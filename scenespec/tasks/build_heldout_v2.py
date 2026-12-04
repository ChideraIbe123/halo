"""Held-out set v2: only objects a robot arm could pick and place on a table. The v1 files stay as they are. Paid
(OpenAI and xAI); every answer is cached outside the repo. Nothing is scored here and no model answers a task.

  filter_v1  every v1 name is put to both models with FILTER_QUESTION (the text logged in DECISIONS.md on
             2026-12-04 before any answer). Yes only when both say yes.
  refill     candidates, most common first: names of the v5 or v6 pool that are not v3u training names; then LVIS
             and Open Images category names. A candidate must not share a head word or WordNet synset with a v3u,
             dev, dev2, test or fresh name or a name already in v2, must be read by the task parser as a name that
             is not in the v3u list, and must pass the question (the OpenAI model first; the xAI model is asked
             only when the OpenAI model said yes, since one no decides). Then the v1 reference method with the
             OpenAI model, the same size question five times to the xAI model, target picks and sentences.
  finish     the xAI size check on the v1 names that passed, the sets, the tasks and the review file.

The xAI size check: its five answers make a range by the v1 agreement rule. A name is dropped when the two ranges do
not overlap on at least one extent, and flagged when the midpoint of the xAI range is outside the OpenAI range on any
extent. The final range is the OpenAI range.

    python -m scenespec.tasks.build_heldout_v2 filter_v1 --openai_cap 28 --xai_cap 26 [--limit 10]
    python -m scenespec.tasks.build_heldout_v2 refill --openai_cap 28 --xai_cap 26 --wordnet <data.noun> [--batch 40] [--max_candidates 0]
    python -m scenespec.tasks.build_heldout_v2 finish --openai_cap 28 --xai_cap 26
"""
import argparse
import collections
import csv
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.geometry import GRIPPER_MAX_WIDTH_M
from scenespec.sizes.heldout_refs_v1 import ASKS, KEYS, decide, readable
from scenespec.sizes.heldout_refs_v1 import PROMPT as SIZE_PROMPT
from scenespec.sizes.review_auto_v5 import sentence_phrase
from scenespec.spec import SIZE_M
from scenespec.tasks.build_heldout_v1 import PLAIN, donors_by_slot
from scenespec.tasks.build_heldout_v1 import PROMPT as TARGET_PROMPT
from scenespec.tasks.build_name_pool_v10 import read_wordnet, shares
from scenespec.tasks.build_swaps import can_hold, order
from scenespec.tasks.parse import parse
from scenespec.teacher import paid

DATA = Path(__file__).parents[1] / "data"
CACHE = Path.home() / "Documents" / "Halo-Competition" / "heldout_v2"
LISTS = Path.home() / "Documents" / "Halo-Competition" / "external_lists"
OPENAI, OPENAI_EFFORT, XAI, XAI_URL = "gpt-6.2-astra", "xhigh", "grok-4.7", "https://api.x.ai/v1/chat/completions"
XAI_USD_PER_M = (2.0, 6.0)          # input, output; reasoning tokens are billed as output and reported outside completion_tokens
BUDGET = dict(openai="heldout_v2_openai", xai="heldout_v2_xai")
SEED, PER_SET, TASKS_PER_NAME = 20261204, 100, 3
CONDITIONS = ("known_word", "one_hand", "tabletop", "size_1_to_30_cm", "gripper_can_hold", "one_solid_item", "not_weapon_drug_animal")
FILTER_QUESTION = """Object name: {name}
Definition: {definition}

Decide whether this is an everyday tabletop object that a robot arm could pick and place. Answer yes only if ALL of these hold:
1. A typical adult knows the word without looking it up.
2. It is a physical object a person can pick up with one hand.
3. It would plausibly sit on a table, counter, desk or workbench.
4. Its usual longest side is between 1 cm and 30 cm.
5. A Franka robot arm with a gripper that opens 8 cm could pick it up and place it: the object usually has a side of 8 cm or less that the gripper can close on.
6. It is one solid item: not a liquid, a powder, a pile, or a thing fixed in place.
7. It is not a weapon, a drug or a living animal.

Reply with one JSON object and nothing else:
{{"known_word": true|false, "one_hand": true|false, "tabletop": true|false, "size_1_to_30_cm": true|false, "gripper_can_hold": true|false, "one_solid_item": true|false, "not_weapon_drug_animal": true|false, "everyday_tabletop": "yes"|"no", "reason": "<one short sentence>"}}
"everyday_tabletop" is "yes" only when all seven are true."""
NO_DEFINITION = "the everyday object of this name"
caps, lock = dict(openai=0.0, xai=0.0), threading.Lock()


def xai_chat(content):
    """(text, dollars) of one grok answer at the model's default reasoning effort."""
    if paid.spent(BUDGET["xai"]) >= caps["xai"]:
        raise paid.OverCap(f"xai: {paid.spent(BUDGET['xai']):.2f} of {caps['xai']} dollars spent")
    data = json.dumps({"model": XAI, "messages": [{"role": "user", "content": content}], "max_completion_tokens": 32000}).encode()
    for attempt in range(8):
        request = urllib.request.Request(XAI_URL, data=data, headers={"Authorization": f"Bearer {os.environ['XAI_API_KEY']}", "Content-Type": "application/json", "User-Agent": "python-client"})
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                result = json.load(response)
            usage = result["usage"]
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            output = usage["completion_tokens"] + (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
            dollars = ((usage["prompt_tokens"] - cached) * XAI_USD_PER_M[0] + cached * XAI_USD_PER_M[0] / 10 + output * XAI_USD_PER_M[1]) / 1e6
            paid._add(BUDGET["xai"], dollars)
            return (result["choices"][0]["message"].get("content") or "").strip(), dollars
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503) or attempt == 7:
                raise RuntimeError(f"xAI returned {error.code}: {error.read().decode()[:300]}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == 7:
                raise RuntimeError(f"xAI unreachable: {error}") from error
        time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError("unreachable")


def as_json(text):
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start: end + 1])


def ask_all(kind, provider, jobs):
    """{key: answer} for (key, prompt) jobs, asking only what the cache `<kind>_<provider>.jsonl` does not hold."""
    CACHE.mkdir(parents=True, exist_ok=True)
    file, done = CACHE / f"{kind}_{provider}.jsonl", {}
    if file.exists():
        for line in file.read_text().splitlines():
            row = json.loads(line)
            done[row["key"]] = row
    stopped = []

    def one(job):
        key, prompt = job
        if key in done or stopped:
            return
        try:
            if provider == "openai":
                text, usd = paid.chat(OPENAI, prompt, BUDGET["openai"], caps["openai"], max_tokens=32000, effort=OPENAI_EFFORT)
            else:
                text, usd = xai_chat(prompt)
            answer = as_json(text)
        except paid.OverCap as error:
            if not stopped:
                print("cap:", error, flush=True)
            stopped.append(key)
            return
        except (RuntimeError, ValueError) as error:
            print("failed:", provider, key, str(error)[:160], flush=True)
            return
        row = dict(key=key, answer=answer, usd=round(usd, 5))
        with lock:
            done[key] = row
            with file.open("a") as f:
                f.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(one, jobs))
    return {key: done[key]["answer"] for key, _ in jobs if key in done}


def usd(kind, provider):
    file = CACHE / f"{kind}_{provider}.jsonl"
    return round(sum(json.loads(line)["usd"] for line in file.read_text().splitlines()), 2) if file.exists() else 0.0


def verdict(answer):
    """(yes, [conditions marked false]) of one filter answer; an unreadable answer is (False, ["unreadable"])."""
    if not isinstance(answer, dict) or any(not isinstance(answer.get(k), bool) for k in CONDITIONS):
        return False, ["unreadable"]
    false = [k for k in CONDITIONS if not answer[k]]
    return str(answer.get("everyday_tabletop", "")).lower() == "yes" and not false, false


def filter_jobs(names):
    return [(c["name"], FILTER_QUESTION.format(name=c["phrase"], definition=c["definition"] or NO_DEFINITION)) for c in names]


def size_range(provider, names):
    """{name: dict(estimates, agreeing, range or None)} from five size answers per name."""
    answers = ask_all("sizes", provider, [(f"{c['name']}|{k}", SIZE_PROMPT.format(phrase=c["phrase"], definition=c["definition"] or NO_DEFINITION)) for c in names for k in range(ASKS)])
    out = {}
    for c in names:
        got = [answers[f"{c['name']}|{k}"] for k in range(ASKS) if f"{c['name']}|{k}" in answers]
        estimates = [e for e in (readable(a) for a in got) if e]
        group, span = decide(estimates) if len(estimates) >= ASKS - 1 else (None, None)
        out[c["name"]] = dict(asked=len(got), estimates_cm=[e["spans"] for e in estimates], agreeing=len(group) if group else 0, range_cm=span)
    return out


def compare(ours, theirs):
    """("ok" | "flag" | "drop" | "no xAI range", note) for the OpenAI range against the xAI range."""
    if theirs is None:
        return "no xAI range", "the xAI answers gave no agreeing range"
    apart = [KEYS[k] for k in range(3) if max(ours[k][0], theirs[k][0]) > min(ours[k][1], theirs[k][1])]
    if apart:
        return "drop", "ranges do not overlap on " + ", ".join(apart)
    outside = [KEYS[k] for k in range(3) if not ours[k][0] <= (theirs[k][0] + theirs[k][1]) / 2 <= ours[k][1]]
    return ("flag", "xAI midpoint outside the OpenAI range on " + ", ".join(outside)) if outside else ("ok", "")


def supported(span):
    """The scorer's own supported test on a range in cm (geometry.unsupported_reason): the middle extent's low is
    within the gripper and the smallest extent's high is not under the spec minimum; and the largest extent's low is
    not over the spec maximum, or no answer inside the spec's bounds could be in range."""
    return span[1][0] / 100 <= GRIPPER_MAX_WIDTH_M and span[0][1] / 100 >= SIZE_M[0] and span[2][0] / 100 <= SIZE_M[1]


def make_tasks(c, pick, slots, containers, surfaces, targets):
    """Up to four task rows for one name, as in v1: two containers then two surfaces."""
    wanted = [(t, "in") for t in pick["containers"] if t in containers][:2] + [(t, "on") for t in pick["surfaces"] if t in surfaces][:2]
    made = []
    for target, relation in wanted:
        sentence = None
        for d in sorted(slots[(target, relation)], key=lambda d: order(c["name"] + d["id"])):
            text = d["text"].replace(d["contract"]["object"], c["wording"])
            read = parse(text)
            if read.ok and read.object == c["name"] and read.target == target and read.relation == relation and text not in {m["text"] for m in made}:
                sentence = dict(text=text, contract=dict(object=read.object_phrase, target=read.target_phrase, relation=relation), swapped_from=d["id"])
                break
        if sentence is None:
            text = PLAIN[relation].format(object=c["wording"], target=target)
            read = parse(text)
            if read.ok and read.object == c["name"] and read.target == target and read.relation == relation:
                sentence = dict(text=text, contract=dict(object=read.object_phrase, target=read.target_phrase, relation=relation), swapped_from=None)
        if sentence:
            low = [v[0] / 100 for v in c["range_cm"]]
            made.append(dict(**sentence, object_name=c["name"], target_name=target, synthetic=True, bucket="eval_unseen_object", target_kind="container" if relation == "in" else "surface",
                             fits_by_proposed_range=bool(can_hold(dict(low=low), targets[target], relation))))
    return made


def blocked_names():
    trained = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"])
    evals = set()
    for file in ("dev_v0.jsonl", "dev2_v0.jsonl", "test_v0.jsonl"):          # object names only
        evals |= {json.loads(line)["object_name"] for line in (DATA / file).read_text().splitlines() if line.strip()}
    return trained, trained | evals | set(json.loads((DATA / "fresh_v0_names.json").read_text())["names"])


def candidates():
    """Refill candidates in order: pool names by frequency, then LVIS names (frequent, common, rare), then Open Images."""
    rank = {line.split()[0]: k for k, line in enumerate((LISTS / "en_50k.txt").read_text().splitlines()) if line.strip()}
    trained, _ = blocked_names()
    v1 = {c["name"] for c in json.loads((DATA / "heldout_v1_names.json").read_text())["names"]}
    pool = {}
    for c in json.loads((DATA / "name_pool_v5_trimmed.json").read_text())["names"]:
        if c["kept"]:
            pool.setdefault(c["name"], dict(name=c["name"], phrase=c["phrase"], definition=c["definition"], source=f"v5 pool ({c['source']})"))
    for c in json.loads((DATA / "name_pool_v6.json").read_text())["names"]:
        if c["one_hand_object"]:
            pool.setdefault(c["name"], dict(name=c["name"], phrase=c["phrase"], definition=c["definition"], source=f"v6 pool ({c['source']})"))
    out = sorted((c for c in pool.values() if c["name"] not in trained | v1), key=lambda c: (rank.get(c["name"], 10 ** 9), c["name"]))
    seen = set(pool) | v1
    lvis = json.loads((DATA / "name_pool_v3_lvis.json").read_text())["names"]
    for c in sorted(lvis, key=lambda c: ("fcr".index(c["frequency"]), rank.get(c["name"], 10 ** 9), c["name"])):
        if c["name"] not in seen | trained:
            seen.add(c["name"])
            out.append(dict(name=c["name"], phrase=c["name"], definition=c["definition"], source="lvis"))
    names = sorted({line.split(",", 1)[1].strip().lower() for line in (LISTS / "class-descriptions-boxable.csv").read_text().splitlines() if "," in line})
    for name in sorted(names, key=lambda n: (rank.get(n, 10 ** 9), n)):
        if name not in seen | trained:
            seen.add(name)
            out.append(dict(name=name, phrase=name, definition="", source="open_images"))
    return out


def load_state():
    file = DATA / "heldout_v2_names.json"
    return json.loads(file.read_text()) if file.exists() else dict(v1=[], new=[], refill_log=[])


def save_state(state):
    (DATA / "heldout_v2_names.json").write_text(json.dumps(state, indent=1) + "\n")


def step_filter_v1(limit):
    drawn = json.loads((DATA / "heldout_v1_names.json").read_text())["names"]
    drawn = drawn[:limit] if limit else drawn
    jobs = filter_jobs(drawn)
    answers = {p: ask_all("filter", p, jobs) for p in ("openai", "xai")}
    estimates = {r["name"]: r for r in json.loads((DATA / "heldout_v1_estimates.json").read_text())["names"]}
    split = json.loads((DATA / "heldout_v1_split.json").read_text())
    where = {**{n: "A" for n in split["set_a"]}, **{n: "B" for n in split["set_b"]}}
    rows, passed, rare, dropped = [], [], [], []
    for c in drawn:
        got = {p: answers[p].get(c["name"]) for p in answers}
        if any(a is None for a in got.values()):
            rows.append(dict(name=c["name"], asked=False))
            continue
        read = {p: verdict(a) for p, a in got.items()}
        false = {p: read[p][1] for p in read}
        yes = all(read[p][0] for p in read)
        rows.append(dict(name=c["name"], definition=c["definition"], everyday_tabletop="yes" if yes else "no", openai=got["openai"], xai=got["xai"]))
        r = estimates[c["name"]]
        if yes and r["kept"] and supported(r["proposed_cm"]):
            passed.append(dict(c, source="v1 draw (" + c["source"] + ")", v1_set=where.get(c["name"]), range_cm=r["proposed_cm"], estimates_cm=r["estimates_cm"]))
        elif yes:
            dropped.append(dict(name=c["name"], reason="passed the question; " + ("no agreeing reference in v1" if not r["kept"] else "not a supported task by the v1 range (gripper width or spec size limits)")))
        elif all(set(f) <= {"known_word"} for f in false.values()) and any(false.values()):
            rare.append(dict(c, v1_set=where.get(c["name"]), said_rare_by=[p for p in false if false[p]], kept_by_agreement=r["kept"], proposed_cm=r["proposed_cm"]))
        else:
            dropped.append(dict(name=c["name"], reason="failed the question", conditions_false=false))
    (DATA / "heldout_v2_filter.json").write_text(json.dumps(dict(name="heldout_v2_filter", question=FILTER_QUESTION, models=dict(openai=f"{OPENAI}, reasoning effort {OPENAI_EFFORT}", xai=f"{XAI}, default reasoning effort"),
                                                                 rule="yes only when both models say yes", v1_names=rows, refill_candidates=load_filter_rows()), indent=1) + "\n")
    if not limit:
        (DATA / "heldout_rare_v1.json").write_text(json.dumps(dict(name="heldout_rare_v1", note="v1 names that failed the everyday-tabletop question only because the word is rare (in both models' answers every condition marked false is the first). Unscored.",
                                                                   names=rare), indent=1) + "\n")
        (DATA / "heldout_v2_dropped.json").write_text(json.dumps(dict(name="heldout_v2_dropped", v1_names=dropped, refill=load_state().get("refill_dropped", [])), indent=1) + "\n")
        state = load_state()
        state["v1"] = passed
        save_state(state)
    count = collections.Counter(k for d in dropped for f in d.get("conditions_false", {}).values() for k in f)
    print(json.dumps(dict(asked=sum(r.get("asked", True) for r in rows), passed_question=sum(r.get("everyday_tabletop") == "yes" for r in rows), pass_with_reference_and_gripper=len(passed), rare_only=len(rare), dropped=len(dropped),
                          dropped_conditions_false=dict(count.most_common()), usd=dict(openai=usd("filter", "openai"), xai=usd("filter", "xai")))))


def load_filter_rows():
    file = DATA / "heldout_v2_filter.json"
    return json.loads(file.read_text()).get("refill_candidates", []) if file.exists() else []


def step_refill(wordnet, batch, max_candidates):
    _, lemmas = read_wordnet(Path(wordnet).expanduser())
    trained, blocked = blocked_names()
    state = load_state()
    slots, containers, surfaces = donors_by_slot()
    targets = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())["targets"]
    accepted, log = {c["name"]: c for c in state["new"]}, {r["name"]: r for r in state.get("refill_log", [])}
    in_sets = sum(c.get("xai_check") != "drop" for c in state["v1"])
    todo = [c for c in candidates() if c["name"] not in log]
    todo = todo[:max_candidates] if max_candidates else todo
    while todo and in_sets + len(accepted) < 2 * PER_SET:
        group, names_now = [], blocked | {c["name"] for c in state["v1"]} | set(accepted)
        while todo and len(group) < batch:
            c = todo.pop(0)
            close = shares(c["name"], c["phrase"], names_now | {g["name"] for g in group}, lemmas)
            wording = sentence_phrase(c["phrase"], c["name"])
            read = parse(f"put the {wording} in the bowl") if wording else None
            why = close or ("the task parser cannot read it" if not (read and read.ok and read.object == c["name"]) else "the parser's name is a v3u training name" if read.object in trained else None)
            if why:
                log[c["name"]] = dict(name=c["name"], source=c["source"], outcome="not asked: " + why)
            else:
                group.append(dict(c, wording=wording))
        first = ask_all("filter", "openai", filter_jobs(group))
        yes1 = [c for c in group if c["name"] in first and verdict(first[c["name"]])[0]]
        second = ask_all("filter", "xai", filter_jobs(yes1))
        yes2 = [c for c in yes1 if c["name"] in second and verdict(second[c["name"]])[0]]
        ours = size_range("openai", yes2)
        sized = [dict(c, range_cm=ours[c["name"]]["range_cm"], estimates_cm=ours[c["name"]]["estimates_cm"]) for c in yes2 if ours[c["name"]]["range_cm"] and supported(ours[c["name"]]["range_cm"])]
        theirs = size_range("xai", sized)
        checked = [(c, compare(c["range_cm"], theirs[c["name"]]["range_cm"])) for c in sized if theirs[c["name"]]["asked"] == ASKS]
        alive = [dict(c, xai_range_cm=theirs[c["name"]]["range_cm"], xai_check=r[0], xai_note=r[1]) for c, r in checked if r[0] != "drop"]
        picks = ask_all("targets", "openai", [(c["name"], TARGET_PROMPT.format(phrase=c["phrase"], definition=c["definition"] or NO_DEFINITION, containers=", ".join(containers), surfaces=", ".join(surfaces))) for c in alive])
        made = {}
        for c in alive:
            p = picks.get(c["name"])
            if isinstance(p, dict) and isinstance(p.get("containers"), list) and isinstance(p.get("surfaces"), list):
                made[c["name"]] = make_tasks(c, dict(containers=[str(v) for v in p["containers"]], surfaces=[str(v) for v in p["surfaces"]]), slots, containers, surfaces, targets)
        for c in group:
            n = c["name"]
            entry = dict(name=n, source=c["source"], openai=first.get(n), xai=second.get(n))
            if n not in first:
                entry["outcome"] = "not answered (cap or failure)"
            elif c not in yes1:
                entry["outcome"] = "failed the question: OpenAI model says no (" + ", ".join(verdict(first[n])[1]) + ")"
            elif n not in second:
                entry["outcome"] = "not answered by the xAI model (cap or failure)"
            elif c not in yes2:
                entry["outcome"] = "failed the question: xAI model says no (" + ", ".join(verdict(second[n])[1]) + ")"
            elif not ours[n]["range_cm"]:
                entry["outcome"] = "no agreeing OpenAI reference" if ours[n]["asked"] == ASKS else "reference not asked in full (cap or failure)"
            elif not supported(ours[n]["range_cm"]):
                entry["outcome"] = "not a supported task by its range (gripper width or spec size limits)"
            elif theirs[n]["asked"] < ASKS:
                entry["outcome"] = "xAI size check not asked in full (cap or failure)"
            elif n not in {a["name"] for a in alive}:
                entry["outcome"] = "dropped by the xAI size check: " + dict((x["name"], r[1]) for x, r in checked)[n]
            elif len(made.get(n, [])) < TASKS_PER_NAME:
                entry["outcome"] = f"fewer than {TASKS_PER_NAME} readable sentences"
            else:
                entry["outcome"] = "accepted"
                accepted[n] = dict(next(a for a in alive if a["name"] == n), tasks=made[n][:TASKS_PER_NAME])
            if "not answered" in entry["outcome"] or "not asked in full" in entry["outcome"]:
                continue          # asked again on the next run
            log[n] = entry
        state["new"], state["refill_log"] = list(accepted.values()), list(log.values())
        save_state(state)
        spent = {p: round(paid.spent(BUDGET[p]), 2) for p in BUDGET}
        print(json.dumps(dict(candidates_seen=len(log), accepted_new=len(accepted), in_sets_v1=in_sets, spent=spent)), flush=True)
        if any(spent[p] >= caps[p] for p in caps):
            break
    print(json.dumps(dict(collections.Counter(r["outcome"].split(":")[0].split(" (")[0] for r in log.values()).most_common())))


def step_finish():
    state = load_state()
    theirs = size_range("xai", state["v1"])
    for c in state["v1"]:
        t = theirs[c["name"]]
        c["xai_range_cm"] = t["range_cm"]
        c["xai_check"], c["xai_note"] = compare(c["range_cm"], t["range_cm"]) if t["asked"] == ASKS else ("not asked", "the xAI size check was not asked in full")
    v1_tasks = collections.defaultdict(list)
    for line in (DATA / "heldout_v1_tasks.jsonl").read_text().splitlines():
        t = json.loads(line)
        v1_tasks[t["object_name"]].append(t)
    alive = [c for c in state["v1"] if c["xai_check"] not in ("drop", "not asked")]
    sets = dict(A=[c for c in alive if c["v1_set"] == "A"], B=[c for c in alive if c["v1_set"] == "B"])
    new = [c for c in alive if c["v1_set"] is None] + state["new"]          # in order: the v1 name that was in neither set, then refill names most common first
    new = new[: max(0, 2 * PER_SET - len(sets["A"]) - len(sets["B"]))]
    order_ = sorted(new, key=lambda c: c["name"])
    random.Random(SEED).shuffle(order_)
    neither = []
    for c in order_:
        key = "A" if len(sets["A"]) <= len(sets["B"]) else "B"
        (sets[key] if len(sets[key]) < PER_SET else neither).append(c)
    while len(sets["A"]) != len(sets["B"]):          # equal sizes: the last name assigned to the larger set goes to neither
        key = "A" if len(sets["A"]) > len(sets["B"]) else "B"
        neither.append(next(c for c in reversed(order_) if c in sets[key]) if any(c in sets[key] for c in order_) else sets[key][-1])
        sets[key].remove(neither[-1])
    filt = json.loads((DATA / "heldout_v2_filter.json").read_text())
    answers = {r["name"]: r for r in filt["v1_names"] if "openai" in r}
    answers.update({r["name"]: r for r in state.get("refill_log", []) if r.get("openai")})
    rows = []
    for key in ("A", "B"):
        tasks = []
        for c in sorted(sets[key], key=lambda c: c["name"]):
            mine = c["tasks"] if "tasks" in c else [{k: v for k, v in t.items() if k != "id"} | dict(v1_id=t["id"]) for t in v1_tasks[c["name"]][:TASKS_PER_NAME]]
            tasks += [dict(id=f"heldout_v2_{c['name'].replace(' ', '_')}_{k:02d}", **t, set=key) for k, t in enumerate(mine)]
            rows.append((c, key, [t["text"] for t in mine]))
        (DATA / f"heldout_v2_set_{key.lower()}.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    (DATA / "heldout_v2_split.json").write_text(json.dumps(dict(
        name="heldout_v2_split", seed=SEED, rule="scenespec/tasks/build_heldout_v2.py finish",
        note="Set A is for decisions. Set B is sealed and scored once, at the end, with the test set. Nothing is scored before the participant approves the references. Names and references never enter a training set.",
        set_a=sorted(c["name"] for c in sets["A"]), set_b=sorted(c["name"] for c in sets["B"]), in_neither=sorted(c["name"] for c in neither),
        dropped_by_xai_size_check=sorted(c["name"] for c in state["v1"] if c["xai_check"] == "drop") + sorted(r["name"] for r in state.get("refill_log", []) if r["outcome"].startswith("dropped by the xAI"))), indent=1) + "\n")
    (DATA / "heldout_v2_estimates.json").write_text(json.dumps(dict(
        name="heldout_v2_estimates", models=dict(openai=f"{OPENAI}, reasoning effort {OPENAI_EFFORT}", xai=f"{XAI}, default reasoning effort"), prompt=SIZE_PROMPT, asks_per_name=ASKS,
        rule="the final range is the OpenAI range; the xAI range can drop or flag a name", names=[dict(name=c["name"], set=key, source=c["source"], range_cm=c["range_cm"], openai_estimates_cm=c["estimates_cm"], xai_range_cm=c["xai_range_cm"],
                                                                                                    xai_check=c["xai_check"], xai_note=c["xai_note"], gripper_rule="supported") for c, key, _ in rows]), indent=1) + "\n")
    span = lambda v: f"{v[0]:g} to {v[1]:g}"      # noqa: E731
    say = lambda a: ("yes" if verdict(a)[0] else "no: " + ", ".join(verdict(a)[1])) + f" ({str(a.get('reason', ''))[:160]})" if isinstance(a, dict) else ""      # noqa: E731
    with open(DATA / "heldout_v2_review.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "definition", "set", "source", "filter_openai", "filter_xai", "openai_smallest_cm", "openai_middle_cm", "openai_largest_cm", "xai_smallest_cm", "xai_middle_cm", "xai_largest_cm", "flag",
                         "gripper_rule", "sentence_1", "sentence_2", "sentence_3", "corr_keep", "corr_smallest_cm", "corr_middle_cm", "corr_largest_cm", "corr_note"])
        for c, key, texts in sorted(rows, key=lambda r: (r[0]["xai_check"] == "ok", r[0]["name"])):
            a = answers.get(c["name"], {})
            xai = [span(v) for v in c["xai_range_cm"]] if c["xai_range_cm"] else ["", "", ""]
            writer.writerow([c["name"], c["definition"], key, c["source"], say(a.get("openai")), say(a.get("xai")), *[span(v) for v in c["range_cm"]], *xai, c["xai_note"], "supported", *texts, "", "", "", "", ""])
    save_state(state)
    dropped = json.loads((DATA / "heldout_v2_dropped.json").read_text())
    dropped["refill"] = [dict(name=r["name"], source=r["source"], reason=r["outcome"]) for r in state.get("refill_log", []) if r["outcome"] != "accepted"]
    dropped["v1_dropped_by_xai_size_check"] = [dict(name=c["name"], reason=c["xai_note"]) for c in state["v1"] if c["xai_check"] == "drop"]
    (DATA / "heldout_v2_dropped.json").write_text(json.dumps(dropped, indent=1) + "\n")
    filt["refill_candidates"] = [dict(name=r["name"], source=r["source"], outcome=r["outcome"], openai=r.get("openai"), xai=r.get("xai")) for r in state.get("refill_log", [])]
    (DATA / "heldout_v2_filter.json").write_text(json.dumps(filt, indent=1) + "\n")
    print(json.dumps(dict(set_a=len(sets["A"]), set_b=len(sets["B"]), in_neither=len(neither), tasks_per_set=TASKS_PER_NAME * len(sets["A"]),
                          v1_names_in_sets=sum(c in state["v1"] for c, _, _ in rows), new_names_in_sets=sum(c not in state["v1"] for c, _, _ in rows),
                          sources=dict(collections.Counter(c["source"].split(" (")[0] for c, _, _ in rows)), xai_check_v1=dict(collections.Counter(c["xai_check"] for c in state["v1"])),
                          xai_check_in_sets=dict(collections.Counter(c["xai_check"] for c, _, _ in rows)), does_not_fit_by_range=sum(1 for key in "ab" for line in (DATA / f"heldout_v2_set_{key}.jsonl").read_text().splitlines() if not json.loads(line)["fits_by_proposed_range"]),
                          usd={f"{k}_{p}": usd(k, p) for k in ("filter", "sizes", "targets") for p in ("openai", "xai")}, ledger={p: round(paid.spent(BUDGET[p]), 2) for p in BUDGET})))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("filter_v1", "refill", "finish", "candidates"))
    ap.add_argument("--openai_cap", type=float, default=0.0)
    ap.add_argument("--xai_cap", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--wordnet", default=str(LISTS / "wn31" / "dict" / "data.noun"))
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--max_candidates", type=int, default=0)
    args = ap.parse_args()
    caps.update(openai=args.openai_cap, xai=args.xai_cap)
    if args.step == "filter_v1":
        step_filter_v1(args.limit)
    elif args.step == "refill":
        step_refill(args.wordnet, args.batch, args.max_candidates)
    elif args.step == "finish":
        step_finish()
    else:
        found = candidates()
        print(len(found), dict(collections.Counter(c["source"].split(" (")[0] for c in found)), [c["name"] for c in found[:80]])


if __name__ == "__main__":
    main()
