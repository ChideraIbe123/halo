"""Size table v1 (rules in DECISIONS.md, 2026-12-05): object names with a typical size, for the neighbors donor.
Paid (xAI and OpenAI); every answer is cached outside the repo. Nothing is scored here and no model answers a task.

  candidates  every phrase of one to three words from our name pools and from the WordNet (artifact and food), LVIS,
              THINGS, Open Images and Objects365 lists. Removed: every object name of dev, dev2, the test set, the 40
              fresh names, set A and set B that is not a v3u training name, and every candidate that shares a head word
              or a WordNet synset with one of them (the `shares` rule of build_name_pool_v10.py). No paid call.
  filter      the one-hand question, in batches, to the xAI model. Only a yes stays.
  sizes       the size question, in batches, to the OpenAI model and to the xAI model separately.
  table       a name stays when the two ranges overlap on all three sorted extents. Its typical size per extent is the
              geometric mean of the lowest low and the highest high. The v3u training names go in with their training
              sizes (per rank, the median over the name's training rows). Also writes a random sample of 60 for a
              hand check.

    python -m scenespec.tasks.build_size_table candidates
    python -m scenespec.tasks.build_size_table filter --xai_cap 20 [--limit 2]
    python -m scenespec.tasks.build_size_table sizes --openai_cap 55 --xai_cap 55 [--limit 2] [--effort low]
    python -m scenespec.tasks.build_size_table table
"""
import argparse
import collections
import csv
import json
import math
import os
import random
import re
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.tasks import build_heldout_v2 as H
from scenespec.tasks import build_name_pool_v10 as V10
from scenespec.tasks import parse as P

DATA = Path(__file__).parents[1] / "data"
CACHE = Path.home() / "Documents" / "Halo-Competition" / "size_table"
LISTS = Path.home() / "Documents" / "Halo-Competition" / "external_lists"
SEED, FILTER_BATCH, SIZE_BATCH, SAMPLE = 20261205, 50, 25, 60
KEYS = ("smallest_cm", "middle_cm", "largest_cm")
XAI_EFFORT, THREADS = "", 48
FILTER_QUESTION = """For each named thing below, with a definition where there is one, answer one question:
Is it one solid physical object that a person can pick up with one hand?

The answer is false for: a liquid, a powder, a pile or a set of many; a living animal, a person or a plant growing in the ground; a place, a building or a thing fixed in place; a thing too big or too heavy for one hand; a material; a word that mostly means something else or names no physical thing.

Answer with one JSON object and nothing else: {{"items": [{{"name": "...", "one_hand_object": true or false}}]}}
with one entry per name, in the same order, the name copied exactly.

{names}"""
SIZE_QUESTION = """For each named object below, with a definition where there is one, think of one typical item of that name. Give the size of the box that just encloses it: its three extents sorted from smallest to largest. For each extent give a low and a high in centimetres that cover typical items of this kind, not unusual ones.

Answer with one JSON object and nothing else: {{"items": [{{"name": "...", "smallest_cm": [low, high], "middle_cm": [low, high], "largest_cm": [low, high]}}]}}
with one entry per name, in the same order, the name copied exactly.

{names}"""


def objects365(path):
    for name in re.findall(r"^\s+\d+: (.+)$", Path(path).read_text(), re.M):
        for part in name.split("/"):
            yield part.strip().lower(), ""


def our_pools():
    for file, keep in (("name_pool_v3.json", lambda c: True), ("name_pool_v3_lvis.json", lambda c: True), ("name_pool_v5.json", lambda c: True), ("name_pool_v6.json", lambda c: True), ("broad_v10_names.json", lambda c: True)):
        for c in json.loads((DATA / file).read_text())["names"]:
            if keep(c):
                yield (c.get("phrase") or c.get("search_phrase") or c["name"]).lower(), c.get("definition", "")


def blocked_names():
    """(names to remove, count per source): the object names of every eval set that are not v3u training names."""
    trained = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"])
    sources = {}
    for file in ("dev_v0.jsonl", "dev2_v0.jsonl", "test_v0.jsonl", "heldout_v2_set_a.jsonl", "heldout_v2_set_b.jsonl"):          # object names only
        sources[file] = {json.loads(line)["object_name"] for line in (DATA / file).read_text().splitlines() if line.strip()}
    sources["fresh_v0_names.json"] = set(json.loads((DATA / "fresh_v0_names.json").read_text())["names"])
    return set().union(*sources.values()) - trained, trained, {k: len(v - trained) for k, v in sources.items()}


def step_candidates():
    synsets, lemmas = V10.read_wordnet(LISTS / "wn31" / "dict" / "data.noun")
    rooms = CACHE.parent / "broad_v10" / "room_lists.jsonl"
    written = [(i["name"], i["definition"]) for line in rooms.read_text().splitlines() for i in json.loads(line)["answer"]] if rooms.exists() else []
    feeds = dict(our_pools=our_pools(), teacher_lists=written, lvis=V10.lvis(LISTS / "lvis_v1_categories.txt"), things=V10.things(LISTS / "things_concepts.tsv"),
                 open_images=V10.open_images(LISTS / "class-descriptions-boxable.csv"), objects365=objects365(LISTS / "o365" / "Objects365.yaml"), wordnet=V10.wordnet(synsets))
    blocked, trained, blocked_by_file = blocked_names()
    raw, gone, kept, removed, examples = collections.Counter(), set(), {}, collections.Counter(), collections.defaultdict(list)
    for source, feed in feeds.items():
        for phrase, definition in feed:
            phrase = re.sub(r"\s+", " ", str(phrase)).strip().lower()
            raw[source] += 1
            if phrase in gone:          # each phrase is counted once
                continue
            gone.add(phrase)
            if phrase in kept:
                kept[phrase]["sources"].add(source)
                kept[phrase]["definition"] = kept[phrase]["definition"] or definition
                continue
            if not V10.WORD.match(phrase) or len(phrase.split()) > 3 or len(phrase) < 3:
                removed["not a plain phrase of one to three words"] += 1
                continue
            head = P.head_noun(phrase)
            if phrase in trained or head in trained and phrase == head:
                removed["a v3u training name (goes in with its training size)"] += 1
                continue
            if head in blocked or phrase in blocked:
                removed["an eval name (dev, dev2, test, fresh, set A or set B)"] += 1
                continue
            close = V10.shares(head, phrase, blocked, lemmas)
            if close:
                reason = "shares a head word with an eval name" if "synset" not in close else "shares a WordNet synset with an eval name"
                removed[reason] += 1
                if len(examples[reason]) < 12:
                    examples[reason].append(f"{phrase}: {close}")
                continue
            gone.discard(phrase)
            kept[phrase] = dict(phrase=phrase, head=head, definition=definition or (synsets[sorted(lemmas[phrase])[0]][1] if phrase in lemmas else ""), sources={source})
    names = sorted((dict(c, sources=sorted(c["sources"])) for c in kept.values()), key=lambda c: c["phrase"])
    excluded = sum(v for k, v in removed.items() if "eval name" in k)
    out = dict(name="size_table_v1_candidates", rule="scenespec/tasks/build_size_table.py candidates", raw_by_source=dict(raw), eval_names_blocked=len(blocked), eval_names_blocked_by_file=blocked_by_file,
               removed=dict(removed.most_common()), removed_by_the_exclusions=excluded, examples_of_removed=dict(examples), candidates=len(names), names=names)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "candidates.json").write_text(json.dumps(out) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "names"}, indent=1))


def lines(batch):
    return "\n".join(f"- {c['phrase']}" + (f": {c['definition'][:140]}" if c["definition"] else "") for c in batch)


def ask_batches(kind, provider, names, size, question):
    """{phrase: the model's entry} over batches; a batch is one cached call keyed by its phrases."""
    batches = [names[k: k + size] for k in range(0, len(names), size)]
    answers = ask_all(kind, provider, [("|".join(c["phrase"] for c in batch), question.format(names=lines(batch))) for batch in batches])
    out = {}
    for batch in batches:
        items = (answers.get("|".join(c["phrase"] for c in batch)) or {}).get("items") or []
        wanted = {c["phrase"] for c in batch}
        out.update({str(i.get("name", "")).lower().strip(): i for i in items if isinstance(i, dict) and str(i.get("name", "")).lower().strip() in wanted})
    return out


def xai_chat(content):
    """(text, dollars) of one grok answer, as build_heldout_v2.xai_chat, with the reasoning effort this module was started with."""
    if H.paid.spent(H.BUDGET["xai"]) >= H.caps["xai"]:
        raise H.paid.OverCap(f"xai: {H.paid.spent(H.BUDGET['xai']):.2f} of {H.caps['xai']} dollars spent")
    body = {"model": H.XAI, "messages": [{"role": "user", "content": content}], "max_completion_tokens": 32000}
    if XAI_EFFORT:
        body["reasoning_effort"] = XAI_EFFORT
    data = json.dumps(body).encode()
    for attempt in range(8):
        request = urllib.request.Request(H.XAI_URL, data=data, headers={"Authorization": f"Bearer {os.environ['XAI_API_KEY']}", "Content-Type": "application/json", "User-Agent": "python-client"})
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                result = json.load(response)
            usage = result["usage"]
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            output = usage["completion_tokens"] + (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
            dollars = ((usage["prompt_tokens"] - cached) * H.XAI_USD_PER_M[0] + cached * H.XAI_USD_PER_M[0] / 10 + output * H.XAI_USD_PER_M[1]) / 1e6
            H.paid._add(H.BUDGET["xai"], dollars)
            return (result["choices"][0]["message"].get("content") or "").strip(), dollars
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503) or attempt == 7:
                raise RuntimeError(f"xAI returned {error.code}: {error.read().decode()[:300]}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == 7:
                raise RuntimeError(f"xAI unreachable: {error}") from error
        time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError("unreachable")


def ask_all(kind, provider, jobs):
    """As build_heldout_v2.ask_all ({key: answer}, cached in `<kind>_<provider>.jsonl`), with this module's thread count."""
    CACHE.mkdir(parents=True, exist_ok=True)
    file, done, stopped, lock = CACHE / f"{kind}_{provider}.jsonl", {}, [], threading.Lock()
    if file.exists():
        for line in file.read_text().splitlines():
            row = json.loads(line)
            done[row["key"]] = row

    def one(job):
        key, prompt = job
        if key in done or stopped:
            return
        try:
            text, usd = H.paid.chat(H.OPENAI, prompt, H.BUDGET["openai"], H.caps["openai"], max_tokens=32000, effort=H.OPENAI_EFFORT) if provider == "openai" else xai_chat(prompt)
            answer = H.as_json(text)
        except H.paid.OverCap as error:
            if not stopped:
                print("cap:", error, flush=True)
            stopped.append(key)
            return
        except (RuntimeError, ValueError) as error:
            print("failed:", provider, key[:60], str(error)[:160], flush=True)
            return
        row = dict(key=key, answer=answer, usd=round(usd, 5), effort=H.OPENAI_EFFORT if provider == "openai" else XAI_EFFORT or "default")
        with lock:
            done[key] = row
            with file.open("a") as f:
                f.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(one, jobs))
    return {key: done[key]["answer"] for key, _ in jobs if key in done}


def setup(args):
    global XAI_EFFORT, THREADS
    XAI_EFFORT, THREADS = args.xai_effort, args.threads
    H.CACHE, H.BUDGET = CACHE, dict(openai="size_table_openai", xai="size_table_xai")
    H.caps.update(openai=getattr(args, "openai_cap", 0.0), xai=getattr(args, "xai_cap", 0.0))
    if getattr(args, "effort", ""):
        H.OPENAI_EFFORT = args.effort


def shuffled_candidates():
    names = json.loads((CACHE / "candidates.json").read_text())["names"]
    random.Random(SEED).shuffle(names)
    return names


def step_filter(args):
    names = shuffled_candidates()
    names = names[: args.limit * FILTER_BATCH] if args.limit else names
    got = ask_batches("filter", "xai", names, FILTER_BATCH, FILTER_QUESTION)
    yes = [c for c in names if (got.get(c["phrase"]) or {}).get("one_hand_object") is True]
    print(json.dumps(dict(asked=len(names), answered=sum(c["phrase"] in got for c in names), yes=len(yes), usd=H.usd("filter", "xai"), spent_xai=H.paid.spent(H.BUDGET["xai"])), indent=1))
    if not args.limit:
        (CACHE / "kept.json").write_text(json.dumps(dict(asked=len(names), answered=sum(c["phrase"] in got for c in names), names=yes)) + "\n")


def span(entry):
    """[[low, high]] * 3 in cm, sorted by rank, or None."""
    try:
        spans = [[float(v) for v in entry[k]] for k in KEYS]
    except (KeyError, TypeError, ValueError):
        return None
    return spans if all(len(s) == 2 and 0 < s[0] <= s[1] for s in spans) and spans[0][0] <= spans[1][1] <= spans[2][1] * 1.0001 else None


def step_sizes(args):
    names = json.loads((CACHE / "kept.json").read_text())["names"]
    names = names[: args.limit * SIZE_BATCH] if args.limit else names
    for provider in args.providers.split(","):
        got = ask_batches("sizes", provider, names, SIZE_BATCH, SIZE_QUESTION)
        print(provider, json.dumps(dict(asked=len(names), readable=sum(span(got.get(c["phrase"]) or {}) is not None for c in names), usd=H.usd("sizes", provider), spent=H.paid.spent(H.BUDGET[provider]))))


def training_sizes():
    """{name: sorted sizes in cm of its v3u training rows}."""
    rows = collections.defaultdict(list)
    for line in (DATA / "sft_v3u_verified.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["object_name"]].append(sorted(100 * v for v in row["spec"]["object"]["size_m"]))
    return rows


def common_lists():
    """{phrase: the common object lists that hold it}, for LVIS, THINGS, Open Images, Objects365 and the DROID task labels."""
    feeds = dict(lvis=V10.lvis(LISTS / "lvis_v1_categories.txt"), things=V10.things(LISTS / "things_concepts.tsv"), open_images=V10.open_images(LISTS / "class-descriptions-boxable.csv"),
                 objects365=objects365(LISTS / "o365" / "Objects365.yaml"))
    held = collections.defaultdict(set)
    for source, feed in feeds.items():
        for phrase, _ in feed:
            held[re.sub(r"\s+", " ", str(phrase)).strip().lower()].add(source)
    for line in (DATA / "droid_tasks_v0.jsonl").read_text().splitlines():          # in-scope task labels: the object phrase and its head noun
        row = json.loads(line)
        for phrase in (row["object_phrase"], row["object"]):
            held[phrase].add("droid")
    return held


def step_table():
    names = json.loads((CACHE / "kept.json").read_text())["names"]
    answers = {provider: ask_batches("sizes", provider, names, SIZE_BATCH, SIZE_QUESTION) for provider in ("openai", "xai")}
    table, counts = {}, collections.Counter()
    for c in names:
        ours, theirs = (span(answers[p].get(c["phrase"]) or {}) for p in ("openai", "xai"))
        if not ours or not theirs:
            counts["no readable range from one of the two"] += 1
        elif any(max(a[0], b[0]) > min(a[1], b[1]) for a, b in zip(ours, theirs)):
            counts["the two ranges do not overlap on some extent"] += 1
        else:
            counts["kept: the two ranges overlap on all three extents"] += 1
            table[c["phrase"]] = dict(source="astra and grok", openai_cm=ours, xai_cm=theirs, typical_cm=[round(math.sqrt(min(a[0], b[0]) * max(a[1], b[1])), 2) for a, b in zip(ours, theirs)])
    trained = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"])
    for name, sizes in sorted(training_sizes().items()):
        if name in trained:
            table[name] = dict(source="v3u training rows", rows=len(sizes), low_cm=[min(s[k] for s in sizes) for k in range(3)], high_cm=[max(s[k] for s in sizes) for k in range(3)],
                               typical_cm=[round(statistics.median(s[k] for s in sizes), 2) for k in range(3)])
            counts["v3u training names"] += 1
    held = common_lists()
    for name, entry in table.items():
        entry["lists"] = sorted(held.get(name, ()))          # empty: only WordNet, our pools or the teacher's lists hold the name
    counts["names in a common object list (LVIS, THINGS, Open Images, Objects365, DROID)"] = sum(bool(e["lists"]) for e in table.values())
    blocked, _, _ = blocked_names()
    assert not blocked & set(table), sorted(blocked & set(table))
    candidates = json.loads((CACHE / "candidates.json").read_text())
    out = dict(name="size_table_v1", units="centimetres, three extents sorted smallest to largest", rule="scenespec/tasks/build_size_table.py; DECISIONS.md 2026-12-05",
               note="Not a size reference of any eval set: no object name of dev, dev2, the test set, the fresh set, set A or set B is in it, nor a name that shares a head word or a WordNet synset with one (v3u training names excepted).",
               models=dict(filter="xai: grok-4.7", sizes=["openai: gpt-6.2-astra", "xai: grok-4.7"]),
               counts=dict(candidates_after_exclusions=candidates["candidates"], removed_by_the_exclusions=candidates["removed_by_the_exclusions"], passed_the_one_hand_question=len(names), **counts, table=len(table)),
               names={k: table[k] for k in sorted(table)})
    (DATA / "size_table_v1.json").write_text(json.dumps(out, indent=0) + "\n")
    sample = random.Random(SEED).sample(sorted(k for k, v in table.items() if v["source"] == "astra and grok"), SAMPLE)
    with open(DATA / "size_table_v1_handcheck60.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "typical_smallest_cm", "typical_middle_cm", "typical_largest_cm", "astra_smallest_cm", "astra_middle_cm", "astra_largest_cm", "grok_smallest_cm", "grok_middle_cm", "grok_largest_cm", "ok", "note"])
        for name in sorted(sample):
            v = table[name]
            writer.writerow([name, *v["typical_cm"], *[f"{a:g} to {b:g}" for a, b in v["openai_cm"]], *[f"{a:g} to {b:g}" for a, b in v["xai_cm"]], "", ""])
    print(json.dumps(out["counts"], indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("candidates", "filter", "sizes", "table"))
    ap.add_argument("--openai_cap", type=float, default=0.0)
    ap.add_argument("--xai_cap", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0, help="batches, for a pilot")
    ap.add_argument("--effort", default="", help="reasoning effort of the OpenAI model")
    ap.add_argument("--xai_effort", default="", help="reasoning effort of the xAI model; empty: its default")
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--providers", default="openai,xai")
    args = ap.parse_args()
    setup(args)
    if args.step == "candidates":
        step_candidates()
    elif args.step == "filter":
        step_filter(args)
    elif args.step == "sizes":
        step_sizes(args)
    else:
        step_table()


if __name__ == "__main__":
    main()
