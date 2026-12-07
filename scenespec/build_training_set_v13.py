"""Training set v13, the last training experiment (DECISIONS.md, 2026-12-06 late): the v12 rows, plus three kinds of
rows built on CPU from the training part of the size table (scenespec/data/names_v12_split.json). Held-out names are
in no row. No model is run here.

  scenes  more scene rows: rows 3 to 6 of a new name, built as v12's second row (a real v3u training row with the name
          swapped in, a size drawn inside the table range, a new target and relation slot per row, the full checker on
          stages 1 to 3 against the table range). At most 9,000 in total; a name's third row goes before any fourth.
  fit     fit rows: for a name with a scene row and a training sentence with a container, where the name's typical
          size does not fit that row's container but some size in its table range does: the object gets the largest
          size that fits (the typical size shrunk toward the low end of the range in steps of 2 percent), kept only if
          the full checker passes. One per name, at most 2,000.
  rows    the v12 rows, the range rows (one per training-part name: the range question, answered with the table
          range), the new scene rows, the fit rows, and more replay rows made as for v12.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.build_training_set_v13 scenes
    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.build_training_set_v13 fit
    python -m scenespec.build_training_set_v13 rows --answers <base answers to replay_prompts_v13.jsonl>
"""
import argparse
import collections
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec.analysis.general_check import tool_calls
from scenespec.build_training_set_v12 import size_answer, sizes_for
from scenespec.geometry import Contract, check_geometry
from scenespec.prompt import build_prompt
from scenespec.size_lookup import load_chain, table_range
from scenespec.spec import SIZE_M, parse_spec
from scenespec.tasks.build_swaps import can_hold
from scenespec.tasks.parse import parse
from scenespec.vote import put_in

DATA = Path(__file__).parent / "data"
PER_NAME, SCENES_TOTAL, FIT_TOTAL, DONORS_TRIED, SHRINK_STEP = 6, 9000, 2000, 48, 0.02
# Written once on 2026-12-06, before any v13 row or score existed (DECISIONS.md).
RANGE_QUESTION = """What are the smallest and the largest typical real-life size of this object: {object}

It is a small item on a table that a robot arm picks up. If it is an animal or a vehicle, it is a toy.

Answer with two lines and nothing else, in this form:
smallest: L x W x H cm
largest: L x W x H cm
where L, W and H are the length, width and height in centimetres, as numbers."""


def order(key):
    return hashlib.sha256(f"v13:{key}".encode()).hexdigest()


def range_answer(entry):
    ref = table_range(entry)
    return "smallest: " + size_answer([v * 100 for v in ref["low"]]) + "\nlargest: " + size_answer([v * 100 for v in ref["high"]])


def swap(d, name):
    """(sentence, contract) of a training row with the name swapped in, or None when the parser does not read it back."""
    text = d["text"].replace(d["contract"]["object"], name)
    read = parse(text)
    if not (read.ok and read.object_phrase == name and read.target == d["target_name"] and read.relation == d["contract"]["relation"]):
        return None
    return text, dict(object=name, target=read.target_phrase, relation=read.relation)


def checks(job):
    import importlib      # noqa: PLC0415 - mujoco is needed only here

    checker, simcheck, controller = (importlib.import_module(f"scenespec.{m}") for m in ("checker", "simcheck", "controller"))
    menagerie = Path(job["menagerie"])
    sim = lambda spec, relation: simcheck.check_sim(spec, relation, menagerie)      # noqa: E731
    arm = lambda spec, relation: controller.check_controller(spec, relation, menagerie)      # noqa: E731
    return lambda answer, contract, sizes: checker.check_output(answer, contract, sizes, sim=sim, controller=arm)      # noqa: E731


def more_rows_for(job):
    """Rows 3 to 6 of one name: continues after its v12 rows, on slots and sentences they did not use."""
    check = checks(job)
    name, entry, targets, have = job["name"], job["entry"], job["targets"], job["have"]
    sizes = dict(objects={name: table_range(entry)}, targets=targets)
    used, taken, made = {tuple(s) for s in job["used_slots"]}, set(job["used_donors"]), []
    for d in job["donors"]:
        if have + len(made) == PER_NAME:
            break
        slot = (d["target_name"], d["contract"]["relation"])
        if slot in used or d["id"] in taken or not can_hold(sizes["objects"][name], targets[d["target_name"]], d["contract"]["relation"]):
            continue
        swapped = swap(d, name)
        if not swapped:
            continue
        text, contract = swapped
        k = have + len(made)
        answer = put_in(json.dumps(d["spec"]), sizes_for(name, entry, k))
        report = check(answer, Contract(object_name=name, target_name=d["target_name"], **contract), sizes)
        if report["passed"]:
            used.add(slot)
            made.append(dict(id=f"v13_{name.replace(' ', '_')}_{k}", text=text, contract=contract, object_name=name, target_name=d["target_name"], spec=json.loads(answer), swapped_from=d["id"],
                             size_rule="drawn inside the table range", stage4=report["stage4"]))
    return made


def fit_row_for(job):
    """One fit row for a name, or None: the first container sentence where the typical size does not fit and a smaller size in the range does."""
    check = checks(job)
    name, entry, targets = job["name"], job["entry"], job["targets"]
    ref = table_range(entry)
    sizes = dict(objects={name: ref}, targets=targets)
    typical = sorted(v / 100 for v in entry["typical_cm"])
    for d in job["donors"]:
        if d["id"] in job["used_donors"] or not can_hold(ref, targets[d["target_name"]], "in"):
            continue
        swapped = swap(d, name)
        if not swapped:
            continue
        text, contract = swapped
        full = Contract(object_name=name, target_name=d["target_name"], **contract)
        fits = lambda size: check_geometry(parse_spec(put_in(json.dumps(d["spec"]), size)), full, sizes)["object_fits_target"]      # noqa: E731
        clamp = lambda size: sorted(min(max(v, math.ceil(lo * 1000) / 1000, SIZE_M[0]), math.floor(hi * 1000) / 1000, SIZE_M[1]) for v, lo, hi in zip(size, ref["low"], ref["high"]))      # noqa: E731
        if fits(clamp(typical)):
            continue          # the typical size fits: not a fit row
        factor, size = 1.0, None
        while factor > SHRINK_STEP:
            factor = round(factor - SHRINK_STEP, 2)
            trial = clamp([math.floor(v * factor * 1000) / 1000 for v in typical])
            if fits(trial):
                size = trial
                break
            if all(abs(v - max(math.ceil(lo * 1000) / 1000, SIZE_M[0])) < 1e-9 for v, lo in zip(trial, ref["low"])):
                break          # already at the low end of the range
        if size is None:
            continue
        answer = put_in(json.dumps(d["spec"]), size)
        report = check(answer, full, sizes)
        if report["passed"]:
            return dict(id=f"v13_fit_{name.replace(' ', '_')}", text=text, contract=contract, object_name=name, target_name=d["target_name"], spec=json.loads(answer), swapped_from=d["id"],
                        size_rule=f"largest size in the table range that fits the container: the typical size times {factor:g}", shrink_factor=factor, stage4=report["stage4"])
    return None


def read(name):
    return [json.loads(line) for line in (DATA / name).read_text().splitlines() if line.strip()]


def donor_rows(targets):
    seen, unique = set(), []
    for d in read("sft_v3u_verified.jsonl"):          # one donor per sentence, as in v12
        if d["text"].count(d["contract"]["object"]) == 1 and d["target_name"] in targets and d["text"] not in seen:
            seen.add(d["text"])
            unique.append(dict(id=d["id"], text=d["text"], contract=d["contract"], target_name=d["target_name"], spec=d["spec"]))
    return unique


def step_scenes(args):
    split, table = json.loads((DATA / "names_v12_split.json").read_text()), json.loads((DATA / "size_table_v1.json").read_text())["names"]
    _, targets = load_chain()
    unique, by_name = donor_rows(targets), collections.defaultdict(list)
    for r in read("sft_v12_scenes_verified.jsonl"):
        by_name[r["object_name"]].append(r)
    assert not set(by_name) - set(split["training"])
    jobs = [dict(name=name, entry=table[name], targets=targets, menagerie=args.menagerie, have=len(rows), used_slots=[(r["target_name"], r["contract"]["relation"]) for r in rows],
                 used_donors=[r["swapped_from"] for r in rows], donors=sorted(unique, key=lambda d: order(name + d["id"]))[:DONORS_TRIED]) for name, rows in sorted(by_name.items())]
    with ProcessPoolExecutor(10) as pool:
        made = [row for rows in pool.map(more_rows_for, jobs, chunksize=8) for row in rows]
    built = len(made)
    made = sorted(made, key=lambda r: (int(r["id"][-1]), order(r["id"])))[:SCENES_TOTAL]          # under the cap, third rows go before fourth rows
    made.sort(key=lambda r: r["id"])
    (DATA / "sft_v13_scenes_verified.jsonl").write_text("".join(json.dumps(r) + "\n" for r in made))
    per_name = collections.Counter(len(by_name[n]) + sum(r["object_name"] == n for r in made) for n in by_name) if len(made) < 200000 else {}
    print(json.dumps(dict(names_with_a_v12_row=len(jobs), rows_built=built, rows_kept_under_the_cap=len(made), rows_by_number=dict(sorted(collections.Counter(int(r["id"][-1]) + 1 for r in made).items())),
                          names_by_scene_rows_v12_and_v13=dict(sorted(per_name.items())), rows_that_also_pass_stage4=sum(r["stage4"] is True for r in made), donor_sentences=len(unique))))


def step_fit(args):
    split, table = json.loads((DATA / "names_v12_split.json").read_text()), json.loads((DATA / "size_table_v1.json").read_text())["names"]
    _, targets = load_chain()
    unique = [d for d in donor_rows(targets) if d["contract"]["relation"] == "in"]
    used = collections.defaultdict(list)
    for r in read("sft_v12_scenes_verified.jsonl") + read("sft_v13_scenes_verified.jsonl"):
        used[r["object_name"]].append(r["swapped_from"])
    names = [n for n in json.loads((DATA / "train_names_v12.json").read_text())["names"] if n in table and n in set(split["training"])]
    jobs = [dict(name=name, entry=table[name], targets=targets, menagerie=args.menagerie, used_donors=used[name], donors=sorted(unique, key=lambda d: order("fit" + name + d["id"]))[:DONORS_TRIED]) for name in names]
    with ProcessPoolExecutor(10) as pool:
        made = [row for row in pool.map(fit_row_for, jobs, chunksize=8) if row]
    built = len(made)
    made = sorted(sorted(made, key=lambda r: order(r["id"]))[:FIT_TOTAL], key=lambda r: r["id"])
    (DATA / "sft_v13_fit_verified.jsonl").write_text("".join(json.dumps(r) + "\n" for r in made))
    factors = sorted(r["shrink_factor"] for r in made)
    print(json.dumps(dict(names_tried=len(jobs), container_sentences=len(unique), rows_built=built, rows_kept_under_the_cap=len(made), shrink_factor_median=factors[len(factors) // 2] if factors else None,
                          shrink_factor_min=factors[0] if factors else None, rows_that_also_pass_stage4=sum(r["stage4"] is True for r in made))))


def step_rows(args):
    split, table = json.loads((DATA / "names_v12_split.json").read_text()), json.loads((DATA / "size_table_v1.json").read_text())["names"]
    held = set(split["held_out"])
    message = lambda role, content: dict(role=role, content=content, tool_calls=None)      # noqa: E731
    v12 = read("sft_v12.jsonl")
    range_rows = [dict(prompt=[message("user", RANGE_QUESTION.format(object=name)), message("assistant", range_answer(table[name]))], tools=None) for name in split["training"]]
    scenes, fit = read("sft_v13_scenes_verified.jsonl"), read("sft_v13_fit_verified.jsonl")
    scene_names = set(json.loads((DATA / "train_names_v12.json").read_text())["names"])
    assert not {s["object_name"] for s in scenes + fit} & held and {s["object_name"] for s in scenes + fit} <= scene_names
    as_row = lambda s: dict(prompt=[message("user", build_prompt(s["text"], s["contract"])), message("assistant", json.dumps(s["spec"]))], tools=None)      # noqa: E731
    answers, replay, kept, dropped = json.loads(Path(args.answers).read_text())["outputs"], [], collections.Counter(), collections.Counter()
    for p in read("replay_prompts_v13.jsonl"):          # the filters of build_training_set_v11.py
        a = answers.get(p["id"])
        calls = tool_calls(a.get("raw", "")) if a and p.get("tools") else []
        reason = ("no answer" if a is None else "cut at the token limit" if a.get("new_tokens", 0) >= args.token_limit else "tool call unreadable" if any(c[1] is None for c in calls)
                  else "empty" if not calls and not a["greedy"].strip() else "looks like a scene spec" if '"size_m"' in a["greedy"] else None)
        if reason:
            dropped[f"{p['kind']}: {reason}"] += 1
            continue
        reply = dict(role="assistant", content="", tool_calls=[dict(type="function", function=dict(name=n, arguments=json.dumps(arguments))) for n, arguments in calls]) if calls else message("assistant", a["greedy"].strip())
        replay.append(dict(prompt=[message("user", p["prompt"]), reply], tools=json.dumps(p["tools"]) if p.get("tools") else None))
        kept[p["kind"]] += 1
    old_replay = json.loads((DATA / "sft_v12_summary.json").read_text())["replay_rows"]
    rows = sorted(replay, key=lambda r: r["prompt"][1]["tool_calls"] is None) + v12 + range_rows + [as_row(s) for s in scenes] + [as_row(s) for s in fit]          # rows with a tool call first, as in v11 and v12
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (DATA / "sft_v13.jsonl").write_text(text)
    summary = dict(rows=len(rows), v12_rows=len(v12), range_rows=len(range_rows), scene_rows_new=len(scenes), fit_rows=len(fit), scene_rows_all_new_names=len(read("sft_v12_scenes_verified.jsonl")) + len(scenes) + len(fit),
                   replay_rows=old_replay + len(replay), replay_rows_new=len(replay), replay_new_by_kind=dict(kept), replay_dropped=dict(dropped), replay_share_percent=round(100 * (old_replay + len(replay)) / len(rows), 1),
                   held_out_names_in_any_new_row=0, vote_names_file="scenespec/data/train_names_v12.json (unchanged: no new name got a scene row)", token_limit=args.token_limit, sha256=hashlib.sha256(text.encode()).hexdigest())
    (DATA / "sft_v13_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("scenes", "fit", "rows"))
    ap.add_argument("--answers")
    ap.add_argument("--token_limit", type=int, default=512)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    dict(scenes=step_scenes, fit=step_fit, rows=step_rows)[args.step](args)


if __name__ == "__main__":
    main()
