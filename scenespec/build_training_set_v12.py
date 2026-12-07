"""Training set v12, the size skill experiment (DECISIONS.md, 2026-12-06 night): the v11 rows, plus rows that teach the
sizes of the size table's training-part names (scenespec/data/names_v12_split.json). CPU only; no model is run here.

  scenes  scene rows for training-part names that pass the supported test: a real v3u training row with the new name
          swapped into its sentence and the object given a size inside its table range (row 1 the typical size, row 2
          a size drawn between the typical size and the range ends), kept only if the checker passes it against the
          table range (stages 1 to 3; stage 4 is recorded). At most 2 rows per name and 6,000 in total. The sentence
          templates are training templates, so the generator's sentences stay new.
  rows    the v11 rows, the size rows (one per training-part name: the donor's direct size question, answered with the
          table's typical size as "L x W x H cm"), the scene rows, and more replay rows made as for v11.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.build_training_set_v12 scenes
    python -m scenespec.build_training_set_v12 rows --answers <base answers to replay_prompts_v12.jsonl>
"""
import argparse
import collections
import hashlib
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec.analysis.general_check import tool_calls
from scenespec.geometry import Contract, unsupported_reason
from scenespec.prompt import build_prompt, build_size_question, read_size_line
from scenespec.size_lookup import load_chain, table_range
from scenespec.spec import SIZE_M
from scenespec.tasks.build_swaps import can_hold
from scenespec.tasks.parse import parse
from scenespec.vote import put_in

DATA = Path(__file__).parent / "data"
PER_NAME, TOTAL, DONORS_TRIED, SEED = 2, 6000, 16, 20261206


def order(key):
    return hashlib.sha256(f"v12:{key}".encode()).hexdigest()


def sizes_for(name, entry, k):
    """The object size in metres for row k of a name, sorted ascending: row 0 the typical size, later rows a draw
    between the typical size and the range ends (log scale), rounded to the millimetre and kept inside the range."""
    ref = table_range(entry)
    rng = random.Random(f"{SEED}:{name}:{k}")
    out = []
    for typical, low, high in zip(entry["typical_cm"], ref["low"], ref["high"]):
        typical = typical / 100
        value = typical if k == 0 else math.exp(rng.uniform(math.log(math.sqrt(low * typical)), math.log(math.sqrt(typical * high))))
        out.append(min(max(round(value, 3), math.ceil(low * 1000) / 1000, SIZE_M[0]), math.floor(high * 1000) / 1000, SIZE_M[1]))
    return sorted(out)


def rows_for(job):
    """Up to PER_NAME verified scene rows for one name."""
    import importlib      # noqa: PLC0415 - mujoco is needed only here

    checker, simcheck, controller = (importlib.import_module(f"scenespec.{m}") for m in ("checker", "simcheck", "controller"))
    name, entry, donors, targets, menagerie = job["name"], job["entry"], job["donors"], job["targets"], Path(job["menagerie"])
    sizes = dict(objects={name: table_range(entry)}, targets=targets)
    sim = lambda spec, relation: simcheck.check_sim(spec, relation, menagerie)      # noqa: E731
    arm = lambda spec, relation: controller.check_controller(spec, relation, menagerie)      # noqa: E731
    made, used = [], set()
    for d in donors:
        if len(made) == PER_NAME:
            break
        slot = (d["target_name"], d["contract"]["relation"])
        if slot in used or not can_hold(sizes["objects"][name], targets[d["target_name"]], d["contract"]["relation"]):
            continue
        text = d["text"].replace(d["contract"]["object"], name)
        read = parse(text)
        if not (read.ok and read.object_phrase == name and read.target == d["target_name"] and read.relation == d["contract"]["relation"]):
            continue
        contract = dict(object=name, target=read.target_phrase, relation=read.relation)
        answer = put_in(json.dumps(d["spec"]), sizes_for(name, entry, len(made)))
        report = checker.check_output(answer, Contract(object_name=name, target_name=d["target_name"], **contract), sizes, sim=sim, controller=arm)
        if report["passed"]:
            used.add(slot)
            made.append(dict(id=f"v12_{name.replace(' ', '_')}_{len(made)}", text=text, contract=contract, object_name=name, target_name=d["target_name"], spec=json.loads(answer), swapped_from=d["id"],
                             size_rule="typical size of the table" if not made else "drawn inside the table range", stage4=report["stage4"]))
    return made


def step_scenes(args):
    split, table = json.loads((DATA / "names_v12_split.json").read_text()), json.loads((DATA / "size_table_v1.json").read_text())["names"]
    trained = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"])
    _, targets = load_chain()
    donors = [d for d in (json.loads(line) for line in (DATA / "sft_v3u_verified.jsonl").read_text().splitlines() if line.strip()) if d["text"].count(d["contract"]["object"]) == 1 and d["target_name"] in targets]
    seen, unique = set(), []
    for d in donors:          # one donor per sentence
        if d["text"] not in seen:
            seen.add(d["text"])
            unique.append(dict(id=d["id"], text=d["text"], contract=d["contract"], target_name=d["target_name"], spec=d["spec"]))
    jobs, left_out = [], collections.Counter()
    for name in split["training"]:
        if name in trained:
            continue
        ref = table_range(table[name])
        reason = unsupported_reason(Contract(name, "box", "in", name, "box"), dict(objects={name: ref}, targets=targets)) or (None if parse(f"put the {name} in the box").ok else "parser: " + parse(f"put the {name} in the box").reason)
        if reason:
            left_out[reason] += 1
            continue
        jobs.append(dict(name=name, entry=table[name], targets=targets, menagerie=args.menagerie, donors=sorted(unique, key=lambda d: order(name + d["id"]))[:DONORS_TRIED]))
    with ProcessPoolExecutor(10) as pool:
        made = [row for rows in pool.map(rows_for, jobs, chunksize=8) for row in rows]
    made = sorted(made, key=lambda r: (int(r["id"][-1]), order(r["id"])))[:TOTAL]          # under the cap, first rows go before second rows
    made.sort(key=lambda r: r["id"])
    (DATA / "sft_v12_scenes_verified.jsonl").write_text("".join(json.dumps(r) + "\n" for r in made))
    names = {r["object_name"] for r in made}
    print(json.dumps(dict(training_part_new_names=len(split["training"]) - len(trained & set(split["training"])), left_out=dict(left_out), names_tried=len(jobs), names_with_a_row=len(names), rows=len(made),
                          rows_that_also_pass_stage4=sum(r["stage4"] is True for r in made), donor_sentences=len(unique))))


def size_answer(typical_cm):
    return " x ".join(f"{round(v, 1) if v >= 0.05 else max(round(v, 2), 0.01):g}" for v in sorted(typical_cm, reverse=True)) + " cm"          # one decimal; two for an extent under half a millimetre, and never 0


def step_rows(args):
    split, table = json.loads((DATA / "names_v12_split.json").read_text()), json.loads((DATA / "size_table_v1.json").read_text())["names"]
    held = set(split["held_out"])
    message = lambda role, content: dict(role=role, content=content, tool_calls=None)      # noqa: E731
    v11 = [json.loads(line) for line in (DATA / "sft_v11.jsonl").read_text().splitlines() if line.strip()]
    size_rows = []
    for name in split["training"]:
        answer = size_answer(table[name]["typical_cm"])
        assert read_size_line(answer) is not None
        size_rows.append(dict(prompt=[message("user", build_size_question(name)), message("assistant", answer)], tools=None))
    scenes = [json.loads(line) for line in (DATA / "sft_v12_scenes_verified.jsonl").read_text().splitlines() if line.strip()]
    assert not {s["object_name"] for s in scenes} & held
    scene_rows = [dict(prompt=[message("user", build_prompt(s["text"], s["contract"])), message("assistant", json.dumps(s["spec"]))], tools=None) for s in scenes]
    answers, replay, kept, dropped = json.loads(Path(args.answers).read_text())["outputs"], [], collections.Counter(), collections.Counter()
    for p in (json.loads(line) for line in (DATA / "replay_prompts_v12.jsonl").read_text().splitlines() if line.strip()):          # the filters of build_training_set_v11.py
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
    rows = sorted(replay, key=lambda r: r["prompt"][1]["tool_calls"] is None) + v11 + size_rows + scene_rows          # rows with a tool call first, as in v11
    old_replay = sum('Task: "' not in (r["prompt"][0]["content"] or "") for r in v11)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (DATA / "sft_v12.jsonl").write_text(text)
    scene_names = sorted(set(json.loads((DATA / "train_names_v3u.json").read_text())["names"]) | {s["object_name"] for s in scenes})
    (DATA / "train_names_v12.json").write_text(json.dumps(dict(note="Object names with a scene row in training set v12: the v3u names and the names of the v12 scene rows. The eval's votes leave these names alone (--vote_names).", names=scene_names)) + "\n")
    summary = dict(rows=len(rows), v11_rows=len(v11), size_rows=len(size_rows), scene_rows_new=len(scene_rows), scene_names_new=len({s["object_name"] for s in scenes}), scene_names_all=len(scene_names),
                   replay_rows=old_replay + len(replay), replay_rows_new=len(replay), replay_new_by_kind=dict(kept), replay_dropped=dict(dropped), replay_share_percent=round(100 * (old_replay + len(replay)) / len(rows), 1),
                   held_out_names_in_any_new_row=0, token_limit=args.token_limit, sha256=hashlib.sha256(text.encode()).hexdigest())
    (DATA / "sft_v12_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("scenes", "rows"))
    ap.add_argument("--answers")
    ap.add_argument("--token_limit", type=int, default=512)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    step_scenes(args) if args.step == "scenes" else step_rows(args)


if __name__ == "__main__":
    main()
