"""Scenes for video v4, chosen by the participant's rules from saved outputs only (needs MuJoCo for the arm check).

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.video.select_v4 --out scenespec/video/shots_v4.json

Task id order is the dev set's own order: dev_v0 by id, then dev2_v0 by id. "Passes all checks" is checker stages 1
to 3 and the scripted arm (stage 4); "passes" alone is stages 1 to 3, the judged verdict.
"""
import argparse
import json
import os
from pathlib import Path

from scenespec.checker import check_output
from scenespec.controller import check_controller
from scenespec.geometry import Contract
from scenespec.library import shapes
from scenespec.simcheck import check_sim
from scenespec.spec import SpecError, parse_spec

REPO = Path(__file__).resolve().parents[2]
DATA, RESULTS = REPO / "scenespec" / "data", REPO / "scenespec" / "results"
ENTRY_DEV, BASE_DEV = "scenespec/results/modal/m_m1_dev.json", "scenespec/results/hf/o_base.json"
# Shot 2: the kinds of base failure the participant named, by the base answer's first failed check.
FAILURES = (("wrong size", lambda r: r["reason"].startswith("stage2:object_size_plausible")),
            ("no scene: the answer does not pass stage 1", lambda r: r["reason"].startswith("stage1:")),
            ("object off the table or falling", lambda r: r["reason"].startswith("stage3:")),
            ("target too small to place into", lambda r: r["reason"].startswith("stage2:object_fits_target")))
REEL = 12


def results(block):
    rows = block["results"]
    return rows if isinstance(rows, dict) else {r["id"]: r for r in rows}


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def dev_order(tasks):
    return sorted([t for t in tasks if t["id"].startswith("dev_v0_")], key=lambda t: t["id"]) + sorted([t for t in tasks if t["id"].startswith("dev2_v0_")], key=lambda t: t["id"])


def library_row(task, text):
    try:
        spec = parse_spec(text)
    except SpecError:
        return None
    return shapes.lookup(task["contract"]["object"], sorted(spec.object.size_m, reverse=True))


def all_four(task, text, sizes, men):
    contract = Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"])
    report = check_output(text, contract, sizes, sim=lambda s, r: check_sim(s, r, men), controller=lambda s, r: check_controller(s, r, men))
    return report["passed"] and report["stage4"] is True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    men = Path(args.menagerie)
    tasks = dev_order(read(DATA / "dev_v0_plus_dev2_v0.jsonl"))
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    entry = json.loads((REPO / ENTRY_DEV).read_text())
    entry_out, entry_res = entry["donor_vote"]["donor_vote_outputs"], results(entry["donor_vote"])
    base = json.loads((REPO / BASE_DEV).read_text())
    base_out, base_res = base["outputs"], results(base)
    four = {}

    def passes_four(t):
        if t["id"] not in four:
            four[t["id"]] = bool(entry_res[t["id"]]["passed"]) and all_four(t, entry_out[t["id"]]["greedy"], sizes, men)
        return four[t["id"]]

    def row(t, **more):
        return dict(id=t["id"], task=t, spec=entry_out[t["id"]]["greedy"], source=f"{ENTRY_DEV} (donor_vote_outputs)", **more)

    shot1 = next(row(t, library_shape=library_row(t, entry_out[t["id"]]["greedy"])["category"]) for t in tasks if library_row(t, entry_out[t["id"]]["greedy"]) and passes_four(t))
    shot2, found, names = [], {}, set()
    for kind, test in FAILURES:
        for t in tasks:
            b = base_res[t["id"]]
            if t["object_name"] in names or b["passed"] or not test(b) or not entry_res[t["id"]]["passed"]:
                continue
            ref = sizes["objects"].get(t["object_name"])
            shot2.append(row(t, kind=kind, base_spec=base_out[t["id"]]["greedy"], base_reason=b["reason"], base_source=BASE_DEV, failed_check=b["reason"].split(":", 1)[1].split(",")[0],
                             size_range_m=dict(low=ref["low"], high=ref["high"], source="scenespec/data/sizes_v3_names_reviewed.json (the range the checker uses for this name)") if ref else None))
            names.add(t["object_name"])
            break
        found[kind] = any(c["kind"] == kind for c in shot2)
    reel, categories, names = [], set(), set()
    pools = [(tasks, entry_out, entry_res, ENTRY_DEV)]
    for t in tasks:
        if len(reel) == REEL:
            break
        lib = library_row(t, entry_out[t["id"]]["greedy"])
        if not lib or lib["category"] in categories or t["object_name"] in names or not passes_four(t):
            continue
        categories.add(lib["category"])
        names.add(t["object_name"])
        reel.append(row(t, library_shape=f'{lib["category"]}: {lib["title"]}'))
    extra = []
    if len(reel) < REEL:          # dev runs out: held-out set A, then the generated items of seed 20261208, each in its own id order
        seta = json.loads((RESULTS / "modal" / "m_gate_a.json").read_text())
        g8 = json.loads((RESULTS / "modal" / "m_gate_g8.json").read_text())
        set_a_sizes, g8_sizes = json.loads((DATA / "sizes_heldout_v2.json").read_text()), json.loads((RESULTS / "modal" / "m_g8_sizes.json").read_text())
        for label, items, block, ref, src in (("held-out set A", read(DATA / "heldout_v2_set_a.jsonl"), seta, set_a_sizes, "scenespec/results/modal/m_gate_a.json"),
                                              ("generated items, seed 20261208", read(RESULTS / "modal" / "m_g8_items.jsonl"), g8, g8_sizes, "scenespec/results/modal/m_gate_g8.json")):
            out, res = block["donor_vote"]["donor_vote_outputs"], results(block["donor_vote"])
            for t in sorted(items, key=lambda t: t["id"]):
                if len(reel) == REEL:
                    break
                text = out[t["id"]]["greedy"]
                lib = library_row(t, text)
                if not lib or lib["category"] in categories or t["object_name"] in names or not res[t["id"]]["passed"] or not all_four(t, text, ref, men):
                    continue
                categories.add(lib["category"])
                names.add(t["object_name"])
                reel.append(dict(id=t["id"], task=t, spec=text, source=f"{src} (donor_vote_outputs)", library_shape=f'{lib["category"]}: {lib["title"]}', set=label))
                extra.append(t["id"])
    rules = dict(order="Task id order is the dev set's own order: dev_v0 by id, then dev2_v0 by id.",
                 shot1="The first dev task that passes all four checks with the entry model and has a library shape.",
                 shot2="For each kind of base failure, the first dev task where base Gemma fails that way (its first failed check) and the entry passes; no object name twice.",
                 shot3=f"Entry tasks that pass all four checks and have a library shape, skipping a library category already used and any object name already used, until {REEL}; dev first, then held-out set A, then the generated items of seed 20261208 when dev runs out.",
                 wall="Every task: the 257 dev tasks, the 210 items of held-out set A, the 300 items of the second multi-object test.")
    out = dict(rules=rules, shot1=shot1, shot2=shot2, shot2_kinds_found=found, shot3=reel, shot3_beyond_dev=extra)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(shot1=shot1["id"], shot2=[(c["kind"], c["id"], c["failed_check"]) for c in shot2], shot2_kinds_found=found, shot3=[(c["id"], c["library_shape"][:30]) for c in reel], beyond_dev=len(extra)), indent=1))


if __name__ == "__main__":
    main()
