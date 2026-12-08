"""Scenes for video v7, chosen by the participant's rules from saved dev and dev2 outputs only (needs MuJoCo to test
whether a base answer can be built).

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.video.select_v7 --out scenespec/video/shots_v7.json

Task id order is the dev set's own order: dev_v0 by id, then dev2_v0 by id. "The entry passes" is checker stages 1 to
3, the judged verdict.
"""
import argparse
import collections
import json
import math
import os
from pathlib import Path

from scenespec.library import shapes
from scenespec.spec import SpecError, parse_spec

REPO = Path(__file__).resolve().parents[2]
DATA, RESULTS = REPO / "scenespec" / "data", REPO / "scenespec" / "results"
ENTRY_DEV, BASE_DEV = "scenespec/results/modal/m_m1_dev.json", "scenespec/results/hf/o_base.json"


def results(block):
    rows = block["results"]
    return rows if isinstance(rows, dict) else {r["id"]: r for r in rows}


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def off(v, lo, hi):
    """How far a value is from the nearest edge of its range, as a ratio (1 inside the range)."""
    if lo is not None and v < lo:
        return lo / max(v, 1e-6)
    if hi is not None and v > hi:
        return v / max(hi, 1e-9)
    return 1.0


def size_error(spec, task, sizes):
    """(ratio, part, line) of the worst size of an answer against its real range: the object's extents (sorted) and
    the target's half width and height."""
    worst = (1.0, None, "")
    ref = sizes["objects"].get(task["object_name"])
    if ref:
        for v, lo, hi in zip(sorted(spec.object.size_m), ref["low"], ref["high"]):
            r = off(v, lo, hi)
            if r > worst[0]:
                longest = max(spec.object.size_m)
                worst = (r, "object", f"{task['object_name']}: longest side {longest:.2f} m, real {max(x for x in ref['low'] if x is not None):.2f} to {max(x for x in ref['high'] if x is not None):.2f} m")
    tref = sizes["targets"].get(task["target_name"])
    if tref:
        for name, v, (lo, hi) in (("half width", spec.target.half_m, tref["half_m"]), ("height", spec.target.height_m, tref["height_m"])):
            r = off(v, lo, hi)
            if r > worst[0]:
                worst = (r, "target", f"{task['target_name']} {name}: {v:.3f} m, real {lo:.3f} to {hi:.3f} m")
    return worst


def buildable(spec, menagerie):
    from scenespec.compile import build_scene      # noqa: PLC0415 - needs mujoco

    try:
        build_scene(spec, Path(menagerie))
        return True
    except Exception:      # noqa: BLE001 - the compiler refuses it
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    tasks = read(DATA / "dev_v0_plus_dev2_v0.jsonl")
    order = sorted([t for t in tasks if t["id"].startswith("dev_v0_")], key=lambda t: t["id"]) + sorted([t for t in tasks if t["id"].startswith("dev2_v0_")], key=lambda t: t["id"])
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    entry, base = json.loads((REPO / ENTRY_DEV).read_text()), json.loads((REPO / BASE_DEV).read_text())
    e_out, e_res = entry["donor_vote"]["donor_vote_outputs"], results(entry["donor_vote"])
    b_out, b_res = base["outputs"], results(base)
    plain = results(entry)          # the adapter alone, for nothing but reference

    def parsed(text):
        try:
            return parse_spec(text)
        except SpecError:
            return None

    def row(t, **more):
        return dict(id=t["id"], task=t, base_spec=b_out[t["id"]]["greedy"], spec=e_out[t["id"]]["greedy"], base_reason=b_res[t["id"]]["reason"], entry_reason=e_res[t["id"]]["reason"],
                    base_source=BASE_DEV, source=f"{ENTRY_DEV} (donor_vote_outputs)", **more)

    failures = [t for t in order if not b_res[t["id"]]["passed"]]
    size_fail = []
    for t in order:
        b = b_res[t["id"]]
        checks = b.get("checks") or {}
        if b["passed"] or not e_res[t["id"]]["passed"] or not (checks.get("object_size_plausible") is False or checks.get("target_size_plausible") is False):
            continue
        spec = parsed(b_out[t["id"]]["greedy"])
        if spec is None:
            continue
        ratio, part, line = size_error(spec, t, sizes)
        espec = parsed(e_out[t["id"]]["greedy"])
        size_fail.append(dict(t=t, ratio=ratio, part=part, line=line, base_longest=max(spec.object.size_m), entry_longest=max(espec.object.size_m), spec=spec))
    size_fail.sort(key=lambda r: -r["ratio"])
    worst, names = [], set()
    for r in size_fail:
        if r["t"]["object_name"] in names:
            continue
        names.add(r["t"]["object_name"])
        ref = sizes["objects"][r["t"]["object_name"]]
        worst.append(row(r["t"], ratio=round(r["ratio"], 2), part=r["part"], size_line=r["line"], base_buildable=buildable(r["spec"], args.menagerie),
                         real_longest_m=[max(x for x in ref["low"] if x is not None), max(x for x in ref["high"] if x is not None)], base_longest_m=r["base_longest"], entry_longest_m=r["entry_longest"]))
        if len(worst) == 5:
            break
    opening = next((w["id"] for w in worst if w["base_buildable"]), None)
    fits = []
    candidates = [t for t in order if not b_res[t["id"]]["passed"] and (b_res[t["id"]].get("checks") or {}).get("object_fits_target") is False and e_res[t["id"]]["passed"]]
    built = [t for t in candidates if parsed(b_out[t["id"]]["greedy"]) and buildable(parsed(b_out[t["id"]]["greedy"]), args.menagerie)]
    for t in (built + [t for t in candidates if t not in built])[:2]:
        spec = parsed(b_out[t["id"]]["greedy"])
        fits.append(row(t, base_buildable=t in built, size_line=f"{t['object_name']}: longest side {max(spec.object.size_m):.2f} m; {t['target_name']} inner half width {spec.target.half_m:.3f} m"))
    broken = next(row(t, raw=b_out[t["id"]]["greedy"]) for t in order if not b_res[t["id"]]["passed"] and b_res[t["id"]]["reason"].startswith("stage1:"))
    ours, seen_checks = [], set()
    entry_fails = [t for t in order if not e_res[t["id"]]["passed"]]
    for t in entry_fails:          # one per failed check if possible
        check = e_res[t["id"]]["reason"].split(":", 1)[1].split(",")[0] if ":" in e_res[t["id"]]["reason"] else e_res[t["id"]]["reason"]
        if check not in seen_checks:
            seen_checks.add(check)
            ours.append(row(t, failed_check=check, entry_buildable=bool(parsed(e_out[t["id"]]["greedy"])) and buildable(parsed(e_out[t["id"]]["greedy"]), args.menagerie)))
        if len(ours) == 2:
            break
    bar = collections.Counter(b_res[t["id"]]["reason"].split(",")[0] for t in failures)
    in_band = {}
    points = []
    for who, out in (("base", b_out), ("entry", e_out)):
        hits = total = 0
        for t in order:
            ref = sizes["objects"].get(t["object_name"])
            spec = parsed(out[t["id"]]["greedy"])
            if not ref or spec is None:
                continue
            total += 1
            ok = all(off(v, lo, hi) == 1.0 for v, lo, hi in zip(sorted(spec.object.size_m), ref["low"], ref["high"]))
            hits += ok
            points.append(dict(who=who, id=t["id"], name=t["object_name"], predicted_longest_m=max(spec.object.size_m), real_low_m=max(x for x in ref["low"] if x is not None),
                               real_high_m=max(x for x in ref["high"] if x is not None), in_range=ok))
        in_band[who] = dict(in_range=hits, of=total, percent=round(100 * hits / total, 1))
    rules = dict(order="Task id order is the dev set's own order: dev_v0 by id, then dev2_v0 by id.",
                 worst_size="Among dev tasks where base Gemma fails a size check (object or target) and the entry passes, ranked by how far base's size is from the nearest edge of the real range, as a ratio; top 5, no object name repeated.",
                 worst_fit="The first 2 dev tasks where base's object does not fit its target and the entry passes, those whose base answer can be built first.",
                 broken="The first dev task where base's answer builds no scene (it fails stage 1).",
                 ours="The first 2 dev tasks where the entry fails, one per failed check where possible.",
                 opening="The most extreme of the 5 worst size errors (the largest ratio) whose base answer can be built and run.",
                 size_chart="Every dev task with a size range on file and a readable answer: the object's longest side against the real range of its longest side; in range = every extent inside its range (the checker's own test).")
    out = dict(rules=rules, worst_size=worst, opening=opening, worst_fit=fits, broken=broken, ours=ours, failure_bar=dict(bar.most_common()), failures=len(failures), dev_tasks=len(order),
               size_failures_ranked=len(size_fail), size_band=in_band, size_points=points)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(worst=[(w["id"], w["task"]["object_name"], w["ratio"], w["size_line"], round(w["base_longest_m"], 3), round(w["entry_longest_m"], 3), w["base_buildable"]) for w in worst],
                          opening=opening, fits=[(f["id"], f["size_line"], f["base_buildable"]) for f in fits], broken=broken["id"], ours=[(o["id"], o["failed_check"], o["entry_buildable"]) for o in ours],
                          bar=dict(bar.most_common()), failures=len(failures), ranked=len(size_fail), band=in_band), indent=1))


if __name__ == "__main__":
    main()
