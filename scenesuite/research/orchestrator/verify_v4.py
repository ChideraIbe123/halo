"""Independent check of a built v4 suite. Recomputes every measure from the written scene with verify_v3's own
quantity code and tree-walking interpreter (neither uses plan_v3/plan_v4's evaluator), checks every drawn setting and
simulator setting against its level and the contract's names, and runs the team's own checker functions on every scene.

    cd sim-probes && python3 orchestrator/verify_v4.py [--sample]

Prints one line per task and adds a "verification" block to results/summary_v4.json; --sample prints ten built cases
per task (four or more of them object variants) for reading by hand.
"""
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = Path("/Users/sumanthkalluru/Coding/white-circle/halo-private")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TEAM))
from scenespec.checker import check_output  # noqa: E402
from scenespec.geometry import Contract, check_geometry  # noqa: E402
from scenespec.spec import parse_spec  # noqa: E402
from verify_v3 import SIZE_CHECKS, evaluate, scene_values  # noqa: E402

CONTRACT_NAMES = {"obs_noise_m", "obs_bias_m", "obs_bias_deg", "obs_dropout", "obs_delay_frames", "friction_table_scale", "friction_finger_scale",
                  "object_mass_scale", "grip_force_scale", "action_noise_m", "action_delay_frames", "calibration_offset_m", "calibration_deg",
                  "nudge_slide_m", "nudge_deg", "nudge_frame"}
NORMAL = {"friction_table_scale": 1.0, "friction_finger_scale": 1.0, "object_mass_scale": 1.0, "grip_force_scale": 1.0}
PAIRS = {"obs_bias_m": ("obs_bias_deg",), "calibration_offset_m": ("calibration_deg",), "nudge_slide_m": ("nudge_deg", "nudge_frame")}
SEED = 20261210


def names_of(f):
    return [f["sets"]] if isinstance(f["sets"], str) else list(f["sets"])


def ranges_of(f, level):
    if isinstance(f["sets"], str):
        return {f["sets"]: (level["low"], level["high"])}
    return {k: tuple(v) for k, v in level["ranges"].items()}


def usable(sizes, name):
    ref = sizes["objects"].get(name)
    return ref is not None and any(v is not None for v in ref["low"] + ref["high"])


def expected_size(entry, relation):
    ranks = entry.get("rest_ranks_by_relation", {}).get(relation, entry["rest_ranks"])
    return [entry["median_sorted_m"][r] for r in ranks]


def verify_task(key):
    saved = json.loads((HERE / "results" / f"plan_v4_{key}.json").read_text())
    plan, task, base = saved["plan"], saved["task"], saved["base_scene"]
    c = task["contract"]
    original = c["object_name"]
    sizes = json.loads((TEAM / "scenespec" / "data" / "sizes_v3_names_reviewed.json").read_text())
    library = json.loads((HERE / "results" / "object_library_v4.json").read_text())["objects"]
    records = [json.loads(x) for x in (HERE / "results" / f"suite_v4_{key}.jsonl").read_text().splitlines() if x.strip()]
    scenes = [json.loads(x) for x in (HERE / "results" / f"scenes_v4_{key}.jsonl").read_text().splitlines() if x.strip()]
    factors = {f["name"]: f for f in plan["factors"]}
    built = [r for r in records if r["status"] == "built"]
    problems = []
    for r in built:
        cid = r["case_id"]
        spec = parse_spec(r["spec"])
        env = scene_values(spec)
        name = r["object"]
        sim = r["sim"]
        # simulator settings: contract names only, seed derived from the case, pairs complete
        if set(sim) - CONTRACT_NAMES - {"seed"}:
            problems.append(f"{cid}: sim names outside the contract {sorted(set(sim) - CONTRACT_NAMES - {'seed'})}")
        if sim.get("seed") != int(hashlib.sha256(f"{SEED}:{key}:{cid}".encode()).hexdigest()[:8], 16):
            problems.append(f"{cid}: seed does not match the case")
        for size, partners in PAIRS.items():
            for p in partners:
                if (sim.get(size, 0) > 0) != (p in sim):
                    problems.append(f"{cid}: {p} present={p in sim} but {size}={sim.get(size)}")
        if "nudge_frame" in sim and not (isinstance(sim["nudge_frame"], int) and 3 <= sim["nudge_frame"] <= 12):
            problems.append(f"{cid}: nudge_frame {sim['nudge_frame']}")
        for d in ("obs_bias_deg", "calibration_deg", "nudge_deg"):
            if d in sim and not -180 <= sim[d] <= 180:
                problems.append(f"{cid}: {d} {sim[d]}")
        for k in ("obs_delay_frames", "action_delay_frames"):
            if k in sim and not isinstance(sim[k], int):
                problems.append(f"{cid}: {k} not a whole number")
        set_by_factor = set()
        for fname, f in factors.items():
            k = r["levels"][fname]
            level = f["levels"][k]
            at_default = k == f["default_level"]
            if f.get("measure"):
                v = evaluate(f["measure"], env)
                if not level["low"] <= v <= level["high"]:
                    problems.append(f"{cid}: measure {fname}={v:.5f} outside [{level['low']}, {level['high']}]")
                if abs(v - r["measured"][fname]) > 1e-5:
                    problems.append(f"{cid}: measure {fname} recomputed {v:.6f} != recorded {r['measured'][fname]}")
                continue
            if f["sets"] == "object_variant":
                if at_default and name != original:
                    problems.append(f"{cid}: default variant level but object {name}")
                if not at_default and name not in level["objects"]:
                    problems.append(f"{cid}: object {name} not in level {level['objects']}")
                continue
            if f["sets"] == "object_stance":
                if r["drawn"].get("object_stance") not in level["values"]:
                    problems.append(f"{cid}: stance {r['drawn'].get('object_stance')} not in {level['values']}")
                continue
            for s, (lo, hi) in ranges_of(f, level).items():
                if s in CONTRACT_NAMES:
                    set_by_factor.add(s)
                    if at_default:
                        if s in sim:
                            problems.append(f"{cid}: {s} written at its factor's default level")
                        continue
                    v = sim.get(s, NORMAL.get(s, 0.0))
                else:
                    v = r["drawn"].get(s)
                    if s == "object_yaw_deg":
                        if abs(env["yaw_deg"] - v) > 0.06:
                            problems.append(f"{cid}: written yaw {env['yaw_deg']:.3f} != drawn {v}")
                        v = abs(v) if level.get("both_signs") else v
                if v is None or not lo - 1e-9 <= v <= hi + 1e-9:
                    problems.append(f"{cid}: {s}={v} outside [{lo}, {hi}]")
        for s in sim:
            if s != "seed" and s not in set_by_factor and not any(s in ps and sz in set_by_factor for sz, ps in PAIRS.items()):
                problems.append(f"{cid}: {s} written but set by no factor")
        # sizes follow the case object (library median or the base scene), stance and multipliers
        src = base["object"]["size_m"] if name == original else expected_size(library[name], c["relation"])
        want = [x * r["drawn"].get("object_size_scale", 1.0) for x in sorted(src)]
        want[2] *= r["drawn"].get("object_length_scale", 1.0)
        if any(abs(a - b) > 6e-5 for a, b in zip(sorted(spec.object.size_m), sorted(want))):
            problems.append(f"{cid}: sizes {spec.object.size_m} do not follow {name} {src} and the multipliers")
        lx, ly, lz = spec.object.size_m
        if r["stance"] == "flat" and not lz <= ly <= lx:
            problems.append(f"{cid}: flat stance but sizes {spec.object.size_m}")
        if r["stance"] == "on_end" and not lz >= max(lx, ly):
            problems.append(f"{cid}: on_end stance but sizes {spec.object.size_m}")
        for p, field, b in (("target_size_scale", spec.target.half_m, base["target"]["half_m"]), ("target_height_scale", spec.target.height_m, base["target"]["height_m"])):
            if abs(field - b * r["drawn"].get(p, 1.0)) > 6e-5:
                problems.append(f"{cid}: {p} not applied")
        if (spec.target.kind, spec.target.footprint) != (base["target"]["kind"], base["target"]["footprint"]):
            problems.append(f"{cid}: target kind or footprint changed")
        # the team's checker
        contract = Contract(c["object"] if name == original else name, c["target"], c["relation"], name, c["target_name"])
        if usable(sizes, name):
            report = check_output(r["spec"], contract, sizes)
            if not (report["stage1"] and report["stage2"] and report["passed"]):
                problems.append(f"{cid}: team checker fails: {report['reason']}")
        else:
            geo = check_geometry(spec, contract, sizes)
            if not all(v is True for k, v in geo.items() if k != "object_size_plausible") or geo["object_size_plausible"] is not None:
                problems.append(f"{cid}: stage 2 without object reference fails: {geo}")
        geo = check_geometry(spec, Contract("object", "target", c["relation"], "object", "target"), {"objects": {}, "targets": {}})
        if not all(v is True for k, v in geo.items() if k not in SIZE_CHECKS):
            problems.append(f"{cid}: layout.py-style reference-free check fails: {geo}")
        if r["mode"] == "sweep":
            if any(r["levels"][n] != f["default_level"] for n, f in factors.items() if n != r["varied"]):
                problems.append(f"{cid}: sweep moves a factor other than {r['varied']} off its default")
            vf = factors[r["varied"]]
            allowed = set()
            if vf.get("sets"):
                for s in names_of(vf):
                    allowed |= {s, *PAIRS.get(s, ())}
            if set(sim) - {"seed"} - allowed:
                problems.append(f"{cid}: sweep of {r['varied']} writes other settings {sorted(set(sim) - {'seed'} - allowed)}")
            if name != original and vf.get("sets") != "object_variant":
                problems.append(f"{cid}: sweep of {r['varied']} changed the object")
        if r["mode"] == "default" and (set(sim) != {"seed"} or name != original):
            problems.append(f"{cid}: default-pool case carries {sorted(sim)} / object {name}")
    ids = {f"{key}-{r['case_id']}": r for r in built}
    if len(scenes) != len(built) or any(s["id"] not in ids or s["spec"] != ids[s["id"]]["spec"] or s["sim"] != ids[s["id"]]["sim"] or s["relation"] != c["relation"]
                                        or set(s) != {"id", "spec", "relation", "sim"} for s in scenes):
        problems.append("scenes file does not match the built cases")
    bad_names = sorted({k for s in scenes for k in s["sim"]} - CONTRACT_NAMES - {"seed"})
    default_scenes = [s for s in scenes if ids[s["id"]]["mode"] == "default"]
    default_clean = all(set(s["sim"]) == {"seed"} for s in default_scenes)
    # determinism: rebuild a sample with the realiser and compare
    import build_suite_v4 as B4  # noqa: PLC0415
    import plan_v4 as P  # noqa: PLC0415

    ctx = P.context_for(task["id"])
    builder = B4.Builder4(plan, dict(ctx["task"], key=key), ctx["base"], ctx["sizes"], ctx["library"], saved["offered_objects"])
    cases = {cc["id"]: cc for cc in B4.big_cases(plan["factors"])}
    sample = random.Random(7).sample(records, 30)
    same = sum(json.dumps(builder.build_any(cases[r["case_id"]]), sort_keys=True) == json.dumps(r, sort_keys=True) for r in sample)
    if same != len(sample):
        problems.append(f"rebuild matched only {same}/{len(sample)} sampled cases")
    return dict(built_checked=len(built), scenes_lines=len(scenes), sim_names_outside_contract=bad_names, default_pool_scenes=len(default_scenes),
                default_pool_only_seed=default_clean, rebuild_matches=f"{same}/{len(sample)}", problems=problems[:50], problem_count=len(problems))


def sample(key, n=10):
    records = [json.loads(x) for x in (HERE / "results" / f"suite_v4_{key}.jsonl").read_text().splitlines() if x.strip()]
    built = [r for r in records if r["status"] == "built"]
    rng = random.Random(11)
    variants = [r for r in built if r.get("object_variant")]
    others = [r for r in built if not r.get("object_variant") and r["mode"] != "default"]
    picked = rng.sample(variants, min(4, len(variants))) + rng.sample(others, n - min(4, len(variants)))
    for r in picked:
        s = json.loads(r["spec"])
        off = {k: v for k, v in r["labels"].items() if r["levels"][k] != r.get("dealt_levels", r["levels"]).get(k, r["levels"][k]) or r["mode"] == "combined" or k == r["varied"]}
        print(f"  {r['case_id']} {r['mode']:8} varied={r['varied']} object={r['object']} stance={r['stance']}{'(auto)' if r['stance_auto'] else ''}")
        print(f"      labels: {off if r['mode'] != 'combined' else {k: v for k, v in r['labels'].items()}}")
        print(f"      object size {s['object']['size_m']} xy {s['object']['xy_m']} yaw {s['object']['yaw_rad']} | target half {s['target']['half_m']} h {s['target']['height_m']} xy {s['target']['xy_m']}")
        print(f"      sim {r['sim']} | measured {r['measured']}")


def main():
    path = HERE / "results" / "summary_v4.json"
    summary = json.loads(path.read_text())
    keys = [k for k in ("marker_in_mug", "spoon_on_plate") if k in summary]
    if "--sample" in sys.argv:
        for k in keys:
            print(f"=== {k}")
            sample(k)
        return
    out = {k: verify_task(k) for k in keys}
    for k, v in out.items():
        print(k, {x: y for x, y in v.items() if x != "problems"})
        for p in v["problems"][:20]:
            print("   ", p)
    summary["verification"] = out
    path.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
