"""Realiser for plan format 4: draw cases from a validated v4 plan and turn each into a concrete, checked scene plus
the simulator settings recorded for the runner.

Per case:
- object: the original object at object_variant's default level; otherwise one name drawn from the level, sized from
  the object library (median of each sorted extent of the sizes Gemma wrote, laid as Gemma lays it for this relation),
  with the base scene's target kept. With the stance factor at its default level (or absent) the stance is the first
  of as written, on end, flat (as written, flat for an "on" task: objects are not stood on end on a surface) that
  passes the fit and grasp checks; a draw whose multiplied extents leave the spec's size limits is redrawn rather than
  clamped; a name that fits in no stance is blocked
  ("object_variant:no_stance_fits_target") and another name of the level is drawn; a case none of whose names can be
  built is infeasible.
- scene parameters (stance, multipliers clipped to the case object's real range, yaw) and measures as format 3
  (build_suite.py's apply_params, interval clipping and position search are reused), then the team's checker: stage 1
  and stage 2 with the size references when the case object's name has a usable reference, otherwise stage 1 and the
  stage 2 checks that need no object reference (as scenespec/policy/layout.py does; the target keeps its reference).
- simulator settings: drawn uniformly from the level ranges, never applied here; a factor at its default level writes
  nothing (normal values). For a non-zero obs_bias_m, calibration_offset_m or nudge_slide_m the direction is drawn
  uniformly from -180 to 180 degrees and the nudge frame uniformly from 3 to 12 unless the plan set them. Every scene
  carries an integer `seed` derived from (task, case id), and every draw uses generators seeded from the case, so a
  rerun gives the same suite.
- combined cases: levels dealt evenly per factor as in format 3, then, when a case cannot be built, the level of the
  factor that blocked it (or of a geometry factor, for a checker block) is redrawn, up to LEVEL_REDRAWS times.

    cd sim-probes && python3 orchestrator/build_suite_v4.py [--tasks marker_in_mug spoon_on_plate]

Reads results/plan_v4_<task>.json; writes results/suite_v4_<task>.jsonl (one record per case),
results/scenes_v4_<task>.jsonl ({"id", "spec", "relation", "sim"} per built case) and results/summary_v4.json.
"""
import argparse
import collections
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_suite as B  # noqa: E402
import plan_v4 as P  # noqa: E402  (puts the team's package on sys.path)
from scenespec.checker import check_output  # noqa: E402
from scenespec.geometry import Contract, check_geometry  # noqa: E402
from scenespec.spec import parse_spec  # noqa: E402

SEED = 20261210
MAX_DRAWS, PARAM_TRIES, LEVEL_REDRAWS = 5000, 200, 25
DEFAULT_POOL, PER_LEVEL, N_COMBINED = 200, 30, 300
POSITION_CHECK = B.POSITION_CHECK
FIT_CHECKS = ("check:object_fits_target", "check:graspable_width")
GEOMETRY_SETTINGS = frozenset(P.SCENE) | {P.VARIANT}


def case_seed(key, case_id):
    """The integer simulator seed of a case: stable across reruns."""
    return int(hashlib.sha256(f"{SEED}:{key}:{case_id}".encode()).hexdigest()[:8], 16)


def has_reference(sizes, name):
    ref = sizes["objects"].get(name)
    return ref is not None and any(v is not None for v in ref["low"] + ref["high"])


# ---------------------------------------------------------------------------------------------- cases
def big_cases(factors, default_pool=DEFAULT_POOL, per_level=PER_LEVEL, n_combined=N_COMBINED, seed=SEED):
    """A pool of all-default cases, `per_level` cases for every non-default level of every factor (all others at
    default), and `n_combined` cases with every factor's levels dealt evenly and shuffled."""
    defaults = {f["name"]: f["default_level"] for f in factors}
    cases = [dict(id=f"d{k:04d}", mode="default", varied=None, levels=dict(defaults)) for k in range(default_pool)]
    count = 0
    for f in factors:
        for index in range(len(f["levels"])):
            if index == f["default_level"]:
                continue
            for _ in range(per_level):
                cases.append(dict(id=f"s{count:05d}", mode="sweep", varied=f["name"], levels=dict(defaults, **{f["name"]: index})))
                count += 1
    return cases + B.combined_cases(factors, n_combined, seed + 1)


# ---------------------------------------------------------------------------------------------- draws
def draw_sim(factors, levels, rng):
    """{setting: value} for the simulator settings of a case; settings at their normal value are left out."""
    out = {}
    for f in factors:
        if not f.get("sets") or f["sets"] in (P.VARIANT, "object_stance") or levels[f["name"]] == f["default_level"]:
            continue
        for s, (lo, hi) in P.level_ranges(f, f["levels"][levels[f["name"]]]).items():
            if s not in P.SIM:
                continue
            out[s] = rng.randint(math.ceil(lo), math.floor(hi)) if P.SIM[s].get("integer") else round(rng.uniform(lo, hi), 6)
    for size, p in P.SIM.items():
        partners = p.get("pair", ())
        if out.get(size, 0) > 0:
            for partner in partners:
                if partner not in out:
                    lo, hi = P.DRAWN[P.SIM[partner]["role"]]
                    out[partner] = rng.randint(lo, hi) if P.SIM[partner].get("integer") else round(rng.uniform(lo, hi), 3)
        else:
            for partner in partners:                      # a direction or frame means nothing without its size
                out.pop(partner, None)
    return {k: v for k, v in sorted(out.items()) if not (P.SIM[k]["role"] in P.NORMAL and v == P.NORMAL[P.SIM[k]["role"]])}


def draw_scene(factors, levels, room, rng):
    """(values {scene parameter: value}, blocker or None); multipliers clipped to the case object's real range."""
    values = {}
    for f in factors:
        if not f.get("sets") or f["sets"] == P.VARIANT:
            continue
        level = f["levels"][levels[f["name"]]]
        if f["sets"] == "object_stance":
            values["object_stance"] = rng.choice(level["values"])
            continue
        for s, (lo, hi) in P.level_ranges(f, level).items():
            if s not in P.SCENE:
                continue
            lo, hi = float(lo), float(hi)
            if s in B.SCALE_PARAMS:
                span = B._interval(lo, hi, room[s])
                if span is None:
                    return values, f"{f['name']}:outside_real_size_range"
                lo, hi = span
            value = rng.uniform(lo, hi)
            if level.get("both_signs") and rng.random() < 0.5:
                value = -value
            values[s] = value
    return values, None


# ---------------------------------------------------------------------------------------------- the builder
class Builder4:
    """Realises cases of one v4 plan on one base scene. `sim` is the checker's stage 3 callable or None."""

    def __init__(self, plan, task, base, sizes, library, offered, sim=None, max_draws=MAX_DRAWS, param_tries=PARAM_TRIES, seed=SEED):
        self.original = task["contract"]["object_name"]
        errors, _, _ = P.validate(plan, offered=offered, original=self.original)
        if errors:
            raise ValueError(f"plan not valid: {errors}")
        self.plan, self.task, self.base, self.sizes, self.library, self.sim = plan, task, base, sizes, library, sim
        self.max_draws, self.param_tries, self.seed = max_draws, param_tries, seed
        self.factors = plan["factors"]
        self.by_name = {f["name"]: f for f in self.factors}
        self.variant = next((f for f in self.factors if f.get("sets") == P.VARIANT), None)
        self.stance = next((f for f in self.factors if f.get("sets") == "object_stance"), None)
        self.measures = []
        for f in self.factors:
            if f.get("measure"):
                fn, used = P.compile_expr(f["measure"])
                self.measures.append((f, fn, bool(P.P3_POSITION_NAMES & set(used))))
        c = task["contract"]
        self.relation = c["relation"]
        self.contract = Contract(c["object"], c["target"], c["relation"], c["object_name"], c["target_name"])
        self._objects = {}

    def object_context(self, name):
        """(base scene with this object's size, Contract keyed by its name, has a usable reference, size room)."""
        if name not in self._objects:
            c = self.task["contract"]
            base = json.loads(json.dumps(self.base))
            if name != self.original:
                base["object"]["size_m"] = [round(v, 4) for v in P.variant_size(self.library["objects"][name], self.relation)]
            contract = Contract(c["object"] if name == self.original else name, c["target"], c["relation"], name, c["target_name"])
            room = P.size_room(base, dict(c, object_name=name), self.sizes)
            self._objects[name] = (base, contract, has_reference(self.sizes, name), room)
        return self._objects[name]

    def stances(self, name, levels, drawn):
        if name == self.original:
            return [drawn]
        out = [drawn]
        if self.stance is not None:
            out += [s for s in self.stance["levels"][levels[self.stance["name"]]]["values"] if s not in out]
        if self.stance is None or levels[self.stance["name"]] == self.stance["default_level"]:
            # standing an object on end is how it goes into a container; on a surface it would lie, so only lie it flat
            auto = P.STANCES if self.task["contract"]["relation"] == "in" else ("as_written", "flat")
            out += [s for s in auto if s not in out]
        return out

    @staticmethod
    def _measure(fn, q):
        try:
            return fn(q)
        except (ArithmeticError, ValueError):
            return None

    def _geometry_ok(self, scene, contract, has_ref, positions):
        """Names of failed stage 2 checks (checks that need positions only when `positions`)."""
        geo = check_geometry(parse_spec(json.dumps(scene)), contract, self.sizes)
        skip = set() if positions else {POSITION_CHECK}
        if not has_ref:
            skip.add("object_size_plausible")
        return [f"check:{k}" for k, v in geo.items() if k not in skip and v is not True]

    def build(self, case):
        key = self.task["key"]
        rng = random.Random(f"{self.seed}:{key}:{case['id']}")
        sim_rng = random.Random(f"{self.seed}:{key}:{case['id']}:sim")
        levels = case["levels"]
        ranges = {f["name"]: f["levels"][levels[f["name"]]] for f in self.factors}
        record = dict(case_id=case["id"], task=key, mode=case["mode"], varied=case["varied"], levels=levels, labels={n: lv["label"] for n, lv in ranges.items()})
        sim = draw_sim(self.factors, levels, sim_rng)
        sim["seed"] = case_seed(key, case["id"])
        blocks = collections.Counter()
        variant_default = self.variant is None or levels[self.variant["name"]] == self.variant["default_level"]
        found = None
        for tries in range(1, self.param_tries + 1):
            name = self.original if variant_default else rng.choice(ranges[self.variant["name"]]["objects"])
            obase, contract, has_ref, room = self.object_context(name)
            values, blocker = draw_scene(self.factors, levels, room, rng)
            if blocker:
                blocks[blocker] += 1
                if variant_default:
                    break                           # the same multiplier interval on every try
                continue
            drawn = values.get("object_stance", "as_written")
            failures = []
            raw = sorted(obase["object"]["size_m"])
            raw = [v * values.get("object_size_scale", 1.0) for v in raw]
            raw[2] *= values.get("object_length_scale", 1.0)
            if not all(B.SIZE_M[0] <= v <= B.SIZE_M[1] for v in raw):     # apply_params would clamp it silently
                blocks["object_size:beyond_spec_limits"] += 1
                continue
            for stance in self.stances(name, levels, drawn):
                scene = B.apply_params(obase, dict(values, object_stance=stance))
                q = P.quantities(scene)
                bad = [f["name"] for f, fn, pos in self.measures if not pos and not B._inside(self._measure(fn, q), ranges[f["name"]])]
                bad += self._geometry_ok(scene, contract, has_ref, positions=False)
                if not bad:
                    found = (name, obase, contract, has_ref, values, stance, scene)
                    break
                failures.append(bad)
            if found:
                break
            if name != self.original and all(any(b in FIT_CHECKS for b in bad) for bad in failures):
                blocks["object_variant:no_stance_fits_target"] += 1
            else:
                blocks.update(failures[0])
        if not found:
            return dict(record, status="infeasible", blocker=blocks.most_common(1)[0][0], blocks=dict(blocks.most_common(6)), param_tries=tries, draws=0, sim=sim)
        name, obase, contract, has_ref, values, stance, scene = found
        position_measures = [(f, fn) for f, fn, pos in self.measures if pos]
        for draw in range(1, self.max_draws + 1):
            scene["object"]["xy_m"] = [round(rng.uniform(*P.X_M), 3), round(rng.uniform(*P.Y_M), 3)]
            scene["target"]["xy_m"] = [round(rng.uniform(*P.X_M), 3), round(rng.uniform(*P.Y_M), 3)]
            q = P.quantities(scene)
            bad = [f["name"] for f, fn in position_measures if not B._inside(self._measure(fn, q), ranges[f["name"]])]
            if bad:
                blocks.update(bad)
                continue
            text = json.dumps(scene)
            if has_ref:
                report = check_output(text, contract, self.sizes, sim=self.sim)
                if not report["passed"]:
                    blocks.update(f"check:{k}" for k, v in report["checks"].items() if v is not True)
                    continue
                checker = dict(mode="stage1+stage2 with references", stage1=report["stage1"], stage2=report["stage2"], stage3=report["stage3"], checks=report["checks"])
            else:
                bad = self._geometry_ok(scene, contract, has_ref, positions=True)
                if bad:
                    blocks.update(bad)
                    continue
                checker = dict(mode="stage1+stage2 without object reference (layout.py rule)", stage1=True, stage2=None, stage3=None,
                               checks=check_geometry(parse_spec(text), contract, self.sizes))
            measured = {f["name"]: round(fn(q), 6) for f, fn, _ in self.measures}
            return dict(record, status="built", draws=draw, param_tries=tries, object=name, object_variant=name != self.original, stance=stance,
                        stance_auto=stance != values.get("object_stance", "as_written"),
                        drawn={k: (round(v, 6) if isinstance(v, float) else v) for k, v in values.items()}, sim=sim, measured=measured,
                        scene=dict(ox=q["ox"], oy=q["oy"], tx=q["tx"], ty=q["ty"], L=q["L"], W=q["W"], H=q["H"], yaw_deg=round(q["yaw_deg"], 3),
                                   target_half=q["target_half"], target_height=q["target_height"]),
                        checker=checker, spec=text, blocks=dict(blocks.most_common(6)))
        return dict(record, status="infeasible", blocker=blocks.most_common(1)[0][0] if blocks else "none", blocks=dict(blocks.most_common(6)),
                    param_tries=tries, draws=self.max_draws, sim=sim)

    def redraw_target(self, record, rng):
        """The factor whose level a failed combined case redraws: the blocking factor, or a geometry factor."""
        for blocker in [record["blocker"]] + list(record.get("blocks", {})):
            head = blocker.split(":")[0]
            if head in self.by_name and len(self.by_name[head]["levels"]) > 1:
                return head
            if head == P.VARIANT and self.variant is not None:
                return self.variant["name"]
        geometry = [f["name"] for f in self.factors if (f.get("sets") and set(P._set_names(f)) & GEOMETRY_SETTINGS) or f.get("measure")]
        return rng.choice(geometry or [f["name"] for f in self.factors])

    def build_combined(self, case, redraws=LEVEL_REDRAWS):
        """Build a combined case, redrawing the level of the blocking factor until it builds or `redraws` run out."""
        rng = random.Random(f"{self.seed}:{self.task['key']}:{case['id']}:levels")
        levels, history = dict(case["levels"]), []
        for attempt in range(redraws + 1):
            r = self.build(dict(case, levels=dict(levels)))
            if r["status"] == "built" or attempt == redraws:
                return dict(r, dealt_levels=case["levels"], level_redraws=attempt, redraw_history=history)
            name = self.redraw_target(r, rng)
            options = [k for k in range(len(self.by_name[name]["levels"])) if k != levels[name]]
            history.append(dict(blocker=r["blocker"], factor=name, was=levels[name]))
            levels[name] = rng.choice(options)

    def build_any(self, case):
        return self.build_combined(case) if case["mode"] == "combined" else self.build(case)


# ---------------------------------------------------------------------------------------------- summary
def yields(records, factors):
    table = []
    for f in factors:
        for k, lv in enumerate(f["levels"]):
            rs = [r for r in records if r["mode"] == "sweep" and r["varied"] == f["name"] and r["levels"][f["name"]] == k]
            if k == f["default_level"]:
                rs = [r for r in records if r["mode"] == "default"]
            table.append(dict(factor=f["name"], family=f["family"], level=k, label=lv["label"], default=k == f["default_level"],
                              cases=len(rs), built=sum(r["status"] == "built" for r in rs)))
    return table


def size_reach(scenes):
    """Smallest height and gripped width (and how many scenes reach the thin, low region) over scenes lines."""
    sizes = [json.loads(s["spec"])["object"]["size_m"] for s in scenes]
    if not sizes:
        return None
    H, W = [s[2] for s in sizes], [s[1] for s in sizes]
    return dict(scenes=len(sizes), min_H=min(H), min_W=min(W), max_H=max(H), max_W=max(W), H_under_2cm=sum(h < 0.02 for h in H), W_under_1_5cm=sum(w < 0.015 for w in W),
                distinct_sizes=len({tuple(s) for s in sizes}))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()] if Path(path).exists() else []


def run_task(key, default_pool=DEFAULT_POOL, per_level=PER_LEVEL, n_combined=N_COMBINED, sim=None, write=True):
    saved = json.loads((HERE / "results" / f"plan_v4_{key}.json").read_text())
    ctx = P.context_for(saved["task"]["id"])
    errors, _, warnings = P.validate_saved(saved, ctx)
    if errors:
        raise SystemExit(f"{key}: plan not valid: {errors}")
    task = dict(ctx["task"], key=key)
    builder = Builder4(saved["plan"], task, ctx["base"], ctx["sizes"], ctx["library"], saved["offered_objects"], sim=sim)
    cases = big_cases(saved["plan"]["factors"], default_pool, per_level, n_combined)
    began = time.time()
    records = [builder.build_any(c) for c in cases]
    seconds = round(time.time() - began, 1)
    built = [r for r in records if r["status"] == "built"]
    scenes = [dict(id=f"{key}-{r['case_id']}", spec=r["spec"], relation=task["contract"]["relation"], sim=r["sim"]) for r in built]
    if write:
        with open(HERE / "results" / f"suite_v4_{key}.jsonl", "w") as out:
            out.writelines(json.dumps(r) + "\n" for r in records)
        with open(HERE / "results" / f"scenes_v4_{key}.jsonl", "w") as out:
            out.writelines(json.dumps(s) + "\n" for s in scenes)
    combined = [r for r in records if r["mode"] == "combined"]
    factors = saved["plan"]["factors"]
    final_levels = {f["name"]: dict(collections.Counter(r["levels"][f["name"]] for r in combined if r["status"] == "built")) for f in factors}
    v3 = {name: size_reach(read_jsonl(HERE / "results" / f"scenes_{name}_{key}.jsonl")) for name in ("v3", "v3big")}
    variants = collections.Counter(r["object"] for r in built if r.get("object_variant"))
    return dict(
        task=task, plan_seconds=saved["seconds"], plan_dollars=saved["dollars"], plan_attempts=len(saved["attempts"]), plan_first_errors=saved["attempts"][0]["errors"],
        plan_warnings=warnings, factors=len(factors), cases=len(records), built=len(built), build_seconds=seconds,
        default_pool=dict(cases=sum(r["mode"] == "default" for r in records), built=sum(r["mode"] == "default" for r in built)),
        sweep=dict(cases=sum(r["mode"] == "sweep" for r in records), built=sum(r["mode"] == "sweep" for r in built)),
        combined=dict(cases=len(combined), built=sum(r["status"] == "built" for r in combined),
                      built_without_redraw=sum(r["status"] == "built" and r["level_redraws"] == 0 for r in combined),
                      redraws=dict(sorted(collections.Counter(r["level_redraws"] for r in combined if r["status"] == "built").items())),
                      final_level_counts_of_built=final_levels),
        yield_by_factor_level=yields(records, factors),
        infeasible_reasons=dict(collections.Counter(r["blocker"] for r in records if r["status"] != "built").most_common(20)),
        variant_objects_built=dict(variants.most_common()),
        stance_auto=sum(bool(r.get("stance_auto")) for r in built),
        checker_modes=dict(collections.Counter(r["checker"]["mode"] for r in built)),
        size_reach=dict(v4=size_reach(scenes), **v3),
        sim_settings_used=dict(collections.Counter(k for s in scenes for k in s["sim"] if k != "seed")),
        seed=SEED, max_draws=MAX_DRAWS, param_tries=PARAM_TRIES, level_redraws=LEVEL_REDRAWS, default_pool_size=default_pool, per_level=per_level, n_combined=n_combined)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=list(P.TASKS))
    args = ap.parse_args()
    path = HERE / "results" / "summary_v4.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    for key in args.tasks:
        s = summary[key] = run_task(key)
        print(f"\n=== {s['task']['text']} === factors {s['factors']}; built {s['built']}/{s['cases']} in {s['build_seconds']} s; default pool {s['default_pool']}; "
              f"sweep {s['sweep']}; combined {s['combined']['built']}/{s['combined']['cases']} (without redraw {s['combined']['built_without_redraw']})")
        for row in s["yield_by_factor_level"]:
            print(f"   {row['factor'][:26]:26} {row['level']} {row['label'][:30]:30} {'*' if row['default'] else ' '} built {row['built']:3}/{row['cases']}")
        print("   reasons:", s["infeasible_reasons"])
        print("   size reach:", s["size_reach"])
        path.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
