"""Turn a plan into a suite: draw the cases and make each one a concrete scene the team's checker passes, with the
simulator settings recorded for the runner.

Per case the object is the original or one name of the case's object level, sized from the object library and laid in
the first stance that fits; scene parameters and measures are drawn until the checker passes; simulator settings are
drawn from the level ranges and never applied here. Every draw is seeded from the task and the case, so a rerun gives
the same suite.
"""

import collections
import hashlib
import json
import math
import random

from scenespec.checker import check_output
from scenespec.geometry import Contract, check_geometry
from scenespec.spec import SIZE_M, TARGET_HALF_M, TARGET_HEIGHT_M, parse_spec
from scenesuite.plan import SUITE_MAX_LEVELS, level_ranges, saved_context, standard_plan, validate, variant_size
from scenesuite.quantities import POSITION_NAMES, X_M, Y_M, compile_expr, quantities
from scenesuite.settings import DRAWN, NORMAL, REST, SCENE, SIM, STANCES, VARIANT
from scenesuite.tasks import size_room

SEED = 20261211  # case draws
RUNNER_SEED = 20261210  # each scene's own simulator seed is derived from this, the task and the case
MAX_DRAWS, PARAM_TRIES = 5000, 200  # position draws and parameter draws per case before it is called infeasible
YAW_LIMIT_RAD = 1.570  # rounding to 3 decimals must stay inside the spec's +-pi/2
SCALE_PARAMS = ("object_size_scale", "object_length_scale", "target_size_scale", "target_height_scale")
POSITION_CHECK = "not_in_goal_at_start"  # the only stage 2 check that depends on positions
FIT_CHECKS = ("check:object_fits_target", "check:graspable_width")
PAIR_REDRAWS = 30
# scenes per group: the pool with nothing changed, each level of a standard condition, each level of a planner's
# factor, the random pool of objects the planner did not group, and the pairs of conditions
SIZE = dict(default_pool=200, per_level=40, planner_per_level=30, pool=300, pairs=400)


# ---------------------------------------------------------------------------------------------- scene edits
def restance(size, stance):
    """Extents [L, W, H] for a stance. flat: longest along x, smallest vertical; on_end: longest vertical."""
    a, b, c = sorted(size)
    return {"as_written": list(size), "flat": [c, b, a], "on_end": [b, a, c]}[stance]


def stance_kept(size, stance):
    """Whether extents [L, W, H] still lie as the stance says once the multipliers are applied."""
    length, width, height = size
    return stance == "as_written" or (height <= width <= length if stance == "flat" else height >= max(length, width))


def _interval(level_lo, level_hi, room):
    lo, hi = (
        max(level_lo, room[0] * (1 + 1e-3)),
        min(level_hi, room[1] * (1 - 1e-3)),
    )  # margin so rounding stays inside
    return (lo, hi) if lo <= hi else None


def apply_params(base, values):
    """A new spec dict: base with stance, multipliers and yaw applied and every number rounded as dump_spec rounds it.
    Positions are left as in base; the search overwrites them."""
    scene = json.loads(json.dumps(base))
    o, t = scene["object"], scene["target"]
    size = restance(o["size_m"], values.get("object_stance", "as_written"))
    size = [v * values.get("object_size_scale", 1.0) for v in size]
    longest = max(range(3), key=lambda i: size[i])
    size[longest] *= values.get("object_length_scale", 1.0)
    o["size_m"] = [round(min(SIZE_M[1], max(SIZE_M[0], v)), 4) for v in size]
    if "object_yaw_deg" in values:
        o["yaw_rad"] = round(max(-YAW_LIMIT_RAD, min(YAW_LIMIT_RAD, math.radians(values["object_yaw_deg"]))), 3)
    t["half_m"] = round(
        min(TARGET_HALF_M[1], max(TARGET_HALF_M[0], t["half_m"] * values.get("target_size_scale", 1.0))), 4
    )
    t["height_m"] = round(
        min(TARGET_HEIGHT_M[1], max(TARGET_HEIGHT_M[0], t["height_m"] * values.get("target_height_scale", 1.0))), 4
    )
    return scene


def _inside(value, level):
    return value is not None and level["low"] <= value <= level["high"]


# ---------------------------------------------------------------------------------------------- seeds
def case_seed(key, case_id):
    """The integer simulator seed of a case: stable across reruns."""
    return int(hashlib.sha256(f"{RUNNER_SEED}:{key}:{case_id}".encode()).hexdigest()[:8], 16)


def has_reference(sizes, name):
    ref = sizes["objects"].get(name)
    return ref is not None and any(v is not None for v in ref["low"] + ref["high"])


# ---------------------------------------------------------------------------------------------- draws
def draw_sim(factors, levels, rng):
    """{setting: value} for the simulator settings of a case; settings at their normal value are left out."""
    out = {}
    for f in factors:
        if not f.get("sets") or f["sets"] in (VARIANT, "object_stance") or levels[f["name"]] == f["default_level"]:
            continue
        for s, (lo, hi) in level_ranges(f, f["levels"][levels[f["name"]]]).items():
            if s not in SIM:
                continue
            out[s] = (
                rng.randint(math.ceil(lo), math.floor(hi)) if SIM[s].get("integer") else round(rng.uniform(lo, hi), 6)
            )
    for size, p in SIM.items():
        partners = p.get("pair", ())
        if out.get(size, 0) > 0:
            for partner in partners:
                if partner not in out:
                    lo, hi = DRAWN[SIM[partner]["role"]]
                    out[partner] = (
                        rng.randint(lo, hi) if SIM[partner].get("integer") else round(rng.uniform(lo, hi), 3)
                    )
        else:
            for partner in partners:  # a direction or frame means nothing without its size
                out.pop(partner, None)
    return {k: v for k, v in sorted(out.items()) if not (SIM[k]["role"] in NORMAL and v == NORMAL[SIM[k]["role"]])}


def draw_scene(factors, levels, room, rng, as_written=True):
    """(values {scene parameter: value}, blocker or None); multipliers clipped to the case object's real range.
    A multiplier of exactly 1 leaves a size as the scene has it, so it is never clipped for the target, nor for
    the object when the case uses the scene's own object (`as_written`): the scene already passed the checker."""
    values = {}
    for f in factors:
        if not f.get("sets") or f["sets"] == VARIANT:
            continue
        level = f["levels"][levels[f["name"]]]
        if f["sets"] == "object_stance":
            values["object_stance"] = rng.choice(level["values"])
            continue
        for s, (lo, hi) in level_ranges(f, level).items():
            if s not in SCENE:
                continue
            lo, hi = float(lo), float(hi)
            unchanged = lo == hi == 1.0 and (as_written or s.startswith("target_"))
            if s in SCALE_PARAMS and not unchanged:
                span = _interval(lo, hi, room[s])
                if span is None:
                    return values, f"{f['name']}:outside_real_size_range"
                lo, hi = span
            value = rng.uniform(lo, hi)
            if level.get("both_signs") and rng.random() < 0.5:
                value = -value
            values[s] = value
    return values, None


# ---------------------------------------------------------------------------------------------- the builder
class Builder:
    """Turns cases of one plan into checked scenes on one base scene. `sim` is the checker's stage 3 callable or None."""

    def __init__(
        self,
        plan,
        task,
        base,
        sizes,
        library,
        offered,
        sim=None,
        max_draws=MAX_DRAWS,
        param_tries=PARAM_TRIES,
        seed=SEED,
    ):
        self.original = task["contract"]["object_name"]
        errors, _, _ = validate(plan, offered=offered, original=self.original, max_levels=SUITE_MAX_LEVELS)
        if errors:
            raise ValueError(f"plan not valid: {errors}")
        self.plan, self.task, self.base, self.sizes, self.library, self.sim = plan, task, base, sizes, library, sim
        self.max_draws, self.param_tries, self.seed = max_draws, param_tries, seed
        self.factors = plan["factors"]
        self.by_name = {f["name"]: f for f in self.factors}
        self.variant = next((f for f in self.factors if f.get("sets") == VARIANT), None)
        self.stance = next((f for f in self.factors if f.get("sets") == "object_stance"), None)
        self.measures = []
        for f in self.factors:
            if f.get("measure"):
                fn, used = compile_expr(f["measure"])
                self.measures.append((f, fn, bool(POSITION_NAMES & set(used))))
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
                base["object"]["size_m"] = [
                    round(v, 4) for v in variant_size(self.library["objects"][name], self.relation)
                ]
            contract = Contract(
                c["object"] if name == self.original else name, c["target"], c["relation"], name, c["target_name"]
            )
            room = size_room(base, dict(c, object_name=name), self.sizes)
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
            auto = STANCES if self.task["contract"]["relation"] == "in" else ("as_written", "flat")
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
        record = dict(
            case_id=case["id"],
            task=key,
            mode=case["mode"],
            varied=case["varied"],
            levels=levels,
            labels={n: lv["label"] for n, lv in ranges.items()},
        )
        sim = draw_sim(self.factors, levels, sim_rng)
        sim["seed"] = case_seed(key, case["id"])
        blocks = collections.Counter()
        variant_default = self.variant is None or levels[self.variant["name"]] == self.variant["default_level"]
        found = None
        for tries in range(1, self.param_tries + 1):
            name = self.original if variant_default else rng.choice(ranges[self.variant["name"]]["objects"])
            obase, contract, has_ref, room = self.object_context(name)
            values, blocker = draw_scene(self.factors, levels, room, rng, as_written=name == self.original)
            if blocker:
                blocks[blocker] += 1
                if variant_default:
                    break  # the same multiplier interval on every try
                continue
            drawn = values.get("object_stance", "as_written")
            failures = []
            raw = sorted(obase["object"]["size_m"])
            raw = [v * values.get("object_size_scale", 1.0) for v in raw]
            raw[2] *= values.get("object_length_scale", 1.0)
            if not all(SIZE_M[0] <= v <= SIZE_M[1] for v in raw):  # apply_params would clamp it silently
                blocks["object_size:beyond_spec_limits"] += 1
                continue
            for stance in self.stances(name, levels, drawn):
                scene = apply_params(obase, dict(values, object_stance=stance))
                q = quantities(scene)
                bad = [
                    f["name"]
                    for f, fn, pos in self.measures
                    if not pos and not _inside(self._measure(fn, q), ranges[f["name"]])
                ]
                bad += self._geometry_ok(scene, contract, has_ref, positions=False)
                if not stance_kept(scene["object"]["size_m"], stance):  # a shortened length can undo the stance
                    bad.append("object_stance:not_kept_after_scaling")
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
            return dict(
                record,
                status="infeasible",
                blocker=blocks.most_common(1)[0][0],
                blocks=dict(blocks.most_common(6)),
                param_tries=tries,
                draws=0,
                sim=sim,
            )
        name, obase, contract, has_ref, values, stance, scene = found
        position_measures = [(f, fn) for f, fn, pos in self.measures if pos]
        for draw in range(1, self.max_draws + 1):
            scene["object"]["xy_m"] = [round(rng.uniform(*X_M), 3), round(rng.uniform(*Y_M), 3)]
            scene["target"]["xy_m"] = [round(rng.uniform(*X_M), 3), round(rng.uniform(*Y_M), 3)]
            q = quantities(scene)
            bad = [f["name"] for f, fn in position_measures if not _inside(self._measure(fn, q), ranges[f["name"]])]
            if bad:
                blocks.update(bad)
                continue
            text = json.dumps(scene)
            if has_ref:
                report = check_output(text, contract, self.sizes, sim=self.sim)
                if not report["passed"]:
                    blocks.update(f"check:{k}" for k, v in report["checks"].items() if v is not True)
                    continue
                checker = dict(
                    mode="stage1+stage2 with references",
                    stage1=report["stage1"],
                    stage2=report["stage2"],
                    stage3=report["stage3"],
                    checks=report["checks"],
                )
            else:
                bad = self._geometry_ok(scene, contract, has_ref, positions=True)
                if bad:
                    blocks.update(bad)
                    continue
                checker = dict(
                    mode="stage1+stage2 without object reference (layout.py rule)",
                    stage1=True,
                    stage2=None,
                    stage3=None,
                    checks=check_geometry(parse_spec(text), contract, self.sizes),
                )
            measured = {f["name"]: round(fn(q), 6) for f, fn, _ in self.measures}
            return dict(
                record,
                status="built",
                draws=draw,
                param_tries=tries,
                object=name,
                object_variant=name != self.original,
                stance=stance,
                stance_auto=stance != values.get("object_stance", "as_written"),
                drawn={k: (round(v, 6) if isinstance(v, float) else v) for k, v in values.items()},
                sim=sim,
                measured=measured,
                scene=dict(
                    ox=q["ox"],
                    oy=q["oy"],
                    tx=q["tx"],
                    ty=q["ty"],
                    L=q["L"],
                    W=q["W"],
                    H=q["H"],
                    yaw_deg=round(q["yaw_deg"], 3),
                    target_half=q["target_half"],
                    target_height=q["target_height"],
                ),
                checker=checker,
                spec=text,
                blocks=dict(blocks.most_common(6)),
            )
        return dict(
            record,
            status="infeasible",
            blocker=blocks.most_common(1)[0][0] if blocks else "none",
            blocks=dict(blocks.most_common(6)),
            param_tries=tries,
            draws=self.max_draws,
            sim=sim,
        )


# ---------------------------------------------------------------------------------------------- cases
def scaled(scale):
    """The suite's group sizes multiplied by `scale` (at least 10 scenes a group)."""
    return {k: max(10, round(v * scale)) for k, v in SIZE.items()}


def cases_for(factors, size=SIZE):
    """The pool with nothing changed and one-factor-at-a-time cases: (cases, every factor's default level)."""
    defaults = {f["name"]: f["default_level"] for f in factors}
    cases = [
        dict(id=f"d{k:04d}", mode="default", varied=None, levels=dict(defaults)) for k in range(size["default_pool"])
    ]
    count = 0
    for f in factors:
        for index, level in enumerate(f["levels"]):
            if index == f["default_level"]:
                continue
            per_level = (
                size["pool"]
                if level.get("random_pool")
                else (size["per_level"] if f["source"] == "standard" else size["planner_per_level"])
            )
            for _ in range(per_level):
                cases.append(
                    dict(
                        id=f"s{count:05d}", mode="sweep", varied=f["name"], levels=dict(defaults, **{f["name"]: index})
                    )
                )
                count += 1
    return cases, defaults


def pair_case(factors, defaults, k, rng):
    a, b = rng.sample(factors, 2)
    levels = dict(defaults)
    for f in (a, b):
        levels[f["name"]] = rng.choice([i for i in range(len(f["levels"])) if i != f["default_level"]])
    return dict(
        id=f"p{k:04d}", mode="pair", varied=f"{a['name']}+{b['name']}", pair=[a["name"], b["name"]], levels=levels
    )


def build_suite(saved, key, seed=SEED, size=SIZE):
    """(the suite's plan, one record per case, the runner's scenes lines) for a saved plan file's content."""
    suite_plan = standard_plan(saved)
    ctx = saved_context(saved)
    task = dict(saved["task"], key=key)
    builder = Builder(suite_plan, task, ctx["base"], ctx["sizes"], ctx["library"], saved["offered_objects"], seed=seed)
    rng = random.Random(f"{seed}:{key}:cases")
    cases, defaults = cases_for(suite_plan["factors"], size)
    records = [builder.build(c) for c in cases]
    for k in range(size["pairs"]):
        for attempt in range(PAIR_REDRAWS):
            record = builder.build(pair_case(suite_plan["factors"], defaults, k, rng))
            if record["status"] == "built":
                break
        records.append(dict(record, pair=record["varied"].split("+"), pair_redraws=attempt))
    relation = task["contract"]["relation"]
    scenes = [
        dict(id=f"{key}-{r['case_id']}", spec=r["spec"], relation=relation, sim=r["sim"])
        for r in records
        if r["status"] == "built"
    ]
    return suite_plan, records, scenes


def summary(suite_plan, records, size=SIZE):
    """What was built: counts by kind of case, every cell short of its scenes, why cases were not built, and how
    many different objects the random pool reached."""
    built = [r for r in records if r["status"] == "built"]
    cells = []
    for f in suite_plan["factors"]:
        for i, level in enumerate(f["levels"]):
            if i == f["default_level"]:
                continue
            wanted = (
                size["pool"]
                if level.get("random_pool")
                else (size["per_level"] if f["source"] == "standard" else size["planner_per_level"])
            )
            n = sum(r["mode"] == "sweep" and r["varied"] == f["name"] and r["levels"][f["name"]] == i for r in built)
            cells.append(
                dict(
                    factor=f["name"],
                    source=f["source"],
                    family=f["family"],
                    level=level["label"],
                    wanted=wanted,
                    built=n,
                )
            )
    pool = collections.Counter(
        r["object"] for r in built if r["mode"] == "sweep" and r["labels"].get(r["varied"]) == REST
    )
    return dict(
        factors=len(suite_plan["factors"]),
        standard_factors=sum(f["source"] == "standard" for f in suite_plan["factors"]),
        cases=len(records),
        built=len(built),
        built_by_kind=dict(collections.Counter(r["mode"] for r in built)),
        cells=len(cells),
        cells_short=[c for c in cells if c["built"] < c["wanted"]],
        cells_empty=[c for c in cells if c["built"] == 0],
        not_built=dict(
            collections.Counter(r.get("blocker") for r in records if r["status"] != "built").most_common(8)
        ),
        random_pool=dict(scenes=sum(pool.values()), objects=len(pool)),
        objects_used=len({r["object"] for r in built}),
    )


def trial_errors(saved, key="trial", scale=0.1):
    """Reasons a plan cannot be built as written (empty when it can), from a small trial suite: the pool with
    nothing changed must build, and so must at least one scene of every cell."""
    try:
        suite_plan, records, _ = build_suite(saved, key, size=scaled(scale))
    except ValueError as refusal:  # the suite's plan itself is not valid
        return [str(refusal)]
    made = summary(suite_plan, records, scaled(scale))
    reasons = collections.Counter(r.get("blocker") for r in records if r["status"] != "built")
    errors = []
    if not made["built_by_kind"].get("default"):
        errors.append(
            f"no scene could be built with every factor at its default level; cases were blocked by {dict(reasons.most_common(3))}"
        )
    for cell in made["cells_empty"]:
        blocked = collections.Counter(
            r.get("blocker")
            for r in records
            if r["status"] != "built"
            and r["mode"] == "sweep"
            and r["varied"] == cell["factor"]
            and r["labels"][cell["factor"]] == cell["level"]
        )
        errors.append(
            f"factor {cell['factor']!r} level {cell['level']!r}: no scene could be built (blocked by {dict(blocked.most_common(2))}); "
            "a multiplier must stay inside the real size range given in the prompt, and a measure's range must be reachable with the other factors at their defaults"
        )
    return errors
