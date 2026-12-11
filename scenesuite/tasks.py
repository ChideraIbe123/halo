"""The tasks a suite can be built for: a sentence, what it asks for, and the scene a language model wrote for it.

A task comes from the team's development set with the entry's saved scene (give its id), or from a JSON file of your
own with the same four things: {"id", "text", "contract": {"object", "target", "relation", "object_name",
"target_name"}, "scene": <the scene spec>}.
"""

import json
import math
import re
from pathlib import Path

from scenespec import spec as S

REPO = Path(__file__).resolve().parents[1]
SIZES_PATH = REPO / "scenespec" / "data" / "sizes_v3_names_reviewed.json"
DEV_PATH = REPO / "scenespec" / "data" / "dev_v0_plus_dev2_v0.jsonl"
ANSWERS_PATH = REPO / "scenespec" / "results" / "modal" / "m_clean4.json"


def load_sizes():
    return json.loads(SIZES_PATH.read_text())


def dev_rows():
    return [json.loads(line) for line in DEV_PATH.read_text().splitlines() if line.strip()]


def saved_scenes():
    """{task id: the entry's saved result} for every development task."""
    return {r["id"]: r for r in json.loads(ANSWERS_PATH.read_text())["donor_vote"]["results"]}


def load_task(ref):
    """(task, the scene as a dict, the scene's text) for a development task id or a task file of your own."""
    if str(ref).endswith(".json"):
        own = json.loads(Path(ref).read_text())
        text = own["scene"] if isinstance(own["scene"], str) else json.dumps(own["scene"])
        return dict(id=own["id"], text=own["text"], contract=own["contract"]), json.loads(text), text
    row = next(r for r in dev_rows() if r["id"] == ref)
    result = saved_scenes()[ref]
    contract = dict(row["contract"], object_name=row["object_name"], target_name=row["target_name"])
    return (
        dict(id=ref, text=row["text"], contract=contract, donor_vote_passed=result["passed"]),
        json.loads(result["output"]),
        result["output"],
    )


def default_key(task):
    """A short file-safe name for a task: object, relation, target and the end of its id."""
    c = task["contract"]
    words = "_".join([c["object_name"], c["relation"], c["target_name"], re.sub(r"\D", "", task["id"])[-4:]])
    return re.sub(r"[^a-z0-9_]+", "_", words.lower()).strip("_")


def available():
    """Development tasks whose saved scene passed the checker (strict JSON, geometry and sizes, settles), in file order."""
    scenes = saved_scenes()
    out = []
    for row in dev_rows():
        r = scenes.get(row["id"])
        if r and r["passed"]:
            out.append(
                dict(
                    id=row["id"],
                    text=row["text"],
                    relation=row["contract"]["relation"],
                    object_name=row["object_name"],
                    target_name=row["target_name"],
                )
            )
    return out


def _room(base_vals, lows, highs, which):
    """The multiplier interval keeping the chosen extents (indices into sorted order) inside their reference."""
    lo, hi = 0.0, math.inf
    for i in which:
        if lows[i] is not None:
            lo = max(lo, lows[i] / base_vals[i])
        if highs[i] is not None:
            hi = min(hi, highs[i] / base_vals[i])
    return lo, hi


def size_room(base, contract, sizes):
    """Allowed multiplier intervals {param: (lo, hi)} from the reviewed references and the spec bounds."""
    ext = sorted(base["object"]["size_m"])
    ref = sizes["objects"].get(contract["object_name"]) or {"low": [None] * 3, "high": [None] * 3}
    low = [max(S.SIZE_M[0], v) if v is not None else S.SIZE_M[0] for v in ref["low"]]
    high = [min(S.SIZE_M[1], v) if v is not None else S.SIZE_M[1] for v in ref["high"]]
    t = base["target"]
    tref = sizes["targets"].get(contract["target_name"]) or {"half_m": [None, None], "height_m": [None, None]}
    th = [max(S.TARGET_HALF_M[0], tref["half_m"][0] or 0), min(S.TARGET_HALF_M[1], tref["half_m"][1] or math.inf)]
    tz = [
        max(S.TARGET_HEIGHT_M[0], tref["height_m"][0] or 0),
        min(S.TARGET_HEIGHT_M[1], tref["height_m"][1] or math.inf),
    ]
    return {
        "object_size_scale": _room(ext, low, high, (0, 1, 2)),
        "object_length_scale": _room(ext, low, high, (2,)),
        "target_size_scale": (th[0] / t["half_m"], th[1] / t["half_m"]),
        "target_height_scale": (tz[0] / t["height_m"], tz[1] / t["height_m"]),
    }
