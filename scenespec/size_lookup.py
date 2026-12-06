"""Where the scorer finds a size range: the reviewed reference files first, the size table second. Standard library only.

The size table (scenespec/data/size_table_v1.json) holds ranges agreed by two model labs; they are not hand
reviewed. A reviewed range always wins over a table range.
"""
import json
from pathlib import Path

DATA = Path(__file__).parent / "data"
REVIEWED = (DATA / "sizes_v3_reviewed.json", DATA / "sizes_v3_names_reviewed.json")
TABLE = DATA / "size_table_v1.json"


def table_range(entry):
    """A table entry as a scorer reference in metres: per sorted extent, the lower low end and the higher high end
    of the two labs' ranges (for a training name, the span of its training rows)."""
    if "openai_cm" in entry:
        spans = [(min(a[0], b[0]), max(a[1], b[1])) for a, b in zip(entry["openai_cm"], entry["xai_cm"])]
    else:
        spans = list(zip(entry["low_cm"], entry["high_cm"]))
    return dict(low=[round(lo / 100, 4) for lo, _ in spans], high=[round(hi / 100, 4) for _, hi in spans], source="size_table_v1: " + entry["source"] + ", not hand reviewed")


def load_chain(reviewed=REVIEWED, table=TABLE):
    """(objects, targets): every object range and target range on file, the earlier source winning."""
    objects, targets = {}, {}
    for path in reviewed:
        sizes = json.loads(Path(path).read_text())
        for name, ref in sizes["objects"].items():
            objects.setdefault(name, ref)
        for name, ref in sizes["targets"].items():
            targets.setdefault(name, ref)
    for name, entry in json.loads(Path(table).read_text())["names"].items():
        objects.setdefault(name, table_range(entry))
    return objects, targets


def fill(sizes, tasks, chain=None):
    """Add to `sizes` (in place) the range of every task object and target it lacks, from the chain. Returns
    ({object names still without a range: task count}, {target names without one: task count})."""
    objects, targets = chain or load_chain()
    no_object, no_target = {}, {}
    for task in tasks:
        for name, own, held, missing in ((task["object_name"], sizes["objects"], objects, no_object), (task["target_name"], sizes["targets"], targets, no_target)):
            if name not in own and name in held:
                own[name] = held[name]
            if name not in own:
                missing[name] = missing.get(name, 0) + 1
    return no_object, no_target
