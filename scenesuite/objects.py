"""The object library: every object name the tuned Gemma model used, with the sizes it wrote.

Reads `scenes_v0/scenes.jsonl` of the team's private Hugging Face dataset over HTTPS into memory (the raw file is never
saved), keeps scenes that passed the team's checker, and writes one compact entry per object name to
data/object_library.json: the sizes Gemma wrote, how many scenes, the relations and targets it appeared with,
and an example sentence. Read only; the token goes only to huggingface.co as an Authorization header (it is not
forwarded on the redirect to the file store) and is never printed.

    HF_TOKEN=... python -m scenesuite.objects inspect    # print the file's structure
    HF_TOKEN=... python -m scenesuite.objects build

Also gives `names_for_task`, the object list a plan prompt offers (rule in its docstring), and `load_library`.
"""

import collections
import hashlib
import json
import os
import statistics
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from scenesuite.tasks import load_sizes

URL = "https://huggingface.co/datasets/Chidera123/gemma4-lora-main-files/resolve/main/scenes_v0/scenes.jsonl"
LIBRARY_PATH = Path(__file__).resolve().parent / "data" / "object_library.json"
MAX_BYTES = 64 * 1024 * 1024


def fetch_lines():
    """The file's non-empty lines, held in memory only."""
    host = urllib.parse.urlparse(URL).hostname
    if host != "huggingface.co":
        raise SystemExit("refusing to send the token to " + str(host))
    request = urllib.request.Request(URL, headers={"User-Agent": "python-client"})
    # an unredirected header is not copied onto the redirect to the file store
    request.add_unredirected_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise SystemExit("file larger than expected")
    return [line for line in data.decode("utf-8").splitlines() if line.strip()]


def _shape(value, depth=0):
    if isinstance(value, dict):
        return {k: _shape(v, depth + 1) for k, v in list(value.items())[:30]} if depth < 3 else "dict"
    if isinstance(value, list):
        return [_shape(value[0], depth + 1), f"len {len(value)}"] if value else []
    if isinstance(value, str):
        return f"str({value[:60]!r})"
    return type(value).__name__ + f"({value!r})"


def inspect(lines):
    rows = [json.loads(x) for x in lines]
    print("lines", len(rows), "bytes", sum(len(x) for x in lines))
    keys = collections.Counter(k for r in rows for k in r)
    print("top-level keys", dict(keys))
    for r in rows[:2]:
        print(json.dumps(_shape(r), indent=1)[:3000])
    for k in keys:
        vals = [r.get(k) for r in rows]
        if all(isinstance(v, (str, bool, int, type(None))) for v in vals):
            c = collections.Counter(v if not isinstance(v, str) or len(v) < 40 else "<long str>" for v in vals)
            if len(c) < 40:
                print(k, dict(c.most_common(15)))


def _reference_state(name, median_sorted, sizes):
    """'none' (no usable reviewed range), 'excluded', 'inside' (Gemma's median lies in the range) or 'outside'."""
    ref = sizes["objects"].get(name)
    if ref is None or not any(v is not None for v in ref["low"] + ref["high"]):
        return "excluded" if ref is not None and ref.get("rule") == "excluded" else "none"
    ok = all(
        (lo is None or v >= lo) and (hi is None or v <= hi)
        for v, lo, hi in zip(median_sorted, ref["low"], ref["high"])
    )
    return "inside" if ok else "outside"


def build_library(lines, sizes):
    """One entry per object name over the scenes that passed the checker (`verified`: stage 1, the reference-free
    stage 2 checks and stage 3)."""
    rows = [json.loads(x) for x in lines]
    kept = [r for r in rows if r.get("verified") is True and not r.get("failed")]
    groups = collections.defaultdict(list)
    for r in kept:
        groups[r["object_name"]].append(r)
    objects = {}
    for name in sorted(groups):
        rs = groups[name]
        written = [json.loads(r["spec"])["object"]["size_m"] for r in rs]
        sorted_sizes = [sorted(s) for s in written]
        median = [round(statistics.median(s[i] for s in sorted_sizes), 4) for i in range(3)]
        # rank of each written axis (0 smallest) in the commonest written pattern, so a median can be laid as Gemma lays it
        ranks = [tuple(sorted(range(3), key=lambda i: (s[i], i)).index(k) for k in range(3)) for s in written]
        patterns = collections.Counter(ranks)
        by_relation = {
            rel: list(collections.Counter(rk for rk, r in zip(ranks, rs) if r["relation"] == rel).most_common(1)[0][0])
            for rel in sorted({r["relation"] for r in rs})
        }
        counts = collections.Counter(tuple(s) for s in written)
        examples = collections.Counter(r["task"] for r in rs)
        objects[name] = dict(
            n=len(rs),
            median_sorted_m=median,
            rest_ranks=list(patterns.most_common(1)[0][0]),
            rest_ranks_by_relation=by_relation,
            sizes_m=[[list(s), c] for s, c in counts.most_common(6)],
            distinct_sizes=len(counts),
            relations=dict(collections.Counter(r["relation"] for r in rs)),
            targets=dict(collections.Counter(r["target"] for r in rs).most_common(4)),
            target_kinds=dict(collections.Counter(json.loads(r["spec"])["target"]["kind"] for r in rs)),
            size_from_donors=sum(bool(r.get("size_from_donors")) for r in rs),
            example=examples.most_common(1)[0][0],
            reference=_reference_state(name, median, sizes),
        )
    return dict(
        source="huggingface dataset Chidera123/gemma4-lora-main-files, scenes_v0/scenes.jsonl (read into memory, not saved)",
        filter="verified is true and failed is empty (stage 1, reference-free stage 2 checks, stage 3)",
        scenes_in_file=len(rows),
        scenes_kept=len(kept),
        names=len(objects),
        fields=dict(
            n="kept scenes with this object_name",
            median_sorted_m="median of each sorted extent (ascending), metres",
            rest_ranks="rank (0 smallest) of the written x, y, z extents in the commonest written pattern",
            rest_ranks_by_relation="the same, per relation",
            sizes_m="commonest written [x, y, z] sizes with counts",
            reference="state of the team's reviewed size range for the name: inside, outside, none, excluded",
        ),
        objects=objects,
    )


# ---------------------------------------------------------------------------------------------- the list a plan may use
GENERIC = frozenset(
    {"object", "objects", "item", "items", "thing", "things", "stuff", "piece", "pieces", "something", "it"}
)
CLASS_QUOTA = {"thin_or_flat": 50, "small": 45, "long": 40, "bulky": 40, "medium": 25}


def size_class(median_sorted):
    """thin_or_flat: smallest extent under 1.2 cm; long: longest at least 12 cm and middle under 4 cm; bulky: middle at
    least 5 cm; small: longest under 6 cm; medium: the rest."""
    a, b, c = median_sorted
    if a < 0.012:
        return "thin_or_flat"
    if c >= 0.12 and b < 0.04:
        return "long"
    if b >= 0.05:
        return "bulky"
    if c < 0.06:
        return "small"
    return "medium"


def names_for_task(library, relation, original, quota=CLASS_QUOTA):
    """The object names a plan for a task with this relation may use, and how they were chosen.

    A name qualifies when Gemma used it with the same relation in a kept scene ("in": put in a container, "on": put
    on a surface), it is not a generic word, and its median size is consistent with the team's reviewed range when one
    exists (names whose range is excluded or whose median falls outside it are dropped, since the checker would reject
    them). Qualifying names are sorted into five size classes by their median sorted extents and the most frequent
    names of each class are kept up to its quota (ties broken by a hash of the name, not the alphabet), so the list spans thin or flat, small, long and bulky objects. The
    task's own object is always included."""
    by_class = collections.defaultdict(list)
    for name, e in library["objects"].items():
        if e["relations"].get(relation, 0) < 1 or name in GENERIC or e["reference"] in ("excluded", "outside"):
            continue
        by_class[size_class(e["median_sorted_m"])].append(name)
    chosen = []
    for cls, limit in quota.items():
        names = sorted(
            by_class[cls],
            key=lambda n: (
                -library["objects"][n]["relations"][relation],
                -library["objects"][n]["n"],
                hashlib.sha256(n.encode()).hexdigest(),
            ),
        )
        chosen += names[:limit]
    if original not in chosen:  # also a name the model never wrote before: its scene carries its size
        chosen.append(original)
    how = dict(
        rule=names_for_task.__doc__.split("\n\n")[1].replace("\n    ", " ").strip(),
        quota=quota,
        relation=relation,
        qualifying=sum(len(v) for v in by_class.values()),
        qualifying_by_class={k: len(v) for k, v in by_class.items()},
        chosen_by_class=collections.Counter(
            size_class(library["objects"][n]["median_sorted_m"]) for n in chosen if n in library["objects"]
        ),
    )
    return sorted(chosen), how


def load_library():
    return json.loads(LIBRARY_PATH.read_text())


def main():
    step = sys.argv[1] if len(sys.argv) > 1 else "build"
    lines = fetch_lines()
    if step == "inspect":
        inspect(lines)
        return
    library = build_library(lines, load_sizes())
    del lines
    LIBRARY_PATH.write_text(json.dumps(library, separators=(",", ":")) + "\n")
    print(
        "scenes",
        library["scenes_in_file"],
        "kept",
        library["scenes_kept"],
        "names",
        library["names"],
        "bytes",
        LIBRARY_PATH.stat().st_size,
    )
    print("reference states", dict(collections.Counter(e["reference"] for e in library["objects"].values())))
    for relation, original in (("in", "marker"), ("on", "spoon")):
        names, how = names_for_task(library, relation, original)
        print(relation, len(names), how["qualifying"], how["qualifying_by_class"], dict(how["chosen_by_class"]))


if __name__ == "__main__":
    main()
