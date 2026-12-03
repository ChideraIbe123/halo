"""Build training set v7: the v3u rows with base Gemma's own object size where that size is in range.

For each v3u row, the few-shot greedy answer base Gemma gave for the same task (the v6 generation) supplies the
object size. If that size is inside the object's reference range it replaces the row's object size, rank for rank
on the row's own axes; the rest of the scene stays. The new row is kept when it passes stages 1 to 3, otherwise
the original row is kept. The five tasks that are the few-shot prompt's own examples keep their rows.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.build_training_set_v7 --outputs <gen shard files, comma separated>
"""
import argparse
import collections
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec import geometry
from scenespec.build_training_set_v6 import SELF, filter_sizes, write
from scenespec.sizes.review_auto_v5 import held_out_names
from scenespec.vote import put_in, read_size

DATA = Path(__file__).parent / "data"


def check_chunk(job):
    from scenespec import checker, simcheck      # noqa: PLC0415 - imported in the worker

    warnings.filterwarnings("ignore")
    sim = lambda spec, relation: simcheck.check_sim(spec, relation, Path(job["menagerie"]))      # noqa: E731
    out = []
    for text, contract in job["items"]:
        report = checker.check_output(text, contract, job["sizes"], sim=sim)
        out.append((report["passed"], report["reason"] or ", ".join(k for k, ok in report["checks"].items() if ok is not True)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    rows = [json.loads(line) for line in (DATA / "sft_v3u_verified.jsonl").read_text().splitlines() if line.strip()]
    generated = {}
    for file in args.outputs.split(","):
        generated.update(json.loads(Path(file).read_text())["outputs"])
    sizes = filter_sizes()
    why, proposals = {}, {}
    for k, row in enumerate(rows):
        ref = sizes["objects"][row["object_name"]]
        if row["id"] not in generated:
            why[k] = "few-shot example task: original row"
            continue
        size = read_size(generated[row["id"]]["greedy"])
        if size is None:
            why[k] = "Gemma's answer has no readable object size"
        elif not all(geometry._in_range(v, lo, hi) for v, lo, hi in zip(size, ref["low"], ref["high"])):
            why[k] = "Gemma's object size is outside the reference range"
        elif size == sorted(row["spec"]["object"]["size_m"]):
            why[k] = "the row already has Gemma's size"
        else:
            proposals[k] = put_in(json.dumps(row["spec"]), size)
    order = sorted(proposals)
    items = [(proposals[k], geometry.Contract(object_name=rows[k]["object_name"], target_name=rows[k]["target_name"], **rows[k]["contract"])) for k in order]
    jobs = [dict(items=items[i: i + 40], sizes=sizes, menagerie=args.menagerie) for i in range(0, len(items), 40)]
    with ProcessPoolExecutor(10) as pool:
        verdicts = [v for chunk in pool.map(check_chunk, jobs) for v in chunk]
    out, failed = [], collections.Counter()
    for k, row in enumerate(rows):
        new = dict(row, size_from="row")
        if k in proposals:
            passed, reason = verdicts[order.index(k)]
            if passed:
                new = dict(row, spec=json.loads(proposals[k]), size_from=SELF, checked_stages="1-3")          # stage 4 was not rerun on the new size
                why[k] = "changed: Gemma's size in the row's scene"
            else:
                why[k] = "the new row fails stages 1 to 3"
                failed[reason] += 1
        elif why[k] == "the row already has Gemma's size":
            new["size_from"] = SELF
        out.append(new)
    assert not {r["object_name"] for r in out} & held_out_names() and [r["id"] for r in out] == [r["id"] for r in rows]
    per_name = collections.defaultdict(lambda: [0, 0])
    for row in out:
        per_name[row["object_name"]][0] += row["size_from"] == SELF
        per_name[row["object_name"]][1] += 1
    share = {name: own / total for name, (own, total) in per_name.items()}
    specs = collections.Counter((r["id"], json.dumps(r["spec"])) for r in out)
    summary = dict(rows=len(out), tasks=len({r["id"] for r in out}), outcome=dict(collections.Counter(why.values()).most_common()), new_row_failures_by_check=dict(failed.most_common()),
                   rows_with_gemma_size=sum(r["size_from"] == SELF for r in out), tasks_with_a_changed_row=len({r["id"] for r in out if r["size_from"] == SELF}),
                   names=len(share), names_with_gemma_size_on_most_rows=sum(v > 0.5 for v in share.values()), names_with_gemma_size_on_every_row=sum(v == 1 for v in share.values()),
                   names_with_gemma_size_on_no_row=sorted(n for n, v in share.items() if v == 0), share_per_name={n: round(v, 2) for n, v in sorted(share.items())},
                   rows_identical_to_another_row_of_the_task=sum(n - 1 for n in specs.values()), rows_identical_in_v3u=len(rows) - len({(r["id"], json.dumps(r["spec"])) for r in rows}),
                   changed_rows_by_original_source=dict(collections.Counter(r["proposer"] for r in out if r["size_from"] == SELF and why[out.index(r)].startswith("changed")).most_common()) if False else None,
                   file=write(DATA / "sft_v7", out))
    summary.pop("changed_rows_by_original_source")
    (DATA / "sft_v7_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "share_per_name"}, indent=1))


if __name__ == "__main__":
    main()
