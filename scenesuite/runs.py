"""Where a run's files live, and how they are read and written (a name ending in .gz is compressed)."""

import gzip
import json
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
PLAN, SUITE_PLAN, SUITE, SCENES, CASES = (
    "plan.json",
    "suite_plan.json",
    "suite.jsonl",
    "scenes.jsonl",
    "cases.jsonl.gz",
)
BUILD, REPORT, REPORT_TEXT = "build.json", "report.json", "report.txt"


def run_dir(key):
    path = RUNS / key
    path.mkdir(parents=True, exist_ok=True)
    return path


def _open(path, mode):
    return (
        gzip.open(path, mode + "t", encoding="utf-8")
        if str(path).endswith(".gz")
        else open(path, mode, encoding="utf-8")
    )


def read_json(path):
    with _open(path, "r") as file:
        return json.load(file)


def write_json(path, value, indent=1):
    with _open(path, "w") as file:
        file.write(json.dumps(value, indent=indent) + "\n")


def read_jsonl(path):
    with _open(path, "r") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path, rows):
    with _open(path, "w") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)
