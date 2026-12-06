"""Build the clean branch: ONE commit on base_commit that holds the work tree without the files kept out of the
public repo (those listed in scenespec/large_files.json, scenespec/media/, result files over 200 KB, anything over
10 MB). Nothing is pushed; the branch is created or moved locally.

    python -m scenespec.tools.build_clean_branch --branch submission-rehearsal
"""
import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
RESULT_LIMIT, FILE_LIMIT = 200_000, 10_000_000


def git(*args, env=None, stdin=None):
    return subprocess.run(["git", *args], cwd=ROOT, env=env, input=stdin, check=True, capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--branch", required=True)
    ap.add_argument("--source", default="HEAD")
    args = ap.parse_args()
    listed = set(json.loads((ROOT / "scenespec" / "large_files.json").read_text())["files"])
    sizes = {line.split("\t")[1]: int(line.split()[3]) for line in git("ls-tree", "-r", "-l", args.source).splitlines() if line.split()[1] == "blob"}
    drop = sorted(p for p, size in sizes.items() if p in listed or p.startswith("scenespec/media/") or size > FILE_LIMIT or (p.startswith("scenespec/results/") and size > RESULT_LIMIT))
    with tempfile.TemporaryDirectory() as folder:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(folder) / "index"))
        git("read-tree", args.source, env=env)
        git("update-index", "--force-remove", "--stdin", env=env, stdin="\n".join(drop) + "\n")
        tree = git("write-tree", env=env)
    source = git("rev-parse", "--short", args.source)
    commit = git("commit-tree", tree, "-p", BASE, "-m", f"Submission tree, cut at work {source}")
    git("branch", "-f", args.branch, commit)
    kept = {p: s for p, s in sizes.items() if p not in set(drop)}
    print(json.dumps(dict(branch=args.branch, commit=commit, cut_at=source, files=len(kept), megabytes=round(sum(kept.values()) / 1e6, 1), left_out=len(drop), largest=max(kept.items(), key=lambda kv: kv[1]))))


if __name__ == "__main__":
    main()
