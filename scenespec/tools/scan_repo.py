"""Scan a branch for secrets and big files before it goes public: every file our commits add or change over
base_commit, in every commit of base_commit..branch, with the checks of prepare_trajectories.py (the exact values
of .env, key patterns, key-like strings behind key names, email addresses). Counts and paths only; no value is printed.

    python -m scenespec.tools.scan_repo --branch submission-rehearsal
"""
import argparse
import collections
import json
import subprocess

from scenespec.tools.build_clean_branch import BASE, FILE_LIMIT, ROOT
from scenespec.tools.prepare_trajectories import env_values, second_scan


def git(*args, text=True):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=text).stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--branch", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    exact, commits = env_values(), git("rev-list", f"{BASE}..{args.branch}").split()
    blobs = {}          # blob id: a path it has
    for commit in commits:
        for line in git("diff-tree", "-r", "--no-commit-id", "--root", "-m", commit).splitlines():
            meta, path = line.split("\t", 1)
            if meta.split()[3] != "0" * 40:
                blobs.setdefault(meta.split()[3], path)
    found, big, where = collections.Counter(), [], collections.defaultdict(collections.Counter)
    for blob, path in blobs.items():
        data = git("cat-file", "blob", blob, text=False)
        if len(data) > FILE_LIMIT:
            big.append((path, len(data)))
        for check, n in second_scan(data, exact).items():
            found[check] += n
            where[check][path] += n
    report = dict(branch=args.branch, commit=git("rev-parse", args.branch).strip(), commits_over_base=len(commits), files_scanned=len(blobs), files_over_10_mb=big,
                  found=dict(found), paths={check: dict(paths.most_common(15)) for check, paths in where.items()})
    if args.out:
        (ROOT / args.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
