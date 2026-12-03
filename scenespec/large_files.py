"""Files too large for git live in a HuggingFace dataset repo; this module lists them and downloads them on demand.
Standard library only. The repo is private while we work (HF_TOKEN is then needed) and public by the final
submission.

scenespec/large_files.json maps each path (relative to the repository root) to its size and SHA-256. A download
is checked against the digest, so it does not matter what the repo serves.

    python -m scenespec.large_files                      # list what is missing locally
    python -m scenespec.large_files --fetch sft_v3u      # download every listed file whose path holds "sft_v3u"
    python -m scenespec.large_files --fetch all
"""
import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

REPO = "Chidera123/gemma4-lora-main-files"
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_suffix(".json")


def listed():
    return json.loads(MANIFEST.read_text())["files"]


def ensure(path):
    """Make sure a listed file is on disk, downloading it if needed. A path that is not listed is left alone.
    Returns the absolute path. Raises RuntimeError on a failed download or a digest mismatch."""
    target = Path(path) if Path(path).is_absolute() else ROOT / path
    key = str(target.resolve().relative_to(ROOT)) if target.resolve().is_relative_to(ROOT) else None
    entry = listed().get(key) if key else None
    if entry is None or target.exists():
        return target
    token = os.environ.get("HF_TOKEN")
    request = urllib.request.Request(f"https://huggingface.co/datasets/{REPO}/resolve/main/{key}", headers={"Authorization": f"Bearer {token}"} if token else {})
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            data = response.read()
    except OSError as error:
        raise RuntimeError(f"cannot download {key} from the dataset repo {REPO}: {error}") from error
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise RuntimeError(f"{key}: the downloaded file does not match the pinned SHA-256")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", default="", help="'all', or a piece of text: every listed path that holds it is downloaded")
    args = ap.parse_args()
    files = listed()
    missing = [p for p in files if not (ROOT / p).exists()]
    if not args.fetch:
        print(json.dumps(dict(listed=len(files), missing=len(missing), missing_megabytes=round(sum(files[p]["bytes"] for p in missing) / 1e6, 1), repo=REPO)))
        return
    for path in missing:
        if args.fetch == "all" or args.fetch in path:
            ensure(path)
            print("fetched", path)


if __name__ == "__main__":
    main()
