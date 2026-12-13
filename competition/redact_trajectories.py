"""Replace keys, tokens and email addresses in a folder of agent session logs with [REDACTED], in place.
Standard library only. Patterns cover Hugging Face, Modal, OpenAI, xAI, Firecrawl, GitHub and AWS keys, private key
blocks and JWTs; on top of that every value in the .env files given with --env, in ~/.modal.toml and in the Hugging
Face token file is replaced wherever it appears. No value is ever printed, only counts.

    python competition/redact_trajectories.py <folder> --env .env          # redact in place
    python competition/redact_trajectories.py <folder> --env .env --check  # count only; exit 1 if anything is left
"""
import argparse
import collections
import os
import pathlib
import re
import sys

PATTERNS = {
    "hf": rb"hf_[A-Za-z0-9]{20,}",
    "modal_id": rb"(?<![A-Za-z0-9])ak-[A-Za-z0-9]{12,}",
    "modal_secret": rb"(?<![A-Za-z0-9])as-[A-Za-z0-9]{12,}",
    "sk": rb"(?<![A-Za-z0-9])sk-[A-Za-z0-9_\-]{16,}",
    "xai": rb"(?<![A-Za-z0-9])xai-[A-Za-z0-9]{20,}",
    "firecrawl": rb"(?<![A-Za-z0-9])fc-[a-f0-9]{20,}",
    "github": rb"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{30,}",
    "github_pat": rb"github_pat_[A-Za-z0-9_]{30,}",
    "aws": rb"AKIA[0-9A-Z]{16}",
    "private_key": rb"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    "jwt": rb"eyJ[A-Za-z0-9_\-]{20,}\.eyJ[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{10,}",
    "email": rb"[A-Za-z0-9._%+\-]+@gmail\.com",
}


def local_values(env_files):
    values = set()

    def add(text):
        text = text.strip().strip("\"'")
        if len(text) >= 16 and " " not in text and not text.startswith(("/", "http")):
            values.add(text.encode())

    for name in env_files:
        path = pathlib.Path(name).expanduser()
        if path.exists():
            for line in path.read_text(errors="ignore").splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    add(line.split("=", 1)[1])
    modal = pathlib.Path("~/.modal.toml").expanduser()
    if modal.exists():
        for line in modal.read_text(errors="ignore").splitlines():
            if "token" in line and "=" in line:
                add(line.split("=", 1)[1])
    for name in ("~/.cache/huggingface/token", "~/.huggingface/token"):
        path = pathlib.Path(name).expanduser()
        if path.exists():
            add(path.read_text())
    return values


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--env", action="append", default=[], help="a .env file whose values are redacted; may be repeated")
    ap.add_argument("--check", action="store_true", help="change nothing; exit 1 if a pattern or value is found")
    args = ap.parse_args()
    patterns = {k: re.compile(v, re.S) for k, v in PATTERNS.items()}
    values, hits = local_values(args.env), collections.Counter()
    for path in pathlib.Path(args.folder).rglob("*"):
        if not path.is_file():
            continue
        before = data = path.read_bytes()
        for value in values:
            hits["exact value"] += data.count(value)
            data = data.replace(value, b"[REDACTED]")
        for kind, pattern in patterns.items():
            data, n = pattern.subn(b"[REDACTED_EMAIL]" if kind == "email" else b"[REDACTED]", data)
            hits[kind] += n
        if data != before and not args.check:
            path.write_bytes(data)
    found = {k: n for k, n in hits.items() if n}
    print(("found " if args.check else "redacted ") + (str(found) if found else "nothing"), f"({len(values)} local values loaded)")
    sys.exit(1 if args.check and found else 0)


if __name__ == "__main__":
    main()
