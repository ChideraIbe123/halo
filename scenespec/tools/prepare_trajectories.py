"""Prepare the agent session logs for submission. Local only: nothing is uploaded.

Copies the session logs of this submission into a new folder outside git, redacts every key, token and email
address in place (nothing else is rewritten), scans the result a second time, and packs it as a tar.gz. No secret
value, whole or partial, is printed or written to the report.

    python -m scenespec.tools.prepare_trajectories --report scenespec/results/trajectories_prepare_v0.json
"""
import argparse
import base64
import collections
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOURCE = Path.home() / ".claude/projects/-Users-chideraibe-Documents-Halo-Competition"
DEST = Path.home() / "Documents/Halo-Competition/trajectories_clean"
B = rb"(?:(?<![A-Za-z0-9_\-])|(?<=\\[nrt]))"      # a key starts at a word start, or right after an escaped newline or tab of JSON text
# First pass: one pattern per kind of key. Order matters: the longer, more specific kinds first.
PATTERNS = [
    ("nebius_key", B + rb"v1\.[A-Za-z0-9_\-]{40,}\.[A-Za-z0-9_\-]{40,}"),
    ("jwt", B + rb"eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"),
    ("github_token", B + rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"),
    ("openai_key", B + rb"sk-(?=[A-Za-z0-9_\-]*[0-9])(?=[A-Za-z0-9_\-]*[A-Z])(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{20,}"),
    ("firecrawl_key", B + rb"fc-[a-f0-9]{32}(?![A-Za-z0-9])"),      # not Modal call IDs, which also start with fc-
    ("huggingface_token", B + rb"hf_[A-Za-z0-9]{30,}"),
    ("xai_key", B + rb"xai-[A-Za-z0-9]{20,}"),
    ("modal_token", B + rb"a[ks]-[A-Za-z0-9]{20,}(?![A-Za-z0-9\-])"),
    ("aws_key", B + rb"(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9])"),
    ("bearer_token", rb"(?<=Bearer )[A-Za-z0-9._\-]{20,}"),
    ("url_password", rb"(?<=://)[^/\s:@\"']{1,64}:[^/\s@\"']{6,}(?=@)"),
]
TLDS = rb"(?:com|org|net|edu|gov|ai|io|co|uk|de|fr|ch|nl|ca|us|me|dev|info|app|cc|jp|cn|in|au|es|it|se|no|fi|pl|ru|br|kr|eu|at|be|dk|cz|ie|il|sg|hk|tw|nz|za|mx|tech|xyz)"
# The address may not start on the letter of an escaped newline or tab (JSON text), and Python decorators are not addresses.
EMAIL = re.compile(rb"(?<!\\)[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\." + TLDS + rb"(?![A-Za-z0-9\-])")
KEEP_EMAIL = (b"noreply@anthropic.com", b"git@github.com")
KEEP_EMAIL_DOMAIN = (b"@example.com", b"@example.org")
# Second pass, written apart from the first: any long, mixed, high-entropy string behind a key-like name.
NAMED = re.compile(rb"(?i)(?:api[_\-]?key|token|secret|passw(?:or)?d|authorization|credential)[A-Za-z_]{0,12}[\"'\\\s:=]{1,8}(?:Bearer\s+)?([A-Za-z0-9._\-+/]{24,})")
# Modal call IDs (fc-01...) are not keys and are left as they are.
PREFIXED = re.compile(B + rb"(?:sk-|fc-(?=[a-f0-9]{16})|hf_|xai-|ghp_|gho_|github_pat_|AKIA|v1\.Cm)[A-Za-z0-9_\-.]{16,}")


def env_values():
    out = {}
    for line in (REPO / ".env").read_text().splitlines():
        name, _, value = line.strip().partition("=")
        value = value.strip().strip("'\"")
        if name and not name.startswith("#") and len(value) >= 12:
            out[name] = value.encode()
    return out


def entropy(raw):
    counts = collections.Counter(raw)
    return -sum(n / len(raw) * math.log2(n / len(raw)) for n in counts.values())


def key_like(raw):
    """Long, with digits, upper and lower case, high entropy, and not a path, a name with words or a hash."""
    if b"REDACTED" in raw or b"/" in raw.strip(b"/") and raw.count(b"/") > 1:
        return False
    if re.fullmatch(rb"[0-9a-f]{24,}", raw) or re.fullmatch(rb"[a-z_.\-]+", raw) or re.fullmatch(rb"[A-Z_.\-]+", raw):
        return False      # commit and file hashes, and plain names
    kinds = sum(bool(re.search(p, raw)) for p in (rb"[0-9]", rb"[a-z]", rb"[A-Z]"))
    return kinds == 3 and entropy(raw) >= 4.0 and not re.search(rb"[a-z]{9,}", raw)


def redact(data, exact):
    counts = collections.Counter()
    for name, value in exact.items():
        n = data.count(value)
        if n:
            data, counts["exact:" + name] = data.replace(value, b"[REDACTED:" + name.lower().encode() + b"]"), n
    for kind, pattern in PATTERNS:
        data, n = re.subn(pattern, b"[REDACTED:" + kind.encode() + b"]", data)
        counts[kind] += n

    def email(match):
        text = match.group(0)
        if text.lower() in KEEP_EMAIL or text.lower().endswith(KEEP_EMAIL_DOMAIN):
            return text
        counts["email"] += 1
        return b"[email redacted]"

    return EMAIL.sub(email, data), +counts


def second_scan(data, exact):
    """Counts only; the matches are never returned."""
    found = collections.Counter()
    for name, value in exact.items():
        found["exact value"] += data.count(value)
        for shift in range(3):      # the same value inside base64 text, at each alignment
            piece = base64.b64encode(b"x" * shift + value)[4:-4]
            found["exact value in base64"] += data.count(piece)
    for kind, pattern in PATTERNS:
        found["first-pass pattern: " + kind] += len(re.findall(pattern, data))
    found["email"] += sum(1 for m in EMAIL.finditer(data) if m.group(0).lower() not in KEEP_EMAIL and not m.group(0).lower().endswith(KEEP_EMAIL_DOMAIN))
    found["key-like string behind a key name"] += sum(key_like(m.group(1)) for m in NAMED.finditer(data))
    found["key prefix"] += sum(key_like(m.group(0)) for m in PREFIXED.finditer(data))
    return +found


def parses(line):
    try:
        json.loads(line)
        return True
    except ValueError:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=str(SOURCE))
    ap.add_argument("--dest", default=str(DEST))
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    source, dest = Path(args.source), Path(args.dest)
    assert REPO not in dest.resolve().parents and dest.resolve() != REPO, "the clean folder must be outside git"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(source, dest / source.name)
    exact = env_values()
    files = sorted(p for p in dest.rglob("*") if p.is_file())
    total, changed, broken = collections.Counter(), 0, 0
    for path in files:
        data = path.read_bytes()
        clean, counts = redact(data, exact)
        if clean != data:
            if path.suffix == ".jsonl":      # every line that was JSON is still JSON
                broken += sum(parses(a) and not parses(b) for a, b in zip(data.split(b"\n"), clean.split(b"\n")))
            path.write_bytes(clean)
            changed += 1
        total.update(counts)
    left = collections.Counter()
    for path in files:
        left.update(second_scan(path.read_bytes(), exact))
    names_left = sum(any(re.search(p, path.name.encode()) for _, p in PATTERNS) for path in files)
    trufflehog = shutil.which("trufflehog")
    hog = None
    if trufflehog:
        run = subprocess.run([trufflehog, "filesystem", str(dest), "--json", "--no-update"], capture_output=True, text=True, check=False)
        hog = sum(1 for line in run.stdout.splitlines() if line.strip().startswith("{") and '"DetectorName"' in line)
    archive = dest.with_name(dest.name + ".tar.gz")
    subprocess.run(["tar", "-czf", str(archive), "-C", str(dest.parent), dest.name], check=True)
    by_kind = collections.Counter()
    for kind, n in total.items():
        by_kind["known key, exact value" if kind.startswith("exact:") else kind] += n
    report = dict(source=str(source), clean_folder=str(dest), files_copied=len(files), files_changed=changed, bytes_copied=sum(p.stat().st_size for p in files),
                  redactions=sum(total.values()), redactions_by_kind=dict(sorted(by_kind.items())), known_keys_from_env=sorted(exact),
                  second_scan_left=sum(left.values()) + names_left + (hog or 0), second_scan_by_check=dict(sorted(left.items())), file_names_with_a_key=names_left, jsonl_lines_broken_by_redaction=broken,
                  trufflehog="not installed; a second regex pass and an entropy check ran instead" if not trufflehog else f"{hog} findings",
                  archive=str(archive), archive_bytes=archive.stat().st_size, archive_mb=round(archive.stat().st_size / 1e6, 2), uploaded=False,
                  kept_emails=[e.decode() for e in KEEP_EMAIL] + ["*" + d.decode() for d in KEEP_EMAIL_DOMAIN],
                  note="The live session log is still being written: run this again on submission day.")
    print(json.dumps(report, indent=1))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
