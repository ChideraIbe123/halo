#!/usr/bin/env bash
# Final submission push. Run ONCE, by hand, from the repo root on branch `submit`, before the cutoff:
#
#     bash competition/final_push.sh https://x.com/<you>/status/<number>
#
# It 1) rebuilds the agent trajectories from the local session folder, redacts them, scans them and uploads them to
# the Hub dataset, 2) writes the X post into finetune.post and sets final_review: true, 3) commits that to `submit`,
# 4) pushes `submit` to origin (the private repo), 5) pushes the same commit to the public fork, and 6) checks that
# both remotes are at that commit. No force push anywhere. HF_TOKEN is read from .env and never printed.
#
# Optional environment: PYTHON (an interpreter with huggingface_hub; default python3), SESSIONS (the session folder),
# PUBLIC_REMOTE (default "public", the fork ChideraIbe123/halo), PUBLIC_BRANCH (default "submit").
set -euo pipefail

POST="${1:-}"
PYTHON="${PYTHON:-python3}"
SESSIONS="${SESSIONS:-$HOME/.claude/projects/-Users-chideraibe-Documents-Halo-Competition}"
PUBLIC_REMOTE="${PUBLIC_REMOTE:-public}"
PUBLIC_BRANCH="${PUBLIC_BRANCH:-submit}"
TRAJ_REPO="Chidera123/halo-trajectories"
MANIFEST="competition/submission.yaml"

fail() { echo "STOP: $*" >&2; exit 1; }

[[ "$POST" =~ ^https://x\.com/[A-Za-z0-9_]+/status/[0-9]+$ ]] || fail "give the X post as https://x.com/<you>/status/<number>"
[ -f "$MANIFEST" ] || fail "run this from the repo root"
[ "$(git rev-parse --abbrev-ref HEAD)" = "submit" ] || fail "check out the branch submit first"
[ -z "$(git status --porcelain --untracked-files=no)" ] || fail "tracked files have uncommitted changes"
git remote get-url origin | grep -q "ChideraIbe123/halo-private" || fail "origin is not the private repo"
git remote get-url "$PUBLIC_REMOTE" | grep -q "ChideraIbe123/halo\(\.git\)\?$" || fail "$PUBLIC_REMOTE is not the public fork"
[ -d "$SESSIONS" ] || fail "no session folder at $SESSIONS"
command -v trufflehog >/dev/null || fail "trufflehog is not installed (brew install trufflehog)"
[ -f .env ] || fail "no .env with HF_TOKEN"
set -a; . ./.env; set +a
[ -n "${HF_TOKEN:-}" ] || fail "HF_TOKEN is not set in .env"
git fetch -q origin submit
git merge-base --is-ancestor origin/submit HEAD || fail "origin/submit has commits this checkout lacks; pull first"

echo "== 1. trajectories"
WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/trajectories"
cp -R "$SESSIONS/." "$WORK/trajectories/claude_projects_1201/"
"$PYTHON" competition/redact_trajectories.py "$WORK/trajectories" --env .env --env ../.env
"$PYTHON" competition/redact_trajectories.py "$WORK/trajectories" --env .env --env ../.env --check || fail "something is still unredacted"
VERIFIED="$(cd "$WORK" && trufflehog filesystem ./trajectories --json --no-update --results=verified 2>/dev/null | grep -c '"DetectorName"' || true)"
[ "$VERIFIED" = "0" ] || fail "trufflehog reports $VERIFIED verified secrets in the trajectories"
(cd "$WORK" && tar -czf trajectories.tar.gz trajectories/)
TRAJ_FILE="$WORK/trajectories.tar.gz" TRAJ_REPO="$TRAJ_REPO" "$PYTHON" - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(path_or_fileobj=os.environ["TRAJ_FILE"], path_in_repo="trajectories.tar.gz", repo_id=os.environ["TRAJ_REPO"], repo_type="dataset", commit_message="Trajectories at the final push")
info = api.repo_info(os.environ["TRAJ_REPO"], repo_type="dataset")
assert not info.private, "the trajectories dataset is still private"
print("uploaded; dataset is public")
PY

echo "== 2. manifest"
POST="$POST" "$PYTHON" - <<'PY'
import os, re
path = "competition/submission.yaml"
text = open(path).read()
text, n = re.subn(r'^(  post: )"[^"\n]*"(\s+# FOR YOUR FINAL SUBMISSION)', lambda m: f'{m.group(1)}"{os.environ["POST"]}"{m.group(2)}', text, flags=re.M)
assert n == 1, f"finetune.post line found {n} times"
text, n = re.subn(r"^final_review: (false|true)\b", "final_review: true", text, flags=re.M)
assert n == 1, f"final_review line found {n} times"
open(path, "w").write(text)
try:
    import yaml
    d = yaml.safe_load(text)
    assert d["finetune"]["post"] == os.environ["POST"] and d["final_review"] is True and d["trajectories"] and d["writeup"]
    assert re.fullmatch(r"[0-9a-f]{40}", d["base_commit"])
    print("manifest parses; finetune.post and final_review are set")
except ImportError:
    print("pyyaml not installed here: the manifest was edited but not parsed")
PY

echo "== 3. commit"
git add "$MANIFEST"
git diff --cached --quiet && fail "the manifest did not change (already final?)"
git commit -q -m "Final submission: X post and final_review"
COMMIT="$(git rev-parse HEAD)"

echo "== 4. push to origin (private)"
git push origin "HEAD:refs/heads/submit"

echo "== 5. push the same commit to the public fork"
git push "$PUBLIC_REMOTE" "$COMMIT:refs/heads/$PUBLIC_BRANCH"

echo "== 6. confirm"
PRIVATE_AT="$(git ls-remote origin refs/heads/submit | cut -f1)"
PUBLIC_AT="$(git ls-remote "$PUBLIC_REMOTE" "refs/heads/$PUBLIC_BRANCH" | cut -f1)"
echo "local   $COMMIT"; echo "private $PRIVATE_AT"; echo "public  $PUBLIC_AT"
[ "$PRIVATE_AT" = "$COMMIT" ] && [ "$PUBLIC_AT" = "$COMMIT" ] || fail "the remotes are NOT at the same commit"
echo "DONE: both remotes are at $COMMIT. Public tree: https://github.com/ChideraIbe123/halo/tree/$PUBLIC_BRANCH"
