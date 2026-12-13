#!/usr/bin/env bash
# Usage: commit_state.sh "message" path... ; commits and pushes with a rebase retry loop.
set -euo pipefail
msg="$1"; shift
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git add -- "$@"
if git diff --cached --quiet; then echo "nothing to commit"; exit 0; fi
git commit -m "$msg"
for attempt in 1 2 3 4 5; do
  if git pull --rebase --autostash && git push; then exit 0; fi
  git rebase --abort 2>/dev/null || true
  sleep $((attempt * 5))
done
echo "could not push state" >&2
exit 1
