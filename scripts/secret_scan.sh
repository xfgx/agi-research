#!/usr/bin/env bash
# Fail if a tracked file contains something that looks like a credential. Runs in CI, so nothing leaks in a public repo.
# Prints only file:line, never the matched value.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
PAT='(pt_(live|test)_[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|gh[osu]_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{32,}|hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|xox[abpr]-[A-Za-z0-9-]{20,}|ntn_[A-Za-z0-9]{30,}|secret_[A-Za-z0-9]{40,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)'
hits=$(git grep -n -I -E "$PAT" -- . ':!scripts/secret_scan.sh' | cut -d: -f1,2 || true)
if git ls-files | grep -E '(^|/)\.env($|\.)' | grep -v '\.env\.example$' >/dev/null; then
  hits="$hits"$'\n'"tracked .env file: $(git ls-files | grep -E '(^|/)\.env($|\.)' | grep -v '\.env\.example$' | tr '\n' ' ')"
fi
if [ -n "$(echo "$hits" | tr -d '[:space:]')" ]; then
  echo "possible credentials found (values not shown):"; echo "$hits"; exit 1
fi
echo "secret scan: clean"
