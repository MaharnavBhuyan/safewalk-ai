#!/bin/sh
echo "== 1. files to be committed"; git status --short | head -40
echo; echo "== 2. possible secrets (review each line)"
git grep -nEi "api[_-]?key|secret|passw(or)?d|token *=|BEGIN (RSA|PRIVATE)" -- . ':!*.md' ':!precheck.sh' || echo "none found"
echo; echo "== 3. personal paths (review each line)"
git grep -nE "C:\\\\Users|D:\\\\|/Users/|/home/" -- . ':!precheck.sh' || echo "none found"
echo; echo "== 4. five biggest tracked files (KB)"
git ls-files -z | xargs -0 du -k | sort -rn | head -5
echo; echo "== 5. tests"
python -m pytest -q
