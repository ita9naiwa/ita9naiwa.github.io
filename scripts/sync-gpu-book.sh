#!/usr/bin/env bash
# Sync Modern GPU Programming HTML build (ita9naiwa/modern-gpu-programming) into public/gpu-bible/
# Usage:
#   ./scripts/sync-gpu-book.sh  # build the latest ita9naiwa main
#   ./scripts/sync-gpu-book.sh /Users/hs/Documents/study/gpu-engineering-bible-src
#   ./scripts/sync-gpu-book.sh b300:/mnt/home/hyunsungl/space/gpu-engineering-bible-src
set -euo pipefail

if [[ $# -eq 0 ]]; then
  SRC=$(mktemp -d)
  trap 'rm -rf -- "$SRC"' EXIT
  git clone --depth 1 --branch main https://github.com/ita9naiwa/modern-gpu-programming.git "$SRC"
else
  SRC=$1
fi
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$REPO_ROOT/public/gpu-bible"

if [[ "$SRC" == *:* ]]; then
  HOST="${SRC%%:*}"
  RPATH="${SRC#*:}"
  echo "Building HTML on $HOST:$RPATH ..."
  ssh "$HOST" "cd '$RPATH' && make html"
  echo "Syncing $HOST:$RPATH/dist/html/ -> $DEST/ ..."
  rsync -az --exclude '*.pdf' --exclude '*.epub' --exclude '.DS_Store' \
    "$HOST:$RPATH/dist/html/" "$DEST/"
else
  echo "Building HTML in $SRC ..."
  (cd "$SRC" && make html)
  echo "Syncing $SRC/dist/html/ -> $DEST/ ..."
  rsync -a --exclude '*.pdf' --exclude '*.epub' --exclude '.DS_Store' \
    "$SRC/dist/html/" "$DEST/"
fi

echo "Done. Review with 'git status' and run 'npm run check' before pushing."
