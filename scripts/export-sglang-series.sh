#!/usr/bin/env bash
# Usage: bash scripts/export-sglang-series.sh            # exports OVERLAY_BRANCH (default dsv41-kt-hybrid)
#        OVERLAY_DIR=... OVERLAY_BRANCH=... bash scripts/export-sglang-series.sh
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OVERLAY_DIR="${OVERLAY_DIR:-$HOME/dev/src/sglang-dsv41-overlay}"
OVERLAY_BRANCH="${OVERLAY_BRANCH:-dsv41-kt-hybrid}"
BASE="${OVERLAY_BASE:-da64c5cbb8cf6bfd39be19da43573fdfd484c43a}"
OUT="$ROOT/patches/sglang"

if [[ ! -d "$OVERLAY_DIR/.git" ]]; then
  echo "export-sglang-series: $OVERLAY_DIR is not a git checkout (set OVERLAY_DIR)" >&2; exit 1
fi
if [[ -n "$(git -C "$OVERLAY_DIR" status --porcelain)" ]]; then
  echo "export-sglang-series: overlay working tree is dirty; commit or stash first" >&2; exit 1
fi
head="$(git -C "$OVERLAY_DIR" rev-parse "$OVERLAY_BRANCH")"
tree="$(git -C "$OVERLAY_DIR" rev-parse "$OVERLAY_BRANCH^{tree}")"
if ! git -C "$OVERLAY_DIR" merge-base --is-ancestor "$BASE" "$head"; then
  echo "export-sglang-series: $BASE is not an ancestor of $OVERLAY_BRANCH" >&2; exit 1
fi

mkdir -p "$OUT"
rm -f "$OUT"/*.patch
git -C "$OVERLAY_DIR" format-patch --no-signature -o "$OUT" "$BASE..$head" >/dev/null
count="$(find "$OUT" -maxdepth 1 -name '*.patch' | wc -l)"
cat >"$OUT/SERIES.env" <<EOF
# Written by scripts/export-sglang-series.sh; read by scripts/tests/check-sglang-patch-series.sh.
OVERLAY_BASE=$BASE
OVERLAY_HEAD=$head
OVERLAY_TREE=$tree
PATCH_COUNT=$count
EOF
# The ci.sh identifier scan refuses home-directory paths anywhere in the repository.
if grep -lE '/(home|media)/[A-Za-z0-9._-]+/' "$OUT"/*.patch; then
  echo "export-sglang-series: the files above contain home-directory paths; redact the overlay commits first" >&2; exit 1
fi
echo "exported $count patches ($BASE..${head:0:8}, tree ${tree:0:8}) to patches/sglang/"
