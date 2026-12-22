#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE="${IMAGE:-dsv41-kt:recipe}"
OVERLAY_DIR="${OVERLAY_DIR:-${HOME:-}/dev/src/sglang-dsv41-overlay}"
SGLANG="$OVERLAY_DIR/python/sglang"
MOE="$SGLANG/srt/layers/moe"
SITE=/opt/sglang/lib/python3.12/site-packages
suite=$1
mounts=()
gpu=()

skip() {
  echo "$suite: $1; skipped" >&2
  exit 3
}

docker image inspect "$IMAGE" >/dev/null 2>&1 || skip "docker or image $IMAGE unavailable"

mount_overlay() {
  [[ -f "$SGLANG/$1" ]] || skip "overlay not found at $OVERLAY_DIR (set OVERLAY_DIR)"
  mounts+=(-v "$SGLANG:$SITE/sglang:ro")
}

scratch() {
  work="$(mktemp -d)"
  trap 'rm -rf "$work"' EXIT
}

# Import only the modules under test. Importing all of SGLang can initialize CUDA.
stub_moe() {
  local stub=$1
  shift
  mkdir -p "$stub/sglang/srt/layers/moe"
  touch "$stub"/sglang/{,srt/,srt/layers/,srt/layers/moe/}__init__.py
  cp "$@" "$stub/sglang/srt/layers/moe/"
  mounts+=(-e PYTHONPATH=/stub -v "$stub:/stub:ro")
}

patch_kt() {
  local path=$SITE/kt_kernel/experts_base.py p
  mkdir -p "$work/kt_kernel"
  docker run --rm --entrypoint cat "$IMAGE" "$path" > "$work/kt_kernel/experts_base.py"
  # 0003+ are compiled into the image. Older images may lack the Python patches.
  for p in "$ROOT"/config/kt-kernel-patches/000[12]-*.patch; do
    patch -d "$work" -p1 -N -s -r - < "$p" >/dev/null || true
  done
  python3 -m py_compile "$work/kt_kernel/experts_base.py"
  mounts+=(-v "$work/kt_kernel/experts_base.py:$path:ro")
}

run_test() {
  docker run --rm "${gpu[@]}" --entrypoint python3 "${mounts[@]}" \
    -v "$ROOT/scripts/tests/$1.py:/t/$1.py:ro" "${@:2}" "$IMAGE" "/t/$1.py"
}
