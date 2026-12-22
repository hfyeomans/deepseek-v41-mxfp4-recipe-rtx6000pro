#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/recipe-image.sh" 'kt provider tests'
for f in kt_contract.py kt_provider.py kt_runtime.py kt_ep_wrapper.py; do
  [[ -f "$MOE/$f" ]] || skip "overlay $MOE/$f not found (set OVERLAY_DIR)"
done
scratch
stub_moe "$work/stub" "$MOE/kt_contract.py" "$MOE/kt_provider.py" "$MOE/kt_runtime.py"
patch_kt
mounts+=(-v "$MOE/kt_ep_wrapper.py:/overlay/kt_ep_wrapper.py:ro"
         -v "$ROOT/scripts/tests/test_kt_deferral_adjacency.py:/t/test_kt_deferral_adjacency.py:ro")
run_test test_kt_provider
