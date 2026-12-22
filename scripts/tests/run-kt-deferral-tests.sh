#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/recipe-image.sh" 'kt deferral tests'
[[ -f "$MOE/kt_ep_wrapper.py" ]] || skip "overlay kt_ep_wrapper.py not found at $MOE/kt_ep_wrapper.py"
scratch
patch_kt
mounts+=(-v "$MOE/kt_ep_wrapper.py:/overlay/kt_ep_wrapper.py:ro")
run_test test_kt_deferral_adjacency
