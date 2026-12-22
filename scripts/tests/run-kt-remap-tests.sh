#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/recipe-image.sh" 'kt remap tests'
[[ -f "$MOE/kt_remap.py" && -f "$MOE/kt_contract.py" ]] ||
  skip "$MOE/kt_remap.py or kt_contract.py not found (set OVERLAY_DIR)"
scratch
stub_moe "$work" "$MOE/kt_contract.py" "$MOE/kt_remap.py"
run_test test_kt_remap
