#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/recipe-image.sh" 'sm120 split seal tests'
mount_overlay kernels/ops/attention/flash_mla_sm120.py
run_test test_sm120_split_seal
