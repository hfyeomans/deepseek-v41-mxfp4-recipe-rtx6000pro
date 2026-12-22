#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/recipe-image.sh" 'moe workspace tests'
mount_overlay srt/layers/moe/moe_runner/flashinfer_cutlass.py
gpu=(--gpus "${TEST_GPUS:-device=0}")
run_test test_moe_workspace
