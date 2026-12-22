#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/recipe-image.sh" 'indexer row tiling tests'
mount_overlay srt/layers/attention/deepseek_v4_backend.py
gpu=(--gpus "${TEST_GPUS:-device=0}")
run_test test_indexer_row_tiling
