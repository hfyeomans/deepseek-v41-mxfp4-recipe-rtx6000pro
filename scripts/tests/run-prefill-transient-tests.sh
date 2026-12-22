#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/recipe-image.sh" 'prefill transient tests'
mount_overlay srt/mem_cache/deepseek_v4_memory_pool.py
gpu=(--gpus "${TEST_GPUS:-device=0}")
rc=0
for t in test_indexer_k_gather test_hc_combine_input; do
  run_test "$t" || rc=$?
done
exit "$rc"
