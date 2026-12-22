#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/recipe-image.sh" 'kt runtime tests'
mount_overlay srt/layers/moe/kt_runtime.py
run_test test_kt_runtime
