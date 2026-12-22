#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/recipe-image.sh" 'kt nan-inject tests'
mount_overlay srt/layers/moe/kt_nan_inject.py
run_test test_kt_nan_inject
