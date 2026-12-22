#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/recipe-image.sh" 'kt buffer tests'
scratch
patch_kt
run_test test_kt_buffer_lifetime
