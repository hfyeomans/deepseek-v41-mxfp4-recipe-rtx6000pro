#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/recipe-image.sh" 'kt timeline tests'
mount_overlay srt/layers/moe/kt_timeline.py
run_test test_kt_timeline -v "$ROOT/scripts/kt-timeline-report.py:/t/kt-timeline-report.py:ro"
