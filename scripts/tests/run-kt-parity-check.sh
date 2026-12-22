#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/recipe-image.sh" 'kt parity check'
EVID="$ROOT/evidence/t319/b"
[[ -f "$EVID/parity/parity.json" ]] || skip "$EVID/parity/parity.json absent"

docker run --rm --entrypoint python3 \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$EVID:/evid:ro" \
  -v "$ROOT/scripts/tests/kt-parity-replay.py:/t/kt-parity-replay.py:ro" \
  "$IMAGE" /t/kt-parity-replay.py check --dumps /evid/dumps --out /evid/parity
