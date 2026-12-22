#!/usr/bin/env bash
# Changing GPU power limits with nvidia-smi -pl requires root.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

URL="http://127.0.0.1:8000"
MODEL=""
CAPS="300,275,250"
OUT="$ROOT/evidence/e8b-power-sweep"
RUNS=3
PHASES="decode,prefill"
CONC=1
SEED_BASE="$(date +%s)"
while [ $# -gt 0 ]; do
  case "$1" in
    --url) URL="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --caps) CAPS="$2"; shift 2 ;;
    --output) OUT="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --phases) PHASES="$2"; shift 2 ;;
    --concurrency) CONC="$2"; shift 2 ;;
    --seed) SEED_BASE="$2"; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done
[ -n "$MODEL" ] || { echo "--model required" >&2; exit 2; }
if ! curl -sf -m 5 "$URL/health" >/dev/null; then
  echo "no healthy server at $URL — start the deployment first (see header), wait for /health, then rerun" >&2
  exit 3
fi
mkdir -p "$OUT"

DEFAULT_PL="$(nvidia-smi -i 0 --query-gpu=power.default_limit --format=csv,noheader,nounits | cut -d. -f1)"
GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')"
SAMPLER_PID=""
restore() {
  if [ -n "$SAMPLER_PID" ]; then kill "$SAMPLER_PID" 2>/dev/null || true; fi
  for g in $GPUS; do nvidia-smi -i "$g" -pl "$DEFAULT_PL" >/dev/null || true; done
  echo "restored -pl $DEFAULT_PL"
  if [ -n "${SUDO_USER:-}" ]; then chown -R "$SUDO_USER" "$OUT" || true; fi
}
trap restore EXIT

sample() {
  nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.current.sm,clocks.current.memory,temperature.gpu,utilization.gpu,fan.speed,clocks_event_reasons.active \
    --format=csv,nounits -lms 500 > "$1" &
  SAMPLER_PID=$!
}
stop_sample() { kill "$SAMPLER_PID" 2>/dev/null || true; SAMPLER_PID=""; }

IFS=, read -r -a caps <<< "$CAPS"
for cap in "${caps[@]}"; do
  echo "== power cap ${cap} W"
  for g in $GPUS; do nvidia-smi -i "$g" -pl "$cap" >/dev/null; done
  sleep 3
  case ",$PHASES," in *,decode,*)
    suffix=""; [ "$CONC" != 1 ] && suffix="-c${CONC}"
    sample "$OUT/power-decode${suffix}-${cap}w.csv"
    python3 "$ROOT/scripts/bench-decode.py" --url "$URL" --model "$MODEL" --concurrency "$CONC" --runs "$RUNS" --warmup 1 --max-tokens 512 \
      --output "$OUT/decode-c${CONC}-${cap}w.json" | tail -1
    stop_sample ;;
  esac
  case ",$PHASES," in *,prefill,*)
    sample "$OUT/power-prefill-${cap}w.csv"
    python3 "$ROOT/scripts/bench-prefill.py" --url "$URL" --model "$MODEL" --tokens 32768 --runs "$RUNS" --seed "$((SEED_BASE + cap))" \
      --output "$OUT/prefill-32k-${cap}w.json" | tail -1
    stop_sample ;;
  esac
done
python3 "$ROOT/scripts/summarize-power.py" "$OUT"
