#!/usr/bin/env bash
set -eu
hub="$HOME/.cache/huggingface/hub"
overlay="${OVERLAY_DIR:-$HOME/dev/src/sglang-dsv41-overlay}"
wrapper="$overlay/python/sglang/srt/layers/moe/kt_ep_wrapper.py"
test -f "$wrapper"
case ${1:-roundtrip} in
  roundtrip|versioned|pipeline) probe=${1:-roundtrip} ;;
  *) exit 2 ;;
esac
test -z "$(nvidia-smi -i 0,1 --query-compute-apps=pid --format=csv,noheader)"
docker run --rm --network none --gpus '"device=0,1"' --ulimit memlock=-1 \
  -u "$(id -u):$(id -g)" -v "$PWD:/w:ro" -w /w \
  -v "${wrapper%/*}:/overlay:ro" -e GLOO_SOCKET_IFNAME=lo \
  -v "$hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214:/hfm:ro" \
  -v "$hub/blobs:/blobs:ro" -e HOME=/tmp -e PYTHONPATH=.:scripts:/overlay \
  -e PYTHONDONTWRITEBYTECODE=1 --entrypoint python3 dsv41-kt:recipe "evidence/e58/$probe.py" "${@:2}"
