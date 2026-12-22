#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/serve.sh tp2|tp3 [--print | --wait | --init-env]
  tp2         SGLang + CPU experts (GPUs 0,1)
  tp3         Hyperflare (GPUs 0,1,2)
  --print     Validate settings and show the command without starting Docker.
  --wait      Start the server and wait for a successful model response.
  --init-env  Optional: create .env.tp2 or .env.tp3 in the repo root and exit.

Without a flag the server starts in the background. No settings file is required.
Each start reads the matching file if present. See docs/CONFIG.md.
Legacy four-GPU experiments moved to scripts/legacy/serve.sh.
EOF
}

print_only=0
wait_ready=0
init_env=0
recipe=""
for arg in "$@"; do
  case "$arg" in
    tp2|tp3)
      [[ -z "$recipe" ]] || { echo "choose one recipe: tp2 or tp3" >&2; exit 2; }
      recipe=$arg ;;
    --print) print_only=1 ;;
    --wait) wait_ready=1 ;;
    --init-env) init_env=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; usage >&2; exit 2 ;;
  esac
done

scripts=$(dirname -- "${BASH_SOURCE[0]}")
if [[ -z $recipe && ${0##*/} != serve-hybrid.sh ]]; then
  usage >&2; exit 2
fi
if (( init_env )); then
  [[ -n $recipe && $# == 2 ]] || { usage >&2; exit 2; }
  exec python3 "$scripts/serve_config.py" init-env "$recipe"
fi
if [[ $recipe == tp3 ]]; then
  cfg="$(python3 "$scripts/serve_config.py" tp3 "$@")" || exit $?
else
  cfg="$(python3 "$scripts/serve_config.py" shell)" || exit $?
fi
declare SNAPSHOT SERVED_MODEL_NAME KT_NUM_GPU_EXPERTS KT_EXPERT_MAP KT_CPUINFER KT_MAX_DEFERRED DSPARK DSPARK_K DSPARK_SPS_TABLE NGRAM NGRAM_DRAFT_TOKENS NGRAM_BREADTH \
  MEM_FRACTION_STATIC CHUNKED_PREFILL_SIZE CONTEXT_LENGTH MAX_RUNNING_REQUESTS CUDA_GRAPH_MAX_BS \
  CUDA_GRAPH_BS MAX_TOTAL_TOKENS EXTRA_SERVER_ARGS EXTRA_DOCKER_ENV EXTRA_DOCKER_ARGS DRY_RUN \
  CONTAINER_NAME BIND_ADDRESS API_KEY_FILE PORT HF_MODEL_DIR OVERLAY_DIR KERNEL_CACHE_DIR IMAGE MANIFEST_DIR HOST_THREAD_CPUS \
  TP_GPU_IDS ENGRAM_PACKED_DIR SERIAL_SHARD_LOAD RESOLVED_LINE CONTAINER_ENV DIAG_ENV TP3_DIR TP3_MTP ENGRAM_STORAGE ENGRAM_CACHE_SIZE
declare -a SHARED_BLOBS
eval "$cfg"

# Preserve the implicit TP2 log and command byte for byte for existing automation.
if [[ $recipe == tp2 ]]; then
  RESOLVED_LINE+=" engine=sglang snapshot=$SNAPSHOT endpoint=http://$BIND_ADDRESS:$PORT model=$SERVED_MODEL_NAME"
fi
recipe=${recipe:-tp2}
echo "$RESOLVED_LINE"
if [[ "$DRY_RUN" == 1 ]]; then exit 0; fi

api_key_mount=()
if [[ -n "$API_KEY_FILE" ]]; then
  api_key_mount=(-v "$API_KEY_FILE:/run/secrets/api-key:ro")
fi

tp2_command() {
entrypoint=python3
entrypoint_args=()
if [[ -n "$HOST_THREAD_CPUS" ]]; then
  entrypoint=taskset
  entrypoint_args=(-c "$HOST_THREAD_CPUS" python3)
fi

snapshot_dir="/hfm/snapshots/${SNAPSHOT}"

server_args=(
  -m sglang.launch_server
  --model-path "$snapshot_dir"
  --served-model-name "$SERVED_MODEL_NAME"
  --host 0.0.0.0 --port 30000
  --tp 2
  --trust-remote-code
  --attention-backend dsv4
  --moe-runner-backend flashinfer_mxfp4
  --enable-deepseek-v4-fp4-indexer
  --kt-weight-path "$snapshot_dir"
  --kt-method MXFP4
  --kt-num-gpu-experts "$KT_NUM_GPU_EXPERTS"
  --kt-cpuinfer "$KT_CPUINFER"
  --kt-max-deferred-experts-per-token "$KT_MAX_DEFERRED"
  --kt-threadpool-count 1
  --cuda-graph-backend-decode breakable
  --mem-fraction-static "$MEM_FRACTION_STATIC"
  --chunked-prefill-size "$CHUNKED_PREFILL_SIZE"
  --context-length "$CONTEXT_LENGTH"
  --max-running-requests "$MAX_RUNNING_REQUESTS"
  --cuda-graph-max-bs-decode "$CUDA_GRAPH_MAX_BS"
  --reasoning-parser deepseek-v41
  --tool-call-parser deepseekv41
)
if [[ "$SERIAL_SHARD_LOAD" == 1 ]]; then
  server_args+=(--model-loader-extra-config '{"enable_multithread_load":false}')
fi
expert_map_mount=()
if [[ -n "$KT_EXPERT_MAP" ]]; then
  server_args+=(--kt-expert-map /expert-map.json)
  expert_map_mount=(-v "${KT_EXPERT_MAP}:/expert-map.json:ro")
fi
kernel_cache_mount=()
if [[ -n "$KERNEL_CACHE_DIR" ]]; then
  kernel_cache_mount=(-v "${KERNEL_CACHE_DIR}:/root/.cache/sglang")
fi
if [[ "$DSPARK" == "1" ]]; then
  server_args+=(--speculative-algorithm DSPARK --speculative-dspark-block-size "$DSPARK_K")
fi
if [[ -n "$DSPARK_SPS_TABLE" ]]; then
  server_args+=(--speculative-dspark-sps-table-path /tmp/compact.json)
fi
if [[ "$NGRAM" == "1" ]]; then
  server_args+=(--speculative-algorithm NGRAM --speculative-num-draft-tokens "$NGRAM_DRAFT_TOKENS"
                --speculative-ngram-max-bfs-breadth "$NGRAM_BREADTH")
fi
if [[ -n "$CUDA_GRAPH_BS" ]]; then
  # shellcheck disable=SC2206  # intentional word splitting of the batch-size list
  server_args+=(--cuda-graph-bs-decode $CUDA_GRAPH_BS)
fi
if [[ -n "$MAX_TOTAL_TOKENS" ]]; then
  server_args+=(--max-total-tokens "$MAX_TOTAL_TOKENS")
fi

# shellcheck disable=SC2206  # intentional word splitting of the override string
server_args+=($EXTRA_SERVER_ARGS)

container_env_flags=()
for kv in $CONTAINER_ENV; do
  container_env_flags+=(-e "$kv")
done
extra_env_flags=()
for kv in $DIAG_ENV $EXTRA_DOCKER_ENV; do
  extra_env_flags+=(-e "$kv")
done
# shellcheck disable=SC2206  # intentional word splitting of the override string
extra_docker_args=($EXTRA_DOCKER_ARGS)
blob_mounts=()
for blob in "${SHARED_BLOBS[@]}"; do
  blob_mounts+=(-v "$blob")
done
if [[ -n "$ENGRAM_PACKED_DIR" ]]; then
  blob_mounts+=(-v "$ENGRAM_PACKED_DIR:/engram-packed:ro")
fi
if [[ -n "$DSPARK_SPS_TABLE" ]]; then
  blob_mounts+=(-v "$DSPARK_SPS_TABLE:/tmp/compact.json:ro")
fi

docker_cmd=(
  docker run -d --init --name "$CONTAINER_NAME" --pull never
  --gpus "\"device=${TP_GPU_IDS}\""
  --ipc=host --shm-size 32g
  --ulimit memlock=-1 --ulimit stack=67108864
  --security-opt label=disable
  --entrypoint "$entrypoint"
  -p "${BIND_ADDRESS}:${PORT}:30000"
  -v "${HF_MODEL_DIR}:/hfm:ro"
  "${blob_mounts[@]}"
  -v "${OVERLAY_DIR}/python/sglang:/sgl-workspace/sglang/python/sglang:ro"
  "${expert_map_mount[@]}"
  "${kernel_cache_mount[@]}"
  "${api_key_mount[@]}"
  "${container_env_flags[@]}"
  "${extra_env_flags[@]}"
  "${extra_docker_args[@]}"
  "$IMAGE"
  "${entrypoint_args[@]}"
  "${server_args[@]}"
)
}

if [[ $recipe == tp3 ]]; then
  auth=()
  if [[ -n "$API_KEY_FILE" ]]; then auth=(--api-key-file /run/secrets/api-key); fi
  mtp=()
  if [[ $TP3_MTP == adaptive ]]; then mtp=(--mtp-draft-tokens 5 --mtp-adaptive-verification); fi
  docker_cmd=(
    docker run -d --init --name "$CONTAINER_NAME" --pull never --network host
    --gpus "\"device=${TP_GPU_IDS}\"" --user "$(id -u):$(id -g)" --cap-drop ALL
    --security-opt no-new-privileges --security-opt "seccomp=$TP3_DIR/seccomp.json"
    --shm-size=8g --memory=218g --memory-swap=218g --ulimit memlock=-1:-1
    -e HOME=/tmp -e 'NVIDIA_DRIVER_CAPABILITIES=compute,utility' -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e "CUDA_VISIBLE_DEVICES=$TP_GPU_IDS"
    -v "$TP3_DIR/flare:/usr/local/bin/flare:ro" -v "$TP3_DIR/approved.toml:/approved.toml:ro"
    -v "$TP3_DIR/model:/model:ro" "${api_key_mount[@]}"
    --entrypoint /usr/local/bin/flare "$IMAGE" run --trust-store /approved.toml --offline --verify-weights
    --host "$BIND_ADDRESS" --port "$PORT" --no-advertise "${auth[@]}" --gpus "$TP_GPU_IDS" --bypass-performance-check
    --served-model-name "$SERVED_MODEL_NAME" --max-concurrency "$MAX_RUNNING_REQUESTS"
    --kv-cache-limit "$MAX_TOTAL_TOKENS" --kv-cache-extend off --embedding-table-storage "$ENGRAM_STORAGE"
    --embedding-table-cache-size "$ENGRAM_CACHE_SIZE" "${mtp[@]}" /model/model.safetensors
  )
else
  tp2_command
fi

if [[ $print_only -eq 1 ]]; then
  printf '%q' "${docker_cmd[0]}"
  printf ' %q' "${docker_cmd[@]:1}"
  echo
  exit 0
fi

if [[ $recipe == tp2 ]]; then
  for path in "$HF_MODEL_DIR/snapshots/$SNAPSHOT" "$OVERLAY_DIR/python/sglang"; do
    [[ -d "$path" ]] || { echo "FAIL missing $path"; exit 1; }
  done
  if [[ -n "$KT_EXPERT_MAP" && ! -f "$KT_EXPERT_MAP" ]]; then
    echo "FAIL KT_EXPERT_MAP=$KT_EXPERT_MAP is not a file"; exit 1
  fi
  # Docker would create a missing mount source as root.
  if [[ -n "$KERNEL_CACHE_DIR" ]]; then
    mkdir -p -- "$KERNEL_CACHE_DIR" || { echo "FAIL cannot create KERNEL_CACHE_DIR=$KERNEL_CACHE_DIR"; exit 1; }
  fi
fi
state="$(docker inspect -f '{{.State.Status}}' "$CONTAINER_NAME" 2>/dev/null || true)"
case "$state" in
  "") ;;
  running|restarting|paused)
    echo "FAIL container $CONTAINER_NAME is $state; stop the current recipe with scripts/stop.sh tp2 or tp3 first"; exit 1 ;;
  *)
    echo "removing exited container $CONTAINER_NAME ($state)"
    docker rm -f "$CONTAINER_NAME" >/dev/null || docker rm -f "$CONTAINER_NAME" >/dev/null ;;
esac
# nvidia-smi can return success with a missing card.
cards="$(nvidia-smi -i "$TP_GPU_IDS" --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits)"
if [[ $(cut -d, -f1 <<<"$cards" | paste -sd, -) != "$TP_GPU_IDS" ]]; then
  echo "FAIL cannot find all GPUs in TP_GPU_IDS=$TP_GPU_IDS" >&2; exit 1
fi
busy="$(awk -F', *' '$2 > 1024 { printf "GPU%s=%sMiB ", $1, $2 }' <<<"$cards")"
if [[ -n "$busy" ]]; then
  echo "FAIL GPU memory in use: ${busy}check nvidia-smi before switching recipes"; exit 1
fi
if [[ $recipe == tp3 && $TP3_MTP == adaptive ]]; then
  # Measured free-memory drop on all three cards: evidence/e64/README.md.
  awk -F', *' '$3+0 < 96955 { print "FAIL adaptive MTP-5 needs 96955 MiB free; GPU" $1 " has " $3 " MiB"; exit 1 }' <<<"$cards"
fi
if command -v ss >/dev/null 2>&1; then
  port_busy=$(ss -ltn "( sport = :${PORT} )" | grep -c LISTEN || true)
else
  port_busy=$(python3 -c 'import socket, sys
host = sys.argv[1].strip("[]")
s = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try: s.bind((host, int(sys.argv[2]))); print(0)
except OSError: print(1)' "$BIND_ADDRESS" "$PORT")
fi
if [[ "$port_busy" != 0 ]]; then
  echo "FAIL port ${PORT} is in use (GLM or V4-Flash still up?)"; exit 1
fi

cid=$("${docker_cmd[@]}")
echo "$cid"
# A concurrent restart can reuse the name. On failure remove only our own instance.
trap 'docker rm -f "$cid" >/dev/null' EXIT
if ! manifest="$(python3 "$scripts/evidence_manifest.py" write --recipe "$recipe" --container "$CONTAINER_NAME" --out-dir "$MANIFEST_DIR")"; then
  echo "FAIL evidence manifest not written; stopping $CONTAINER_NAME"; exit 1
fi
echo "manifest $manifest"
echo "started $CONTAINER_NAME; follow startup with: docker logs -f $CONTAINER_NAME"
if (( wait_ready )); then
  API_KEY='' API_KEY_FILE="$API_KEY_FILE" python3 "$scripts/wait-ready.py" --recipe "$recipe" --strict --container "$cid" --interval 1
  [[ $(docker inspect -f '{{.State.Running}}' "$cid") == true ]] || { echo "FAIL $CONTAINER_NAME exited during startup" >&2; exit 1; }
else
  probe_env=""
  if [[ $recipe == tp3 ]]; then probe_env="TP3_MTP=$TP3_MTP "; fi
  echo "then (same environment): ${probe_env}scripts/wait-ready.py --recipe $recipe --strict --container $cid"
fi
trap - EXIT
