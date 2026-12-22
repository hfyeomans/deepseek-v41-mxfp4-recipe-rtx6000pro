#!/usr/bin/env bash
# Launch Flash-1214 on two cards (SGLang + KT, default) or three (Hyperflare).
# Choose at startup. Stop the previous container first; never switch it in place.
#
#   scripts/serve-hybrid.sh [tp2|tp3] --wait    # launch and check a streamed answer
#   scripts/serve-hybrid.sh [tp2|tp3] --print   # preview only
#   scripts/stop.sh                    # stop (removes the hybrid or the legacy container, whichever is up)
#
# Configuration comes from the environment and config/profiles/<PROFILE>.env only; the repo
# `.env` file belongs to the legacy serve.sh chain and is never read here (docs/CONFIG.md).
set -euo pipefail

print_only=0
wait_ready=0
recipe=""
for arg in "$@"; do
  case "$arg" in
    tp2|tp3)
      [[ -z "$recipe" ]] || { echo "choose one recipe: tp2 or tp3" >&2; exit 2; }
      recipe=$arg ;;
    --print) print_only=1 ;;
    --wait) wait_ready=1 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

# Every knob (type, default, evidence, where it goes) is declared once in
# scripts/serve_config.py (T3.19e). It validates the environment, refuses the
# combinations the evidence condemned (T3.16b / E34d / T3.29; each refusal names its
# override), rejects unknown KT_* / DSPARK* / NGRAM* variables and removed knobs, and emits the
# resolved values this script evals. `python3 scripts/serve_config.py markdown` prints
# the knob table (docs/CONFIG.md). PROFILE=<name> (default `qualified`) loads
# config/profiles/<name>.env under the environment (T3.24a): registry default < profile
# < environment; the resolved line and the manifest name the profile and every env override.
# Unsafe knobs (ALLOW_UNTESTED_FIT, KT_ALLOW_UNSAFE_DEFERRAL, ALLOW_UNKNOWN_KNOBS), EXTRA_* and
# diagnostics are refused under every profile but PROFILE=developer (T3.24b).
scripts=$(dirname -- "${BASH_SOURCE[0]}")
if [[ $recipe == tp3 ]]; then
  cfg="$(python3 "$scripts/serve_config.py" tp3 "$@")" || exit $?
else
  cfg="$(python3 "$scripts/serve_config.py" shell)" || exit $?
fi
# Assigned by the eval (listed for shellcheck): the knobs this script reads directly plus
# RESOLVED_LINE, CONTAINER_ENV (fixed + forwarded -e pairs) and DIAG_ENV (set-only diagnostics).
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

# Mount only the bearer file. Its contents never go on either server's command line.
api_key_mount=()
if [[ -n "$API_KEY_FILE" ]]; then
  api_key_mount=(-v "$(realpath -- "$API_KEY_FILE"):/run/secrets/api-key:ro")
fi

tp2_command() {
# T3.52: with HOST_THREAD_CPUS set the whole server process tree (both TP ranks, tokenizer, HTTP)
# starts under `taskset -c <list>`; kt-kernel re-pins its workers to the physical cores itself, so
# only the floating host threads move off them (E44: C4 106 / 123 -> 125, no slow mode).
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
# Expert placement map (T3.8b): mounted read-only, named to the overlay's kt_remap.py.
expert_map_mount=()
if [[ -n "$KT_EXPERT_MAP" ]]; then
  server_args+=(--kt-expert-map /expert-map.json)
  expert_map_mount=(-v "${KT_EXPERT_MAP}:/expert-map.json:ro")
fi
# Kernel caches (T3.47 / E40): /root/.cache/sglang holds the Triton, DeepGEMM, FlashInfer-autotune and
# CUDA JIT caches. Ephemeral before 2026-10-11, so every serve paid the first prefill's Triton
# compiles (14 s for `_hc_mix_reduce_sinkhorn_kernel` alone) on the first user request.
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

# Container env from the registry (fixed Engram/indexer values, forwarded knobs), then
# diagnostics the caller set (KT_TIMELINE*, SGLANG_BCG_DEBUG_*, ...), then EXTRA_DOCKER_ENV.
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

# --init: a PID-1 reaper, so a killed server never leaves a zombie that makes the first
# `docker rm -f` fail ("PID ... is zombie and can not be killed", seen twice 2026-10-11; R22).
docker_cmd=(
  docker run -d --init --name "$CONTAINER_NAME"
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
  # EXTRA_SERVER_ARGS may still carry a literal --api-key; keep it out of the printed line.
  printf '%q ' "${docker_cmd[@]}" | sed 's/--api-key [^ ]*/--api-key <redacted>/; s/ $//'; echo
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
# A same-name container that is still running is a conflict; one that has exited (reboot, OOM,
# a killed serve) is debris and is removed here so a relaunch does not need a manual `docker rm`
# (R22: blocked a relaunch twice on 2026-10-11).
state="$(docker inspect -f '{{.State.Status}}' "$CONTAINER_NAME" 2>/dev/null || true)"
case "$state" in
  "") ;;
  running|restarting|paused)
    echo "FAIL container $CONTAINER_NAME is $state; scripts/stop.sh first"; exit 1 ;;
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
  echo "FAIL GPU memory in use: ${busy}(another serve up? scripts/stop.sh, then nvidia-smi)"; exit 1
fi
if [[ $recipe == tp3 && $TP3_MTP == adaptive ]]; then
  # Measured free-memory drop on all three cards: evidence/e64/README.md.
  awk -F', *' '$3+0 < 96955 { print "FAIL adaptive MTP-5 needs 96955 MiB free; GPU" $1 " has " $3 " MiB"; exit 1 }' <<<"$cards"
fi
# Port preflight: ss when present, else a bind probe (R22: a missing ss used to skip the check).
if command -v ss >/dev/null 2>&1; then
  port_busy=$(ss -ltn "( sport = :${PORT} )" | grep -c LISTEN || true)
else
  port_busy=$(python3 -c 'import socket, sys
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try: s.bind((sys.argv[1], int(sys.argv[2]))); print(0)
except OSError: print(1)' "$BIND_ADDRESS" "$PORT")
fi
if [[ "$port_busy" != 0 ]]; then
  echo "FAIL port ${PORT} is in use (GLM or V4-Flash still up?)"; exit 1
fi

cid=$("${docker_cmd[@]}")
echo "$cid"
# A concurrent restart can reuse the name. On failure remove only our own instance.
trap 'docker rm -f "$cid" >/dev/null' EXIT
# Evidence manifest (T3.19f): what served, on what, in what box state, with a content hash the
# evidence scripts stamp into every JSON they write. A serve without one cannot produce evidence,
# so a write failure stops the container rather than leaving an unrecorded server up.
if ! manifest="$(python3 "$scripts/evidence_manifest.py" write --recipe "$recipe" --container "$CONTAINER_NAME" --out-dir "$MANIFEST_DIR")"; then
  echo "FAIL evidence manifest not written; stopping $CONTAINER_NAME"; exit 1
fi
echo "manifest $manifest"
echo "started $CONTAINER_NAME; follow startup with: docker logs -f $CONTAINER_NAME"
if (( wait_ready )); then
  API_KEY='' API_KEY_FILE="$API_KEY_FILE" python3 "$scripts/wait-ready.py" --recipe "$recipe" --strict --container "$cid" --interval 1
  [[ $(docker inspect -f '{{.State.Running}}' "$cid") == true ]] || { echo "FAIL $CONTAINER_NAME exited during startup" >&2; exit 1; }
elif [[ $recipe == tp3 ]]; then
  echo "then: TP3_MTP=$TP3_MTP scripts/wait-ready.py --recipe tp3 --strict --container $cid"
else
  probe_host="$BIND_ADDRESS"; [[ "$probe_host" == "0.0.0.0" || "$probe_host" == "::" ]] && probe_host=127.0.0.1
  echo "then: scripts/wait-ready.py --url http://${probe_host}:${PORT} --container ${CONTAINER_NAME} && scripts/verify.py --url http://${probe_host}:${PORT} --model ${SERVED_MODEL_NAME}"
fi
trap - EXIT
