# Launcher configuration registry

## Switch between two and three GPUs

**Use `scripts/serve.sh tp2 --wait` or `scripts/serve.sh tp3 --wait`.** The recipe selects the engine. Both default to `http://127.0.0.1:8000/v1` and `dsv41-flash-hybrid`. Match `PORT`, `SERVED_MODEL_NAME` and `API_KEY_FILE` across recipes to keep the same client settings.

**Set [reasoning effort](TROUBLESHOOTING.md#thinking-mode-surprises) explicitly when switching.** Omitting it means off on TP2 and 75 on TP3. Send `none` for off on either. For effort 50 use `high` on TP2 and `low` on TP3.

| Recipe | Engine and devices | Capacity | `--wait` |
|---|---|---|---|
| `tp2` | SGLang + KT, GPUs 0 and 1 plus CPU experts | 262,144 tokens × 4 at the default settings | Check the model, release shard pages and prime one long prompt. |
| `tp3` | Patched Hyperflare, GPUs 0, 1 and 2, all routed experts resident | 262,144 × 4 or up to 1,048,576 for one request, sharing 1,114,112 GPU cache tokens | Verify the signed core and weights, then require a short, correct streamed answer. No long prime. |

Preview the next launch first. Before installation TP3 shows a placeholder image. Finish active requests before stopping: a switch removes the old container and its conversation cache. Use the running recipe’s settings to stop it, especially if you changed `CONTAINER_NAME`.

```bash
# TP2 → TP3 after installing both
scripts/serve.sh tp3 --print
scripts/stop.sh tp2
scripts/serve.sh tp3 --wait
scripts/evidence_manifest.py show --recipe tp3

# TP3 → TP2
scripts/serve.sh tp2 --print
scripts/stop.sh tp3
scripts/serve.sh tp2 --wait
```

### Save local settings

**Edit the private file at the repository root.** The files in [`config/profiles/`](../config/profiles/) ship with the recipe. The launcher reads them even if you never create a private file.

| Create once if needed | Private file | Shipped default | Optional setting |
|---|---|---|---|
| `scripts/serve.sh tp2 --init-env` | `.env.tp2` | [`qualified.env`](../config/profiles/qualified.env) | [`PROFILE=adaptive`](#choose-a-tp2-profile) |
| `scripts/serve.sh tp3 --init-env` | `.env.tp3` | [`tp3.env`](../config/profiles/tp3.env) | [`TP3_MTP=adaptive`](#choose-a-tp3-build) requires a separate export |

`--init-env` creates a commented template (mode `0600`, ignored by Git). It never overwrites your file or starts Docker. Uncomment only the settings you need, one `NAME=value` per line. Use absolute paths or `{repo}` for this checkout. No shell commands or `$HOME` expansion. Comment out a line to inherit future defaults.

**Shell overrides win**, followed by the selected local file, the [shipped profile](../config/profiles/) and the [registry](../scripts/serve_config.py). For example, `PORT=8100 scripts/serve.sh tp3 --print` previews one change without editing `.env.tp3`. Keep TP2 variables out of the shell when switching to TP3. Changes take effect on restart.

`serve.sh` runs `serve_config.py` internally. Don’t source any files. `serve-hybrid.sh` remains a compatibility name for older commands, including implicit TP2. The old four-card and E5 scripts, `load-env.sh` and `example.env` moved to [scripts/legacy/](../scripts/legacy/). Only that launcher reads `.env`.

### Authentication and trust

Loopback is reachable by other local users. TP2 listens on `0.0.0.0:30000` inside Docker. `BIND_ADDRESS` controls the published port, not access from peers on the bridge. Use a key on shared hosts. Keep remote traffic behind HTTPS.

```bash
unset API_KEY
export API_KEY_FILE="$HOME/.config/dsv41/api-key"
mkdir -p "$(dirname "$API_KEY_FILE")"
(umask 077; set -C; openssl rand -hex 32 > "$API_KEY_FILE")  # first use only
```

Both recipes mount the file read-only. The launching user must own it, with no group or other access (`chmod 0600`). Keep one token on one line. Save only the **path** in `.env.tp2` or `.env.tp3`. `--wait` uses that file automatically. For standalone clients, benchmarks and probes with an explicit `--url`, export `API_KEY_FILE` separately. A nonempty `API_KEY` overrides the file for clients only.

Use [overlay 0069](../patches/sglang/README.md#apply) and rotate keys used with older TP2 builds: startup logs could expose them. The [switch test](../evidence/e71/README.md#switching-recipes) checks log hygiene and unauthenticated rejection.

| Recipe | What you must trust |
|---|---|
| TP2 | Local image, overlay, checkpoint code and writable kernel cache. The container runs as root with host IPC, default capabilities, `label=disable` and `--trust-remote-code`. |
| TP3 | Local `flare`, runtime image, publisher approvals and seccomp policy. The installer records your inputs, not a repository allowlist. Keep the install and its parents under your control. The launcher checks ownership and rejects group or other write access to `TP3_DIR` and `install.json`. |

### Install a local TP3 export once

TP2 needs none of these files. TP3 needs a trusted, **patched** `flare` executable, its local runtime image, the matching [signed Flash-1214 export](../evidence/e71/README.md#build-the-target-only-export), its existing publisher trust store and Hyperflare's `io_uring` seccomp file. An unmodified community export does not have the required sampling contract. The installer does not download, sign or approve anything.

```bash
scripts/tp3.py --core "$CORE_DIR/model.safetensors" --flare "$FLARE" \
  --trust-store "$TRUST_STORE" --image "$RUNTIME_IMAGE" \
  --seccomp "$HYPERFLARE/selene-manager/deploy/seccomp-io-uring.json"
```

The installer hard-links the read-only core and companions into `~/.cache/dsv41-recipe/tp3`. If the export lives on another filesystem, set `TP3_DIR` to an unused absolute path **on that filesystem**, both for installation and launch. Never edit a linked export in place. Use another directory for a different build. The receipt records the image ID, core ID and file hashes. A compatible shape and signature do not prove a different build passed [the same tests](../evidence/e71/README.md).

The [TP3 profile](../config/profiles/tp3.env) lets you set `TP3_MTP`, `TP3_DIR`, `PORT`, `CONTAINER_NAME`, `SERVED_MODEL_NAME`, `API_KEY_FILE`, `MANIFEST_DIR` and `BIOS_SLOT`. The installer and launcher use the same profile. GPUs `0,1,2`, loopback `127.0.0.1`, four slots, the token limits above, a 218 GiB container limit, 112 GiB hybrid Engram and 3,840-token chunks stay fixed. TP3 rejects TP2 settings such as `PROFILE`, `KT_*` or `DSPARK`.

Both TP3 builds default to temperature 1. Omit sampler overrides such as `top_p: 0.9` or `top_k: 1`: unsupported values return HTTP 400. Send `reasoning_effort: "none"` to disable thinking.

### Choose a TP3 build

| `TP3_MTP` | Temperature | Use it for |
|---|---|---|
| `off` (default) | 0–1 | True greedy at zero, interactive work and the [qualified context ladder](../evidence/e71/README.md). No predictor loaded. |
| `adaptive` (optional) | 0.2–1 | Sustained, sampled generation. [Four coding workers](../evidence/e64/README.md) finished 34–42% more correct programs/hour with drafting enabled, but waited 93–204 ms longer for first text. |

`adaptive` needs the [separate signed DSpark export](../evidence/e64/README.md#rebuild-the-predictor-separately). Install it once alongside the target. The commands below use the default directories. If you override `TP3_DIR`, use a **different** path for each build and supply it again at launch.

```bash
TP3_MTP=adaptive scripts/tp3.py --core "$PREDICTOR_DIR/model.safetensors" --flare "$FLARE" \
  --trust-store "$TRUST_STORE" --image "$RUNTIME_IMAGE" \
  --seccomp "$HYPERFLARE/selene-manager/deploy/seccomp-io-uring.json"
TP3_MTP=adaptive scripts/serve.sh tp3 --print

# Drain any running requests before each switch.
scripts/stop.sh tp3
TP3_MTP=adaptive scripts/serve.sh tp3 --wait

# Restore the greedy-capable target.
scripts/stop.sh tp3
TP3_MTP=off scripts/serve.sh tp3 --wait
```

The adaptive install uses `~/.cache/dsv41-recipe/tp3-adaptive`. The launcher checks for at least 96,955 MiB free **on each card**. Our tightest card had only 265 MiB left while serving four full windows. Readiness probes at 0.2. Clients that send zero (including the greedy benchmarks) must use the target instead. Switching takes a restart. `PROFILE=adaptive` selects a different TP2 configuration.

## Choose a TP2 profile

On TP2, `TP_GPU_IDS` chooses the pair and `PROFILE` chooses how that pair serves requests. Neither selects the engine. `PROFILE=tp3` is invalid. The registry and profile settings below apply to TP2.

Start with **`qualified`** for shared use, long prompts or the context ladder. Try **`adaptive`** for one coding agent if finishing sooner matters more than seeing the first token quickly. `PROFILE` selects a startup configuration, not a per-request mode. Neither profile moves experts while serving or switches to TP3.

| `PROFILE` | Experts per layer, GPU / CPU | What runs | When to use it |
|---|---:|---|---|
| [`qualified`](../config/profiles/qualified.env) (default) | 219 / 165 | Ordinary decode, no drafts | Best sustained four-stream throughput and 16K/32K prefill in both [E61f comparisons](../evidence/e61/README.md#e61f-independent-coding-agents-at-262k--4). |
| [`adaptive`](../config/profiles/adaptive.env) | 204 / 180 | Built-in DSpark proposes five tokens. [The verifier chooses how many to check per stream](ADAPTIVE.md#how-much-should-each-stream-verify). | Optional, 1214 at 262K × 4 only. Delivered 680 vs 521 correct programs/hour solo with packed Engram. Slower sustained four-stream decode. |
| [`developer`](../config/profiles/developer.env) | 219 / 165 initially | Same starting values as `qualified`, with diagnostics and explicit guard bypasses available | Isolated experiments. Selecting it alone turns on no probes or bypasses. |

**Choose the reader separately.** Both profiles read the original checkpoint unless you set `ENGRAM_PACKED_DIR`. All six E61f launches used [packed Engram](#packed-engram-on-flash-1214). Keep the reader fixed when comparing profiles. The [qualified headline](BENCHMARKS.md#flash-1214-on-two-gpus) uses the original reader.

### Preview, switch and verify

`DRY_RUN=1` prints the resolved settings. `--print` also shows the complete Docker command. Switch a running TP2 server after its requests finish:

```bash
PROFILE=adaptive scripts/serve.sh tp2 --print
scripts/stop.sh tp2
PROFILE=adaptive scripts/serve.sh tp2 --wait
```

With systemd, change `Environment=PROFILE=...` in the [unit drop-in](../systemd/dsv41-flash.service.in) and restart the service instead. The unit uses `--wait` once. It refuses a conflicting serve rather than stopping it on startup.

The HTTP port can open before `--wait` finishes. A failed readiness check removes only the container this launch created. For background startup, omit `--wait` and run the printed `wait-ready.py` check with the same environment. It checks the existing container.

**What is running now?** A preview describes the next launch. To check the current server, match the container name and ID in the last launch record to a running container, then read `profile=`, `overrides=[...]` and the resolved values. If the IDs differ, the record describes a different server.

```bash
python3 scripts/evidence_manifest.py show
docker ps --format '{{.Names}} {{.ID}}'
```

### Adaptive TP2 and rollback

Install the [current overlay](../patches/sglang/README.md#apply) for both profiles. `adaptive` needs patches 0065 and 0066. Patch 0067 releases each layer's file handles without a full Python heap scan. No image rebuild or extra model download is needed.

For `adaptive`, expect `profile=adaptive`, `dspark=1`, `dspark_k=5` and `verify=compact`. The server log should show `DSpark ragged-verify scheduler enabled (mode=compact` and `sps_table=/tmp/compact.json`. The launcher mounts the [cost table](../evidence/e61/compact.json) read-only.

To roll back, stop TP2, clear experimental overrides in the shell and `.env.tp2`, then run `PROFILE=qualified scripts/serve.sh tp2 --wait`. Expect `profile=qualified`, `gpu=219 cpu=165` and `dspark=0`. **`dspark_k=5` alone does not enable drafts.** Switch profiles rather than toggling `DSPARK`: the map, count, draft flag and table must change together.

### Settings you can change

Settings below apply at the next start unless marked per request. A successful preview checks configuration, not capacity or performance. For a complete list of types, defaults and constraints, see the [registry table](#all-launcher-settings).

| Goal | Setting | Limits and verification |
|---|---|---|
| Four agents or one long session | `CONTEXT_LENGTH`, `MAX_RUNNING_REQUESTS`, `MEM_FRACTION_STATIC` | Use the combinations below. Input and output share each slot. Leave `MAX_TOTAL_TOKENS` unset to size the pool automatically. |
| Choose two cards | `TP_GPU_IDS=0,1` | Use two distinct, ascending host indices. `0,2` selects a different pair, not three GPUs. Recheck bandwidth and fit on a new pair. |
| Faster startup on local NVMe | `SERIAL_SHARD_LOAD=1` (default) | [E72a](../evidence/e72/README.md) saved 59–75 s on TP2 with packed Engram. Tensor copies still run in parallel. Set `SERIAL_SHARD_LOAD=0` to restore SGLang's buffered reader or supply your own `--model-loader-extra-config`. |
| Faster cold prompts | [`ENGRAM_PACKED_DIR`](#packed-engram-on-flash-1214) | Optional on either 1214 profile. Build once on NVMe. Unset to read the checkpoint. Both fetch one chunk ahead. |
| Point to local files | `HF_MODEL_DIR`, `OVERLAY_DIR`, `KERNEL_CACHE_DIR` | Use the Hub repo directory, overlay checkout root and persistent kernel cache respectively. Keep `SNAPSHOT` paired with the [checkpoint](#using-a-cached-checkpoint). |
| Change the endpoint | `PORT=8000`, `BIND_ADDRESS=127.0.0.1`, `API_KEY_FILE`, `SERVED_MODEL_NAME` | Keep loopback for local use. For network access provide a key file. Update clients to match. |
| Control thinking | Per request: `reasoning_effort`; server fallback: `REASONING_EFFORT=high` | Thinking is off unless requested. Known request tiers override the fallback. This is independent of DSpark. |
| Tune CPU workers | `KT_CPUINFER=16`, `HOST_THREAD_CPUS=auto`, `KT_MAX_DEFERRED=4` | Both profiles use one worker per physical core on the 9955WX. Changing deferral can change answers. |
| Tune prefill | `CHUNKED_PREFILL_SIZE=8192`, `KT_GPU_PREFILL_MIN_TOKENS=1024` | The chunk caps work per pass. The cutoff decides whether the GPUs also run the host experts in that pass. Treat changes as experiments. |

For example, a fresh 9,215-token prompt alone takes two passes. The GPUs stream the host experts for the first 8,192 tokens. The last 1,023 fall just below the cutoff, so the CPU handles those experts. [Lowering the cutoff to 896](../evidence/e60/README.md#which-pacing-decisions-deserve-another-test) changes only the second pass in this example. It doesn't change how many experts stay on each device.

**Context ladder** for `qualified`. Prefix `scripts/serve.sh tp2 --wait` with the overrides in one row, or put them on separate lines in `.env.tp2`. On `adaptive`, keep the default 262K × 4 allocation, chunk, memory fraction, token pool and graph sizes even for a single agent.

| Per-request limit × slots | Overrides from the default |
|---|---|
| 65,536 × 4 | `CONTEXT_LENGTH=65536` |
| 262,144 × 4 | None |
| 524,288 × 1 | `CONTEXT_LENGTH=524288 MAX_RUNNING_REQUESTS=1 MEM_FRACTION_STATIC=0.962` |
| 1,048,576 × 1 | `CONTEXT_LENGTH=1048576 MAX_RUNNING_REQUESTS=1 MEM_FRACTION_STATIC=0.962` |

## Configuration rules

The launcher checks the [combined settings](#save-local-settings) before starting Docker. It rejects unknown or duplicate file keys, invalid types, removed settings and known unsafe combinations. On TP2 an empty `MAX_TOTAL_TOKENS` or `CUDA_GRAPH_BS` delegates sizing to SGLang.

Only the shell can select `PROFILE=developer` or a custom TP2 profile path. `developer` permits diagnostic variables, `EXTRA_*` arguments and explicit guard overrides. Setting `ALLOW_UNKNOWN_KNOBS=1` there disables the unknown-name check. Keep these out of measured defaults. A preview cannot prove the settings fit.

## Using a cached checkpoint

The launcher expects [1214](../evidence/e51/README.md) at
`$HOME/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214`, revision
`8108c1f477ea07125394e8be834696f6f9b13cfe`. For the same revision in a different cache, set
`HF_MODEL_DIR` to the Hub repository directory, not its `snapshots` subdirectory.

To roll back to 1017, stop the current server and clear any 1214 overrides in `.env.tp2`.
Export the matching path and revision so readiness releases the correct shards. The last
two variables select the 1017 references for `release-smoke.sh`.

```bash
unset PROFILE ENGRAM_PACKED_DIR
export HF_MODEL_DIR=/models_engrams/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017
export SNAPSHOT=1bae0e1088993b9b82de08f59de5be5a34e42170
export BASELINE_CORPUS="$PWD/evidence/t1017/nll/baseline"
export IDENTITY_CORPUS="$BASELINE_CORPUS"
scripts/serve.sh tp2 --wait
```

The launcher mounts the repository read-only at `/hfm`. For Hub caches that link outside the
repository into `hub/blobs/xx/<hash>`, it also mounts the selected revision's shared files
read-only at `/blobs/xx/<hash>`. It never needs the whole Hub cache. A missing shared file
fails the launch. To return to 1214, stop the server, run
`unset HF_MODEL_DIR SNAPSHOT BASELINE_CORPUS IDENTITY_CORPUS` and launch again.

## Packed Engram on Flash-1214

For frequent cold code prompts at 262K × 4, [packing each row with its scale](../evidence/e55/repeat/README.md) saved 9–12% to first token. Warm edits alone saved about 1%. Leave `ENGRAM_PACKED_DIR` unset if space is tight or your workload spends most of its time generating tokens.

Reserve **195.32 GiB extra** on local NVMe. Keep the original checkpoint. Use overlay patch 0064 or later with the same image. Build once with the server stopped (333 s here). For a nonstandard Hub cache, append `--snapshot "$HF_MODEL_DIR/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe"` to the build or verify command.

```bash
python3 scripts/packed_engram.py build "$HOME/.cache/dsv41-recipe/engram-1214-v1"
```

For each launch, use the same environment for the server, readiness and benchmarks:

```bash
export ENGRAM_PACKED_DIR="$HOME/.cache/dsv41-recipe/engram-1214-v1"
scripts/serve.sh tp2 --wait
```

The builder checks both source hashes and reads back both outputs before publishing the directory. Launch checks the layout and local file identities without hashing hundreds of GiB again. To audit all bytes, run `python3 scripts/packed_engram.py verify "$ENGRAM_PACKED_DIR"`. A missing or stale cache stops launch. Build into a new directory or clear `ENGRAM_PACKED_DIR` in both shell and `.env.tp2`, then restart to read the original files.

## Custom TP2 profiles and cache experiments

Use [`.env.tp2`](#save-local-settings) for everyday overrides. For a separate experiment, copy [`qualified.env`](../config/profiles/qualified.env) outside the checkout and preview with `PROFILE="$HOME/my-tp2.env" scripts/serve.sh tp2 --print`. The copy replaces the shipped profile, so `.env.tp2` settings still override it. A file named `developer.env` has developer privileges. Recheck custom copies after upgrades: `overrides=[]` compares against the selected file, not the shipped defaults.

For cache experiments, `wait-ready.py --keep-shard-cache` keeps the 46 ordinary shards cached and `--no-prime` skips the long prompt. `KERNEL_CACHE_DIR` persists compiled kernels separately. Row caching, admission prefetch and live mask logging need [experimental overlays](../evidence/e53/). Confirm hits or log records before timing.

## All launcher settings

The TP2 registry sends `server-arg` settings to SGLang, `container-env` into Docker and `diagnostic-env` only when set. `launcher` and `guard` stay on the host. Regenerate this table with `python3 scripts/serve_config.py markdown`.

<!-- generated: python3 scripts/serve_config.py markdown -->
| knob | type | default | sink | doc | evidence |
|---|---|---|---|---|---|
| `PROFILE` | str | `qualified` | launcher | Profile file to load under the environment: a name -> config/profiles/<name>.env, or a path. `qualified` = drafts off and context ladder. `adaptive` = Flash-1214 TP2 compact DSpark at 262K x 4. `developer` = qualified settings with permission for diagnostics, EXTRA_* and unsafe knobs. | config/profiles/ |
| `PROFILE_OVERRIDES` | str | `""` | launcher | Derived: names set by the local file or shell, recorded in the launch manifest. |  |
| `IMAGE` | str | `dsv41-kt:recipe` | launcher | Image built by config/Dockerfile.dsv41-kt (dev-dsv41 + pruned kt-kernel). |  |
| `TP_GPU_IDS` | str | `0,1` | launcher | Two ascending host nvidia-smi indices (e.g. 0,2). Docker exposes only this pair to TP2. Check PCI bus IDs after a hardware change. Release smoke takes the pair from the launch manifest. | evidence/e49/ |
| `CONTAINER_NAME` | str | `dsv41-kt` | launcher | Both recipes share this name by default. Stop the running recipe with `scripts/stop.sh tp2` or `scripts/stop.sh tp3`. |  |
| `SERVED_MODEL_NAME` | str | `dsv41-flash-hybrid` | server-arg | Name the OpenAI-compatible API serves. |  |
| `BIND_ADDRESS` | str | `127.0.0.1` | launcher | Host interface. Empty selects loopback. Other interfaces require `API_KEY_FILE` unless `PROFILE=developer`. |  |
| `API_KEY_FILE` | str | `""` | launcher | Path to a private file you own (`chmod 0600`) containing one bearer token. The launcher mounts it read-only. Export the path for standalone clients. See [authentication](#authentication-and-trust). |  |
| `PORT` | int | `8000` | launcher | Host port mapped to the container's 30000. |  |
| `HF_MODEL_DIR` | str | `derived` | launcher | Hub model directory under ~/.cache/huggingface/hub, mounted read-only at /hfm. Set both HF_MODEL_DIR and SNAPSHOT to use another checkpoint. |  |
| `SNAPSHOT` | str | `8108c1f477ea07125394e8be834696f6f9b13cfe` | launcher | Checkpoint snapshot under HF_MODEL_DIR/snapshots. | PROVENANCE.md, evidence/e52/ |
| `SERIAL_SHARD_LOAD` | flag | `1` | server-arg | Open checkpoint shards in sequence while keeping parallel tensor copies. Zero uses SGLang's buffered reader. | evidence/e72/ |
| `OVERLAY_DIR` | str | `derived` | launcher | SGLang overlay checkout; its python/sglang is bind-mounted over the image's. |  |
| `KERNEL_CACHE_DIR` | str | `derived` | launcher | Host path for compiled kernels and tuning results. Empty disables reuse across container restarts. | evidence/t310/ |
| `MANIFEST_DIR` | str | `derived` | launcher | Where each launch writes its evidence manifest (scripts/evidence_manifest.py); current.json is the one the evidence scripts stamp with. |  |
| `BIOS_SLOT` | str | `3` | launcher | BIOS profile the operator booted, as declared (not read from firmware): 3 = FCLK 2100 / VSOC 1.05 V / VDDG 950 mV / EXPO 6400 (BIOS guide T3-F1v, Boot 12). The manifest records it beside the HSMP-measured FCLK/MCLK so a mismatch is visible. | docs/BIOS-OPTIMIZATION-GUIDE.md |
| `KT_NUM_GPU_EXPERTS` | int | `219` | server-arg | GPU-resident routed experts per layer, selected by `KT_EXPERT_MAP`. The CPU holds the remaining 165 of 384. Adaptive uses 204 GPU and 180 CPU to fit the predictor. | evidence/t328/README.md, evidence/t36g-placement/, evidence/t36g2-placement-r2/ |
| `KT_EXPERT_MAP` | str | `derived` | server-arg | Per-layer EL8 map mounted at /expert-map.json. The loader puts the selected experts first without changing routing. Adaptive uses the 204 map; qualified uses the 219 map. Empty selects checkpoint order on the drafts-off base. | evidence/t38b/, evidence/e61/ |
| `KT_CPUINFER` | int | `16` | server-arg | CPU expert workers. One per physical core on the 9955WX. Extra workers compete with GPU launch threads. | evidence/e26-single-user/, evidence/t339/ |
| `HOST_THREAD_CPUS` | str | `auto` | launcher | CPU list for server threads. `auto` selects the expert workers’ SMT siblings (`16-31` here) and warns if none exist. Explicit lists must avoid worker CPUs. Empty leaves server threads unpinned. | evidence/t341/serve-stock/, evidence/t352/ |
| `KT_MAX_DEFERRED` | int | `4` | server-arg | Maximum low-scoring expert contributions per token added one layer late. Zero disables overlap. Five and six failed quality tests. | evidence/e21-deferral/, evidence/t315-d5/, evidence/t328/ |
| `KT_GPU_PREFILL_MIN_TOKENS` | int | `1024` | container-env | Minimum uncached rows in a prefill batch for GPU streaming. Each GPU copies weights directly from shared pinned host memory, one layer at a time. Below the cutoff, kt-kernel runs the host experts on the CPU. Set 0 to disable streaming. This does not change expert placement for decode. | evidence/t339/window2/, evidence/e60/ |
| `KT_GPU_PREFILL_LOG` | flag | `0` | container-env | Log per-chunk streamed-prefill timing. |  |
| `KT_NAN_PROBE_MIN_TOKENS` | int | `0` | diagnostic-env | Per-layer non-finite check on forwards of >= N MoE tokens (E22d/E24 diagnosis; 0 = off). Was 1 in the E24 qualification serves; a diagnostic since T3.24b now that KT_REJECT_NAN_ROWS (C10) owns rejection. | evidence/e24-nan/ |
| `DSPARK` | flag | `0` | server-arg | Enable the model's MTP draft stages (3.85 GiB per rank). Use PROFILE=adaptive for compact verification. DSPARK=1 alone selects fixed verification and does not make room for the drafts. | evidence/e23-spec-decode/, evidence/e61/ |
| `DSPARK_K` | int | `5` | server-arg | DSPARK block size; tested 1..5 (E23 R0-R3). | evidence/e23-spec-decode/ |
| `DSPARK_SPS_TABLE` | str | `""` | server-arg | Frozen TP2 cost table for compact verification. Adaptive uses evidence/e61/compact.json. Absent on qualified and developer. | evidence/e61/ |
| `NGRAM` | flag | `0` | server-arg | Draft from the request's own tokens instead of DSpark. **Avoid:** rejected drafts can leave incorrect decode state (E43). Copy tasks gained speed, but reviews and four-client runs slowed down. | evidence/e23-spec-decode/r6-ngram/, evidence/t39hb/ |
| `NGRAM_DRAFT_TOKENS` | int | `5` | server-arg | --speculative-num-draft-tokens for NGRAM (verify window incl. the root; SGLang's default is 12, which would route 12 rows of CPU experts per step; 5 matches DSpark's K=4 window). | evidence/e23-spec-decode/r6-ngram/ |
| `NGRAM_BREADTH` | int | `1` | server-arg | --speculative-ngram-max-bfs-breadth for NGRAM (1 = one chain per step; SGLang's default 10 builds a tree, more verify rows). | evidence/e23-spec-decode/r6-ngram/ |
| `MEM_FRACTION_STATIC` | float | `0.96` | server-arg | Static memory fraction. Use `0.962` above 262K for a single slot. At `0.96` the KV pool can fall short of the advertised context. | evidence/e34-indexer-memory/b-ii/512k/, evidence/t329/ |
| `CONTEXT_LENGTH` | int | `262144` | server-arg | Combined input and output tokens per request, up to 1,048,576. See [tested combinations](BENCHMARKS.md#qualified-contexts) for slot counts and memory settings. | evidence/t337/, evidence/e34-indexer-memory/, evidence/t329/README.md |
| `CHUNKED_PREFILL_SIZE` | int | `8192` | server-arg | Maximum prefill tokens per step. Larger chunks need more temporary VRAM. At 8,192 the launcher allows at most 219 GPU experts. | evidence/e34-indexer-memory/d-ii/, evidence/t328/README.md |
| `MAX_RUNNING_REQUESTS` | int | `4` | server-arg | Decode slots. 4 at the 262K default and at 64K; above 262K: 1 (T3.29; 512K / 1M x >1 never run). 262K x 4 needs the expandable lever (T3.31 idea 8; default on). | evidence/t329/README.md |
| `SGLANG_LOGPROB_CHUNK_SIZE` | int | `512` | container-env | A return_logprob request materialises chunk x 129,280-vocab fp32 logits (1.06 GB at SGLang's 2048) and a CUDA OOM there kills the server, not the request (E29). 512 is bit-identical and no slower. | evidence/t36g2-placement-r2/ |
| `MAX_TOTAL_TOKENS` | int | `derived` | server-arg | KV pool cap (T3.6g): slots x context + one 16K chunk. Left to the fraction SGLang sized the pool 15x too large (E26 A4). MAX_TOTAL_TOKENS="" lets the fraction size it again. | evidence/e26-single-user/ |
| `CUDA_GRAPH_MAX_BS` | int | `4` | server-arg | Largest captured decode batch. |  |
| `CUDA_GRAPH_BS` | list | `1 2 3 4` | server-arg | Explicit decode capture list. SGLang derives [1, 2, 4] and pads bs=3 to 4, which cost C3 22 % (E26 B1); capturing 3 costs ~nothing. Qualified by the E27 served soak. CUDA_GRAPH_BS="" falls back to the derived list. | evidence/e26-single-user/, evidence/e27-soak/ |
| `ENGRAM_PACKED_DIR` | str | `""` | launcher | Optional local Flash-1214 cache built by scripts/packed_engram.py (195.32 GiB extra). Mounted read-only at /engram-packed. Empty uses original shards; an invalid cache stops launch. | evidence/e55/storage.md |
| `ENGRAM_FILE_PREFETCH` | str | `ahead` | container-env | How the Engram rows left in the checkpoint shard are fetched (T3.20/E36): ahead = layer 14's rows advised and gathered on a worker thread from layer 1's break; sync = serial MADV_WILLNEED per distinct page in the break; pool = the E18 per-row thread pool (A/B comparator). | evidence/t320-engram-prefetch/ |
| `ENGRAM_FILE_THREADS` | int | `16` | container-env | Threads of ENGRAM_FILE_PREFETCH=pool only (E18). | evidence/e18-engram-file/ |
| `ENGRAM_CHUNK_AHEAD` | flag | `1` | container-env | With `ENGRAM_FILE_PREFETCH=ahead`, fetch both tables’ rows for the next chunk while the current chunk runs. Zero fetches only the current chunk. | evidence/t320-engram-prefetch/chunk-ahead/ |
| `ENGRAM_ADMISSION_PREFETCH` | flag | `0` | container-env | Off. Requires an experimental overlay. E55c fetched first-chunk rows at admission on a separate worker. It helped behind four active decodes but slowed every idle request. | evidence/e55/admission.md |
| `ENGRAM_ROW_CACHE_MB` | int | `0` | container-env | Off. E55b budgets MiB across both ranks and tables including tags. The older T3.48 overlay allocates per rank and rounds up. Neither ships in the default overlay. | evidence/e55/ |
| `DECODER_SWA_BOUNDED_REPLAY` | flag | `0` | server-arg | Off. The launcher refuses both variants: 128 rows lost accuracy and 2560 slowed prefill and failed on short extends. | evidence/e35-bounded-replay/, evidence/e35ii/ |
| `BOUNDED_REPLAY_TAIL` | int | `2560` | container-env | Inactive placeholder for historical manifests. Overriding the tail is refused (E53). | evidence/e35ii/ |
| `RUNTIME_EXPERT_MASK` | flag | `0` | container-env | T3.8d stage 2: with the expert-distribution recorder on (EXTRA_SERVER_ARGS --expert-distribution-recorder-mode stat, developer profile), every recorder dump feeds the PR #2093 EMA hotness tracker and logs its mask's GPU share vs the static el8 mask. Log-only - the mask never remaps anything (the weight swap is stage 3). 0 = off. | evidence/t38d/ |
| `RUNTIME_EXPERT_MASK_DIR` | str | `""` | container-env | Container path the live mask is appended to as JSONL per dump (T3.8d stage 2; empty = log only). | evidence/t38d/ |
| `EXTRA_SERVER_ARGS` | str | `""` | launcher | Appended verbatim (word-split) to the sglang.launch_server command. |  |
| `EXTRA_DOCKER_ENV` | str | `""` | launcher | Space-separated KEY=VALUE pairs passed as -e (e.g. CUDA_LAUNCH_BLOCKING=1). |  |
| `EXTRA_DOCKER_ARGS` | str | `""` | launcher | Extra `docker run` flags, word-split (diagnosis: bind-mount an instrumented module). |  |
| `DRY_RUN` | flag | `0` | guard | Stop after the resolved line, before any docker call (guard probes, config tests). |  |
| `ALLOW_UNTESTED_FIT` **(unsafe)** | flag | `0` | guard | Bypass the VRAM-fit refusals below to run an experiment on purpose. |  |
| `KT_ALLOW_UNSAFE_DEFERRAL` **(unsafe)** | flag | `0` | guard | Bypass the D>=5 refusal (fails the NLL gate, T3.15). |  |
| `ALLOW_UNKNOWN_KNOBS` **(unsafe)** | flag | `0` | guard | Accept variables in an owned name family (OWNED_PREFIXES) this registry does not declare. |  |
| `SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE` | flag | `1` | container-env | Reduce fragmentation by using expandable segments for prefill buffers after graph capture. Weights, graph pools and KV stay in ordinary segments. Required for 262K × 4. | evidence/t331/64k4-lever-soak/, evidence/e34-indexer-memory/d-v-a/262k-4slot-idea8/ |
| `KT_REJECT_NAN_ROWS` | flag | `1` | container-env | Fail only requests with NaN or positive infinity in next-token logits (`NonFiniteLogits`, HTTP 500 or a stream error). Keep negative-infinity masks. Other requests continue. | evidence/e24-nan/c10/ |
| `SGLANG_DSV41_CLAMP_MAX_NEW_TOKENS` | flag | `1` | container-env | Cap requested output at the space left after the prompt instead of returning HTTP 400. Prompts that exceed context still fail. | evidence/t335/ |
| `SGLANG_FLASHINFER_MOE_FUSED_FINALIZE` | flag | `0` | container-env | Leave off for repeatable greedy decoding. Fused finalization can sum expert outputs in a different order on each run. | evidence/t315b/, evidence/t315c/ |
| `SGLANG_DSV41_SORT_DECODE_TOPK` | flag | `1` | container-env | Sort selected sparse attention slots by logical position before decode. On SM120 the same slots in a different order can change the result. | evidence/t315b/, evidence/t315c/ |
| `SGLANG_DSV41_FP8_GEMV` | flag | `0` | container-env | Use FP8 matrix-vector kernels for selected dense projections at decode batches of one to four. Gained 1–2% solo, none at C4. No effect on prefill. | evidence/t341/ |
| `REASONING_EFFORT` | str | `high` | container-env | Fallback when thinking is requested without a recognized tier. Use `low` (25), `high` (50), `xhigh` (75), `max` (100) or 1–100. This does not enable thinking. [Client fields differ](TROUBLESHOOTING.md#thinking-mode-surprises). |  |
| `KT_NAN_INJECT` | str | `""` | diagnostic-env | T3.13 / C10 test hook: row=<r>,bs=<b>,step=<n>,layer=<l> adds NaN to row r's hidden state after MoE layer l on rank 0's n-th bs=b decode replay (kt_nan_inject.py). Never set in a serve that is measured. | evidence/e24-nan/c10/ |
| `KT_TIMELINE` | flag | `0` | diagnostic-env | T3.19a per-layer decode timeline recorder (kt_timeline.py). | evidence/t319/a/ |
| `KT_TIMELINE_DIR` | str | `""` | diagnostic-env | Where the timeline recorder writes (container path). |  |
| `KT_TIMELINE_SAMPLE` | int | `0` | diagnostic-env | Record every Nth step. |  |
| `KT_TIMELINE_MAX_RECORDS` | int | `0` | diagnostic-env | Stop recording after N records. |  |
| `KT_TIMELINE_DUMP_MAX` | int | `0` | diagnostic-env | Max tensor dumps. |  |
| `KT_TIMELINE_DUMP_MAX_TOKENS` | int | `0` | diagnostic-env | Only dump forwards of <= N tokens. |  |
| `KT_TIMELINE_DUMP_LAYERS` | str | `""` | diagnostic-env | Comma-separated layer ids to dump. |  |
| `KT_FORCE_SYNC_SUBMIT` | flag | `0` | diagnostic-env | kt_provider: submit CPU expert work synchronously (parity debugging). |  |
| `SGLANG_BCG_DEBUG_SYNC` | flag | `0` | diagnostic-env | Breakable CUDA graph: synchronise after every segment. |  |
| `SGLANG_BCG_DEBUG_EAGER` | str | `""` | diagnostic-env | Breakable CUDA graph: `draft` or `target` runs that runner's graph segments eagerly on the static buffers (the other runner keeps captured graphs); localizes a graph-only miscompute. Any other value (including `1`) is ignored by the overlay. |  |
| `SGLANG_BCG_DEBUG_INPUTS` | flag | `0` | diagnostic-env | Breakable CUDA graph: log segment inputs. |  |
| `SGLANG_BCG_DEBUG_LAYER_BREAKS` | flag | `0` | diagnostic-env | Breakable CUDA graph: log where the graph breaks. |  |
| `SGLANG_DSV41_STEP_FINGERPRINT_DIR` | str | `""` | diagnostic-env | Container directory for per-rank decode fingerprints by layer and step. Bind-mount it to retain the files. Leave unset for timing runs. | evidence/t315e/ |
| `SGLANG_DSV41_STEP_FINGERPRINT_TRIGGER_SEQ_LEN` | int | `0` | diagnostic-env | With the recorder on: when row 0's compressed indexer sequence length equals this value, also dump that step's full top-k input row and selected set for every indexer source layer (ring of 128). | evidence/t315e/ |
| `KT_B2_UVA_EXPERTS` *(removed)* | str | `""` | guard | KT_B2_UVA_EXPERTS / KT_B2_MAX_TOKENS were removed at T3.16j (B2 rejected, E30); unset them. |  |
| `KT_B2_MAX_TOKENS` *(removed)* | str | `""` | guard | KT_B2_UVA_EXPERTS / KT_B2_MAX_TOKENS were removed at T3.16j (B2 rejected, E30); unset them. |  |
