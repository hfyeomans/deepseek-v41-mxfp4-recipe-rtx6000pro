# Launcher configuration registry

## Switch between two and three GPUs

**Choose `tp2` or `tp3` at launch.** No argument still starts TP2. A switch restarts the server and drops its conversation cache. Both use `http://127.0.0.1:8000/v1` and `dsv41-flash-hybrid` by default. Keep the same `PORT`, `SERVED_MODEL_NAME`, `API_KEY_FILE` and `CONTAINER_NAME` if you override them.

**Set [reasoning effort](TROUBLESHOOTING.md#thinking-mode-surprises) explicitly when switching.** Omitting it means off on TP2 and 75 on TP3. Send `none` for off on either. For effort 50 use `high` on TP2 and `low` on TP3.

| Recipe | Engine and devices | Capacity | `--wait` |
|---|---|---|---|
| `tp2` (default) | SGLang + KT, GPUs 0 and 1 plus CPU experts | 262,144 tokens × 4 at the default settings | Check the model, release shard pages and prime one long prompt. |
| `tp3` | Patched Hyperflare, GPUs 0, 1 and 2, all routed experts resident | 262,144 × 4 or up to 1,048,576 for one request, sharing 1,114,112 GPU cache tokens | Verify the signed core and weights, then require a short, correct streamed answer. No long prime. |

Preview both without starting a container. A preview before TP3 installation shows a placeholder for its Docker image. Stop the old server only after its requests finish. Use a clean shell for the next launch: TP3 rejects `PROFILE`, `KT_*`, `DSPARK`, TP2 fit overrides and any `TP_GPU_IDS` other than `0,1,2`. It never falls back to TP2.

```bash
scripts/serve-hybrid.sh tp2 --print
scripts/serve-hybrid.sh tp3 --print

# After the one-time TP3 install, from a running TP2 server:
scripts/stop.sh
scripts/serve-hybrid.sh tp3 --wait
python3 scripts/evidence_manifest.py show

# Return to the two-card default:
scripts/stop.sh
scripts/serve-hybrid.sh tp2 --wait
```

### Authentication and trust

Loopback is reachable by other local users. TP2 listens on `0.0.0.0:30000` inside Docker. `BIND_ADDRESS` controls the published port, not access from peers on the bridge. Use a key on shared hosts. Keep remote traffic behind HTTPS.

```bash
unset API_KEY
export API_KEY_FILE="$HOME/.config/dsv41/api-key"
mkdir -p "$(dirname "$API_KEY_FILE")"
(umask 077; set -C; openssl rand -hex 32 > "$API_KEY_FILE")  # first use only
```

Both launchers mount the file read-only. The launching user must own it, with no group or other access (`chmod 0600`). Keep one token on one line. Clients send it to the URL you specify. A nonempty `API_KEY` overrides the file **for clients only**. Use [overlay 0069](../patches/sglang/README.md#apply) and rotate keys used with older TP2 builds: startup logs could expose them. The [switch test](../evidence/e71/README.md#switching-recipes) checks log hygiene and unauthenticated rejection.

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

TP3 binds only to `127.0.0.1`. Both builds use a 218 GiB container limit, hybrid Engram at 112 GiB, 3,840-token chunks and temperature 1 unless the client specifies it. Omit sampler overrides such as `top_p: 0.9` or `top_k: 1`: unsupported values return HTTP 400. For non-thinking requests the shared client field is `reasoning_effort: "none"`.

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
TP3_MTP=adaptive scripts/serve-hybrid.sh tp3 --print

# Drain any running requests before each switch.
scripts/stop.sh
TP3_MTP=adaptive scripts/serve-hybrid.sh tp3 --wait

# Restore the greedy-capable target.
scripts/stop.sh
scripts/serve-hybrid.sh tp3 --wait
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

From the repo root, preview without starting a container. `DRY_RUN=1` prints the resolved settings. `--print` also shows the complete Docker command.

```bash
DRY_RUN=1 bash scripts/serve-hybrid.sh
PROFILE=adaptive bash scripts/serve-hybrid.sh --print
```

After current requests finish, run `bash scripts/stop.sh` **with the old settings**. It removes the serving container and interrupts any remaining requests. Then choose one profile and use the same shell for launch, readiness and benchmarks:

```bash
export PROFILE=adaptive    # or: export PROFILE=qualified
bash scripts/serve-hybrid.sh --wait
```

Both profiles use `http://127.0.0.1:8000/v1` and `dsv41-flash-hybrid` unless overridden. With systemd, change `Environment=PROFILE=...` in the [unit drop-in](../systemd/dsv41-flash.service.in) and restart the service instead. The unit uses `--wait` once. It refuses a conflicting serve rather than stopping it on startup.

`--wait` returns success after the configured model answers, the launcher requests release of the ordinary shard pages and a full chunk plus a tail completes. A failed startup removes only the container this launch created. Clients should wait for the command to succeed: the HTTP port can open earlier. To launch in the background instead, run `bash scripts/serve-hybrid.sh` and then `python3 scripts/wait-ready.py` in the same environment. That standalone check treats a failed prime as a warning unless you add `--strict`.

**What is running now?** A preview describes the next launch. To check the current server, match the container name and ID in the last launch record to a running container, then read `profile=`, `overrides=[...]` and the resolved values. If the IDs differ, the record describes a different server.

```bash
python3 scripts/evidence_manifest.py show
docker ps --format '{{.Names}} {{.ID}}'
```

### Adaptive TP2 and rollback

Install the [current overlay](../patches/sglang/README.md#apply) for both profiles. `adaptive` needs patches 0065 and 0066. Patch 0067 releases each layer's file handles without a full Python heap scan. No image rebuild or extra model download is needed.

For `adaptive`, expect `profile=adaptive`, `dspark=1`, `dspark_k=5` and `verify=compact`. The server log should show `DSpark ragged-verify scheduler enabled (mode=compact` and `sps_table=/tmp/compact.json`. The launcher mounts the [cost table](../evidence/e61/compact.json) read-only.

To roll back, stop the server, run `unset PROFILE`, clear any experimental overrides and relaunch. Changing profiles does **not** clear other exported variables. Expect `profile=qualified`, `gpu=219 cpu=165` and `dspark=0`. **`dspark_k=5` alone does not enable drafts.** Don't toggle `DSPARK` to switch profiles: the map, count, draft flag and table must change together. The launcher rejects incompatible adaptive settings rather than falling back silently.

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

**Context ladder** for `qualified` in a clean shell. Prefix `bash scripts/serve-hybrid.sh` with the overrides in one row, or export them for the session. On `adaptive`, keep the default 262K × 4 allocation, chunk, memory fraction, token pool and graph sizes even for a single agent.

| Per-request limit × slots | Overrides from the default |
|---|---|
| 65,536 × 4 | `CONTEXT_LENGTH=65536` |
| 262,144 × 4 | None |
| 524,288 × 1 | `CONTEXT_LENGTH=524288 MAX_RUNNING_REQUESTS=1 MEM_FRACTION_STATIC=0.962` |
| 1,048,576 × 1 | `CONTEXT_LENGTH=1048576 MAX_RUNNING_REQUESTS=1 MEM_FRACTION_STATIC=0.962` |

## Configuration rules

Every knob `scripts/serve-hybrid.sh` honours is declared once in
[`scripts/serve_config.py`](../scripts/serve_config.py) (T3.19e): type, default, where the value
goes (`server-arg` → an `sglang.launch_server` flag, `container-env` → always passed with `-e`,
`diagnostic-env` → passed with `-e` only when you set it, `launcher` → used by the script itself,
`guard` → exists only to bypass a refusal) and the evidence that set the default. The launcher
evals the registry's output, so the `resolved:` line and the `FAIL config:` refusals come from
one place; `scripts/tests/test_serve_config.py` pins both to goldens.

Rules the registry enforces before any docker call:

- an unknown `KT_*` / `DSPARK*` variable in the environment is refused (a mistyped knob used to
  run the default while the log claimed otherwise); `ALLOW_UNKNOWN_KNOBS=1` under
  `PROFILE=developer` passes it through;
- (T3.24b) an `unsafe` knob, an `EXTRA_*` escape hatch or a diagnostic set to a non-default value
  is refused under every profile but `developer`, with the message naming `PROFILE=developer`;
- a removed knob is refused with the experiment that removed it;
- a value that does not parse as its type is refused;
- the T3.16b / E34d / T3.29 fit and quality refusals apply (each names its override);
- `MAX_TOTAL_TOKENS=""` and `CUDA_GRAPH_BS=""` mean "let SGLang derive it".

Probe without starting anything: `DRY_RUN=1 scripts/serve-hybrid.sh` (resolved line only) or
`scripts/serve-hybrid.sh --print` (resolved line + the docker command). Regenerate the table
below with `python3 scripts/serve_config.py markdown`; `scripts/ci.sh` fails when it is stale.

## Using a cached checkpoint

The launcher expects [1214](../evidence/e51/README.md) at
`$HOME/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214`, revision
`8108c1f477ea07125394e8be834696f6f9b13cfe`. For the same revision in a different cache, set
`HF_MODEL_DIR` to the Hub repository directory, not its `snapshots` subdirectory.

To roll back to 1017, stop the current server and export the matching path and revision in
the shell running both the launcher and `wait-ready.py`. The readiness check uses these
values to release cached pages from the correct shards. The last two variables select the
1017 numerical references if you run `release-smoke.sh`.

```bash
unset PROFILE ENGRAM_PACKED_DIR
export HF_MODEL_DIR=/models_engrams/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017
export SNAPSHOT=1bae0e1088993b9b82de08f59de5be5a34e42170
export BASELINE_CORPUS="$PWD/evidence/t1017/nll/baseline"
export IDENTITY_CORPUS="$BASELINE_CORPUS"
bash scripts/serve-hybrid.sh
python3 scripts/wait-ready.py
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
bash scripts/serve-hybrid.sh --wait
```

The builder checks both source hashes and reads back both outputs before publishing the directory. Launch checks the layout and local file identities without hashing hundreds of GiB again. To audit all bytes, run `python3 scripts/packed_engram.py verify "$ENGRAM_PACKED_DIR"`. A missing or stale cache stops launch. Build into a new directory or **stop the server, run `unset ENGRAM_PACKED_DIR` and relaunch** to read the original files.

## Profiles (T3.24a)

`PROFILE=<name>` (default `qualified`) loads [`config/profiles/<name>.env`](../config/profiles/)
between the registry defaults and the environment:

    registry default  <  profile file  <  environment

so an env override is still an experiment on top of a named profile. The `resolved:` line ends
with `profile=<name> overrides=[KNOB ...]` (the knobs the environment set, in registry order;
`DRY_RUN` is never listed) and the launch manifest records both (`PROFILE`, `PROFILE_OVERRIDES`),
so every evidence file names the profile it was measured on and what was changed on top of it.

To save local settings, copy `config/profiles/qualified.env` outside the checkout, edit the **existing** values and set `export PROFILE="$HOME/my-tp2.env"` to the copy's path. Preview it before launch. The file is data: use literal paths, not shell commands or `$HOME` inside it. A custom file inherits missing settings from the registry, not another profile. Recheck your copy after upgrades. `overrides=[]` means no environment overrides, not that the file matches the shipped recipe.

- A profile is `KNOB=value` lines (`#` comments, optional quotes, `{repo}` = the recipe root).
  Every key must be a non-removed registry knob under its canonical name; a mistyped value, an
  unknown or removed knob, a duplicate, or `PROFILE` itself is refused (rc 2, naming file:line).
- `unsafe` knobs (`ALLOW_UNTESTED_FIT`, `KT_ALLOW_UNSAFE_DEFERRAL`, `ALLOW_UNKNOWN_KNOBS`), the
  `EXTRA_*` escape hatches and the diagnostics (`diagnostic-env` sink: `KT_NAN_PROBE_MIN_TOKENS`,
  `KT_NAN_INJECT`, `KT_TIMELINE*`, `SGLANG_BCG_DEBUG_*`, `KT_FORCE_SYNC_SUBMIT`) are refused in
  every profile except one whose file is named `developer.env` (`PROFILE=developer`, or a local
  copy `PROFILE=/path/to/developer.env`).
- **The same rule holds for the environment (T3.24b):** setting one of those knobs to a
  non-default value under any other profile is refused (rc 2) with a message naming
  `PROFILE=developer`, so a measured serve under `qualified` can never carry a guard bypass, an
  injected server flag or a probe, and every experiment that does is recorded as
  `profile=developer overrides=[...]` in the resolved line and the manifest. A knob set to its
  default (`ALLOW_UNTESTED_FIT=0`, `KT_TIMELINE=0`, `EXTRA_SERVER_ARGS=`) is not an experiment and
  is accepted. `KT_NAN_PROBE_MIN_TOKENS` moved from `container-env` to `diagnostic-env` here: the
  overlay's own default is 0, so the default docker command simply no longer carries it, and
  `KT_REJECT_NAN_ROWS` (C10) owns NaN handling in a release serve.
- The guards judge the resolved values, so a profile at 226 / 4096 is held to the same E34d /
  T3.29 refusals as the environment.
- `python3 scripts/serve_config.py check-profiles` checks the shipped profiles against the
  registry. `qualified.env` and `developer.env` use the drafts-off base. `adaptive.env`
  changes four settings together: GPU expert count, map, DSpark and the verification table.
  The generated defaults below describe a launch with no overrides.
- A value that is a path (`KT_EXPERT_MAP`) is written as `{repo}/config/...` in the shipped
  profiles; `PROFILE=<path>` (anything containing a `/`) loads a file outside `config/profiles/`.
- Not the legacy `scripts/serve.sh` / `load-env.sh` `PROFILE` (`4gpu-sglang` / `2gpu-attempt`,
  the 4-GPU path); those names are refused here as unknown profiles.

## Where the hybrid reads its knobs (and where it does not)

The hybrid launcher reads **the environment and `config/profiles/<PROFILE>.env` only**. It never
reads the repo `.env` file: that file (`config/example.env` → `.env`, port 8010, container
`dsv41-flash-rtxpro6000`, `GPU_DEVICES`) belongs to the legacy all-GPU `scripts/serve.sh` chain,
whose knob names collide with this registry's (`PROFILE`, `PORT`, `CONTAINER_NAME`), so one file
cannot serve both. Set hybrid knobs as `KNOB=value scripts/serve-hybrid.sh`, `export` them, or in
a systemd drop-in (`systemd/dsv41-flash.service.in` shows the `Environment=` form). An
`API_KEY_FILE=` line in `.env` therefore does **not** key the hybrid (T3.43a / R36).

`stop.sh`, `wait-ready.py` and `release-smoke.sh` resolve the same environment through
`python3 scripts/serve_config.py endpoint` (`URL= MODEL= CONTAINER=`), so the probe and the stop
address the container the launcher started; the legacy chain passes `--url` / `--container`
explicitly. After a chat completion, `wait-ready.py` requests eviction of the 46 non-Engram shards
(`--keep-shard-cache` opts out) and sends one chunk + 1,000-token prime prefill (`--no-prime`), see
T3.10 / E40; `KERNEL_CACHE_DIR` below persists the kernel caches across serves (clear with
`docker run --rm -v ~/.cache/dsv41-recipe/kernel-cache:/c alpine sh -c 'rm -rf /c/*'`, the
container writes it as root). An environment variable in an owned name family (`KT_*`, `DSPARK*`, `NGRAM*`,
`ENGRAM_*`, `SGLANG_DSV41_*`, `CUDA_GRAPH_*`, `EXTRA_*`, `ALLOW_*`, `MEM_FRACTION*`,
`CONTEXT_LENGTH*`, `CHUNKED_PREFILL*`, `MAX_RUNNING*`, `MAX_TOTAL*`, …; the full list is
`OWNED_PREFIXES` in `serve_config.py`) that is not a declared knob is refused, so a typo cannot
launch the default while the log claims the override; variables outside those families
(`CUDA_VISIBLE_DEVICES`, `HF_TOKEN`) pass through untouched.

**Experimental overlays (E53).** The shipped overlay has no readers for row caching,
admission prefetch or live mask logging. `--print` and launch both refuse to enable them.
Select the matching experimental `OVERLAY_DIR` first. Row cache and admission need
`ENGRAM_FILE_PREFETCH=ahead`. Mask logging needs the `stat` recorder and a dump;
`RUNTIME_EXPERT_MASK_DIR` only changes where that logger writes. A source check catches
missing readers, not inactive runtime paths. Verify hits or emitted records before timing.

## All launcher settings

<!-- generated: python3 scripts/serve_config.py markdown -->
| knob | type | default | sink | doc | evidence |
|---|---|---|---|---|---|
| `PROFILE` | str | `qualified` | launcher | Profile file to load under the environment: a name -> config/profiles/<name>.env, or a path. `qualified` = drafts off and context ladder. `adaptive` = Flash-1214 TP2 compact DSpark at 262K x 4. `developer` = qualified settings with permission for diagnostics, EXTRA_* and unsafe knobs. | config/profiles/ |
| `PROFILE_OVERRIDES` | str | `""` | launcher | Derived, not settable: the knobs the environment set on top of the profile, in registry order (what the `resolved:` line prints as overrides=[...] and the launch manifest records). |  |
| `IMAGE` | str | `dsv41-kt:recipe` | launcher | Image built by config/Dockerfile.dsv41-kt (dev-dsv41 + pruned kt-kernel). |  |
| `TP_GPU_IDS` | str | `0,1` | launcher | Two ascending host nvidia-smi indices (e.g. 0,2). Docker exposes only this pair to TP2. Check PCI bus IDs after a hardware change. Release smoke takes the pair from the launch manifest. | evidence/e49/ |
| `CONTAINER_NAME` | str | `dsv41-kt` | launcher | docker container name; `docker rm -f` it to stop. |  |
| `SERVED_MODEL_NAME` | str | `dsv41-flash-hybrid` | server-arg | Name the OpenAI-compatible API serves. |  |
| `BIND_ADDRESS` | str | `127.0.0.1` | launcher | Host interface the port is published on. Empty = loopback (T3.43a / R5: before 2026-10-11 an empty value published on every interface). A non-loopback bind is refused without API_KEY_FILE unless PROFILE=developer. |  |
| `API_KEY_FILE` | str | `""` | launcher | Path to a file holding one bearer token; non-empty mounts it read-only into the container, where the server reads it (SGLANG_API_KEY_FILE, overlay patch 0052; T3.43c / R23: before, the key sat on the container argv, visible to `ps` and `docker inspect`), after which every endpoint but /health* and /metrics needs `Authorization: Bearer`. A path, not the key, so the manifest and the resolved line never carry the secret. The evidence scripts read the same variable (openai_client.auth_headers). Set it whenever the port is exposed beyond this host (T3.35: tailscale funnel). Checked at resolve time: a regular file holding exactly one non-empty line (openai_client.read_api_key, the reader the clients use), so a directory or a multi-line key fails the launch instead of 401-ing every evidence script against a healthy server (T3.43a / R4). |  |
| `PORT` | int | `8000` | launcher | Host port mapped to the container's 30000. |  |
| `HF_MODEL_DIR` | str | `derived` | launcher | Hub model directory under ~/.cache/huggingface/hub, mounted read-only at /hfm. Set both HF_MODEL_DIR and SNAPSHOT to use another checkpoint. |  |
| `SNAPSHOT` | str | `8108c1f477ea07125394e8be834696f6f9b13cfe` | launcher | Checkpoint snapshot under HF_MODEL_DIR/snapshots. | PROVENANCE.md, evidence/e52/ |
| `SERIAL_SHARD_LOAD` | flag | `1` | server-arg | Open checkpoint shards in sequence while keeping parallel tensor copies. Zero uses SGLang's buffered reader. | evidence/e72/ |
| `OVERLAY_DIR` | str | `derived` | launcher | SGLang overlay checkout; its python/sglang is bind-mounted over the image's. |  |
| `KERNEL_CACHE_DIR` | str | `derived` | launcher | Host directory bind-mounted at the container's /root/.cache/sglang (Triton, DeepGEMM, FlashInfer autotune and the CUDA JIT caches). Before 2026-10-11 the cache died with the container, so every serve re-compiled the first prefill's Triton kernels on the first user request (+14 s on a 16K prompt, T3.47 / E40). Keyed by kernel source hash, so an overlay or image change is a miss, not a stale hit. Empty = ephemeral, as before. | evidence/t310/ |
| `MANIFEST_DIR` | str | `derived` | launcher | Where each launch writes its evidence manifest (scripts/evidence_manifest.py); current.json is the one the evidence scripts stamp with. |  |
| `BIOS_SLOT` | str | `3` | launcher | BIOS profile the operator booted, as declared (not read from firmware): 3 = FCLK 2100 / VSOC 1.05 V / VDDG 950 mV / EXPO 6400 (BIOS guide T3-F1v, Boot 12). The manifest records it beside the HSMP-measured FCLK/MCLK so a mismatch is visible. | docs/BIOS-OPTIMIZATION-GUIDE.md |
| `KT_NUM_GPU_EXPERTS` | int | `219` | server-arg | Adaptive K=5 uses 204 GPU / 180 CPU to fit the draft stages. Qualified uses 219 / 165. Routed experts per layer resident on the GPUs (contiguous IDs 0..N-1 of 384; the rest run on the CPU through kt-kernel). ~0.33 GB per expert per rank. 208 -> 226 at T3.6g once the KV pool was capped; 230 rejected (E29: needs chunk 2048 + fraction 0.975, fails the NLL gate); 226 -> 219 on 2026-10-08 (E34d-ii + T3.28) to afford CHUNKED_PREFILL_SIZE=8192: prefill +38/+47 % at 16K/32K, C1 wall -1.9 %, pooled NLL +0.00075 +- 0.00098. 226/158 + 4096 is the measured fallback. | evidence/t328/README.md, evidence/t36g-placement/, evidence/t36g2-placement-r2/ |
| `KT_EXPERT_MAP` | str | `derived` | server-arg | Per-layer EL8 map mounted at /expert-map.json. The loader puts the selected experts first without changing routing. Adaptive uses the 204 map; qualified uses the 219 map. Empty selects checkpoint order on the drafts-off base. | evidence/t38b/, evidence/e61/ |
| `KT_CPUINFER` | int | `16` | server-arg | kt-kernel worker threads; one per physical core. E26 A1 on the 16-core 9955WX: 14 and 16 are a plateau, 24 costs -12 %, 30 collapses to 5 tok/s (workers beyond the core count float on SMT siblings and starve the two TP-rank launch threads). T3.39: 14 workers gained 9% on 16K prefill before the FlashInfer workspace fix, then lost 11–25% on 99128a7e. Both tests predate shared weight arenas. Keep 16 here. | evidence/e26-single-user/, evidence/t339/ |
| `HOST_THREAD_CPUS` | str | `auto` | launcher | T3.52 / E44: cpulist (taskset syntax, e.g. `16-31`) the server process tree starts on (`docker run --entrypoint taskset -c <list> python3 ...`). kt-kernel pins its KT_CPUINFER workers to the first logical CPU of each physical core regardless of the inherited mask, while every other thread (the TP0 scheduler, the busy-spinning TP1 main thread, tokenizer, HTTP) floats on every CPU and stalls the CPU-tier fork-join whenever it lands on a worker's core: C4 reads 106 or 123 on the same serve. `auto` = the SMT siblings of the workers' cores from the host's sysfs topology (16-31 on the 9955WX; no-op with a warning on a host without SMT). A list that overlaps a worker CPU is refused (the forced collision read C4 33.8). Empty = floating threads, the pre-T3.52 behaviour. Qualified 2026-10-12 with `auto` (`evidence/t352/`) and flipped to the default the same day on owner approval: every release gate green, C4 126.7 / 123.0 with no 106 mode, C1 60.7 / 60.3, NLL bit-identical, decode numerics unchanged; paired A/B/A/B on the same serve puts prefill at -0.7…-1.9 % pinned (the Engram gather, scheduler and tokenizer share 16 logical CPUs instead of 32). | evidence/t341/serve-stock/, evidence/t352/ |
| `KT_MAX_DEFERRED` | int | `4` | server-arg | Expert deferral D (E21): each token's D lowest-scored routed experts are computed during the next layer and added one layer late. D=4: +22 % C1 over D=0, NLL within gate (T3.28: +0.00066 +- 0.00103 on the forced CPU path). D=5 fails the NLL gate (+0.00287, T3.15) and greedy consistency; D=6 loses 0.23 nats. 0 disables. | evidence/e21-deferral/, evidence/t315-d5/, evidence/t328/ |
| `KT_GPU_PREFILL_MIN_TOKENS` | int | `1024` | container-env | Minimum uncached rows in a prefill batch for GPU streaming. Each GPU copies weights directly from shared pinned host memory, one layer at a time. Below the cutoff, kt-kernel runs the host experts on the CPU. Set 0 to disable streaming. This does not change expert placement for decode. | evidence/t339/window2/, evidence/e60/ |
| `KT_GPU_PREFILL_LOG` | flag | `0` | container-env | Log per-chunk streamed-prefill timing. |  |
| `KT_NAN_PROBE_MIN_TOKENS` | int | `0` | diagnostic-env | Per-layer non-finite check on forwards of >= N MoE tokens (E22d/E24 diagnosis; 0 = off). Was 1 in the E24 qualification serves; a diagnostic since T3.24b now that KT_REJECT_NAN_ROWS (C10) owns rejection. | evidence/e24-nan/ |
| `DSPARK` | flag | `0` | server-arg | Enable the model's MTP draft stages (3.85 GiB per rank). Use PROFILE=adaptive for compact verification. DSPARK=1 alone selects fixed verification and does not make room for the drafts. | evidence/e23-spec-decode/, evidence/e61/ |
| `DSPARK_K` | int | `5` | server-arg | DSPARK block size; tested 1..5 (E23 R0-R3). | evidence/e23-spec-decode/ |
| `DSPARK_SPS_TABLE` | str | `""` | server-arg | Frozen TP2 cost table for compact verification. Adaptive uses evidence/e61/compact.json. Absent on qualified and developer. | evidence/e61/ |
| `NGRAM` | flag | `0` | server-arg | NGRAM=1 turns on SGLang n-gram speculation (--speculative-algorithm NGRAM: drafts come from a suffix cache of the request's own tokens, no draft model, no extra weights). E23 R6: pays only where the output copies spans of the prompt; a verify of N rows routes N rows' worth of CPU experts. Exclusive with DSPARK. NOT RECOMMENDED (T3.9h-b / E43): on DSV4 it runs the chain-only verify (patch 0059) and wins +60-76 % C1 on copy workloads but loses 26 % on review and 63 % at C4, and under rejected draft rows the decode state is wrong (teacher-forced probe: one emitted token at -20.5 nats, 8 flips > 0.5 nats on review; spec-off reads 0 / 1). Reproduces with the target runner eager, so it is a verify-path state defect, not a CUDA-graph one; open as T3.9h-c. | evidence/e23-spec-decode/r6-ngram/, evidence/t39hb/ |
| `NGRAM_DRAFT_TOKENS` | int | `5` | server-arg | --speculative-num-draft-tokens for NGRAM (verify window incl. the root; SGLang's default is 12, which would route 12 rows of CPU experts per step; 5 matches DSpark's K=4 window). | evidence/e23-spec-decode/r6-ngram/ |
| `NGRAM_BREADTH` | int | `1` | server-arg | --speculative-ngram-max-bfs-breadth for NGRAM (1 = one chain per step; SGLang's default 10 builds a tree, more verify rows). | evidence/e23-spec-decode/r6-ngram/ |
| `MEM_FRACTION_STATIC` | float | `0.96` | server-arg | SGLang static fraction. 0.92 -> 0.96 at T3.6g (the pool is capped by MAX_TOTAL_TOKENS, so the fraction only has to leave room for prefill transients and capture). 0.962 is the qualified value for the 512K x 1 rung, where 0.96 silently caps the pool at 505,856 tokens and 400s longer inputs. | evidence/e34-indexer-memory/b-ii/512k/, evidence/t329/ |
| `CONTEXT_LENGTH` | int | `262144` | server-arg | Served context. 32K -> 64K on 2026-10-07 (E34a + soak); 64K -> 262K x 4 on 2026-10-11 (T3.37 / T3.46: the 262K x 4 pool costs no prefill or decode against 64K x 4 on the T3.39 overlay, 12 gates + E27-shape soak passed, stress trough 596 MiB after T3.39 removed the per-call FlashInfer workspace). 64K x 4 remains a per-rung override (CONTEXT_LENGTH=65536); 128K/512K/1M x 1 are single-slot rungs (T3.29; 512K and 1M need MEM_FRACTION_STATIC=0.962, guarded). Values above 1,048,576 are refused: the ladder stops there (T3.43a / R24). | evidence/t337/, evidence/e34-indexer-memory/, evidence/t329/README.md |
| `CHUNKED_PREFILL_SIZE` | int | `8192` | server-arg | Prefill chunk. 4096 -> 8192 on 2026-10-08 together with 226 -> 219 experts (E34d-ii, T3.28): first-turn TTFT is what chunk buys for long coding sessions. 16384 is +22 % prefill but costs 14 experts (E34d-iv); 2048 frees ~1.5 GB per rank but costs 40 % of prefill (E29). The fused-MoE prefill workspace scales with the chunk (E34d), so 8192 only fits beside <= 219 experts. | evidence/e34-indexer-memory/d-ii/, evidence/t328/README.md |
| `MAX_RUNNING_REQUESTS` | int | `4` | server-arg | Decode slots. 4 at the 262K default and at 64K; above 262K: 1 (T3.29; 512K / 1M x >1 never run). 262K x 4 needs the expandable lever (T3.31 idea 8; default on). | evidence/t329/README.md |
| `SGLANG_LOGPROB_CHUNK_SIZE` | int | `512` | container-env | A return_logprob request materialises chunk x 129,280-vocab fp32 logits (1.06 GB at SGLang's 2048) and a CUDA OOM there kills the server, not the request (E29). 512 is bit-identical and no slower. | evidence/t36g2-placement-r2/ |
| `MAX_TOTAL_TOKENS` | int | `derived` | server-arg | KV pool cap (T3.6g): slots x context + one 16K chunk. Left to the fraction SGLang sized the pool 15x too large (E26 A4). MAX_TOTAL_TOKENS="" lets the fraction size it again. | evidence/e26-single-user/ |
| `CUDA_GRAPH_MAX_BS` | int | `4` | server-arg | Largest captured decode batch. |  |
| `CUDA_GRAPH_BS` | list | `1 2 3 4` | server-arg | Explicit decode capture list. SGLang derives [1, 2, 4] and pads bs=3 to 4, which cost C3 22 % (E26 B1); capturing 3 costs ~nothing. Qualified by the E27 served soak. CUDA_GRAPH_BS="" falls back to the derived list. | evidence/e26-single-user/, evidence/e27-soak/ |
| `ENGRAM_PACKED_DIR` | str | `""` | launcher | Optional local Flash-1214 cache built by scripts/packed_engram.py (195.32 GiB extra). Mounted read-only at /engram-packed. Empty uses original shards; an invalid cache stops launch. | evidence/e55/storage.md |
| `ENGRAM_FILE_PREFETCH` | str | `ahead` | container-env | How the Engram rows left in the checkpoint shard are fetched (T3.20/E36): ahead = layer 14's rows advised and gathered on a worker thread from layer 1's break; sync = serial MADV_WILLNEED per distinct page in the break; pool = the E18 per-row thread pool (A/B comparator). | evidence/t320-engram-prefetch/ |
| `ENGRAM_FILE_THREADS` | int | `16` | container-env | Threads of ENGRAM_FILE_PREFETCH=pool only (E18). | evidence/e18-engram-file/ |
| `ENGRAM_CHUNK_AHEAD` | flag | `1` | container-env | With ENGRAM_FILE_PREFETCH=ahead, the post-hasher break also hashes the chunked request's next prefill chunk and queues both tables' rows behind the current chunk's on the worker, so they land while this chunk's layers run instead of 0.3-0.6 s late after the next hasher on a cold page cache (T3.20 (c)). 0 = per-chunk fetch only (A/B comparator). | evidence/t320-engram-prefetch/chunk-ahead/ |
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
| `SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE` | flag | `1` | container-env | T3.31 idea 8: after CUDA-graph capture, empty the cache and switch the allocator to expandable segments so chunk-sized prefill temporaries stop fragmenting (262K x 4 at chunk 8192 OOMed on a 320 MiB request with 1.05 GiB reserved-but-unallocated). Graph pools, weights and the KV pool stay ordinary segments. Default since 2026-10-09 on the T3.31 64K x 4 soak (NLL 0 moved, C1/C4/prefill within noise, +390 MiB min free under stress); set 0 for the pre-flip allocator. | evidence/t331/64k4-lever-soak/, evidence/e34-indexer-memory/d-v-a/262k-4slot-idea8/ |
| `KT_REJECT_NAN_ROWS` | flag | `1` | container-env | T3.13 / C10: a batch row whose next-token logits hold NaN/+Inf fails that request alone (HTTP 500, err_type NonFiniteLogits, streamed as an error chunk) while the other rows keep decoding and the server stays up. Well-formed rows are bit-identical (-Inf masks are kept). 0 = stock SGLang: sample from sanitized logits / finish silently on an out-of-vocab id. | evidence/e24-nan/c10/ |
| `SGLANG_DSV41_CLAMP_MAX_NEW_TOKENS` | flag | `1` | container-env | T3.35: a request whose prompt fits the context but whose max_tokens would overrun it gets max_new_tokens clamped to the remaining budget (one logger.info line) instead of the stock HTTP 400. Coding agents send a fixed ceiling (Amp: max_completion_tokens 128000), which otherwise turns a 262K server into a 134K one. The scheduler already clamps the same way, so accepted requests are unchanged; over-length prompts are still rejected. 0 = stock 400. | evidence/t335/ |
| `SGLANG_FLASHINFER_MOE_FUSED_FINALIZE` | flag | `0` | container-env | T3.15b / E38: the FlashInfer cutlass MXFP4 fused-MoE *fused finalize* sums the top-k expert outputs in a run-dependent order on every decode step, one of the two sources of the bs=1 greedy drift. 0 (default since 2026-10-11, T3.15c) takes the unfused finalize; with SGLANG_DSV41_SORT_DECODE_TOPK=1 temperature-0 output is bit-identical run to run (C1 / C4 / prefill unchanged, pooled dNLL -0.0003 bit-stable across serves). 1 = the upstream default (fused; greedy drifts 320-390 chars at bs=1). | evidence/t315b/, evidence/t315c/ |
| `SGLANG_DSV41_SORT_DECODE_TOPK` | flag | `1` | container-env | T3.15b / E38, overlay patches 0053 / 0054: past 512 prompt tokens the indexer top-k emits the same sparse slots in a run-dependent order and the SM120 sparse decode kernel is order-sensitive; 1 (default since 2026-10-11, T3.15c) sorts the decode top-k by logical position, the other half of bit-reproducible greedy decode. 0 = the unsorted stock order. Residual past ~14K tokens: the top-k kernel's own tie-break (T3.15d), logprobs only. | evidence/t315b/, evidence/t315c/ |
| `SGLANG_DSV41_FP8_GEMV` | flag | `0` | container-env | T3.41, overlay patch 0060: at decode M <= 4 the seven dense W8A8 [32, 32] block-scaled projections take an FMA row-dot GEMV (kernels/t341/) instead of the E20 tensor-core tiles; the per-(N, K, M) table in the overlay's configs/gemv,*.json holds only sweep winners (L2-cold, in-graph: 1.1-1.45 TB/s vs ~780 GB/s, +3 to +51 % per call (+12 to +51 % at M=1)). Served (E44): C1 +1-2 %, C4 flat, decode numerics within the spec-off baseline, NLL cannot see it (prefill-only). Stays 0 until a pinned paired A/B shows >= +2 % C1. Prefill and M > 4 are untouched. 0 = E20 Triton path. | evidence/t341/ |
| `REASONING_EFFORT` | str | `high` | container-env | The V4.1 reasoning budget the server renders when a thinking-mode request names no tier it knows: SGLang's tiers are low=25, high=50, xhigh=75, max=100 (a lower scale than DeepSeek's reference encoding.py, low=50 / high=75 / max=100, benchmarks at 100), or an int 1..100. Thinking itself is off unless the request asks (a `reasoning_effort` other than `none`, or `chat_template_kwargs.thinking`). A request that names a known tier or an int budget wins over this default; an unknown tier (OpenAI's minimal / medium) logs one warning and takes it. Only the prompt prefix changes; no kernel or memory effect. |  |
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
| `SGLANG_DSV41_STEP_FINGERPRINT_DIR` | str | `""` | diagnostic-env | T3.15e per-step per-layer decode fingerprint recorder (dsv4/step_fingerprint.py): each rank writes <dir>/rank<r>.pt with order-independent sums of the indexer input / logits / selected slots / sparse q / o for every decode step and layer (container path; bind-mount a host dir with EXTRA_DOCKER_ARGS). Bisects the 14,775-token greedy residual. Never set in a serve that is measured. | evidence/t315e/ |
| `SGLANG_DSV41_STEP_FINGERPRINT_TRIGGER_SEQ_LEN` | int | `0` | diagnostic-env | With the recorder on: when row 0's compressed indexer sequence length equals this value, also dump that step's full top-k input row and selected set for every indexer source layer (ring of 128). | evidence/t315e/ |
| `KT_B2_UVA_EXPERTS` *(removed)* | str | `""` | guard | KT_B2_UVA_EXPERTS / KT_B2_MAX_TOKENS were removed at T3.16j (B2 rejected, E30); unset them. |  |
| `KT_B2_MAX_TOKENS` *(removed)* | str | `""` | guard | KT_B2_UVA_EXPERTS / KT_B2_MAX_TOKENS were removed at T3.16j (B2 rejected, E30); unset them. |  |
