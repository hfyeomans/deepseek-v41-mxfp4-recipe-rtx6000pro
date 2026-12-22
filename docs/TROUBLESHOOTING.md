# Troubleshooting

Flash-1214 runs on [TP2 (SGLang + KT) or TP3 (Hyperflare)](CONFIG.md#switch-between-two-and-three-gpus). C1–C4 mean one to four concurrent requests. Run commands from the repository root. Save the launch's `resolved:` line and container logs before restarting. Redact secrets before sharing them.

[Access](#access-and-http-errors) · [Thinking](#thinking-mode-surprises) · [OMP and Amp](#using-the-server-from-a-coding-agent-omp-amp-any-openai-compatible-client) · [Launch](#launch-failures) · [Memory](#tp2-runs-out-of-vram) · [Speed](#slow-loading-prefill-or-decode) · [Wrong answers](#wrong-answers-and-failed-requests) · [Graph failures](#tp2-graph-and-kernel-errors) · [Hardware](#hardware) · [Evidence](#evidence-and-ci)

## Access and HTTP errors

Both recipes default to `http://127.0.0.1:8000/v1` and model `dsv41-flash-hybrid`. `verify.py`, `bench-decode.py` and `bench-prefill.py` use port 8000. For another port, pass `--url http://127.0.0.1:8100` **without** `/v1`; probes append the route.

| Symptom | Check and fix |
|---|---|
| Connection refused or wrong model after switching | Wait for the [launcher's `--wait` check](#slow-loading-prefill-or-decode) to pass. An open port isn't enough. Match `PORT` and `SERVED_MODEL_NAME` to the [running container](CONFIG.md#preview-switch-and-verify), not a preview. Switching clears the conversation cache. |
| `/health` works but `/v1/models` returns 401 | A keyed server expects `Authorization: Bearer <token>`. TP2 exempts `/health*` and `/metrics`. Test the actual API with and without credentials: expect the configured model and 401 respectively. |
| TP3 returns 400 before generating | Remove unsupported overrides such as `top_p: 0.9` or `top_k: 1`. Both builds default to temperature 1. `TP3_MTP=adaptive` accepts 0.2–1; for greedy generation at 0 use the [target-only build](CONFIG.md#choose-a-tp3-build). |
| Empty `/v1/completions` reply, instant `finish_reason: "stop"` | A short bare prompt can produce EOS immediately. Use `/v1/chat/completions` for the chat template or give raw completions an unfinished sentence. |
| Stop button leaves a slot busy | Close the HTTP response. Merely stopping reads can leave generation running to its limit. [E65](../evidence/e65/README.md#clients-kept-streaming-through-replacement) finished a replacement in 344 ms on TP2 and 110 ms on TP3 while all three peers kept streaming. On four-slot TP2, `python3 scripts/verify-disconnect-abort.py --output disconnect.json` checks for a free slot within 10 s. |

### The key is set but the client still fails

1. Set [API_KEY_FILE](CONFIG.md#authentication-and-trust) in the shell or [`.env.tp2` or `.env.tp3`](CONFIG.md#save-local-settings). The launcher ignores `.env`. Use a regular file owned by the launching user, mode `0600`, containing one token on one line without whitespace. Both recipes mount it read-only at `/run/secrets/api-key`. Never put a secret in profile files, `EXTRA_*`, argv or evidence.
2. For [recipe clients](../scripts/openai_client.py), `unset API_KEY` and export the same `API_KEY_FILE`. A nonempty `API_KEY` overrides the file for clients only. The launcher's `--wait` clears that override, so it can succeed while a separate probe fails. Check the destination before sending credentials.
3. On TP2 [apply the overlay](../patches/sglang/README.md#apply) through 0069. Patches 0068–0069 are required for keyed launches. **Rotate keys used on older builds**: the [switch test](../evidence/e71/README.md#switching-recipes) caught one in startup logs.

Use a key on shared hosts, even on loopback. TP2's `BIND_ADDRESS` controls the published port, not Docker bridge peers reaching `0.0.0.0:30000` inside the container. Release profiles refuse non-loopback publication without a key. TP3 binds only to `127.0.0.1`. Use authenticated HTTPS for remote access.

## Thinking mode surprises

**Send a top-level `reasoning_effort` name.** Use `none` for off on either engine. For effort 50, send `high` to TP2 and `low` to TP3. The [OMP maps below](#using-the-server-from-a-coding-agent-omp-amp-any-openai-compatible-client) make that switch explicit.

| Chat `reasoning_effort` | TP2 · SGLang | TP3 · Hyperflare |
|---|---:|---:|
| Omitted | Off | 75 |
| `none` | Off | Off |
| `minimal` | 50 (fallback) | 50 |
| `low` | 25 | 50 |
| `medium` | 50 (fallback) | 75 |
| `high` | 50 | 75 |
| `xhigh` | 75 | 75 |
| `max` | 100 | 100 |

- **TP2 still off after changing `REASONING_EFFORT`:** this sets the fallback (`high` by default), not an on switch. A recognized request tier wins. `chat_template_kwargs.thinking: true` without a tier uses the fallback.
- **Same token count, different behavior:** compare input IDs. TP2 accepted top-level `0.75` but rejected `75`; TP3 did the reverse. Nested numeric `chat_template_kwargs` values 25, 75 and 100 worked in TP2 chat but `/v1/tokenize` rendered 50 at the same length. See [E65's paired checks](../evidence/e65/checks.jsonl).
- **No reasoning text:** check usage. A short TP2 reply can emit the closing delimiter (ID 128822) first: one reasoning token, no visible reasoning, correct answer in [two of 32 trials](../evidence/e65/delimiter.jsonl).
- **Answer cut off:** reasoning and the answer share `max_tokens`. Effort changes the prompt, not that limit. On [four coding tasks](../evidence/e65/README.md), both engines passed 8/8 attempts at 50. Every miss at higher effort exhausted 16,384 tokens. Lower effort or leave more output room; this panel doesn't establish a universal best tier.

## Using the server from a coding agent (OMP, Amp, any OpenAI-compatible client)

Match the client window to the running recipe. Reserving 32,768 output tokens in a 262,144-token window leaves **229,376** for the entire encoded prompt, including tools and history. TP3's 1,048,576-token single-request ceiling doesn't give four clients that much each: they share 1,114,112 cache tokens.

### OMP turns thinking on for `off` or changes effort after a switch

In `~/.omp/agent/models.yml`, merge this TP2 provider under `providers:`. The explicit model overrides discovery. **`auth: none` is for an unkeyed local server only.** For a keyed server replace it with the provider's private `apiKey` setting (the token, not the path). Don't commit it.

```yaml
providers:
  sglang-dsv41:
    baseUrl: http://127.0.0.1:8000/v1
    api: openai-completions
    auth: none
    models:
      - id: dsv41-flash-hybrid
        name: DeepSeek-V4.1-Flash (local)
        contextWindow: 262144
        maxTokens: 32768
        reasoning: true
        compat:
          thinkingFormat: openai
          reasoningContentField: reasoning_content
          maxTokensField: max_tokens
          supportsUsageInStreaming: true
          reasoningDisableMode: none-effort
          reasoningEffortMap: {minimal: low, low: low, medium: high, high: xhigh, xhigh: max}
```

For TP3 replace only the map under `compat`:

```yaml
reasoningEffortMap: {minimal: low, low: low, medium: low, high: high, xhigh: max}
```

With the matching map, `off / medium / high / xhigh` select **off / 50 / 75 / 100**. [OMP 19.8.8 wire captures](../evidence/e65/omp.jsonl) show why `none-effort` matters: otherwise `off` sent `minimal`, enabling thinking. `persistent` omitted the field. The TP2 map left in place on TP3 makes `medium` select 75.

Try `omp --model sglang-dsv41/dsv41-flash-hybrid --thinking medium`. For client timing use `omp bench sglang-dsv41/dsv41-flash-hybrid --detailed --par 4`; use [recipe benchmarks](BENCHMARKS.md) for manifest-backed comparisons.

### Amp can't reach the model

Amp's servers call the Custom URL, even with a local runner. Loopback won't work. Use a trusted HTTPS proxy to the keyed server and expose only the routes needed. Check external DNS and TLS first: in [T3.35](../evidence/t335/README.md), Tailscale Funnel DNS took about 14 minutes and the first HTTPS request triggered certificate issuance. Respect certificate rate limits and remove temporary exposure afterwards.

T3.35 used a `chat-completions` provider mapping `deepseek/deepseek-v4.1-flash` to `dsv41-flash-hybrid`. Set the router credential, not an extra `Authorization` header. The CLI at the time used `amp config model-providers edit-router <id> --api-key-file "$API_KEY_FILE"` and `amp config model-providers test <id>`. Check for HTTP 200, then select the mapped model in the thread.

### TP2 returns HTTP 400 around 134K input tokens

Amp requested `max_completion_tokens: 128000` in T3.35. Stock SGLang subtracted that from 262,144, leaving 134,144 input tokens. Patch 0051 (`SGLANG_DSV41_CLAMP_MAX_NEW_TOKENS=1`) logs `max_new_tokens 128000 clamped to …` and shortens **only the output allowance**. `0` restores the stock refusal.

Compact early. A prompt at or above the window still fails; at 262,282 tokens even the compaction call failed. Bound tool output and shorten the history outside the model if already over. Avoid `--allow-auto-truncate`: it can silently cut the prompt.

## Launch failures

For `FAIL config: …`, preview with `scripts/serve.sh tp2 --print` or `scripts/serve.sh tp3 --print`. Inspect `profile=` and `overrides=[…]` on TP2 and `drafts=` on TP3. The [registry](../scripts/serve_config.py) checks settings before Docker starts; a preview doesn't prove they fit.

| Symptom | Cause and fix |
|---|---|
| `unknown knob(s)` or `expected int` | Check spelling, type and exported variables. Shell values override the [local settings](CONFIG.md#save-local-settings). For obsolete names see [retired workarounds](#retired-workarounds-what-an-old-evidence-readme-or-launch-log-may-still-show). |
| `PROFILE=qualified refuses it` or `PROFILE=adaptive refuses it` | Remove non-default diagnostics, guard bypasses and `EXTRA_*` from the environment and profile. For isolated tests use `PROFILE=developer`, which starts with drafts off and enables no bypass by itself. |
| `adaptive DSpark requires …` | Keep the 204 GPU / 180 CPU expert map, five drafts, [compact table](../evidence/e61/compact.json), graph sizes and 262K × 4 allocation together. Patches 0065–0066 fix [cross-request state](../evidence/e61/README.md#e61d-compact-verification-needs-per-request-boundaries). To [roll back](CONFIG.md#adaptive-tp2-and-rollback), clear overrides in the shell and `.env.tp2`. Don't set `DSPARK=0` inside `adaptive`. |
| `tp3 does not accept …` or wrong export | Use a clean shell. Remove `PROFILE`, `KT_*`, `DSPARK` and TP2 sizing overrides; TP3 needs GPUs `0,1,2`. `TP3_MTP` selects a separately installed build, not a TP2 profile. Never edit a hard-linked export in place. |
| `adaptive MTP-5 needs 96955 MiB free` | Check **each** GPU with `nvidia-smi`. Free the cards or use the TP3 target-only build. The predictor stays resident even when not drafting. [E64](../evidence/e64/README.md) had only 265 MiB left on the tightest card at four full windows. |
| `checkpoint does not fit` in `scripts/legacy/preflight.sh` | This tests the legacy resident layout, short about 112 GiB on two cards even with host Engram. Use [TP2](CONFIG.md), not `ALLOW_UNQUALIFIED=1`. E5's predicted ~140 GiB/card weight-load OOM was [a projection](FEASIBILITY.md), not a measured crash. |
| `scripts/legacy/download-model.sh` refuses to start | The legacy downloader needs `hf` and about 500 GiB at `MODEL_DIR` including existing data. Vision, drafts and text span all 48 shards. For TP2 use the [Hub repository directory and matching snapshot](CONFIG.md#using-a-cached-checkpoint), not `snapshots/` itself. |

## TP2 runs out of VRAM

**Check the [context settings](CONFIG.md#settings-you-can-change) first.** On `qualified`, 262K × 4 needs 219 GPU experts, chunk 8192 and `SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE=1`. Without it the third chunk failed. Don't enable expandable segments globally before capture: that broke custom all-reduce. For 512K or 1M use one slot and `MEM_FRACTION_STATIC=0.962`; at 0.96 the 512K pool capped at 505,856. Look for `WARNING: KV pool capped`. Above 1,048,576 there is no override.

- **`Triton kernel … device-loaded after serving started`** means a new shape loaded below about 1 GiB free, not an OOM. Keep the GPUs exclusive. The [1214 default](../evidence/e72/README.md#tp2-freeze) completed near-full stress with only 78 / 143 MiB left. E28's old 0.5 GB warning threshold and 226 → 222 expert fallback applied to 4 × 30K, not this placement.
- **Dropped connection plus `torch.OutOfMemoryError` in `input_logprob_processor._forward_by_chunk`:** the scheduler kills the server, not just the request. E29 failed even fresh at 230 experts / chunk 2048 / fraction 0.975. Scoring 2,048 × 129,280 fp32 logits needed 1.06 GB plus a 530 MB bf16 copy. Restore `SGLANG_LOGPROB_CHUNK_SIZE=512` (bit-identical on 4,795 scores). If still short, restore the qualified placement rather than shrinking the scoring chunk again.

After changing placement or chunk size, test a quiet server with `scripts/stress-kv-full.py` at the intended concurrency and prompt size, **then** `scripts/nll-score.py` on that same server. Read `min free` per GPU. Stress alone misses the logits allocation. The [full smoke](../scripts/release-smoke.sh) targets context minus 2,048 tokens per slot and scores the corpus.

## Huge pages and background compaction

`HugePages_Total: 0` is normal. Qualified TP2 shares about 136 GiB of CPU expert weights and reads Engram from files. The separate four-card host-table experiment requests transparent huge pages. Neither consumes a static HugeTLB pool; reserving 160 GiB would leave only 87 GiB for ordinary allocations here.

If updates slow despite free RAM, compare `kcompactd0` CPU time with gaps at the [same reply positions](../evidence/e60/README.md#e60f3-identical-replies-slowed-during-compaction). Flat `compact_stall` rules out new **direct** stalls, not background compaction. Serial loading didn't eliminate the penalty. Keep normal cleanup; avoid global cache drops, restarts to find a quiet run and [unverified memory tuning](../plan/RESEARCH.md#which-memory-controls-reach-tp2).

## Slow loading, prefill or decode

Launch with `scripts/serve.sh tp2 --wait` or `scripts/serve.sh tp3 --wait`. If you omitted `--wait`, run the printed `wait-ready.py` command in the same environment. It checks the existing server without starting another container.

TP2 checks a reply, requests eviction of the 46 ordinary shards without touching Engram and primes a full chunk plus a tail. Only non-strict checks allow `--keep-shard-cache` and `--no-prime`. TP3 checks a short stream without the long prime.

| TP2 symptom | What to check and change |
|---|---|
| Weight progress finished but startup hasn't | Copies and conversion can outlast iteration. Keep `SERIAL_SHARD_LOAD=1` (serial opens, parallel copies). [E72a](../evidence/e72/README.md#e72a-time-outstanding-work-not-just-the-progress-bar) saved 59–75 s with packed Engram. The old 10–30 min estimate included a separate four-card 189 GiB host-table copy. Readiness times out after an hour by default. |
| First long prompt costs ~20 s extra | Look for `_hc_mix_reduce_sinkhorn_kernel` compiling for ~14 s and a lazy expert runner. Check `primed:` and the persistent `KERNEL_CACHE_DIR` mount (`~/.cache/dsv41-recipe/kernel-cache`, root-written; empty disables it). [T3.10](../evidence/t310/README.md) measured 16K first use at 7.8 instead of 24–25 s. Cold Engram alone cost 1.7–3.1 s. |
| Prefill near 200 W/card, 262K × 4 takes 320 s | Check `fincore` and `dropped … non-Engram shards`. In T3.10, 73 GiB of stale pages limited Engram to ~10 GiB. Real text touched ~190 KiB of pages per fresh token. Targeted `DONTNEED` brought stress down to 257 s and 16K prefill from 3,311 to 4,248 tok/s. |
| `Using default W8A8 Block FP8 kernel config` | Missing device/shape JSON cost 40 ms of a 70 ms step in E20. Restore overlay 0004's seven `[32,32]` configs and SM120 `SPLIT_K`/`SWAP_AB` support. After changing TP, [retune](../kernels/e20/tune_w8a8_block32.py) in the container for the new sharded shapes. Expect `Using configuration from …` per shape. |
| C3 slower than C2 | A derived `[1,2,4]` capture list pads three rows to four. Restore `CUDA_GRAPH_BS="1 2 3 4"` (`--cuda-graph-bs-decode`); confirm `bs=[1, 2, 3, 4]` in capture logs. E26 C3 rose from 38.3 to 49.0 summed tok/s. Recheck every width for [row corruption](#check-every-batch-row). |
| Raising `KT_CPUINFER` leaves GPUs idle | Workers beyond physical cores compete with launch threads on SMT siblings. On the 9955WX, 24 workers lost 12%; 30 fell to 4.9 tok/s. Keep 16, `HOST_THREAD_CPUS=auto` and SMT on. Don't overlap worker CPUs with scheduler, Python, NCCL or Engram threads. |
| `kt-cpu-per-step.sh` always reports 16 busy threads | Workers spin for 50 ms between jobs. CPU time counts waiting. Sample socket traffic with `python3 scripts/hsmp-clocks.py --watch 1 --n 45 --json out.json` during decode. E26 measured 98 GB/s against the then 125 GB/s two-CCD ceiling; socket totals don't isolate the experts. |

## Wrong answers and failed requests

### Same prompt, different greedy answers on TP2

Check `fused_finalize=0 sort_decode_topk=1` in `resolved:`. FlashInfer fused finalize and indexer order past 512 tokens made GPU reductions vary. Keep `SGLANG_FLASHINFER_MOE_FUSED_FINALIZE=0` and `SGLANG_DSV41_SORT_DECODE_TOPK=1` (0053–0054). [The drafts-off comparison](../evidence/t315c/README.md) found no measurable throughput cost and −0.0003 nats/token.

Repeat `python3 scripts/greedy-drift.py --output drift.json` on an idle server; it flushes the prefix cache. Hold the prompt, concurrency and profile fixed. Switching from `adaptive` to `qualified` changes placement as well as verification, so don't require identical answers across profiles.

`identical=True … bitwise=False` can mean **logprobs only**. [E42](../evidence/t315e/README.md) found an exact fp32 tie at positions 512/513 in layer 36's ranking after a 14,775-token prompt. One rank sometimes chose differently in service despite identical logits, patch 0055 and zero flips in 12,800 offline replays. Logprobs moved by ≤0.051; the argmax never changed. The production trigger remains unknown. For a new case, bind-mount a private dump directory under `PROFILE=developer`, set `SGLANG_DSV41_STEP_FINGERPRINT_DIR` to its container path and run `scripts/fingerprint-diff.py` on the host directory. Don't benchmark with recording on.

### `NGRAM=1` passes NLL but adds a seventh column to a six-column table

**Leave `NGRAM=0`.** [E43](../evidence/t39hb/README.md) found a 20.5-nat gap at token 20 and eight review flips above 0.5 nats versus one with drafts off. A warm corpus hid the rejected-row defect. Teacher forcing never rejects a draft, self-comparison can reproduce the same wrong token, and needles only check for the answer.

Before timing a speculative path, compare all four cold prompts against drafts off with `scripts/spec-consistency.py --flush-cache --output consistency.json`. Eager target reproduced the failure; overlap was off, KT reproducible, the offline C128 ring cleared and online C128 off. Suspects remain rejected c4 indexer writes, paged SWA and accepted `seq_lens`. No fix shipped: even with copy gains, review lost 26% and C4 lost 63%.

### HTTP 500 `NonFiniteLogits` or a sampling assert

On TP2, `KT_REJECT_NAN_ROWS=1` aborts only the NaN/+Inf row (500 or streamed error). Other rows continue. Rewriting bad values protects the sampler; −Inf grammar masks stay intact. **Don't retry, force a token or disable rejection.** Save the request and both ranks' `[non-finite-logits] rid=… row=… mode=…` lines from `docker logs dsv41-kt`. Without that marker, inspect the tokenizer-manager traceback for another 500.

In isolation only, launch with `PROFILE=developer KT_NAN_INJECT=row=1,bs=4,step=3,layer=20` and run `scripts/verify-nan-rejection.py --model dsv41-flash-hybrid`. [E24](../evidence/e24-nan/c10/README.md) expected one abort, three successes, then four clean requests and healthy service. Never inject during measurement.

Older `probability tensor contains either inf, nan or element < 0` crashes often surfaced at the **next** sync in Engram. Save logs before removing the failed container. Check for [Xid 43](#hardware) before relaunching.

| Reproducer | What distinguished it |
|---|---|
| E20: intermittent first mixed batch, both ranks | All 70 tuned GEMM checks were finite. Untouched `torch.empty` split pages could contain FP8 NaN bytes `0x7F`/`0xFF`. Zero-fill (0005) passed the reproducer. A Triton prefill comparison can isolate the SM120 kernel if it recurs. |
| E21: first four-row decode at deferral D ≥ 5 | KT bug C explained the assert. Patched D=5 survived 61K tokens but failed quality: ΔNLL +0.00287 vs 0.002 limit, greedy drift after 9–39 characters in that test. D=6 lost 0.23 nats. Keep `KT_MAX_DEFERRED=4`. |
| E22c: D=4, `#new-token: 1024` | The scheduler logged padded lengths after the forward. Only 4 × 166 = 664 real tokens ran, below the 1,024 streaming threshold. This was the CPU path. Twenty matching batches stayed clean. E24 attributed it to bug C, **not bisected**; ~3M patched decode tokens showed no recurrence. |

For a soak, `PROFILE=developer KT_NAN_PROBE_MIN_TOKENS=1` distinguishes non-finite MoE inputs (attention/dense side) from bad outputs. It sees prefill and eager decode, **never captured replay**. `operation not permitted when stream is capturing` in `_nan_probe` means a host sync such as `.item()` ran during capture. Patch 0017 skips it; keep new probes capture-safe too.

## TP2 graph and kernel errors

Check the [overlay patch index](../patches/sglang/README.md#index) separately from the [KT image patches](../config/kt-kernel-patches/README.md). The overlay mounts at launch; KT changes require an image rebuild.

| Startup failure | Cause and fix |
|---|---|
| `ImportError: libnvrtc.so.12` in `deep_gemm` | Even `--no-deps` let the `kt-kernel==0.7.0.post4` wheel overwrite CUDA 13 DeepGEMM and downgrade `sgl_kernel` to 0.3.21. Rebuild with [the Dockerfile](../config/Dockerfile.dsv41-kt) and `prune_wheel.py`. `kt_smoke.py` checks 0.4.6.post1, `fp8_fp4_paged_mqa_logits` and no cu12 links. Don't downgrade CUDA or install `sgl-deep-gemm==0.2.0`. E17/E18 didn't use the overwritten modules. |
| `deep_gemm_metadata=None` | The SM120 Torch/TileLang fallbacks skipped metadata needed by the FP4 indexer. Check `--enable-deepseek-v4-fp4-indexer`, `SGLANG_OPT_USE_TILELANG_INDEXER=0` and `SGLANG_FP8_PAGED_MQA_LOGITS_TORCH=0` together. |
| `Unsupported BCG output type: LogitsProcessorOutput` | File-backed Engram breaks the graph. Overlay 0003 copies dataclass outputs between segments; 0011–0012 preserve per-field rows and verify width. Keep `breakable` on this fork. |
| `sparse_mla_sm120_prefill.cu dispatch_dsv4_dual` | FlashInfer 0.6.18 compiled extra pages of 64 or 2, not c1/c2's 256/128. Prefill above 64 query rows failed; decode accepts a runtime size. Overlay 0003 re-pages touched blocks to 64 with a separate `extra` buffer, costing ~2–3 GB/card. |
| `_count_mm_tokens_in_extend`: `NoneType` is not iterable | Eager target verification has no `extend_prefix_lens_cpu`, even when a text request carries multimodal metadata. Patch 0014 skips multimodal embedding for verify and decode/idle. The graph dummy had no multimodal input. |

### `KTContractError: layer N`

Keep overlay 0020's metadata checks. Silent casts or a wrong all-reduce group can corrupt the CPU contribution. Run `bash scripts/tests/run-kt-contract-tests.sh` with the recipe image and overlay, no GPU needed.

- **At load (`check_moe_topology`):** TP only, no expert parallelism. Match MoE and model TP groups; only rank 0 owns the KT wrapper. Other ranks contribute zeros until the reduction. GPU experts must be in `[0,384)` and deferral in `[0,6)`; launch guards are stricter.
- **At forward (`check_moe_boundary`):** require nonempty bf16 hidden states `[tokens,5120]`, integer IDs (int32/64) and floating weights `[tokens,6]`. Check verify row scaling, contiguity and a single CUDA device per rank. Fix the producing operation, not the contract.

## DSpark on: `illegal memory access` in `dspark_verify.py … breakable_cuda_graph.py replay → seg.replay()` on the first decode after a long prompt

E23 separated two TP2 faults. Prompts ≤512 tokens survived but tool calls broke. At 5,376 or 13,463 tokens the first verify crashed. Eager passed the same prompts; `CUDA_LAUNCH_BLOCKING=1` only identified replay.

**Bug A: garbled tokens and low acceptance.** Captured side-stream work wasn't ordered against the main stream. Acceptance was 0.26–0.57 vs 0.77 eager. Disabling overlap matched 171 tokens exactly. Check for `DSpark on SM120: multi-stream overlap forced off in code` before load. On [OverlapGateError](../evidence/t316-review-intake/c4-overlap-gate/launch-gate-check.txt), remove `SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=1`. Ordinary decode retains overlap.

**Bug B: Xid 31 in layer 0 on a second request or mixed batch.** `_split_kv_pages_to_64` grew the shared mask from 71 to 1,093–1,206 pages after capture. Replays wrote freed device memory. `positions`/`out_cache_loc` contained page marks (`65792` = `00 01 01 00`). `POST_REPLAY` didn't fix it; the index guard found no out-of-range indices despite FlashInfer lacking a positive upper-bound check.

Check for `[sm120-split] sealed page-split buffers` on both ranks before capture. Patches 0015/0022 retain old tensors, size buffers from real pools, guard page marks and forbid growth of sealed keys. On `SM120SplitBufferSealedError`, fix missing or resized pools in `reserve_split_buffers()`. **Never re-enable growth.** See the [crash and fixed excerpts](../evidence/e23-spec-decode/crash/).

For isolated graph diagnosis use `PROFILE=developer` and reproduce the relevant draft and placement settings:

- `SGLANG_BCG_DEBUG_EAGER=target` or `draft` tests one runner; `=1` does nothing. `EXTRA_SERVER_ARGS="--debug-cuda-graph"` keeps segmentation but runs ops eagerly. For full eager use `EXTRA_SERVER_ARGS="--cuda-graph-backend-decode disabled"`; the launcher's explicit backend beats the old disable flags.
- `SGLANG_BCG_DEBUG_SYNC=1` localizes the first failing segment. E23 used `EXTRA_DOCKER_ENV="SGLANG_BCG_DEBUG_LAYER_BREAKS=all SGLANG_SM120_IDX_GUARD=1"` for layer breaks and bounds checking. Use `SGLANG_BCG_DEBUG_INPUTS=1` to compare input bytes with allocation pointers and growth after capture.

### Bug C: C4 segfault in `cuGraphLaunch` or Xid 31 `ENGINE CE4 … VIRT_WRITE @ 0x0`

If C1–C3 pass but rank 0 dies at C4, check **pinned host buffers**. In E23 the pre-segment sync passed and `KT_MAX_DEFERRED=0` still crashed. FlashInfer autotune requested 4 × (5 + 1) = 24 verify rows before registration. The graph retained KT's temporary copy and callback pointers; capture at 18 replaced the tuple. `[6,12,18]` was cached, 24 missing. Neither deferral nor bug B explained this.

KT patch 0001 promotes registered temporaries to permanent buffers and retires replaced eager buffers behind CUDA events so CPU callbacks finish first. [R3](../evidence/e23-spec-decode/r3/) went from an immediate C4 segfault to 3/3 probes at D=0 and a clean D=4 matrix. Patch 0002 and overlay 0018 now fail fast. **Don't bypass `KT_BUF` assertions.**

| Message | What to correct |
|---|---|
| `capturing unregistered kt buffer size` | Register every runner's token counts before FlashInfer autotune. For fixed verification the width is `bs × (K+1)`. Check `KT_BUF capture sizes registered … now=…`. |
| `temporary allocation during CUDA graph capture` | Warm up the exact capture shape eagerly. Check padding and `captured_req_width`. |
| `promote temp buffer bs=N` | The patch rescued an early allocation. This warning isn't expected on a healthy launch. Find the forward preceding registration. |
| `were never registered` or `have no graph-owned kt buffer` | Match `kt_capture_token_sizes()` to actual runner widths. Every captured count must appear in both `registered` and `cached` in `KT_BUF post-capture`. |

## C4 decode drops from ≈ 148 to ≈ 50 tok/s after the bug C patch — and four identical greedy prompts in one batch return four different answers on the old build

**Historical correction, not a 1214 throughput target.** With drafts off, recycled pinned pages stayed mapped. The batch-four graph computed CPU experts for row 0 and returned stale bytes for rows 1–3. C3 padded to four. Restoring pristine `experts_base.py` restored the false speed; a fresh permanent tuple was as slow as promotion. The extra time was inside graph callbacks, not Python.

Discard E19–E23 R0 C3/C4 decode figures, not C1/C2, prefill or single-row NLL. Patched C4 was 50.8 summed / 47.0 wall tok/s. Identical prompts bought only 11% over distinct: the CPU cost followed token–expert evaluations, not unique experts. See the [benchmark erratum](BENCHMARKS.md).

### Check every batch row

Before accepting a speedup, run `scripts/verify-batch-consistency.py --model dsv41-flash-hybrid --same-prompt --flush-cache --concurrency 4` on isolated TP2. Repeat for each captured width. Flushing removes the reference/repeat cache asymmetry. Default minimum shared prefix: 40 characters against the single-row reference and between rows. Staggered admissions can legitimately differ later.

[Unpatched rows](../evidence/e23-spec-decode/r3/batch-consistency/) diverged at character 16 or lost the prompt entirely. Patched C3 matched byte-for-byte; C4 shared at least 225 characters. The original 12-token test only read row 0. Neither `verify.py` nor single-request NLL tests concurrency.

## Misleading TP2 profiles

| `/start_profile` symptom | Check and fix |
|---|---|
| HTTP 200, `step-profile.py` says `no GPU events` | CPU events without kernels or GPU copies suggest CUPTI didn't attach. `CPU,CUDA` didn't fix it. Cause unresolved. Check driver profiling permissions; try profiling before the first benchmark and `PROFILE=developer EXTRA_DOCKER_ENV="KINETO_LOG_LEVEL=2"`. E20's 470 µs wait measured D=0, not D=4. |
| 182 ms steps at 30 tok/s | CPU tracing instruments KT callbacks and Python launches. E26 GPU-only (`"activities": ["GPU"]`) still cost ~1.8×. Use `gap-context.py` for patterns and unprofiled `bench-decode.py` for wall time. Subtract `gpu_busy` (union of intervals); summing overlapping categories double-counts work. |
| Eight steps include prefill, or 79 all-reduces instead of 80 | `num_steps` counts scheduler iterations. Start after first text or separate prefill before averaging. E30 split at the last gap >3 ms and divided decode reductions by 80. Don't reuse that divisor blindly: [E61](../evidence/e61/README.md#gpu-1-waits-before-the-expert-results-arrive) counted 83 on ordinary steps and seven more with K=5. |

## Hardware

- **GPU0 reads 100%, P0, ~94 W, 2 MiB with no model:** after a device assert check `journalctl -k` for Xid 43 and `nvidia-smi` for clients. A faulted channel can pin clocks despite normal GEMM/copy speed. A new context won't clear it. Only with all workloads and display users stopped, reset the affected card (`sudo nvidia-smi --gpu-reset -i 0` for GPU0) or reboot. A kiosk such as `cage` can hold both devices. Restore any stopped display and verify idle near 0%, P8, ~25 W.
- **325 W cap disappeared:** reboot restores 300 W here, also the 1214 comparison setting. Check `nvidia-smi --query-gpu=index,power.limit --format=csv` before comparing. For an intentional 325 W trial, check [power and cooling](HARDWARE.md) before applying `sudo nvidia-smi -pl 325` or the optional `gpu-power-limit.service`.
- **`Global Memory Interconnect PCS Unit … Corrected error` flood:** [E27](../evidence/bios-trials/2026-09-23-boot4-t3f1-fclk2100/mce-summary.txt) saw Bank 16, code 6, ~500/s at FCLK 2100 with Auto voltages despite clean DRAM EDAC. The fabric was retrying. Stop the trial on any MCE. Don't add voltage. Restore the last known-good BIOS profile (then slot 2, FCLK Auto/2000), cold boot and check `scripts/hsmp-clocks.py`, EDAC `ce_count`/`ue_count` and `journalctl -k -b 0` for expected clocks and zero errors. Inspect `-b -1` for the failed boot. Redact PPIN and hostname; record the failure per the [BIOS guide](BIOS-OPTIMIZATION-GUIDE.md).

## Evidence and CI

For `FAIL evidence manifest: …`, run `python3 scripts/evidence_manifest.py show`. Compare the recorded container ID with the running one. `verify PATH` recomputes a manifest hash; `check-evidence evidence/` checks sibling stamps.

| Error | Fix |
|---|---|
| `no manifest at …` | Launch through `scripts/serve.sh`. Check `scripts/evidence_manifest.py show --recipe tp3` (or `tp2`). If using a custom directory, give standalone probes `EVIDENCE_MANIFEST=/absolute/path/to/current.json`. `none` explicitly records an unmanifested run. |
| `different container` or `cannot be inspected` | Restore inspection or relaunch. `EVIDENCE_MANIFEST_ALLOW_STALE=1` records `allowed_stale`, not a match. |
| `a different manifest` | Keep one launch per output directory. Start a fresh directory, never overwrite its `manifest.json`. |
| `content hash does not match` | The file changed. Rerun rather than patching the hash. Don't edit signed-off evidence to make a check pass. |
| `possible identifier or secret` | Scrub home paths, hostnames, LAN addresses, GPU UUIDs, PCI IDs, serials and tokens before publishing. Use placeholders, not scanner exceptions. |

## Retired workarounds (what an old evidence README or launch log may still show)

| Old TP2 setting | Replacement |
|---|---|
| `KT_B2_UVA_EXPERTS`, `KT_B2_MAX_TOKENS` | E30 rejected direct UVA experts. Overlay 0029 removed them. Unset both; even zero is refused. |
| `SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=0` by hand | Patches 0021/0036 enforce this for DSpark/NGRAM on SM120, not plain decode. |
| `KT_NAN_PROBE_MIN_TOKENS=1` in release runs | Patch 0050 handles per-request rejection. Probing and injection are developer-only. |
| Bind-mounting `experts_base.py` | The image builds in KT patches 0001–0003. |
| `ALLOW_UNTESTED_FIT=1` | Use the measured ladder. Ordinary guards reject >226 GPU experts at chunk ≥4096, >219 at ≥8192 and fixed DSpark above 208. The bypass is developer-only. |
| `KT_ALLOW_UNSAFE_DEFERRAL=1` | Developer-only. Keep D=4 for quality. |
| 226 GPU experts / chunk 4096 by default | E34 moved to 219 / 8192. The old pairing remains a measured single-slot fallback with matching placement. |
| Shell `${VAR:-default}` and unchecked overrides | Use [typed settings](CONFIG.md#configuration-rules). `ALLOW_UNKNOWN_KNOBS=1` is developer-only. |

## SM120 reports from other stacks

These are leads from vLLM issues #47266, #56700, #30135 and the 0xSero SGLang recipe, **not** default changes for Flash-1214. Confirm the backend before applying a workaround.

| Symptom | Check and isolate |
|---|---|
| Startup hangs without log progress | Test disabling only the affected DeepGEMM or FlashInfer autotune. Otherwise keep backend selection automatic. |
| Capture crashes | Check memory and graph support. Compare eager mode (`--enforce-eager` in vLLM); expect slower decode. |
| Wrong answers only beyond 100K | Check FP8 KV scale layout against a fixed build or BF16 where supported. On a 262K TP2 server run `scripts/verify.py --url http://127.0.0.1:8000 --context 262144`. |
| Slow MXFP4 experts | Check logs for Marlin fallback instead of native grouped FP4. Compare FlashInfer MXFP4. |
| PCIe NCCL hang or all-reduce error | Check `nvidia-smi topo -p2p r` for `OK`. Test `--disable-custom-all-reduce` in vLLM. |
| Sparse MLA dispatch failure | Check head configuration and SM120 coverage in the FlashInfer build. The four-card recipe used SGLang's preview image. |
