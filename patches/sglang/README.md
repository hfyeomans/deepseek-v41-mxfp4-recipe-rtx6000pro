# SGLang overlay as a patch series (T3.24c)

Everything this recipe changes in SGLang, as `git format-patch` files on top of one upstream commit. With this directory, the public `dev-dsv41` image and the model snapshot, the exact serving stack can be rebuilt without access to the local overlay clone. The kt-kernel side of the hybrid is a separate, much smaller series in [`config/kt-kernel-patches/`](../../config/kt-kernel-patches/) (three patches applied by `config/Dockerfile.dsv41-kt`).

| | |
|---|---|
| Upstream base | `sgl-project/sglang` commit `da64c5cbb8cf6bfd39be19da43573fdfd484c43a` — "[DSV4.1] Support raw-index output in TopK v2 (port of #33672) (#39098)", the commit the `lmsysorg/sglang:dev-dsv41` image was built from (`ai.sglang.build.commit` label; see `PROVENANCE.md`) |
| Overlay branch | `dsv41-kt-hybrid` in the local clone `~/dev/src/sglang-dsv41-overlay` (no fork, no push) |
| Exported head | `4cdeec69ca0bca7ece7eb376d7fedb37e50d7c32`, tree `0b416cc0a416ba0b2418ae28b467f9fdc34dd3ea`, 69 patches. The `recipe-2026-10` tag stays at `682fc6a0` (0050). See [SERIES.env](SERIES.env) and the index below. |
| Commits as written | no history rewrite: author, dates and messages are the overlay's. A themed rebase into ≈ 8 reviewable units is **T3.24c-ii**, an owner decision |

## Apply

For a new TP2 install, run this from the recipe root. It checks out the base in the launcher's default directory, applies the patches and verifies the resulting files. Set `OVERLAY_DIR` to an unused absolute path for a side-by-side install and keep it exported for TP2 only.

```bash
(
  set -eu
  source patches/sglang/SERIES.env
  dest=${OVERLAY_DIR:-"$HOME/dev/src/sglang-dsv41-overlay"}
  mkdir -p "$(dirname "$dest")"
  mkdir "$dest"
  git -C "$dest" init -q
  git -C "$dest" fetch --depth=1 https://github.com/sgl-project/sglang.git "$OVERLAY_BASE"
  git -C "$dest" checkout --detach "$OVERLAY_BASE"
  git -C "$dest" -c user.name=recipe -c user.email=recipe@localhost am "$PWD"/patches/sglang/*.patch
  test "$(git -C "$dest" rev-parse 'HEAD^{tree}')" = "$OVERLAY_TREE"
  echo "Verified $PATCH_COUNT patches in $dest"
)
```

**Upgrading:** stop the server first. From a clean TP2 freeze checkout at 0067 (tree `c9466ef45ee56540f5f5d4ec0ccf74c561df2415`), run `git am /path/to/recipe/patches/sglang/006[89]-*.patch`. From 0064 use `006[5-9]-*.patch`, or from 0066 use `006[7-9]-*.patch`. Verify the resulting tree as above. No image rebuild is needed.

**Keyed TP2 launches require 0068 and 0069.** The earlier file mount protected the process arguments but SGLang could still print the bearer token in startup logs and return it in `/server_info`. Rotate keys used with those builds. The launcher checks the mounted source files because `git am` can change commit IDs.

Only `python/sglang/` is mounted at runtime. [`scripts/serve-hybrid.sh`](../../scripts/serve-hybrid.sh) bind-mounts `$OVERLAY_DIR/python/sglang` read-only over `/sgl-workspace/sglang/python/sglang` inside `dsv41-kt:recipe`, so a checkout produced by the commands above can serve by setting `OVERLAY_DIR` to it. `config/Dockerfile.dsv41-kt` builds the image (base image digest + pruned kt-kernel wheel + the kt patches); the overlay is applied at run time, not build time.

## Keep in sync

- `bash scripts/export-sglang-series.sh` re-exports the branch (deletes the old `*.patch`, rewrites `SERIES.env`). Run it after every overlay commit that a recipe commit depends on.
- `scripts/tests/check-sglang-patch-series.sh` (in `scripts/ci.sh`) applies the series onto a clean `da64c5cb` checkout in a temporary shared clone (≈ 1.5 s) and fails when the tree hash differs from `SERIES.env`, or when the overlay branch has moved without a re-export. It exits 3 (skipped) on a machine without a git checkout that holds the base commit.
- The ci.sh identifier scan covers these files; the overlay commits contain no home-directory paths or host identifiers.

## Index

Recipe tasks and experiments are in `plan/TASKS.md` and `plan/ROADMAP.md`; the upstream-candidacy column is the unit in [`docs/research/OPEN-SOURCE-PLAN.md`](../../docs/research/OPEN-SOURCE-PLAN.md) §3 (PR n = numbered candidate, *diag* = opt-in diagnostics, *RFC* = "later, as design discussions", *local* = recipe-only, not meant for upstream, — = landed after the plan's last classification pass).

| # | Overlay commit | Change | Recipe task / experiment | OPEN-SOURCE-PLAN |
|---|---|---|---|---|
| 0001 | `3805730e` | Compact CPU-expert view for kt-kernel EP; kt-kernel 0.7 API; `fuse_routed_scaling_factor_in_topk=False` | E17 | RFC |
| 0002 | `a1ca246a` | Engram `layout=file`: tables stay in the checkpoint shard, rows fetched per step | E18 | RFC |
| 0003 | `cd55166a` | Breakable-graph (BCG) dataclass outputs; `extra` KV pools re-paged to 64 rows for FlashInfer SM120 sparse-MLA prefill | E19 | early fix |
| 0004 | `32a25f37` | Seven tuned W8A8 block-FP8 `[32,32]` Triton configs for RTX PRO 6000 Max-Q; SPLIT_K/SWAP_AB kernel allowed on SM120 | E20 | PR 1 |
| 0005 | `1d6a98d3` | Zero-fill the SM120 page-split scratch (stale bytes decoded to FP8 NaN) | T3.6d2 | PR 3 |
| 0006 | `11e7f745` | kt expert deferral with the compact CPU view | E21 | RFC |
| 0007 | `0138c6ad` | Layerwise streamed GPU prefill coordinator for CPU experts (`KT_GPU_PREFILL_MIN_TOKENS`) | E22b | RFC |
| 0008 | `670994ac` | `KT_NAN_PROBE_MIN_TOKENS` per-layer non-finite probe | E22d | diag (not ready) |
| 0009 | `6032dd44` | Prefill-graph breaks kept out of the speculative TARGET_VERIFY step | E23 | early fix |
| 0010 | `3b1fedce` | Low-ratio source-projection break is prefill-graph only | E23 | early fix |
| 0011 | `71645529` | BCG dataclass outputs keep per-field row counts | E23 | rides with PR 4 |
| 0012 | `95f2fe3d` | BCG output cap scales with `captured_req_width` | E23 | rides with PR 4 |
| 0013 | `b457c4e6` | `SGLANG_BCG_DEBUG_SYNC` fault attribution; nested breaks run eagerly under `--debug-cuda-graph` | E23 R1 | diag |
| 0014 | `4685955e` | `SGLANG_BCG_DEBUG_EAGER=draft\|target`; verify skips the mm-embedding path | E23 R1 | diag |
| 0015 | `838490a6` | SM120 page-split never frees graph-captured buffers; pre-sized from pool geometry | E23 R3 | PR 4 |
| 0016 | `07f4aef0` | Debug sync before segment 0 (fault inherited from the preceding eager step) | E23 R3 | diag |
| 0017 | `cad73914` | NaN probe skipped while a CUDA graph is capturing | E22d / E23 | diag |
| 0018 | `8ad514ed` | kt capture sizes registered before the eager autotune forward; captured ⊆ registered ⊆ cached assertion | T3.16c | SGLang half of PR 5 |
| 0019 | `7e41317e` | B2 direct-UVA experts (`KT_B2_UVA_EXPERTS`) — superseded by 0029 | T3.18 / E30 | local (retired) |
| 0020 | `b93cb915` | `kt_contract.py`: executable SGLang→kt boundary and rank-topology contract | T3.16d | RFC |
| 0021 | `5b531732` | Multi-stream overlap forced off for DSpark on SM120; explicit `=1` refused (Bug A) | review C4 | overlap-gate PR |
| 0022 | `9ecd54a6` | `reserve_split_buffers()` seals the page-split buffers; a later grow raises | review C5 | follow-up to PR 4 |
| 0023 | `e66d44fb` | `KT_TIMELINE=1` per-layer decode timeline + recorded-tensor dump | T3.19a | diag |
| 0024 | `9fc14817` | `CpuExpertProvider` / `BufferLease` / `ForwardLedger` seam around `KTMoEWrapper`; C3 remainder asserts | T3.19b | RFC |
| 0025 | `1953a92e` | `_TORCH_INDEXER_SCORE_BUDGET_BYTES` 1 GiB → 256 MiB | E34a | PR 6 rider |
| 0026 | `c639cbee` | Dense fp4 indexer prefill scoring tiled over query rows under the score budget | E34b | PR 6 |
| 0027 | `d6811728` | Prefill candidate masks published at block granularity | E34b-ii | PR 6 |
| 0028 | `095789db` | Runner-owned kt state (`KtRuntime`), explicit `CompactMXFP4Loader`, no module registry | T3.19c | RFC |
| 0029 | `b6c76738` | Remove the B2 direct-UVA residue (ledger G2) | T3.16j | local |
| 0030 | `bc73ef8d` | Streamed prefill as `PrefillPipeline` + `LayerwisePrefillCoordinator` (`kt_prefill.py`) | T3.19d | RFC |
| 0031 | `b6dc5173` | Prefill candidates published as block-ID lists | E34e | PR 6 |
| 0032 | `2323052b` | Persistent FlashInfer CUTLASS MXFP4 workspace per device | E34d-v (i) | — |
| 0033 | `e5f60f54` | Indexer pool gathers fp4 key rows by page/offset | E34d-v (ii) | — |
| 0034 | `f18dc961` | bf16 hc stream passed to `hc_combine` at the model tail | E34d-v (ii) | — |
| 0035 | `1eeb48cd` | Streamed expert scales converted to E8M0 in place on the landing zone | E34d-v (ii) | — |
| 0036 | `16260ad3` | Overlap gate also forces multi-stream overlap off for NGRAM on SM120 | T3.9h | overlap-gate PR |
| 0037 | `84cd3ec4` | `deepseek_v4_hook`: NGRAM speculation admitted on probation | T3.9h (n-gram rejected) | local |
| 0038 | `eeb5320c` | V4.1 feature guard admits NGRAM beside DSpark | T3.9h (n-gram rejected) | local |
| 0039 | `30e8c412` | Optional `expandable_segments` after CUDA-graph capture (`SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE`, the "lever") | T3.31 idea 8 | — |
| 0040 | `ff516964` | Engram file layout: ahead-of-use row fetch for the second Engram layer (`SGLANG_DSV41_ENGRAM_FILE_PREFETCH`) | T3.20 / E36 | RFC (Engram) |
| 0041 | `53714776` | One post-hasher break starts every Engram layer's fetch; layer breaks only join | T3.20 round 2 | RFC (Engram) |
| 0042 | `88b2f081` | Engram pinned staging allocated on the launch thread; worker CPU-only (capture-safe) | T3.20 | RFC (Engram) |
| 0043 | `ad973440` | One ahead worker shared by every Engram table | T3.20 | RFC (Engram) |
| 0044 | `99128a7e` | One C++ `FusedMoeRunner` per routed-expert count | T3.8b (qualification serve) | — |
| 0045 | `755fe3f0` | `vl_routing` reports routed ids to the expert-distribution recorder | T3.8b | — |
| 0046 | `c777da2d` | `kt_remap.py`: per-layer expert remap at load (`--kt-expert-map`), compact loader explicit order | T3.8b | — |
| 0047 | `9d481b0b` | Engram: hash and fetch the chunked request's next prefill chunk from the post-hasher break | T3.20 (c) | RFC (Engram) |
| 0048 | `a8537fe7` | `kt_prefill`: shared weight arenas replace the kt export (pairs with kt patch 0003) | T3.39 window 2 K2 | — |
| 0049 | `124ca1de` | `kt_prefill`: down scales staged as whole rows in one copy, sliced on device | T3.39 window 2 qual | — |
| 0050 | `682fc6a0` | Sampler/scheduler: a NaN/Inf logits row aborts that request, not the server | T3.13 / C10 | — |
| 0051 | `90ae890e` | `tokenizer_manager`: clamp `max_new_tokens` to the remaining context instead of HTTP 400 (`SGLANG_DSV41_CLAMP_MAX_NEW_TOKENS`) | T3.35 | upstream candidate |
| 0052 | `05f9e88b` | `server_args`: read the bearer token from the file named by `SGLANG_API_KEY_FILE` when `--api-key` is absent, so the key is on neither the argv (`ps`) nor the env (`docker inspect`) | T3.43c / R23 | upstream candidate |
| 0053 | `e07379c6` | `deepseek_v4_backend.py` `_low_ratio_index_topk_decode` + `environ.py`: `SGLANG_DSV41_SORT_DECODE_TOPK=1` (default 0) sorts each decode row's sparse top-k slots descending (padding stays last) before attention, because `topk_v2` emits the same set in a run-dependent order past 512 entries and the SM120 sparse decode kernel is order-sensitive; with `SGLANG_FLASHINFER_MOE_FUSED_FINALIZE=0` greedy decode becomes bit-reproducible (E39 later found a kernel-side tie residual past ~14K tokens, T3.15d) | T3.15b / E38 | upstream candidate (the top-k kernel could emit sorted output instead) |
| 0054 | `743f8fa9` | `deepseek_v4_backend.py` `_low_ratio_index_topk_decode`: with the 0053 lever on, select *logical positions* first (`page_table=None`), sort those, then map to KV slots through `filter_topk_pages` (the route the candidate-consuming layers already take), so the attention order depends on the request's tokens and not on the KV allocator's slot numbering. Residual run-to-run jitter past ~14K tokens is the kernel's arrival-order tie-break (T3.15d, upstream #35257), not this sort | T3.15c / E39 | upstream candidate |
| 0055 | `a8804318` | `topk_impl.cuh` (DSV4 `topk_v2` JIT header): exact, deterministic top-k — 64-bit `exact_bin << 32 \| ~idx` key so final-round ties rank by `(value desc, idx asc)`, per-round byte refinement in the register / streaming and persistent-cluster paths instead of the 2,048-candidate truncation, warp-aggregated histogram adds; 0/29 set moves on every tie case, tie-free rows unchanged in time | T3.15d / E41 | upstream candidate (sgl-project/sglang #35257) |
| 0056 | `8b86a84f` | `dsv4/step_fingerprint.py` (new) + `deepseek_v4_backend.py` + `environ.py`: `SGLANG_DSV41_STEP_FINGERPRINT_DIR` (default unset, zero cost) — per-step, per-layer, order-independent fingerprints (bit-pattern sum / sum of squares) of the decode indexer input, logits, selected slots, sparse q and o, written per rank as `<dir>/rank<r>.pt`; graph-capturable (device-side accumulation, no sync) | T3.15e / E42 | diagnostic, local |
| 0057 | `833dc954` | `step_fingerprint.py`: the scalar record under CUDA-graph capture uses a device fill instead of an H2D copy (capture-safe) | T3.15e / E42 | diagnostic, local |
| 0058 | `3caa0182` | `step_fingerprint.py` + `environ.py`: `SGLANG_DSV41_STEP_FINGERPRINT_TRIGGER_SEQ_LEN` — when row 0's compressed indexer length equals the value, also dump that step's full top-k input row and selected set for every indexer source layer (ring of 128) | T3.15e / E42 | diagnostic, local |
| 0059 | `0887a342` | `ngram_worker.py`: chain-only verify when the KV pool has no `move_kv_cache` (DeepSeek-V4): `chainify_drafts()` refuses breadth ≠ 1, skips the KV move, clears the rejected rows' offline C128 slots. Fixes the T3.9h crash; E43 found a residual verify-path state defect under rejected rows (the `NGRAM` knob stays off and is not recommended) | T3.9h-b / E43 | diagnostic, local |
| 0060 | `d00e8e30` | `fp8_kernel.py` + `fp8_utils.py` + `environ.py` + `configs/gemv,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Max-Q_Workstation_Edition,dtype=fp8_w8a8,block_shape=[32, 32].json` (new): `SGLANG_DSV41_FP8_GEMV` (default off) — at decode M ≤ 4 a plain FP32-FMA row-dot GEMV (`fp8_gemv_dsv41`, both block scales folded into the activation, optional SPLIT_K) replaces the E20 tensor-core tiles for the 23/28 (shape, M) winners of a 423-config sweep (per call +3…+51 % (+12…+51 % at M = 1), e.g. 16384×1280 M=1 26.9 → 14.5 µs); the five losers keep the Triton GEMM. Serve-level: C1 +1–2 %, C4 flat (E44) | T3.41 / E44 | upstream candidate (SM120 GEMV path) |
| 0061 | `deec7a6f` | `topk_impl.cuh` + `topk_v2.cuh` + `test_topk_v2.py`: fixes the cluster (DSMEM) refinement path of 0055's exact tie handling — each rank now folds its key AND/OR locally and publishes one slot that rank 0 reduces (many-warp 64-bit DSMEM atomics into one word lost updates), peers no longer read rank 0's counts after it may have exited (the small-batch INDICES mode and the persistent kernel), and every cluster kernel ends on a cluster barrier. Found by forcing `SUPPORT_CLUSTER` on SM120 (upstream enables the path on SM90/SM100 only): stock forced 288 pass, patched forced 156 fail → 302 pass; default path 302 pass; probe 72/72 exact and stable (stock 13/72). Appends a regression test | T3.51 / E45 | upstream candidate — part of the #35257 patch |
| 0062 | `ffd2f9de` | Adapt the MIT-licensed Flash-1214 encoder (`8108c1f4`). Keep literal user text, tool results and assistant continuations distinct from template markers. Bind returned images in tool-call order. Retain the recipe's effort tiers. | [T5.3 / E51](../../evidence/e51/README.md) | local |
| 0063 | `6491d339` | Advise both pages when an Engram weight or scale row straddles a page boundary. No change to the gathered bytes. | [T6.2 / E54](../../evidence/e54/README.md) | local |
| 0064 | `396feb89` | Optionally gather each Engram row and scale from one packed page. Keep the loader on the checkpoint and use the original path when `ENGRAM_PACKED_DIR` is empty. | [T6.3 / E55f](../../evidence/e55/repeat/README.md) | local |
| 0065 | `60fde2a0` | Use each compact row's own request history for Engram lookups. | [T7.6d / E61d](../../evidence/e61/README.md#e61d-compact-verification-needs-per-request-boundaries) | local |
| 0066 | `6d5e3e29` | Use the same token owners in attention when requests verify different numbers of drafts. | [T7.6d / E61d](../../evidence/e61/README.md#e61d-compact-verification-needs-per-request-boundaries) | local |
| 0067 | `f4a1410a` | Release each compact KT layer's file handles immediately without a full heap scan. Keep the final collection. | [T7.7 / E72c](../../evidence/e72/README.md#e72c-release-each-layer-without-scanning-the-python-heap) | local |
| 0068 | `6dee155a` | Mask configured API keys and the TLS key password in logs and configuration readbacks. Preserve the actual values for authentication. | [T8.0d / E71](../../evidence/e71/README.md#switching-recipes) | upstream candidate |
| 0069 | `4cdeec69` | Read the bearer file before resolving server arguments. An explicit CLI key still takes precedence. | [T8.0d / E71](../../evidence/e71/README.md#switching-recipes) | local |
