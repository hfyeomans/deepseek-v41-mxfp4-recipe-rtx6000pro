# E69: native Flash-1214 on three 300 W GPUs

**All 15,360 routed experts fit on the GPUs. Four requests streamed together at exactly 262,144 tokens each on two starts.** The first cache budget only admitted three at that size. Use the [larger pool](#four-full-contexts-need-more-than-four-windows-of-cache) for TP3 experiments.

**Stable attention selection restored document replay.** With identical cache contents, [different tied positions survived](#decode-chose-different-positions-from-the-same-cache) on different requests. Ordering ties by logical position [fixed the live comparisons](#stable-cutoffs-repeated-all-16-document-continuations). [Intermediate trims](#every-trim-must-use-the-same-tie-order) also need that rule. See [E71](../e71/README.md) for the resulting build and its limits. TP2 remains the [default](../../docs/CONFIG.md#choose-a-tp2-profile).

## Check graph coverage before loading weights

The runs used [Hyperflare](https://github.com/NVIDIA/hyperflare-inference/tree/f8be69c0a6ad9082b40cc343681c7c7e7b682e80), [the community recipe](https://github.com/local-inference-lab/hyperflare-recipes/tree/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a) and [the same 48 checkpoint shards as TP2](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe). Use the [E68 build](../../plan/RESEARCH.md#hyperflare-on-two-and-three-cards) with separate staging, kernel and core caches. No expert offload, row sharding or speculation.

| Chunk | Required encoder-only sizes | Export observation |
|---:|---|---|
| 4,096 (default) | 3,072 / 3,584 / 4,096 | Stopped before tuning. Its prefill graphs jump from 3,072 to 4,096. |
| 3,840 | 3,072 / 3,584 / 3,840 | All three present. Graph construction finished in 52.1 s. |

The [TP3 policy](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/deepseek41/tp3_policy.py#L117-L141) requests extra graphs for chunks that do not need the final decoder work. [Ignition](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/ignition/components/capacity.py) changes the spacing between sizes from 512 to 1,024 at 4,096. The [validator](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/deepseek41/decoder_prefill.py#L77-L88) rejects the missing size. Changing the chunk preserves that check and requires no patch.

[CPU-only replay](graphs.jsonl) reproduced the failure with and without row sharding. It also found that 7,680 passes the size check. [On three GPUs](#larger-chunks-help-long-prompts-but-delay-four-16k-clients), that size shortened long prompts but delayed a peer's next token.

```python
from dataclasses import replace
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig, _default_parameters
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import encoder_capacities

for chunk in (3840, 4096, 6144, 7680, 8192, 9216, 12288):
    for shard in (False, True):
        p = replace(_default_parameters(), max_concurrency=4, prefill_chunk=chunk,
                    speculation=None, prompt_logprobs=True, row_shard_prefill=shard)
        c = PreparationConfig(parameters=p, devices=(0, 1, 2))
        try:
            print(chunk, shard, encoder_capacities(c.policy.prefill.prefill_skip_suffix,
                                                   c.prefill_capacities, chunk=chunk))
        except ValueError as error:
            print(chunk, shard, error)
```

## Tuning finished before the cleanup failure

At 3,840 the stock recipe finished tuning in 2,315.3 s (496/496 groups, 4,789 candidates measured, zero rejected). Then [TP3 cleanup](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/deepseek41/bootstrap.py#L1287-L1294) raised `AttributeError` on `session.clear_tuning_owners()`. No core was written. This was not a GPU allocation failure.

[Ignition already releases those objects](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/ignition/preparation/tuning.py#L645-L681) before `tune()` returns. The [one-line recipe patch](../../patches/hyperflare-recipes/0001-guard-tp3-tuning-cleanup.patch) calls the public cleanup hook only if present. It keeps example release and program reclamation intact. A CPU-only check with the installed `RecordedPreparationSession` reproduced the TP3 error, then passed with the patch for both tight and ordinary memory modes. The upstream test for sessions that do expose the hook still passed.

## Scoring needs equal Engram blocks

With cleanup fixed, compilation stopped at 4/36. The 2,048-token scoring graph divided the input into 768, 768 and 512 rows. [The reduction](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/deepseek41/engram.py#L4504) returned 768 × 25,600 values on the last call. They cannot fit a 512 × 25,600 view. Disabling prompt scores would have removed the fixed-token quality check.

The [scoring patch](../../patches/hyperflare-recipes/0002-align-engram-scoring-blocks.patch) uses the greatest common divisor of the graph size and block size when a short tail would remain. Here it processes eight equal blocks of 256 rows. Only the local, partial and projected buffers shrink. The lookup and mask still cover all 2,048 tokens. Full 3,840 and 7,680 graphs keep 768-row blocks.

The added test failed on the pinned source at 2,048 and passed with the other 19 scratch tests after the patch. A CPU shape replay also ran the prepared reduction for every scored size at both chunk settings. This checks dimensions, not numerical parity.

### What still fails on the newer recipe

**The Engram failure survives [recipe PR #478](https://github.com/local-inference-lab/hyperflare-recipes/pull/478).** On December 20 we changed only the Python recipe to [833a3a55](https://github.com/local-inference-lab/hyperflare-recipes/tree/833a3a55e13f2ea723dfac584da4484142b19cfe), retaining E69's installed Ignition and FlashInfer. All eight upstream `test_deepseek41_main_export_fixes.py` cases passed. They cover cleanup, collectives and the proposal gather. The [ladder check above](#check-graph-coverage-before-loading-weights) still failed at 4,096 with and without row sharding: 3,584 was missing. Report that separately.

Apply only the test hunk of recipe patch 0002. Run `python -m pytest -q tests/recipes/test_deepseek41_scratch.py`. The new test alone failed (37 passed): `2048 % 768 != 0`. Calling the prepared reduction on meta tensors then taking the [last block view](https://github.com/local-inference-lab/hyperflare-recipes/blob/833a3a55e13f2ea723dfac584da4484142b19cfe/hyperflare_recipes/recipes/deepseek41/engram.py#L4494-L4506) raised `shape '[512, 25600]' is invalid for input of size 19660800`. After applying the decoder hunk, **38/38 passed**. The reduction accepted every scored size at 3,840 and 7,680, using 256 rows only for the misaligned 2,048 case. This CPU reproduction makes 0002 a [standalone contribution candidate](../../plan/RESEARCH.md#which-hyperflare-changes-belong-upstream). It does not qualify a new GPU stack.

### The upstream export fixes also work on our pin in CPU tests

We backported only the recipe and tests from [8fc319d8](https://github.com/local-inference-lab/hyperflare-recipes/commit/8fc319d86a40ff8f0f095d1c07afbfa7879b9f20). With local patch 0002 and the E69 runtime and FlashInfer, **99 CPU tests passed** across `tests/recipes/test_deepseek41_{main_export_fixes,scratch,staged,hosts,dspark}.py`, including eight export fixes and 20 scratch tests. Both chunk sizes passed the same shape replay.

### Use upstream fixes for new TP3 exports

**Use #478 in place of recipe patches 0001, 0003 and [0004 for DSpark](../e70/README.md#upstream-478-replaces-the-local-dspark-workaround). Keep 0002.** The upstream code handles both cleanup hooks and restores each communication channel's wait limit after warmup. Start with a clean, separate recipe checkout. From this repository root:

```bash
set -euo pipefail
repo=${HYPERFLARE_RECIPES:?set this to the separate recipe checkout}
fix=8fc319d86a40ff8f0f095d1c07afbfa7879b9f20
test "$(git -C "$repo" rev-parse HEAD)" = 5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a
test -z "$(git -C "$repo" status --porcelain)"
git -C "$repo" fetch --no-tags --depth=2 https://github.com/local-inference-lab/hyperflare-recipes.git "$fix"
git -C "$repo" diff "$fix^" "$fix" -- hyperflare_recipes/ tests/recipes/ |
  git -C "$repo" apply - "$PWD"/patches/hyperflare-recipes/0002-*.patch
```

**Target only.** For [the greedy experiment](#reproduce-the-greedy-experiment), add recipe patch 0005, the same runtime and FlashInfer patches and `--no-mtp`. The [new signed export](recipe478.jsonl) reused all 135 weight and Engram files, warmed 27 forwards and captured 36 graphs per GPU. The same traced server completed 249 requests without failures, cache hits or substitutions. All 128 single-token probes, 4,096 greedy decisions and 24 stop checks passed. Sampling at 1 chose below the maximum on 87 of 1,024 decisions.

**This does not fix ranking.** Nine identical short prefill shapes produced six different answers, first differing at output token eight. The 128-token prefix repeated exactly twice. Scores changed at 4 of 519 positions for 520 tokens (two runs) and 1,515 of 2,047 for 2,048 tokens (three runs). Both first changed at input index 516. Keep the original measurements tied to their original builds.

## Graph capture needs both PCIe channels

With scoring fixed, all 36 graphs compiled. Capture failed before recording the first one. [The resident recipe](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/deepseek41/bootstrap.py#L3402-L3409) hands over a pair of communication channels: one for decode and one for larger prefill transfers. [Ignition](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/ignition/preparation/capture.py#L1259) calls `.capture(stream=...)` on a single object. The earlier offloaded TP2 export used one channel and never exercised this branch.

The [capture patch](../../patches/hyperflare-recipes/0003-capture-both-pcie-channels.patch) opens both capture contexts on the same stream and closes them in reverse order. A CPU replay reproduced the tuple error and checked separate, shared, single and absent channels, including cleanup on failure during entry and recording. The scratch, host and cleanup checks passed together (46 tests).

To reproduce the **original E69 baseline only**, apply the first three patches instead of [the backport](#use-upstream-fixes-for-new-tp3-exports). The experiment mounted the resulting `bootstrap.py` and `decoder.py` read-only. It did not modify Helios, the sampling policy or the TP2 export. The [fourth patch](../e70/README.md) applies to the original DSpark experiment.

```bash
git -C "$HYPERFLARE_RECIPES" apply --check "$PWD"/patches/hyperflare-recipes/000[1-3]-*.patch
git -C "$HYPERFLARE_RECIPES" apply "$PWD"/patches/hyperflare-recipes/000[1-3]-*.patch
```

## Resident experts still leave work for the host

The [checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/config.json) routes each token to **6 of 384 experts per layer**. It also has one shared expert per layer. The 40 layers contain 15,360 routed experts and 46,080 packed projection matrices. The [TP3 layout](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/docs/models/deepseek.md#L42-L60) splits each routed expert into three 768-wide slices. All three cards work on the same six selected experts. Each card holds **84.375 GiB of packed values** in this layout, rather than 128 whole experts per layer.

The 48 shard headers account for **475.24 GiB** of tensor data. These are selected source sizes from `data_offsets`, before conversion or replication. The [resolved placement policy](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/deepseek41/tp3_policy.py#L610-L650) explains why fitting all routed experts does not eliminate host traffic.

| Source tensors | GiB in checkpoint | 3,840-token export and serve |
|---|---:|---|
| Routed MXFP4 values | 253.125 | Each expert has two 2,304 × 2,560 byte matrices and one 5,120 × 1,152 byte matrix. Split rows for `w1`/`w3`, packed columns for `w2`. |
| Routed block scales | 15.820 | [Lossless CSF encoding](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/components/weights.py#L2123-L2131) changes storage size, not the MXFP4 values. |
| Engram values / scales | 183.111 / 5.722 | Disk-backed rows with a 32 GiB shared RAM cache. Keep scales in RAM in addition to the cache. |
| Input embeddings / vision and aligner | 1.233 / 0.904 | Read embedding rows from the host. Stage vision weights when needed. |

The loader reported **88.682 GiB of model tensors per rank**, excluding working space and KV cache. Neither prefill nor attention row sharding is enabled. The attention layout pads eight output groups to nine. Check for unequal useful work across ranks before treating a late arrival as a slow link.

On December 20 UTC, before the 3,840 export, the cache volume had 784 GiB free, host memory had 238 GiB available and the three Max-Q GPUs had 97,309 / 97,274 / 97,309 MiB free. CUDA reported peer access in all six directions. Driver 620.70.10 passed the IOMMU check. Flare reported six driver tuning settings absent or off, and could not verify PCIe ACS. No driver changes. The offline exporter had a 218 GiB memory limit, no container swap and a 1 GiB locked-memory limit. The source checkpoint was read-only. The TP2 export stayed on its own volume.

```bash
ignition export deepseek-v4.1-flash-1214 --config "$CONFIG" --gpus 0,1,2 \
  --max-concurrency 4 --prefill-chunk-size 3840 --prompt-logprobs --no-mtp --verbose
```

Each start verified five local development signatures and 460.5 GiB of stored data, then uploaded 36 graphs per rank. [Inspection of the signed core](layout.jsonl) matched all 46,080 projection ranges **on each rank** to their checkpoint slices. Each occupied a disjoint range in device memory. No external expert pools, asynchronous expert transfers or drafts. The runtime reported 90.45 GiB loaded per card before cache allocation.

## Four full contexts need more than four windows of cache

With 8,192 pages of 128 tokens, the normal stress test passed. Four distinct prompts of 253,242–253,924 tokens each generated 256 tokens and streamed together for 1.32 s. But when each client used the full window, the fourth waited for a slot. All four finished in both tests. **Counting completions alone would have missed the queue.**

| [Exact test](baseline.jsonl) | GPU pages | Peak active | Last first token | Four-way streaming | Updates per client between first and last shared sample |
|---|---:|---:|---:|---:|---:|
| `repeat` | 8,192 | 3 | 47.31 s | 0 s | 0 |
| `pad-a` | 8,704 | 4 | 38.44 s | 9.14 s | 961 |
| `pad-b` | 8,704 | 4 | 38.73 s | 9.18 s | 956 |

The only serving change was `--kv-cache-limit 1114112` instead of `1048576`. At the last shared sample on both restarts, requests held 8,192 pages, [snapshot backing](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/scheduler/cache_memory.rs#L674) took 457 and 55 were free. Host KV stayed at zero. The larger pool cost 66 MiB per GPU and left at least 3,115 MiB free. This is a tested budget for these prompts, not a minimum or a guarantee for arbitrary conversation histories.

For the exact test, build four prompts with [the stress generator](../../scripts/stress-kv-full.py) at 266,000, seeds 6910–6913. Insert single-token words before the question until `/tokenize` reports 261,120 tokens including the chat template. Use a fresh cache salt, thinking off, a common start barrier and 1,024 forced output tokens. Check actual usage and `finish_reason=length` for every client. Sample [active requests and held KV](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/server/metrics.rs#L1772-L1793) every 200 ms. Exclude reservations. Count only samples with four active requests between the latest first content event and earliest last content event. Both restarts had 46 such samples.

## TP3 baseline without drafts

Use [the two unprofiled launches](baseline.jsonl) with enough cache for the exact test, `pad-a` / `pad-b`. The earlier `base` and `repeat` were faster at C4 (405.71 / 405.07 wall tok/s) but used the smaller pool, different stress histories and different prefill seeds. They do not establish the cost of extra pages. For the larger pool, add these serving options to the verified offline core:

```bash
--gpus 0,1,2 --max-concurrency 4 --kv-cache-limit 1114112 --kv-cache-extend off \
  --embedding-table-storage disk --embedding-table-cache-size 32G
```

| Clients | Wall tok/s | Summed decode tok/s | Median first token | Median last first token per batch | Median p95 gap | GPU J/output token |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 161.97 / 162.28 | 166.14 / 166.56 | 85 / 85 ms | 85 / 85 ms | 6.30 / 6.30 ms | 5.08 / 5.09 |
| 2 | 265.01 / 264.91 | 273.39 / 273.25 | 125 / 125 ms | 164 / 164 ms | 7.30 / 7.30 ms | 3.21 / 3.21 |
| 4 | 394.19 / 394.40 | 411.49 / 411.91 | 224 / 227 ms | 355 / 355 ms | 9.57 / 9.59 ms | 2.23 / 2.23 |

Each client generated 512 tokens on the [distinct code fixtures](../../scripts/bench-decode.py), offset 6. One warmup then six C1 batches, three each at C2 and C4. Wall rates include first-token latency. Energy uses the three NVML energy counter deltas over each batch, excluding CPU and storage. C4 busy medians were 293 / 300 / 287 W on GPUs 0 / 1 / 2 on both starts. The highest sampled temperature was 90.29°C. No thermal slowdown samples.

| Single prompt | First sweep TTFT after one prime | Fresh input tok/s after stress | Fresh TTFT after stress |
|---|---:|---:|---:|
| 16K | 0.871 / 0.872 s | 23,131 / 23,146 | 0.694 / 0.694 s |
| 32K | 1.260 / 1.270 s | 25,617 / 25,650 | 1.250 / 1.249 s |
| 64K | 2.658 / 2.683 s | 26,548 / 26,670 | 2.406 / 2.395 s |
| 128K | 4.579 / 4.609 s | 26,876 / 26,927 | 4.748 / 4.739 s |

The first sweep ran once per size in ascending order. The second used three fresh [prefill prompts](../../scripts/bench-prefill.py) per size, seed 777. Take medians separately for client TTFT and actual input tokens divided by TTFT. No reported prefix hits. No OS cache flush. The 16K and 32K token counts matched [TP2](../e72/README.md#tp2-freeze) exactly. TP3 used temperature 1 throughout. TP2 used 0.2 for decode and 0 for prefill. Both forced the decode length with `ignore_eos` and disabled thinking and drafts. Only TP2 also set `min_tokens`. The difference between recipes cannot isolate CPU expert cost.

Both launches retrieved 6/6 pairs at 63,563 and 255,388 input tokens. Separate four-way stress with 256 output tokens overlapped at both sizes. With the exact test included, each server completed 70 requests through the benchmark with no failed requests.

Startup took 98.6 / 98.8 s including 67.5 / 67.6 s verifying stored data, before prime. The container reached its 218 GiB limit during verification with 217.58 GiB in file cache at the highest sample. Anonymous memory peaked separately at 47.39 / 47.38 GiB. Neither launch recorded additional limit hits after readiness, container swap or OOM kills. Budget verification and serving separately in [E70](../../plan/EXPERIMENTS.md#engram-placement-on-three-gpus).

## Sampling and scores still need work

The export declares a fixed temperature of 1. It silently changed all 11 requests at 0 or 0.2. Three of the ten zero-temperature requests chose a token below the reported maximum. No measured performance request triggered a clamp. Do not use this export for greedy tests.

| [65,653 fixed scores](baseline.jsonl) vs [frozen TP2](../e72/README.md#tp2-freeze) | ΔNLL, nats/token (positive is worse) | Paired z | Document-clustered z |
|---|---:|---:|---:|
| `base` | +0.000063 | −0.07 | −0.05 |
| `repeat` | −0.002447 | +2.50 | +1.42 |
| `pad-a` | +0.002653 | −2.75 | −4.03 |
| `pad-b` | −0.000512 | +0.53 | +0.52 |

`pad-a` failed the [quality screen](../../plan/EXPERIMENTS.md#dual-profile-experiments) and lost ground on all eight documents. `pad-b` passed with identical settings. Between those launches 64,013 log probabilities changed for **the same input IDs**. The smaller pool also varied across restarts. Neither averaging away the failure nor blaming the cache change is justified.

[Two passes on one more unprofiled start](replicates.jsonl) changed 63,904 scores without a restart. Both processed 65,661 input IDs across eight documents with zero prefix hits. Mean absolute change was 0.12481 nats, yet average ΔNLL between passes was only −0.000280. Each pass improved slightly against TP2 (−0.000248 / −0.000529). The scheduler ran 27 then 28 prefill graphs. All four original launches ran 27. These are input scores, not counts of different generated answers.

## E69a.1: four coding clients at temperature 1

**Both recipes passed 158/164 programs on each seed. TP3 delivered 3.55× and 3.77× as many correct programs per generation hour.** It finished sooner on 157/157 and 152/154 programs both recipes solved. The third card, engine, memory layout and kernels all changed together. This comparison cannot assign the gain to any one of them.

| [Four clients refilling finished slots](quality.jsonl) | TP3, seed 0 | TP2, seed 0 | TP2, seed 1 | TP3, seed 1 |
|---|---:|---:|---:|---:|
| Generation seconds including failures | 82.32 | 292.48 | 302.78 | 80.22 |
| Correct programs/hour | 6,910 | 1,945 | 1,879 | 7,090 |
| Generated tokens / wall tok/s | 29,271 / 355.58 | 30,044 / 102.72 | 29,989 / 99.05 | 28,565 / 356.07 |
| Median / p95 first token, ms | 85 / 191 | 478 / 814 | 494 / 850 | 85 / 194 |
| Median / p95 completion, s | 1.74 / 3.90 | 6.42 / 12.50 | 6.35 / 14.51 | 1.74 / 3.74 |
| Gaps over 500 ms / requests affected | 0 / 0 | 69 / 55 | 94 / 65 | 0 / 0 |
| Longest gap, ms | 213 | 778 | 885 | 212 |
| Eight reasoning responses, tokens / wall s | 21,113 / 81.73 | 19,317 / 185.59 | 18,985 / 197.03 | 16,784 / 60.49 |

[Different misses](paired.jsonl) matter. At seed 0 only TP3 passed task 78 and only TP2 passed 116. At seed 1 only TP3 passed 32, 103, 129 and 160. Only TP2 passed 68, 93, 130 and 132. [Restoring fixture helpers](../e58/helpers.py) recovered 50 for both at seed 0. The table uses unmodified scores. Resampling 164 task IDs with both seeds kept together (20,000 draws, Python `Random(6901)`) gives a 95% percentile interval of −1.83 to +1.83 percentage points for the pass-rate difference. Equal totals on these tasks do not prove equivalence.

Each launch passed 16/16 streamed two-city tool requests and returned all six correct math answers. TP3 sometimes put the answer in a display equation rather than on the last line. All four subarray programs matched brute force on 4,686 inputs. All four LRU implementations passed capacity-two eviction and update checks plus 4,000 threaded put/get pairs in isolated containers. These are the [E68a.1 spot checks](../e68/README.md#e68a1-four-clients-replacing-finished-tasks), not a concurrency proof. No truncations, TP3 clamps, swap-outs or sampled thermal slowdowns during these tasks.

**Reproduction.** Launch in table order, using the [3,840-token TP3 setup](#tp3-baseline-without-drafts) and [frozen TP2](../e72/README.md#tp2-freeze) without drafts. Use the [E68a.1 requests](../e68/README.md#e68a1-four-clients-replacing-finished-tasks): tools, [HumanEval](../../scripts/bench-humaneval.py) at 4,096 tokens with thinking off, then [reasoning](../../scripts/bench-reasoning.py) at 16,384 with effort 50 (0.5 on TP2). Override the client to `temperature=1, top_p=1, top_k=-1`. The two launches per recipe matched message hashes and prompt lengths. Neither TP3 coding run reported prefix hits. KT did not report them. Exclude loading and sandbox time. These sampled results are separate from greedy pass@1 and forced-length throughput.

## Fixed input scores still vary

The two TP2 launches reproduced **130,182/130,182 scores exactly**. Between passes on the same TP3 process, 63,915–63,982 of the original 65,653 scores changed. The largest absolute shift in mean NLL between those passes was 0.003925 nats/token, larger than the 0.002 regression limit.

| [TP3 minus TP2 NLL](scores.jsonl), nats/token | Original eight texts | Eight additional texts |
|---|---:|---:|
| First launch, three passes | −0.001368 / +0.001475 / −0.000880 | −0.001818 / −0.003416 / −0.001792 |
| Restart, three passes | −0.001949 / −0.000738 / +0.001976 | −0.001960 / +0.000362 / −0.001859 |

One pass in each column exceeded the absolute document-clustered z limit of 2. The restart's +0.001976 was worse (z −2.03 for log probability). The first launch's −0.003416 was **better** (z +4.72). Neither repeated consistently. Keep both flags and the earlier `pad-a` failure. The coding result justifies further testing at the supported temperature, not promotion.

Use the [original input IDs](../e52/a/nll/baseline/) in filename order. Then take up to 12,288 IDs per file from `evidence/{e55,e58,e59,e60,e61,e68,e72}/README.md` in that order and `docs/ADAPTIVE.md` at `f9b5a57`. Tokenize once with `/tokenize`, `add_special_tokens=false`. Reuse those exact IDs for both recipes. Request one output token, score positions after the first with Flare `prompt_logprobs=0` or SGLang `/generate` with `return_logprob=true, logprob_start_len=0`. Compare each pass separately with [pooled_stats](../../scripts/nll-score.py). The additional texts contributed 64,529 positions. All TP3 scoring passes reported zero prefix hits.

### Graph choice alone cannot explain the variation

On [two separate diagnostic launches](graph-scores.jsonl), 40/48 and 39/48 same-text pairs used the same graphs and chunk boundaries. Across launches, 126/144 pairs matched. **Every matched pair differed at the first scored position.** These comparisons reuse the same three passes per text. They are diagnostic counts, not independent trials.

Each launch repeated six prefixes of the E60 text ten times: 128, 512, 2,048, 3,840, 3,841 and 7,680 input tokens. Each length used the same graph sequence on both starts. Even 128 tokens in one 128-token graph gave ten different score vectors. The variation survived holding the cache salt fixed, adding the beginning-of-sentence token to the first 127 IDs, and scoring the 24 IDs of a real chat prompt. These tests rule out a change in chunk boundaries as a necessary cause. They do not identify which operation varies.

This also affects generation. On each start, nine of ten uncached [sky-color requests](../../scripts/verify-batch-consistency.py) used a single `prefill256` graph. With the same 24 input IDs, thinking off, temperature 1 and seed 0, **the highest-ranked first token** was `Sun` six times and `During` three times, then four and five on restart. This uses [raw log probabilities before sampling](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/docs/api.md#L94-L102), not the sampled answer. A greedy sampler alone cannot guarantee identical text if the winner changes. Neither word establishes an incorrect answer.

For each start, log the graph name, capacity, slot, generation, starting position and token count per lane just after [successful submission](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/server/runtime.rs#L5949-L5953). Group by slot and generation. Match the 148 serial requests in order and require contiguous coverage of every input. Compare ordered `(graph, capacity, start, count)` tuples. Keep both instrumented launches out of timing results. The signed core did not change.

### E69a.2: positive temperatures work on TP3

**The separate export honored 0.2, 0.6 and 1.0. It still turned zero into 0.2.** All 128 requests at zero incremented the clamp counter. On 19 the chosen token scored strictly below the best token for that request. That rules out greedy decoding even if the best token changes between requests. [The server clamps first](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/server/request.rs#L933-L952), so [validation never sees zero](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/model.rs#L263-L274). Unsupported requests consumed slots and returned normal completions. Keep this export experimental.

| [Requested temperature](sampling.jsonl) | Top choice / 384 (expected) | Repeat / 256 (expected) | ΔNLL vs frozen TP2, original / additional | Clustered z, original / additional |
|---:|---:|---:|---:|---:|
| 0.2 | 352 (350.22) | 222 (221.51) | **+0.002134** / −0.000197 | −1.31 / +0.07 |
| 0.6 | 302 (304.64) | 184 (177.40) | +0.001083 / −0.002305 | −0.45 / **+2.46** |
| 1.0 | 282 (282.66) | 154 (160.51) | +0.001218 / −0.001496 | −1.04 / +0.87 |

Use the [E68a.2 prompts, seeds and likelihood calculation](../e68/README.md#e68a2-positive-temperatures-work-zero-still-samples) with four clients. In all six groups the requested temperature fit the observed choices better than either alternative. No choice fell outside the reported top 20. Separately, use the sky prompt at zero with seeds 69000–69127, one at a time. All 18 natural stop, `BETA` stop and one-token cap checks passed. In both streaming modes only zero and one FP32 step outside each bound caused substitutions in the 18 boundary probes. Across all stages the server admitted and completed 2,172 requests with zero prefix hits.

**The score check still failed twice in six comparisons.** Score the [same 16 texts](#fixed-input-scores-still-vary) once per temperature, rotating the starting temperature per text. Positive ΔNLL is worse. The original set at 0.2 exceeded +0.002 nats/token. The additional set at 0.6 improved but crossed the two-sided z limit. Ten repeats of the same 128-token prefix produced ten score vectors. Both `Sun` and `During` ranked first at every temperature on the same 24-token prompt. These are raw scores before sampling. The test does not show that changing temperature caused the variation.

One position had the largest absolute score difference on the additional set in **all nine passes** across the two stock launches and this one. In `new-e58`, zero-based input index 5,276 is token 7837 (` allowed` after `+0.002`). TP2 scored it −62.956 twice. TP3 ranged from −201.130 to −7.194. The largest difference contributed +0.002141 nats/token across 64,529 positions by itself. Keep it in the test. It cannot explain the original set's failure because that set does not contain this document.

**Reproduction.** Apply the [range change](../e68/README.md#the-cached-tp2-weights-passed-preflight) to the patched TP3 recipe. Repeat the 3,840 export with `--reuse-weights`, private metadata and hard links to [immutable payloads](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/core/cache.rs#L6-L22). The preflight matched the revision and all 21 preparation parameters on TP3 SM120 and refused TP2 SM120 and TP3 SM90. The copied Inductor cache first failed during warmup because it referenced the original absolute path. Mount the private copy at both paths inside the export container. Keep the original cache untouched.

The new core reused all 135 weight and Engram files (491,945,749,072 bytes, same inodes). The server verified five signatures and 460.5 GiB of stored data, then loaded 90.45 GiB per GPU and 36 graphs per rank. All three ranks retained their 46,080 routed slices. Use the [same 8,704-page pool](#tp3-baseline-without-drafts). This run did not repeat the full-context stress or timing baseline.

### Fixed-order expert sums stabilize short prompts only

**Adding the six expert outputs in a fixed order stopped the first-token winner from flipping on the sky prompt. It did not make long prompts repeatable.** [Changing the order of addition](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/docs/logprobs-design.md#L159-L164) can change BF16 rounding and later routing decisions. [TP2 once had a similar problem](../t315b/README.md), but its SGLang controls do not configure Hyperflare.

Repeat the [range export](#e69a2-positive-temperatures-work-on-tp3) with `B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1` in the **export process**. [The planner](https://github.com/local-inference-lab/flashinfer/blob/4d616af20c564c4516a2355927221e2f7d1f3091/flashinfer/experimental/b12x/moe/fused_moe/_preparation.py#L277-L288) consults [the switch](https://github.com/local-inference-lab/flashinfer/blob/4d616af20c564c4516a2355927221e2f7d1f3091/flashinfer/experimental/b12x/moe/fused_moe/_impl.py#L1951-L1958) for eligible dynamic kernels. Setting it on an existing server cannot change captured graphs. Both cores used identical sampling ranges, 21 preparation parameters, 135 weight and Engram files, and 8,704 GPU pages. Record the switch separately: both exports reported the same recipe source identity.

The [phase-two kernel](https://github.com/local-inference-lab/flashinfer/blob/4d616af20c564c4516a2355927221e2f7d1f3091/flashinfer/experimental/b12x/moe/_shared/kernels/w4a8_phase2.py#L1580-L1601) can write one result per route instead of adding directly into a shared output. [CUPTI traces](stability.jsonl) on all three ranks confirmed a separate `W4A16TopKSumKernel` after `W4A8MaterializedPhase2Kernel`: 40 sums per short graph and 80 per 3,840-token scoring graph, versus zero in the control. The weights stayed MXFP4. All 16 prefill graphs changed node counts. Decode graph counts stayed the same.

Run fixed order then the control with [graph logging](#graph-choice-alone-cannot-explain-the-variation) and CUDA tracing, then repeat in the same order without instrumentation. Use new cache salts, prompt scores for the first 128 and 3,840 E60 IDs at temperature 1, and raw top-four chat log probabilities at 0.2, 0.6 and 1 with seed 0. No prefix hits.

| Probe | Control, traced / plain | Fixed order, traced / plain |
|---|---:|---:|
| 128 IDs, distinct score vectors in ten repeats | 10 / 10 | 1 / 1 |
| Sky prompt, `During` ranked first out of 30 | 13 / 14 | 30 / 30 |
| 3,840 IDs, distinct score vectors in three repeats | 3 / 3 | 3 / 3 |

The two fixed-order starts reproduced all 127 short scores and the sky prompt's top-two margin exactly. `During` beat `Sun` by 0.05680 nats even when the first traced request split into 22 + 2 IDs. The control changed all 127 scores in every pair of traced repeats. The chat result concerns the model's ranking, not which word a sampler must choose.

On the plain starts, score the [same 16 documents](#fixed-input-scores-still-vary) three times. In all 48 within-document comparisons, the first difference moved from index 1 to **513–519**. Both arms passed all six pooled screens this time. The fixed arm still changed 58,981–59,038 of 64,529 additional-set scores per pair. E58 index 5,276 scored −23.33, −204.26 and −17.95, versus −62.96 twice on TP2. Keep the position and the earlier failures in the record. A passing average does not resolve the variation.

### Fixed order kept four slots but used more memory

| [One uninstrumented start each](stability.jsonl) | Range control | Fixed order |
|---|---:|---:|
| C1 / C2 / C4 wall tok/s | 163.74 / 269.80 / 405.86 | 161.70 / 264.79 / 393.85 |
| C4 median last first token / p95 gap | 207 / 9.57 ms | 357 / 9.58 ms |
| Fresh 16K / 32K input tok/s | 23,175 / 25,681 | 23,029 / 25,163 |
| Fresh 16K / 32K TTFT | 0.693 / 1.245 s | 0.698 / 1.273 s |
| Fresh 64K / 128K TTFT | 2.399 / 4.733 s | 2.448 / 4.833 s |
| Exact 262K × 4 overlap / updates per client | 9.28 s / 963 | 9.20 s / 959 |
| Loaded per GPU / minimum free during stress | 90.45 GiB / 3,115 MiB | 91.60 GiB / 1,941 MiB |

Use the [baseline traffic](#tp3-baseline-without-drafts) with the initial sweep, original score check, short probes and three scoring passes before stress. Run exact, 64K and 262K stress in that order before timing decode and fresh prompts. Each server completed 161 requests through the benchmark. Both retrieval sizes returned 6/6. Each exact test held at least 1,044,992 tokens across 46 shared samples, without host KV. Neither server recorded a thermal slowdown or swap.

**Keep the range control for performance experiments.** Fixed order costs 1,174 MiB per card and leaves the long-input issue open. The C4 wall rate fell 3.0% in this pair while the p95 gap barely moved. The large difference in startup latency for the last client needs a separate graph check. The [original baseline](#tp3-baseline-without-drafts) also took 355 ms without fixed order.

### E69a.3–4: reject unsupported values before generation

**The unmodified pins cannot decode greedily.** [Helios](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/model.rs#L264-L274) rejects zero if it reaches validation and [Ignition](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/ignition/components/sampling.py#L64-L71) requires a positive temperature. Do not label top-k sampling or a small positive temperature as argmax.

Changing the HTTP range alone would fail. The [device admission check](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/ignition/components/sampling.py#L878-L887) also requires a positive value, and [both score kernels](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/ignition/components/sampling.py#L305-L369) divide by it. At zero, a compatible build must select the highest allowed score after penalties and masking, break ties consistently and leave positive-temperature requests in the same batch unchanged. Even a correct sampler cannot fix a changing input ranking.

The [experimental HTTP patch](../../patches/hyperflare-inference/0001-reject-unsupported-sampling.patch) checks the loaded core's own list of substitutions before it queues any choices. It returns HTTP 400 naming the parameter and points to `/v1/models`. Apply it only to a separate checkout of `hyperflare-inference` at `f8be69c0`, then rebuild with `cargo build --locked --release --manifest-path flare-cli/Cargo.toml`. It changes HTTP behavior for **every model served by that binary**. It does not modify the signed export or the TP2 launcher.

On the same range core, the original admission path [accepted all 36 unsupported requests](admission.jsonl) and processed 522 prompt tokens. The patched binary returned 36 field-specific errors. No requests entered the scheduler, no graphs launched and all four slots remained available. Both paths completed all 32 supported requests without a substitution. These checks cover generation on `/v1/chat/completions` and `/v1/completions`, with and without streaming.

For each endpoint and streaming mode use one output token, a fresh salt and four concurrent callers for invalid requests. Test zero, one FP32 step below 0.2 and above 1, then individually `top_p=0.9`, `top_k=1`, `min_p=0.1`, `repetition_penalty=1.2` and presence or frequency penalty 0.1. For valid requests test omitted and null temperature, both endpoints of the range, one FP32 step inside each, 0.6 and all supported fields together at 0.2 with repetition penalty 1.1. Check counters before invalid requests, between groups and after valid requests.

## Rank timing favors testing prefill first

GPU 0 often started the explicit collective kernel last, but **the start spread covered less than 1% of the decode graph time** in both passes at both widths. No evidence here justifies changing which GPU owns the work.

| [Second instrumented pass](ranks.jsonl), median | Full-width graphs | Graph duration | W4A8 kernels active | No recorded work on any GPU | Collective start spread | Last start to last end |
|---|---:|---:|---:|---:|---:|---:|
| C1 decode | 127 | 6.13 ms | 3.72 ms | 64 µs | 2.27 µs | 17.15 µs |
| C4 decode | 127 | 9.60 ms | 6.82 ms | 62 µs | 1.88 µs | 15.65 µs |

Match ranks by graph replay order, overlapping times and kernel counts. Within each graph match one-shot, two-shot and head-gather kernels by node order and family. At C4, ranks 0 / 1 / 2 started last 511 / 131 / 247 times. The union of first-to-last start intervals covered 0.38% of graph time. The interval after the last start includes synchronization and work, not just transfer. W4A8 kernels can synchronize internally. Kernel times do not separate useful arithmetic from waits or the cost of padding eight attention groups to nine. No separate peer DMA copies appeared during steady decode. That does not imply zero PCIe traffic.

In one trace a 50-token prompt used 1,538 recorded prefill activities on GPU 0 and no explicit peer copies. A repeat used 4,830 and transferred 2.21 GiB per GPU. Time to first token went from 62 to 86 ms. All four short prompts (31–166 tokens) used the larger activity pattern in the four-client trace. [Hyperflare chooses from measured graph costs](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/docs/scheduling-runtime-design.md#L282-L295). These counts alone do not identify the selected graphs.

At 16K × 4 the repeat recorded 47.53 GB of peer copies per GPU during prefill. The first pass read 7.63 GB of Engram data from disk, the second read none. Both used fresh cache salts. Across the two **unprofiled baseline** launches the engine's [embedding readiness counter](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/server/metrics.rs#L1195) accounted for 4.38% / 4.35% of replay time in the initial 16K–128K sweep and 0.86% / 0.79% in the exact four-client test. Worker disk waits overlap. Do not add them to elapsed time or count every read as a stall.

Nsight Systems 2026.1.3 exited 139 during graph setup before traffic. CUDA 13.3 CUPTI activity recording succeeded with no reported drops. The two windows `traced` and `posttrace` mean first and repeat on both servers. Only `activity` recorded kernels and copies. `untraced` ran the same requests in the same order on a fresh start. The recorded run took 0.9% / 3.9% longer for the 128-token C1 batches and 8.4% / 10.0% longer at C4, mostly before the last client started receiving tokens. Scheduling can change between launches. Neither run contributes to the baseline. Timing arrays in `ranks.jsonl` are median and p95. Within a graph, take the union across streams and ranks for each category. Categories overlap.

## Short prompts stayed on 256-token graphs

On two fresh starts, one per reduction order, [log the submitted graph](prefixes.jsonl) without CUDA profiling. Run the 50-token prompt 12 times alone, then eight batches of four distinct prompts (50, 31, 166 and 42 tokens). Send four 16K prompts together and one 128K prompt, then repeat the short sweep. Use a barrier, one forced output token and fresh salts. Group graph lanes by slot and generation, require contiguous coverage of each prompt and match launch counts to the server counters.

Both first requests split into 48 + 2 tokens and read 9.375 MiB of Engram rows. Every subsequent short request used one `prefill256` graph, including four separate submissions per batch. Excluding the first request, C1 median TTFT stayed at 51–52 ms and the last of four first tokens at 209–211 ms before and after long traffic. **Long prompts alone did not reproduce the 355 ms delay.** The test does not cover all cache histories or concurrent decode. Keep both timing ranges.

### Score variation tracks position even within one graph

On each start repeat the first 512, 513, 514, 515, 516, 520, 576, 1,024, 2,048, 3,840 and 5,376 IDs from E60 and E58 five times at temperature 1. Each arm produced 212 same-graph pairs and eight pairs with different graphs. No prefix hits. For fixed order, **76 matched pairs repeated exactly. The other 136 first differed at indices 514–521.** The control diverged at index 1 in every pair.

Two effects remain. Even a single `scored_prefill3840` graph varied near position 515 on repeat. Separately, for 513 E60 IDs, switching from a single 2,048-capacity graph to a 512 + 1 split changed the first score. The four split runs matched each other exactly. A change in graph choice can affect early scores but is unnecessary for the later variation.

**The smallest repeatable split is three new rows after 512.** On the fixed build, five repeats of the first 515 E58 IDs gave five different scores at index 514. The preceding 513 scores matched. All ten pairs of the same-length E60 control matched throughout. Both used `scored_prefill512` followed by three live rows in `scored_prefill128`. The final graph never crossed a [512-row query batch](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/deepseek41/attention.py#L92-L108). Crossing that boundary *within* a graph cannot be necessary for this failure.

Query position 513 predicts token 514. The [layer schedule](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/deepseek41/config.py#L53-L70) and [index lengths](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/deepseek41/attention.py#L784-L798) give **514 positions for 512 slots** from layer 20, versus 257 at layers 2–19. On the separate 128-ID probe, all ten `scored_prefill128` replays per rank in both arms ran three dense selectors, one hierarchical selector and four fused selectors. That trace identifies the kernels, not the selected positions on E58.

Two paths can break ties. Layer 20 [merges candidates](https://github.com/local-inference-lab/flashinfer/blob/4d616af20c564c4516a2355927221e2f7d1f3091/flashinfer/experimental/b12x/attention/dsa_indexer/hierarchical_fused.py#L3294-L3357) and can [fill tied slots by atomic arrival](https://github.com/local-inference-lab/flashinfer/blob/4d616af20c564c4516a2355927221e2f7d1f3091/flashinfer/experimental/b12x/attention/dsa_indexer/mxfp4.py#L2848-L2885). All 65 eight-position blocks fit the separate 2,048-block budget. Layers 24, 28, 32 and 36 rescore candidates with [another tie path](https://github.com/local-inference-lab/flashinfer/blob/4d616af20c564c4516a2355927221e2f7d1f3091/flashinfer/experimental/b12x/attention/dsa_indexer/fused_indexer.py#L2288-L2306). Sorting retained IDs cannot recover a discarded one.

Finally repeat the 18 temperature boundary probes, 18 stopping checks and 128 zero probes. Both servers completed all 367 requests with zero prefix hits. All stopping checks passed. Both still clamped every zero request. The fixed build chose a lower-ranked token 61 times versus 20 in the control. Different raw margins mean these counts do not compare answer quality.

### The three ranks disagreed on a tied attention slot

**At layer 28 the same 514 scores produced two different sets of 512 positions.** On E58, position 21 always fell below the cutoff. Positions 329 and 428 both scored −2.46875, with one slot left. [The three GPUs disagreed on which to keep in eight of ten requests](attention.jsonl). The other 511 retained positions and their scores matched. The attention output changed at layer 28, then the query changed at layer 29. These are positions in the prompt, not expert IDs.

| Fixed expert order, 515 input IDs | Ranks disagreeing within a request | Distinct choices across all three ranks | Distinct log probabilities at index 514 |
|---|---:|---:|---:|
| E58 | 8/10 | 7 rank combinations | 7 (−2.880 to −2.817) |
| E60 control | 0/10 | 1 | 1 (−4.150) |

On E60 the two lowest scores tied, but **both** positions were discarded. A tie matters here only when it straddles the cutoff. The [fused merge](https://github.com/local-inference-lab/flashinfer/blob/4d616af20c564c4516a2355927221e2f7d1f3091/flashinfer/experimental/b12x/attention/dsa_indexer/fused_indexer.py#L2288-L2306) hands out the last slots in atomic arrival order. The [subsequent sort](https://github.com/local-inference-lab/flashinfer/blob/4d616af20c564c4516a2355927221e2f7d1f3091/flashinfer/experimental/b12x/attention/dsa_indexer/fused_indexer.py#L6033-L6096) puts surviving positions in order but cannot change membership.

**Diagnostic protocol.** Use the fixed-order range export, disk Engram, 32 GiB row cache and fresh cache salts. Warm with five probes each at 512, 513 and 514 IDs. Alternate which text goes first in each pair. All 20 requests used 512 + 3 live rows, with no prefix hits. Compare query row 1 of the second graph. All scores through index 513 matched within each text.

On each rank, capture live selector inputs and outputs at layers 20/24/28/32/36 and attention queries, quantized values and scales at layers 20–39. Copy after both dependent projections, before the next ordinary graph edge, to preserve the programmatic launch dependencies. Compare by logical ID: physical pages change across requests. Check the mapping through the page table, the 514 unpadded pairs before the layer 28 merge and all 512 selected scores against a CPU sort. Use these instrumented runs for correctness only. This probe cannot establish the cause of every difference on long texts.

### A second tie explains why the old score did not repeat

**Ranking equal scores by position eliminated the layer 28 disagreement on this input.** All three ranks kept 329 in [ten of ten replays](tied.jsonl). Previously 17 of 30 individual selections kept it. The E58 score at index 514 went from seven distinct values to one. The E60 control reproduced its original score exactly.

The [predeclared check](../../plan/EXPERIMENTS.md#hyperflare-sampling-and-quality) still **failed**. It required the one original replay where all three ranks kept 329 to predict the new score. That replay had resolved another tie differently:

| E58 query 513 | Equal scores for the last slot | Original replay 3 kept | New export kept, all 30 observations |
|---|---|---:|---:|
| Layer 28 | 329 and 428 at −2.46875 | 329 | 329 |
| Layer 36 | 72 and 307 at −3.421875 | 307 | 72 |

The original log probability was −2.839539. The new one was −2.804153. [Comparing the captures](downstream.jsonl), the first 513 scores and all 514 position scores at each of layers 24, 28, 32 and 36 matched the original replay. The first different selection and attention output occurred at layer 36. The query changed at layer 37. Every new selection at these four layers matched a CPU sort by descending score then ascending logical position. The result explains a difference from one old sample. It does not establish better answers.

**Reproduction.** Apply [ordered.patch](ordered.patch) only in a private copy of `local-inference-lab/flashinfer` at `4d616af2`. Repeat the fixed-order export with fresh kernel caches and the same 135 weight and Engram files. On `scored_prefill128` the four fused selectors shared one binary on all ranks (116,456 bytes before, 121,752 after). Autotuning also moved the first late attention node from 723 to 727. Find the 20 calls by kernel signature and buffer dimensions, check the following two projection dependencies and compare by logical position. Do not reuse graph offsets. Repeat the 512 + 3 protocol above. This diagnostic changes only the buffered final radix pass for ordered MXFP4 merges. It leaves the hierarchical selector and overflow path alone.

### The tie fix stopped working by 520 input tokens

**Stop the selector experiment.** Without the capture copies, every matched pair through 516 IDs repeated exactly. At 520 IDs only one of 20 did. The 115 disagreements in 212 matched prefix pairs rule out a general fix. We did not test 517–519 IDs.

| Exact score vectors on the same graph | Fixed sums alone | Fixed sums plus logical ties |
|---|---:|---:|
| 512–514 IDs | 56/56 | 56/56 |
| 515–516 IDs | 20/40 | 40/40 |
| 520 IDs | 0/20 | 1/20 |
| 576–5,376 IDs | 0/96 | 0/96 |
| Total | 76/212 | 97/212 |

Repeat the [prefix sweep](prefixes.jsonl) with [the new export](cutoff.jsonl). Use five passes per text and length, compare all ten pairs and exclude eight pairs with different graph sequences in each arm. These pairs share samples. At 520 IDs every run used 512 + 8 live rows. E58 first differed at score index 517 or 519, E60 at 518. The 128-ID control repeated ten times and `During` led all 30 chat probes at 0.2, 0.6 and 1.0.

On both eight-document sets, repeat each full text three times. **All 48 pairs used matching graphs and all 48 diverged**, first at indices 513–518. E58 index 5,276 scored −184.68 / −109.91 / −18.63. Five of six pooled checks passed. The sixth had lower loss (−0.002215 nats/token, z = +2.65). The concern is repeatability, not a demonstrated quality loss. All 209 requests completed with zero prefix hits. The data do not identify which operation caused the remaining differences.

**Upstream check, December 20.** The newer [fused selector](https://github.com/local-inference-lab/flashinfer/blob/99b0b71dd7c8280188570d60eb26527c5fb67bed/flashinfer/experimental/b12x/attention/dsa_indexer/fused_indexer.py#L2302-L2309) still assigns the last tied slots by atomic arrival. [Helios](https://github.com/NVIDIA/hyperflare-inference/blob/651d2b7649897f4ef70189920a0543776d79b63e/helios/src/model.rs#L264-L275) and [Ignition](https://github.com/NVIDIA/hyperflare-inference/blob/651d2b7649897f4ef70189920a0543776d79b63e/ignition/components/sampling.py#L64-L71) still require positive temperatures. This was a source check only. An upgrade alone has no demonstrated path through both gates. Retain the 512 + 8 example and both full sets as acceptance tests for a replacement.

### Most changes were small, some exceeded 50 percentage points

For each of the [130,182 scored positions](#fixed-input-scores-still-vary), convert the known next token's log probability to probability with `exp`. Take the maximum minus the minimum across three passes **within one launch**. The [records](spread.jsonl) store fractions for the median and nearest-rank p95. These are descriptive counts, not new acceptance thresholds.

| Launch | Median spread | p95 spread | Positions over 10 points | Positions over 50 points |
|---|---:|---:|---:|---:|
| Fixed sums | 0.75 points | 9.52 points | 5,727 | 17 |
| Fixed sums and logical ties | 0.76 points | 9.50 points | 5,718 | 25 |
| [E71 candidate](../e71/README.md), ordinary sums | 1.10 points | 10.62 points | 7,562 | 35 |

With the tie fix, [input ID 269 at index 3,299](../e52/a/nll/baseline/07-serve-hybrid-sh.json) received **25.6%, 98.8% and 22.2%** on identical input IDs and graph sequences. Twelve of 16 texts had at least one shift above 50 points. This rules out a purely last-decimal difference. Scoring the supplied token alone does not tell us which alternative would win or whether a generated answer would fail. The launches differed in instrumentation and configuration, so use the table to assess repeatability within each run, not to rank the builds.

### Layer 20 made a different choice at 520 tokens

The 512 + 8 replay exposed a second selection algorithm. Layer 20 merges partial lists of positions, then trims the result to 512. All three GPUs saw the same candidates and BF16 scores, but their arrival order changed. On E58 query 518 the GPUs disagreed about the last slots in **10/10** requests. On E60 query 517 they disagreed in **9/10**. This happened before the model picked an output token.

Use the previous fixed-order export with [ordered.patch](ordered.patch). Capture the eight live rows of `scored_prefill128` for each of ten uncached replays of each text on all three ranks. Recover each position from the partial lists, verify each appears once, then sort on CPU by descending score and ascending logical position. Compare the set of 512 survivors, not the order of the incoming lists. Check the returned scores against the captured values.

In ten replays of those 480 rows, the original GPU merge disagreed with that reference **394/4,800** times. The [modified final trim](hierarchical.patch) disagreed **0/4,800** times. It counts equal-score entries with smaller logical positions before assigning the remaining slots. It leaves the earlier partial selections unchanged. These are repeated observations of the same inputs, not 4,800 independent samples or a throughput test.

The new signed export contained the changed merge on all three ranks. It still failed the full 512 + 8 replay: **0/20** matched pairs repeated exactly, with the first difference at index 517–519. Across all lengths, 96/212 pairs matched. All 48 matched full-document pairs differed, even though all six pooled comparisons passed on that traced start. At nine positions the probability spread exceeded 50 percentage points. Keep the isolated regression case. Stop changing selectors without a new capture that explains the remaining difference.

## The sampler picked the winner but the winner changed

**The experimental TP3 patch honors `temperature: 0`. It does not guarantee identical answers.** The frozen TP2 recipe uses SGLang, which maps zero to top-1 and uses `argmax` for a batch of greedy requests. Hyperflare [changed zero even on two cards](../e68/README.md#e68a2-positive-temperatures-work-zero-still-samples). That difference comes from the serving engine and exported graphs, not the number of GPUs or a change of checkpoint.

The [runtime patch](../../patches/hyperflare-inference/0003-target-only-greedy.patch) and [recipe patch](../../patches/hyperflare-recipes/0005-target-only-greedy.patch) allow explicit zero on this target-only core. The sampler applies penalties and masks, then retains only the lowest token ID at the maximum score for that row. This avoids dividing by zero or randomly choosing among tied maxima. Log probabilities still report the underlying scores. Omitted temperature stays at 1. No drafts.

On both the traced disk-cache start and the untraced hybrid start, all 128 first-token probes picked the winner. Across one to four callers, including mixed requests, **8,192/8,192** greedy tokens matched the highest reported score. At temperature 1, 185/2,048 choices fell below it. On each start all 24 stopping checks passed, 36 invalid requests returned HTTP 400 before scheduling, and 32 valid controls completed. The [results](greedy.jsonl) separate these from the historical E71 build.

### Positive temperatures matched the stock sampler in a paired replay

The hybrid server chose the top token **846 times in 1,152 draws** versus 787.69 expected from the reported top 20 (z = 4.16). At 0.6 the observed draws fit 0.2 better. The independent 768-seed repeat used only the sky prompt: 421 top choices versus 409.76 expected (z = 0.81). Each requested temperature fit best on that repeat. The prompt mix changed, so the repeat alone cannot dismiss the first result.

To isolate the patch, replay each seed and temperature through both versions of `CapturedSampler` on the GPU. Place the recorded top 20 log probabilities at their original IDs in the 129,280-token vocabulary, mask the rest and reset the counter for each first draw. **Stock and patched agreed on all 1,920 draws**, 640 each at 0.2, 0.6 and 1. Both differed from the live server twice, at 1 on the naming prompt. This checks the patch on identical, truncated inputs. It does not validate the full distribution or explain the initial excess.

### One coding result changed under the same settings

Four clients replaced finished tasks immediately. Both runs used the same 164 HumanEval tasks, seed 0, temperature 0, thinking off, fresh salts, a 4,096-token limit and the [isolated scorer](../../scripts/bench-humaneval.py). Both ran on a single untraced launch with hybrid Engram at 112 GiB. All 328 answers stopped normally without prefix hits. The rates include failed generations and exclude grading time.

| Greedy coding | First pass | Second pass |
|---|---:|---:|
| Passed | 160/164 | 159/164 |
| Generation time | 83.19 s | 82.63 s |
| Wall output tok/s | 355.79 | 356.56 |
| Median time to first token | 85 ms | 85 ms |
| Correct programs per generation hour | 6,924 | 6,928 |

Of 164 programs, 29 changed text and 26 changed their Python syntax tree. **159 passed twice, four failed twice and only task 130 changed outcome.** The first solution used the next even term of the specified sequence. The second substituted the term three positions back, giving 6 instead of 8 for the last value of `tri(3)`. These runs show a real correctness difference on one task. They do not establish a lower overall pass rate or isolate the effect of the sampler. The longest input was 431 tokens. The 520-token prefill case cannot explain every difference.

Ordinary completions also varied. Request up to 32 greedy tokens three times after each of 16 documents without scoring the prompt. The text changed for eight documents on the traced start and seven on hybrid. Four gave empty responses every time on both starts. Even with the same recorded prefill graphs, six of 23 pairs changed text. Separately, five of six pooled score checks passed on hybrid. The exception **improved** mean NLL by 0.00252 nats/token but crossed the two-sided limit (z = 2.41). At 23 positions the probability spread exceeded 50 points. A good average can hide large individual differences.

### Random test inputs did not explain the coding failure

The [grader](../../scripts/bench-humaneval.py) now sets `--test-seed` independently of the model's `--seed`. Each program starts in its own Python process with the selected random seed and hash seed zero. Task 32 sets its own seed. We verified the dataset and program bytes against the saved generations and tests, then [graded all 2,296 programs twice](regrade.jsonl) at test seed 0. No verdict changed. All 164 reference solutions passed and all 164 controls that raised an exception failed. Task 130 still failed on the incorrect recurrence.

Tasks 38, 50 and 53 each draw 100 random cases. We [replayed the 42 saved programs](seed-panel.jsonl) at seeds 0–9 in both orders and checked the inputs against independently generated hashes. The same 38 passed every seed. Four task 50 runs lacked `encode_shift` and passed when we restored that helper, a separate control that does not change the score. A deliberately wrong adder failed only when the first argument was a positive multiple of 100. It escaped detection at seeds 1, 4, 6 and 9. **Keep the random cases, compare identical draws, and report all seeds.** Regrading adds no new model answers.

### The first decode step already varied with one client

Ask `Implement a stable topological sort in Python with cycle detection. Return only the code.` ten times for 64 tokens at zero with seed 0 and no cache hits. Each of two starts produced five different continuations. On the traced start nine requests used a single `prefill256` with the same 20 live IDs. Those nine alone produced four different continuations. This rules out concurrent clients and the first request's split prefill as necessary causes.

On the hybrid start, submit the exact common prefix as token IDs to `/v1/completions` for one more token, ten times per position. Compare within each path. Rebuilding a prompt need not give the same scores as incremental decode.

| Token to predict | Distinct top-four score lists during generation | As a fresh prompt | Winning IDs during generation | As a fresh prompt |
|---|---:|---:|---|---|
| 1 | 1 | 1 | 9854 × 10 | 9854 × 10 |
| 2 | 10 | 1 | 36490 × 10 | 36490 × 10 |
| 8 | 10 | 1 | 6328 × 8, 201 × 2 | 6328 × 10 |

The [graph inventory](greedy.jsonl) shows 40 fixed-order expert sums per rank in `prefill256`, but 40 fused `W4A8PersistentLayerMegakernel` calls instead in each of `decode1`, `decode2` and `decode4`. The fixed-order prefill setting does not put those same reduction kernels into decode. The inventory alone cannot identify which operation varied.

On the same signed core, a diagnostic server copied selected tensors out of `decode1`. After a one-token warm-up, all 12 uncached requests used slot 0, a single `prefill256` with the same 20 input IDs and one decode step. They all emitted 9854 then 36490. Token one's top four repeated exactly. Token two had 12 different top-four lists, even though the winner held.

| First decode step, zero-based layers | Between identical requests | Within each request |
|---|---|---|
| Layer 0 | Three of six FP32 routing weights varied on GPU 1. The combined output repeated exactly. | All three GPUs agreed on the combined output. |
| Layer 1 | On trial 5, element 4,784 of the combined output and the next residual each moved by one BF16 step. | The GPUs agreed, including on the changed value. |
| Layer 2 | The same trial differed at 72 of 20,480 residual elements. | All three GPUs agreed. |
| Layer 39 | 12 distinct combined outputs across 12 trials. | All three GPUs agreed. |

Compare the next residual when present, otherwise the combined output (layers 0, 13 and 39). No replicated sample disagreed across ranks. The first difference between runs appeared at layer 1 in 11 of 66 pairs and later in the rest. The early routing-weight changes occurred on trials 2 and 10, **not** trial 5. This does not show that a route changed or that one rounding difference caused a coding failure. The [fused kernel](https://github.com/local-inference-lab/flashinfer/blob/4d616af20c564c4516a2355927221e2f7d1f3091/flashinfer/experimental/b12x/moe/_shared/kernels/persistent_layer/_attn_tail.py#L2507-L2515) uses floating-point atomic additions. Their order is a hypothesis, not a measured cause. Do not use the instrumented run for timing.

### Short decode stabilized without changing TP3

**Keeping just the feed-forward network (FFN) fused was enough for this short prompt.** All three [exports](fusion.jsonl) used the same 135 weight and Engram files, three-way split, attention padding and greedy sampler. On each GPU we checked `prefill256` and decode widths 1, 2 and 4. Every prefill graph had 40 fixed-order expert sums. Each decode graph had 40 calls of the indicated kind. The table uses the same traced binary, a 32 GiB disk row cache and no prefix hits. The [full-layer control](greedy.jsonl) is `native-greedy-traceb`.

| Decode implementation | Distinct top-four lists at token 2, ten trials | Distinct 64-token answers | Documents with changing text, three trials each | Changed text with matching prefill graphs |
|---|---:|---:|---:|---:|
| Full-layer kernel | 10 | 5 | 8/16 | 6/23 pairs |
| FFN kernel only | 1 | 1 | 10/16 | 10/23 pairs |
| Separate kernels with ordered expert sums | 1 | 1 | 10/16 | 10/24 pairs |

For the FFN-only export change only `cute_megakernel_full_layer=False` in the [resident TP3 policy](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/deepseek41/tp3_policy.py#L772-L775). For separate kernels start again from the full-layer control and change only `use_cute_megakernel=False`. Repeat the solo and ordinary document probes above. Within each alternative, all 64 top-four lists repeated exactly. **Between** alternatives the scores differed at token two and the text diverged at token ten. Repeatability does not establish which answer is better.

The [full-layer path](https://github.com/local-inference-lab/flashinfer/blob/4d616af20c564c4516a2355927221e2f7d1f3091/flashinfer/experimental/b12x/moe/_shared/kernels/w4a8_persistent_layer.py#L15-L42) also fuses attention output projection, inter-GPU summation, mixing and normalization. It changes [how partial FFN results accumulate](https://github.com/local-inference-lab/flashinfer/blob/4d616af20c564c4516a2355927221e2f7d1f3091/flashinfer/experimental/b12x/moe/_shared/kernels/w4a8_persistent_ffn.py#L4767-L4796). This narrows the short-prompt investigation to the execution path. It does not isolate an instruction or exclude an interaction with TP3.

**A first-token change survives all three paths.** Take the first two uncached `new-e60` completions on each traced launch. All six used the same 12,288 IDs, slot 0 and four identical graph choices with 3,840 + 3,840 + 3,072 + 1,536 live rows. The first answer token changed from 3425 to 926 on the full and separate paths, and from 926 to 3019 on FFN-only. See `matched_prefill` in [fusion.jsonl](fusion.jsonl). No incremental decode step had run for that answer yet. Keep this ordinary request alongside the 520-token scoring case. Stop the fusion sweep.

### The three GPUs agreed on routes within each request

**The expert choices changed between repeats.** Ten uncached `new-e60` requests used the existing FFN-only core, slot 0, 12,288 identical input IDs, temperature and seed zero, and up to 32 output tokens. One used a different final graph. The [nine matched requests](routes.jsonl) had 3,840 + 3,840 + 3,840 + 768 live rows, three different first tokens and six output sequences. No prompt scores or prefix hits.

We copied the six expert IDs and FP32 weights immediately after routing on each GPU. Count each token and layer once if **any** repeat differs. Check the order before sorting IDs to compare sets. These diagnostic copies cover layers 0–19 in the first two `prefill3840` launches only. The terminal graphs were different from the ones targeted for capture. Do not infer timing or full-model agreement from these samples.

| Token range, zero-based | Token-layer rows | Different six-expert sets across repeats | Disagreements between GPUs on IDs or weights within a repeat |
|---|---:|---:|---:|
| 0–3,839 | 76,800 | 32,225 | 0 |
| 3,840–7,679 | 76,800 | 45,979 | 0 |

Layer 2 showed the first observed change in weights at token 1,030, order at 1,036 and membership at 1,050. At 1,030 the attention selector has 515 compressed positions competing for 512 slots. The router sees the result of that selection. A changing route alone cannot tell us which operation changed first.

### One GPU reproduced the layer 2 disagreement

**The selector chose different positions from identical inputs without any inter-GPU communication.** At token 1,030, 511 positions scored above −1.5703125. Positions 116 and 363 tied at that score for the last slot. In 20 replays of the exact GPU binary, 116 won 19 times and 363 won once. Either is a valid top-512 result. Their attention values need not match.

On the same FFN-only core run four fresh one-token requests using the 12,288 IDs above. Compare only the first `prefill3840` graph. The first two graphs matched on all four runs, the final one differed on the first run. Recover the first 16 key pages in logical order and compare the query, scales, weights, lengths and active width byte for byte. All 12 input sets matched across requests and GPUs. The physical pages changed.

| Layer 2, queries 960–1,215 | Changed within a GPU over four runs | GPUs disagreed within a request |
|---|---:|---:|
| Selected positions | 115 | 114 |
| Expert routing weights | 115 | 0 |
| Six-expert sets | 8 | 0 |

Count a row once if any comparison differs. Every change of selected positions involved a cutoff tie. The attention outputs changed before the replicated routing decisions. This locates one source of variation. It does not prove that it caused a specific final answer or a failed program.

**Isolate selection from scoring.** Replay the captured `MultiQueryFusedMXFP4` binary on GPU 0 with the original 2,048 queries. Present each half of the keys separately so all visible scores fit. Reassemble scores by logical position and sort on CPU by descending score, then ascending position. Three reconstructions agreed. On the full input, 835 of 840 rows with a tie across the cutoff changed membership over 20 runs. No row with 512 or fewer positions changed. All retained scores matched their positions, and no strictly better candidate was lost. See [the capture and replays](dense.jsonl).

### Resolving only cutoff ties cost 6% in the isolated kernel

The [diagnostic patch](dense.patch) leaves the score calculation intact. After the radix pass finds the cutoff, reuse the upper histogram banks to stage up to 512 equal-score entries. If only some fit, count how many tied entries have a smaller 24-bit logical position. Use that rank to fill the remaining slots. Above 512 ties, scan the carry instead. The order in which threads arrive no longer decides membership on this five-byte carry path.

| Median µs per 2,048-query call | Control A | Candidate A | Candidate B | Control B |
|---|---:|---:|---:|---:|
| Full scan on captured inputs | 70.88 | 127.83 | 127.91 | 70.87 |
| Staged ties on captured inputs | 70.90 | 75.36 | 75.25 | 70.87 |
| Staged ties with lengths capped at 512 | 38.67 | 39.34 | 39.35 | 38.67 |

Use 64 calls per CUDA graph, ten warmups and 21 timed replays per process. `variant1/2` in [dense.jsonl](dense.jsonl) are the rejected full scan, `packed1/2` the staged version. Both staged runs matched the CPU reference on all 2,048 rows in all 20 correctness passes. Repeating the same keys to force multiple trims cost 11.3% at 2,048 positions and 7.3% at 8,192 in one pair. These are kernel timings, **not** server TTFT or decode costs.

**Checkpoint-free regression.** In a private [E68 environment](../../plan/RESEARCH.md#hyperflare-on-two-and-three-cards) with the pinned FlashInfer fork, apply `ordered.patch`, `hierarchical.patch`, `dense.patch`, `late.patch`, `partition.patch` and `two-way.patch` in order. Use a fresh compile cache and run `CUDA_VISIBLE_DEVICES=0 python evidence/e69/dense_replay.py` from this repository. Stop after `partition.patch` to reproduce the two-way failure, after `late.patch` for the general partition failure or after `hierarchical.patch` for the original unsplit control. Do not reuse an exported graph.

The test uses unit keys except for zero keys 13 and 448. With 512 visible positions both fit, at 513 only one fits and at 514 both lose. In the middle group 742/1,024 rows changed on the unsplit control. The patched kernel kept 13 on all 20,480 observations. Both controls stayed stable. Separate synthetic checks covered 511/512/513 ties, all-equal inputs and positions 1,023 vs 65,545 to catch low-16-bit comparisons.

The dense change cannot resolve the 520-token case: layer 2 sees only 260 positions there.

### Two other kernels changed the last attention slots

**At 520 tokens, the first observed change was in layer 36.** On two starts of the [signed #478 build](#use-upstream-fixes-for-new-tp3-exports), the same query and candidate IDs produced different selections. E58 query 517 exchanged positions 306 and 328. E60 query 516 exchanged 154 and 297. The next token's score changed. The earlier selector at layer 20 matched the CPU reference throughout. These are prompt positions, not routed experts or output tokens.

Warm with five requests each at 512, 513 and 514 tokens. Alternate E58 and E60 for ten uncached repetitions each, reversing the order each pair. All used the same 512 + 8 split. On the two starts, **22/45 and 22/45** E58 pairs matched every score, versus **6/45 and 4/45** for E60. These pairs share observations. The last four selectors used two cooperating GPU thread blocks per row. That path bypassed the [earlier fix](ordered.patch). Kernel choice can change during export. This comparison does not implicate #478.

On the second start we recovered the five key pages of the final E58 request. We replayed each row on GPU 0, scored two disjoint subsets that each fit in 512 slots and checked all 30 live selections against the reconstructed scores. For query 517, 510 positions scored higher than −2.203125 and three tied there: 304, 306 and 328. The reference keeps the two lowest IDs. A tied selection can change the attention result without losing a higher score.

| [E58 rows changing membership in 20 launches](late.jsonl) | Query 517 | Query 518 | Query 519 | Unique cutoff, query 512 |
|---|---:|---:|---:|---:|
| Two blocks, exact `scored_prefill128` binary | 111/128 | 9/128 | 12/128 | 0/128 |
| One block, exact `scored_prefill2048` binary | 510/512 | 2/512 | 498/512 | 0/512 |
| Two blocks, ordered merge | 0/128 | 0/128 | 0/128 | 0/128 |
| One block, ordered local selection | 0/512 | 0/512 | 0/512 | 0/512 |

Each row is a copy of one captured input. The 2,048-capacity binary ran the **same 520-token examples**, not a fresh capture at 2,048. Both recompiled controls reproduced the variation. The initial diagnostic matched the reference on all 51,200 row executions. On the three tied examples, two-block calls took 15.79–15.82 µs versus 13.33–13.35 µs recompiled. One-block calls took 25.57–25.62 µs versus 25.73–25.81 µs. Use the [same CUDA graph timing protocol](#resolving-only-cutoff-ties-cost-6-in-the-isolated-kernel). These timings predate the masked-row correction below. They are not server latencies.

**Why changing the merge alone is insufficient.** Local selection can discard a tied ID before merging. Stage up to 384 tied entries in the spare histogram and rank by logical ID. Above 384, scan the carry. For two blocks, let the last block merge both 512-entry lists in a 1,024-entry buffer. Otherwise the 512-entry overflow path can still choose by arrival. With the old buffer, the ordered merge alone missed every all-equal test at 1,024–16,384 positions. Wider cooperative merges remain unchanged.

**Checkpoint-free regression.** Use the dense test environment above through `dense.patch`. Run `CUDA_VISIBLE_DEVICES=0 python evidence/e69/late_replay.py` before and after `late.patch`. The [probe](late_replay.py) shuffles unique IDs on each of eight launches, including 383, 384 and 385 ties, all-equal scores and repeated trims. Check both the scores and which positions survived. In [late.jsonl](late.jsonl), `binary` and `singlebinary` are the exported kernels, `auto` and `single` their recompiles, `relay` just the old ordered merge and `fix` and `singlefix` the combined change.

**Masked positions need a final tie-break.** Our first diagnostic export stopped in tuning with CUDA error 700. The [tuning fixture](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/fixtures/mxfp4_indexer.py) offers 16,384 candidates with only 512 visible. A block can see only masked entries, all with ID −1. Ranking them by ID alone sent multiple writers to one slot and left others uninitialized. The four-block probe reproduced an out-of-bounds shared-memory read on GPU 0. The [corrected patch](late.patch) uses the local slot to break duplicate-ID ties in both paths. Compute Sanitizer reported zero errors on the first four-block launch. The one-, two- and four-block probes returned the expected 512 visible IDs and scores. All 40,960 shuffled rows matched the reference.

### The same prompt took two attention paths

**The signed retry fixed the 520-token replay.** With the dense and late patches on the [#478 greedy build](#reproduce-the-greedy-experiment), all 20 pairs of 512 + 8 requests repeated every prompt score, up from [0/20](#layer-20-made-a-different-choice-at-520-tokens). The 128-row graph also switched from two blocks to one during tuning. This is a result for the combined export, not a measurement of either patch alone.

For the same 2,048 E60 input IDs, one 2,048-row graph repeated all scores in 3/3 pairs. Four successive 512-row graphs repeated them in **0/10**. The four-graph E58 control also scored 0/10. Nineteen pairs first differed at input index 1,031 and one at 1,033. Query 1,030 predicts input ID 1,031, counting from zero. Each comparison is within one schedule. The schedules came from separate probes, not a randomized comparison of chunk sizes.

The 512-row graph divides the visible keys for **one query** among GPU thread blocks. Each block proposes positions and a merge keeps 512. This is separate from both TP3 and the four successive calls to the graph. The 2,048-row graph skips that merge.

**One GPU reproduced the first discrepancy.** Replay the signed 512-row binaries with [previously captured layer 2 inputs](dense.jsonl), not a new live capture. Reconstruct scores in halves and verify their hash. Freeze the partial IDs, scores and counts, then launch only the merge 20 times. Positions changed in 0/512 rows starting at 512, 379/387 tied rows starting at 1,024 and 453/453 tied rows starting at 1,536. The first change was at query 1,030: position 116 survived 15 times and 363 five times. Neither outranked the other. No strictly better score was discarded.

The [partition patch](partition.patch) reuses the dense selector's spare histogram space. It compares full logical IDs only within the cutoff group, scanning the complete buffer only when more than 512 positions tie. It covers intermediate and final trims in `_merge_partition_range`, not the separate fast two-way or split-reduction paths.

| Median µs per 512-query merge | Original | Full scan, rejected | [Staged ties](partition.jsonl) |
|---|---:|---:|---:|
| 512–1,023, no trim | 8.72–8.79 | 8.72–8.73 | 8.76–8.77 |
| 1,024–1,535 | 14.29–14.32 | 71.34–71.46 | 14.89–14.91 |
| 1,536–2,047 | 14.87–14.90 | 111.98–113.76 | 15.66–15.68 |

Run original → candidate → candidate → original for each implementation using the [same timing protocol](#resolving-only-cutoff-ties-cost-6-in-the-isolated-kernel). Both recompiles matched the stable CPU reference. Staging added 4.2–5.4% over its paired controls on the two ranges that trimmed. These are isolated kernel times, not request latency.

### Prompt scores repeated on matching schedules

**All 130,182 supplied-token probabilities repeated exactly across three passes over 16 documents.** Each [signed export](partition.jsonl) completed 455 uncached requests with the same traced server, weights and sampling settings. Match the graph names, starting offsets and live row counts before comparing scores. Pairs share requests and are not independent observations.

| Scored input | Dense + late | Add ordered partition merge |
|---|---:|---:|
| Exact prefix pairs, matching schedules | 180/216 | 216/216 |
| Exact full-document pairs, matching schedules | 15/48 | 48/48 |
| Positions with probability spread over 10 percentage points | 453 | 0 |

The partition build passed both score screens against frozen TP2. But at 5,376 E58 IDs one request ran 2,048 + 3,328 live rows. Four others ran 3,840 + 512 + 512 + 512. **5,203 of 5,375 scores differed** between schedules, including 144 probability differences over ten points. The four comparisons all involve the same outlying request. The first difference was at input index 1, before any attention list filled. Ordering ties cannot explain that early difference.

Ordinary generation uses different graphs. Without prompt scoring, we asked for up to 32 greedy tokens three times per document. Of 24 pairs with the same schedule, five stopped immediately both times. All 19 remaining pairs started with the same token, but only ten gave it exactly the same score and only 13 repeated the full text. All nine first-score discrepancies involved `terminal_prefill3072`. Of 20 nonempty pairs on different schedules, two changed their first token. Both involved the same E58 request.

### A stable first token does not guarantee stable code

The [two-way patch](two-way.patch) routes a specialized merge through the ordered implementation. On frozen lists, 824 and 820 of 840 tied rows changed across launches with the original; none changed with the replacement. The [isolated merge](two-way.jsonl) took 29.62 instead of 17.37 µs. The export also retuned `decode2`. Do not attribute a whole-server cost or a change in later tokens to the merge alone.

The [independent audit](audit_replay.py) checked 16 pinned documents, graph order, offsets, live counts, scores and server counters. All [three builds](audit.jsonl) completed 455 requests each. These comparisons exclude immediate stops from the last two columns and match the schedule within each build.

| Successive changes | Exact prefix pairs | Exact document pairs | Same first ID and score | Same full output IDs, up to 32 tokens |
|---|---:|---:|---:|---:|
| Dense + late | 180/216 | 15/48 | 7/19 | 11/19 |
| Add ordered partition merge | 216/216 | 48/48 | 10/19 | 13/19 |
| Also replace two-way merge | 216/216 | 48/48 | 25/25 | 15/25 |

Restricting the last two builds to the **same 13 affected pairs**, first-score matches rose from 7 to 13, full text from 9 to 10. The latest build picked the highest score on 4,096/4,096 greedy decisions. On a [restart](schedule.jsonl), nine matched runs of the short coding prompt still produced six answers.

### Changing the prefill schedule can change the first answer

In [48 one-token requests](controls.jsonl) with **zero decode launches**, all 22 nonempty pairs on the same schedule repeated the top four scores. Two of 17 different-schedule pairs changed the winner, both involving the same E58 request (736 vs 3425). Comparing this start to the previous 32-token run, 59/59 matched pairs repeated the first ID and score. Across schedules 21/58 changed ID. These are overlapping comparisons on 16 documents, not a failure rate. `04-benchmarks` did not repeat the earlier 666-producing schedule on the one-token start.

At both temperatures 0 and 1, changing the [prefill schedule](schedule.jsonl) changed 519/519 supplied-token scores at 520 E60 IDs and 2,031/2,047 at 2,048 IDs. Respectively 12 and 57 probabilities moved by over ten percentage points. We did not recover a second schedule at 5,376 E58 IDs. With the same first 256 IDs and a different suffix, all 22 same-schedule pairs repeated the first 255 scores. With **identical input** and different schedules none of 16 pairs repeated that prefix. The difference starts before the attention cutoff.

### Engram rounds differently across prefill graphs

Both [instrumented starts](row0.jsonl) reproduced all 31 control schedules and score vectors, with 55 prefill launches and no decode per start. Compare row zero at 520 IDs, once as 512 + 8 and once in a single 2,048-capacity graph. Each graph repeated four snapshots per GPU. Token 5 matched the checkpoint embedding. The sampled layer 0 attention values matched. Router logits differed by at most 0.000003815 and the same six experts received slightly different weights. Only **one of 20,480** residual elements differed before Engram. Each rank read identical lookup values across graphs.

The [gathered path](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/deepseek41/engram.py#L2709-L2718) rounds the first two projection results to BF16 before adding the third. The larger graph's reduction matched FP32 addition followed by one BF16 rounding. The two sets of partials differed at one coordinate by 0.000000030. Using **either** set, changing just the rounding reproduced both projections, including all **5,468/25,600** numerical differences. Rounding once matched the BF16 reference computed from the FP64 sum everywhere. Eight zero signs differed between ranks on the larger graph, with no numerical difference.

We crossed each residual with each projection on GPU 0 using the pinned `EngramMix`, layer 1 query × key normalization weights and the recorded epsilon. Both original outputs matched bit for bit at 512 and 256 rows in both orders. Changing just the residual changed **zero** mixed elements. Changing just the projection reproduced **all 2,018/20,480** differences with either residual. The independent FP64 mix missed one small-graph element, so the crossover uses the original GPU operation. Masked controls passed through unchanged.

On the live traces the maximum weight gap reached 0.002061 in layer 1. The order changed in layer 2; layer 3 exchanged expert 255 for 49. The top-six sets differed at 30 of 40 layers on this token. All ranks agreed within each graph. **The crossover isolates the mix, not the later route changes, final answer or task 130.**

### One pass preserves precision without an FP32 buffer

Run [engram_replay.py](engram_replay.py) in the pinned GPU environment. Two seeds replace the contents of the same captured buffers. An integer sum supplies a reference before rounding, including a cancellation case: 1 + 1/256 − 1 must give 1/256. Directing the first BF16 add into an FP32 buffer still lost that fraction. Explicitly casting first and the one-pass Triton sum both matched all **45,875,200** synthetic outputs and all 25,600 captured values from the larger graph. The two BF16 adds missed 7,681,669 synthetic outputs. These are arithmetic stress cases, not independent prompts.

| Rows × 25,600 | Two BF16 adds | Explicit FP32 buffer | One pass in FP32 |
|---|---:|---:|---:|
| 128 | 8.20 / 8.20 | 24.71 / 24.66 | 6.15 / 6.14 |
| 256 | 12.34 / 12.34 | 45.09 / 49.02 | 8.22 / 8.20 |
| 512 | 25.97 / 29.47 | 142.50 / 143.69 | 15.06 / 15.15 |

[Median µs per sum](engram.jsonl), 21 blocks of 50 CUDA graph replays in forward and reverse method order. Inputs were already resident and outputs separate. No projection, interconnect, server or TTFT timing. The existing 512-row graph has three distinct 25 MiB ranges in both Engram layers on every GPU. The replay also passed with output overwriting the first input. A new export must explicitly keep all three live and verify the actual allocation and dependencies. These results do not qualify an engine.

### Decode has a separate source of variation

On the [partition build](fc2.jsonl), 64 two-token requests repeated both IDs. All 64 second-token score lists differed. With matching expert inputs, weights and work order, 78/170 layer 1 pairs differed at element 4,784. All 720 addition orders for a matched pair yielded just the two observed values; the other 5,119 elements agreed. Replaying unordered GPU adds reproduced both. Fixed order agreed across 2,048 copies. Use the device projections here: a CPU reconstruction missed individual products.

Changing router weights alone reproduced a different layer 0 element (1,225), but not the layer 1 difference. In [4,098 reduction orders per layer](router.jsonl), all top-six selections survived and the replay recovered all three and seven observed weight vectors. This shows what can produce the variation, not which addition happened first on a live request.

**Both reductions mattered in [the combined replay](paired-decode.jsonl).** We checked the hashes of the 64 snapshots and processed them in forward and reverse order. These are repeats of one step of one prompt. The table counts distinct 5,120-element outputs in each layer. Both orders gave the same counts.

| Calculation | Layer 0 | Layer 1 |
|---|---:|---:|
| Captured from the server | 2 | 2 |
| Fixed expert sums, captured router weights | 2 | 1 |
| Fixed router, unordered expert sums | 1 | 2 |
| Fixed router and expert sums | 1 | 1 |

For the fixed router, sum the 160 norm fragments and 20 partial dot products in ascending order, then normalize the six selected weights in slot order. The six experts matched the independent high-precision ranking on every rank. For the fixed expert sum, add the six weighted GPU projections in slot order before combining the shared branch and the three ranks. The resulting vectors matched 63/64 and 47/64 original snapshots respectively. **This is an offline replay.** It does not establish repeatability across layers, complete answers or coding tests.

### Rounding once did not stabilize the first token

**The sum-only round stopped after one private export.** The same prompt still produced two different first tokens before decode. The [combined decode replay](paired-decode.jsonl) passed in isolation, but changing decode cannot repair an earlier decision. We did not build a second export, rerun HumanEval or reopen E71 in that round. The [cross-schedule experiment](#live-prefill-repeated-the-first-token) below tests the other sources of variation together.

**What changed.** Apply [sum3.patch](sum3.patch) to Hyperflare Recipes on the [two-way control](#a-stable-first-token-does-not-guarantee-stable-code), using the [#478 greedy setup](#reproduce-the-greedy-experiment) and a fresh forward cache. Keep the same 135 files, four slots, 3,840-token chunks, 8,704 pages, disk Engram with a 32 GiB row cache and no drafts. This is a diagnostic setup, distinct from E71's hybrid storage. We inspected eight graph types per rank. In all 30 instances of the new sum (five graphs × two layers × three GPUs), the partials occupied separate ranges, the projections ran in order and the mix consumed the first buffer after the sum. `scored_prefill2048` kept its original reduction.

**The arithmetic fix worked locally.** The four starts completed [591 requests](sum3.jsonl): 455 main, 57 schedule, 48 one-token and 31 with snapshots. On the 520-ID probe the two scoring graphs reproduced their respective scores without snapshots. All three GPUs agreed within each graph. Comparing the graphs on row zero:

| Boundary | Before | After |
|---|---:|---:|
| Layer 1 projection elements that differed | 5,468 / 25,600 | 0 / 25,600 |
| Layer 1 mixed elements that differed | 2,018 / 20,480 | 0 / 20,480 |
| First layer with a different top-six expert set | 3 | 6 |
| Layers with a different top-six set | 30 / 40 | 29 / 40 |

Router weights still differed in layer 0, before the first Engram lookup. By layer 14 the Engram projections agreed but **20,304 of 20,480** mixed elements differed. The mix also depends on the incoming hidden state. Matching the projection does not make that state identical. This is a single scored row, not a trace of the long unscored prompt below.

**All ten previously conflicting schedules recurred** across the [three generation starts](sum3.jsonl). E60 settled on ID 864 across three schedules. E58 gave three winners across four schedules, and `04-benchmarks` still gave two across three. In the 48 one-token requests alone, the server ran 136 prefill graphs and **zero decode graphs**. Excluding immediate stops, all 15 matched pairs repeated the top four scores. Four of 21 pairs across schedules changed the winner, two pairs per affected prompt. These comparisons share requests and do not estimate a failure rate.

**Reproduce the failing tail.** Use the `token_ids` from [04-benchmarks](../e52/a/nll/baseline/04-benchmarks.json) as a raw completion prompt. Send all 12,029 IDs, temperature and seed zero, four log probabilities, a fresh cache salt and up to 32 output tokens. Do not request prompt scores: that selects different graphs. In [both builds](sum3-cases.jsonl), slot 0 processed the first 11,520 tokens as two `prefill3840` launches and one `terminal_prefill3840`. Only the last graph name and capacity changed in the trace. Both processed **509 live tokens**.

| Last graph | First ID and decoded piece | Lead over runner-up, nats (new build) | What followed on the new build |
|---|---|---:|---|
| `prefill512` | 1718, `</` | 0.500 | Closing tags, stopped after 12 tokens |
| `terminal_prefill3072` | 666, `**` | 0.883 | Two runs diverged on token two (`512` vs `E`), both reached 32 tokens |

Requesting just one token on restart reproduced both IDs and their exact scores. The model assigned `</` **46.7% vs 13.5%** probability on the two paths and `**` **28.3% vs 43.6%**. Neither winner was tied. This is document continuation, not a tool-call or coding verdict. The trace does not prove identical intermediate values. A future fix must cover both tails: replaying only one cannot test the discrepancy.

**Separate scoring from generation.** On the 455-request start, 216/216 prefix pairs and 48/48 document pairs repeated their score vectors on matching schedules. Of 30 matched continuation pairs, eight stopped immediately in both requests. The other 22 repeated the first ID and score, but only nine repeated every ID. On the same 22 nonempty pairs the previous build repeated 12 texts. In the short sort test, each of two starts produced four distinct 64-token answers among nine requests with the same 20 IDs and one `prefill256`. The first differing ID was token 10 on one start and token 8 on the other.

| Same input, different scoring graphs | Changed scores, control → new | Probability shifts over 10 points, control → new | Largest shift, new |
|---|---:|---:|---:|
| E60, 520 IDs | 519 → 519 of 519 | 12 → 11 | 20.8 points |
| E60, 2,048 IDs | 2,031 → 2,028 of 2,047 | 57 → 58 | 61.9 points |
| E58, 5,376 IDs | 5,203 → 5,194 of 5,375 | 144 → 154 | 47.7 points |

The E60 counts held at both temperatures 0 and 1. The E58 comparison reuses one outlier against four identical repeats. Across the full 16 documents on the same schedules, all 130,182 scores repeated on three passes. Against frozen TP2, mean negative log likelihood changed by +0.000367 nats/token on the original set and −0.001906 on the additional set. The latter **improved** but narrowly missed the two-sided screen (z = 2.009, limit 2). The first-token failure stands independently of this threshold.

### Two prefill paths agreed through the first router

**Offline, the two graphs went from 267 different top-six expert sets to zero.** This test stops at the first routing decision in layer 0. The [combined replay](#fixed-arithmetic-repeated-the-first-token-offline) follows a smaller set of inputs through all 40 layers.

**Reproduce before changing arithmetic.** [Three diagnostic starts](tail-paths.jsonl) used the same signed core, slot 0, no cache hits, temperature and seed zero, four scores and one output token. Force the two observed schedules above in small/large/large/small order. Then swap two of the last 509 IDs, excluding the final ID, six times with seed 6904, alternating order. Each start completed 16 requests, 64 prefill launches and zero decode launches. Their results matched. Both the original and swap 5 changed winner across schedules. On all 36 original rank captures the incoming token IDs, 2,841,088 state bytes and 90 pages across eight KV planes (10,252,800 bytes) matched. The large graph processes two halves of 1,536 rows. All live tokens fit in its first half.

**Where the differences start.** The first residual mixer (mHC) split the same dot products into 20 vs 15 parts. Just three of 2,606,080 BF16 outputs changed. Two changes survived MXFP8 quantization and reached 199 sliding-window rows. Separately, even on 172 rows with identical contributions from all three GPUs, the sum differed in 195,515 places: the small graph accumulated in FP32, while the large ring rounded an intermediate pair to BF16. [Crossing the operations](tail-paths.jsonl) on `04-benchmarks` gave these cumulative results:

| Layer 0 replay, 509 live rows | Different FFN input elements | Different top-six sets |
|---|---:|---:|
| Original paths | 827,649 | 9 |
| Round the three-way sum once | 556,775 | 8 |
| Also use 20 splits in both mixers | 10,170 | 0 |
| Also keep each Q-B and WO-A/B projection tile on one worker instead of splitting its sum with Stream-K | 0 | 0 |

**Check the router separately.** Even with equal FFN inputs, matrix size changed how the gate summed its 5,120 products. [router_replay.py](router_replay.py) groups ten 512-wide products into five FP32 pairs and adds them in order. Subtracting the median from every text selection bias preserved the original bias exactly on reversal in 40 layers. It resolved one artificial FP32 tie on `07-serve-hybrid-sh`, row 181: FP64 ranked expert 25 above 85 by 0.0000003944. Routing weights still use uncorrected scores. This does not guarantee every close decision will match FP64. Separately, using the wide graph's warp selector at 128 rows removed 59,782 small weight differences over 20,360 captured rows without changing IDs. [route_width.py](route_width.py) checks padding and ties.

**Holdouts and limits.** [tp3_replay.py](tp3_replay.py) rebuilds the 128 preceding tokens and 509 active rows from the local 1214 snapshot with [layer0_replay.py](layer0_replay.py). Pass the snapshot directory and the same 16-document input file as [audit_replay.py](audit_replay.py). Use the pinned B12X fork with [direct.patch](direct.patch) in an isolated checkout. [Two fresh three-GPU runs](first-route.jsonl) produced identical records. The control changed 108 sets on 16 document tails, 63 on six swaps and 96 on 16 disjoint interior windows (seed 6910). The candidate matched across shapes and ranks on all 19,342 correlated positions, including the router logits, IDs and weights. FFN input differences fell from 21,969,173 to zero. Membership agreed with independent CPU FP64 ranking **on each candidate input**. Three sets differed from the original small path, 268 from the large path and two from both. Matching the two shapes does not preserve every old answer.

**Cost on these cards.** [tp3_reduce.py](tp3_reduce.py) sends each original BF16 shard to both peers, adds by rank in FP32 using existing scratch and keeps the gather. Against an exact integer reference, the ring missed 5,926,262 of 35,389,440 seeded outputs, the direct variant zero. It also matched the once-rounded FP64 reference on the captured triples in all shard positions. Across two sizes and two synchronization modes the median overhead over the ring was 1.26–2.22%, versus 5.75–7.87% for separate reduce-scatter and gather. [Isolated timings](prefill-kernels.jsonl) for stock vs fixed gate projection were 16.38 / 16.38 µs at 512 rows, 27.28 / 32.09 at 1,536 and 32.85 / 44.91 at 1,920. [projection_replay.py](projection_replay.py) tests projection shapes separately. These timings do not measure served latency. No checkpoint or launcher change.

### The expert sum changed every row entering layer 1

**With the same routes and weights, each GPU produced the same local expert results on both paths.** The difference came when the GPUs combined them. The large graph rounded the first pair before adding the third contribution. That changed 17,783,575 of 99,031,040 BF16 values (17.96%) on the 38 windows above. [Sending the original shards](direct.patch) and rounding only the final sum matched the small graph and an independent CPU FP64 sum on all three ranks. See [expert-block.jsonl](expert-block.jsonl).

**Verify the controls first.** Two more starts of the same signed core repeated all 16 requests and prefix states. [expert_replay.py](expert_replay.py) reconstructed the 54 [expert hashes](expert-capture.jsonl) and [carry_replay.py](carry_replay.py) matched the 40 [transition hashes](carry-capture.jsonl) for the original 509 rows at both widths. Treat positive and negative BF16 zero as equal. Run `B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1 python evidence/e69/expert_replay.py SNAPSHOT INPUTS` twice in the first-router environment. Use the exported packed M32 expert kernels, not the standalone M16 heuristic. Preserve the five-column tile order for the original Engram projection.

After combining the three ranks, GPU 0 replayed the transition into layer 1. Hold the residual and layer 0 mixer coefficients fixed, and vary one operation at a time. The two processes gave identical [records](carry.jsonl). Count only `source=fixed` (38 windows); `small` and `large` validate the original paths. Each pair counts differing elements and rows with at least one difference.

| Change from the small path | Layer 1 initial QKV elements | Affected rows of 19,342 | Rows with changed mixer matrix |
|---|---:|---:|---:|
| Round the first pair early | 22,536,981 | 19,342 | 19,342 |
| Use whole tiles for Engram projection | 14,621 | 89 | 920 |
| Split the mixer sum 15 ways instead of 20 | 4,078 | 11 | 19,323 |
| Compare widths with one rounding, whole tiles and 20 splits on both | 0 | 0 | 0 |

The mixer matrix also feeds later residuals. Checking only the attention projection would have missed most of its differences. This replay ends at the initial layer 1 projection. It cannot show which final token should win or whether the coding verdict will repeat.

### A few changed cache entries reached hundreds of queries

**Changing only the matrix sizes used to build the cache and selection weights changed 861 of 3,054 attention outputs.** Changing only the size of the reader changed none. These are six correlated comparisons on one prompt, not a failure rate. The earlier layers already delivered different inputs in the live run. We held each input fixed in turn to isolate the extra effect of the cache writer.

**Controls.** Two more starts of the same signed core repeated the 16 uncached requests, 64 prefill launches and zero decode launches above. [Start f](kv-capture.jsonl) captured the inputs to the four shared KV sources (layers 2, 8, 14 and 20). [Start g](kv-live.jsonl) read back the four new logical pages and the first attention read at layers 2, 8 and 14. Both repeated the original token results. The live cache matched the replay on both shapes, both repeats and all three ranks. We checked the layer 20 cache but did not replay its downstream readers.

[kv_replay.py](kv_replay.py) reproduced all 44 captured tensors, including 28 matrix products. On the same inputs, changing 512 to 3,072 rows changed 1,559,958 FP32 gate values and 1,547,644 FP32 value entries. [After packing](kv.jsonl), just **32 of 904,952 bytes** differed over 2,542 slot comparisons: 16 index bytes in 16 slots and 16 latent bytes in eight slots. The query coefficients are separate from those bytes.

[kv_attention.py](kv_attention.py) replayed each rank's data on GPU 0. It reproduced 1,563,648 selected positions and scores and 116,100,864 packed output and scale bytes before any substitution. Each row below compares the same six sets of 509 queries. Count a row once if any rank changed, and count a replacement once if a selected position left the set. [Two runs agreed exactly](kv-attention.jsonl).

| Change on otherwise identical inputs | Positions replaced | Changed output rows | Changed final queries |
|---|---:|---:|---:|
| Selector and attention reader width only | 0 | 0 | 0 / 6 |
| Index and coefficient changes only | 27 | 23 | 0 / 6 |
| Latent bytes only, positions fixed | 0 | 848 | 2 / 6 |
| All three changes | 27 | 861 | 2 / 6 |
| Same fixed-order products at both widths | 0 | 0 | 0 / 6 |

Index bytes alone replaced 22 positions and coefficients alone replaced five. Seven changed latent slots were read 917 times. The combined change touched 158,502 output bytes. For comparison, the original paths with **different** upstream inputs disagreed on 42,674 positions across 1,527 rows, counting one direction. The isolated result cannot explain that entire gap. Matching outputs between widths also does not imply preserving either original output.

**Use fixed-order products for the next replay.** [kv_widths.py](kv_widths.py) put the same 128 seeded rows at random offsets in ten signed prefill capacities, 128 through 3,840. [Across two runs](kv-widths.jsonl), 26/28 stock products varied with width, 22/28 varied when requesting cuBLASLt without split-K and 0/28 varied with fixed sums. Repeated 512-row blocks also matched at the two original widths, but do not cover every capacity. At 2,048 and 3,840 the fixed path matched even after shuffling the rows. It reduced mean FP32 error against CPU FP64. It did not always improve BF16 rounding: 77 key entries missed the rounded reference vs 38 / 77 on stock, and ten coefficients vs 0 / 16.

For the layer 2 value projection alone, medians across four timing samples at 512 / 3,072 rows were 18.41 / 68.51 µs stock, 24.62 / 76.99 µs without split-K, 18.31 / 95.38 µs fixed and 18.32 / 108.80 µs in blocks. This is a cost to measure in a full replay, not a served latency estimate.

To reproduce, use the first-router environment with the signed build's selector patches. Pass the local checkpoint and the eight captured normalization tensors to `kv_replay.py` and `kv_widths.py`. For `kv_attention.py` also pass the selector, logical pages and rank-local attention tensors from start g. The hashes and measurements are here. The raw captures stay local. No new export, coding run or recipe change.

### Fixed arithmetic repeated the first token offline

**The same three GPUs produced identical scores for every possible next token at both widths.** On `04-benchmarks`, the original paths picked `</` and `**`. Both replays picked `**` after fixing the order of operations. The weights and three-way split stayed the same.

| Disagreements between 512 and 3,072 rows, 509 live | Original arithmetic | Fixed arithmetic |
|---|---:|---:|
| [Top-six expert sets](tail.jsonl), original prompt, layers 0–19 | 3,489 / 10,180 | 0 / 10,180 |
| [Vocabulary scores](suffix.jsonl), original plus six seeded swaps | 904,960 / 904,960 | 0 / 904,960 |
| First output tokens, same seven inputs | 2 / 7 | 0 / 7 |

**The answer can change even when the original paths agreed.** Three of the five previously matching pairs switched winners. The swaps share one document and most of its tokens. These are regression cases, not independent quality samples. The [coding prompts](#one-coding-result-changed-under-the-same-settings) were at most 431 tokens long, so this long-prompt test cannot explain the change in task 130.

**How to check the result.** [Start h](suffix-live.jsonl) recorded 16 one-token requests with no decode launches. Both controls reproduced all 129,280 scores for each of the 14 distinct input and width combinations. Start each path from the same saved state after 11,520 tokens. Run [tail_replay.py](tail_replay.py) with the snapshot, routes, KV inputs from starts f and g and an output directory. Pass the snapshot, start g inputs, that directory and the start h captures to [suffix_replay.py](suffix_replay.py). The latter consumes the computed layer 20 handoff, retaining absolute positions and all global keys but starting a fresh local window for the last 128 rows. Neither replay substitutes later activations from the server.

Use the pinned three-GPU environment above with `B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1`. The candidate keeps 20 mixer splits, whole projection tiles, ordered router and KV sums, centered selection biases and one rounding after the FP32 rank sum. The common 128-row suffix stays unchanged. Two fresh processes produced identical records. This tests a combined calculation, not the cost or necessity of each change. No candidate server has run it yet.

### Three graph sizes agreed on seven more inputs

**The fixed calculation repeated every next-token score offline.** [Start i](holdout-live.jsonl) used the same signed core for 32 one-token requests, 128 prefill launches and zero decode launches. For each 12,288-token input, three graphs processed the same last 768 tokens from identical incoming state. The [unmodified replay](holdout.jsonl) first matched all 2,714,880 live scores (7 inputs × 3 widths × 129,280 tokens). With the same changes as the 509-token test, differences against the 1,024-row graph fell from **1,809,920 to zero**. Two fresh processes emitted identical records.

| Arithmetic and graph capacity | E58 prediction after `61.` | Actual next tokens matched | Mean negative log probability of the actual token |
|---|---|---:|---:|
| Original, 1,024 | `12` | 4/7 | 2.2043 |
| Original, 3,072 | `07` | 4/7 | 2.2399 |
| Original, 3,840 | `02` | 4/7 | 2.1748 |
| Fixed, each of the three | `02` | 4/7 | 2.1871 |

E58 was the only input whose winner changed with graph size. The source continued with `39`, so every path missed it. The three original predictions repeated in reverse request order. Lower negative log probability means more weight on the source token. Seven positions cannot establish a quality gain or loss, and this replay measured neither serving latency nor generated code.

[holdouts.py](holdouts.py) tokenizes E58, E60, E61 and four Python source bundles at `f9b5a57` once, then withholds the next ID. Seed 6914 selects the Python windows. Pass the snapshot and parsed start i captures to [holdout_replay.py](holdout_replay.py) in the environment above. The 3,840-row control uses nine mixer splits across the full Engram-to-KV input at layer 14 and 15 per half for the feed-forward mix. Using the half-width geometry for both missed 76,967 router scores on E58. The candidate kept 20 splits throughout the variable-width part.

### Moving the chunk boundary stopped changing the offline scores

**The original paths disagreed on 904,960 of 904,960 next-token scores. The fixed paths agreed on all of them.** [Replay both chunks](holdout_replay.py) with `--split` on the same seven inputs. Start at token 7,680, use a 3,072-row final graph and let each path build its own sliding window, index and KV pages. The control matched all 14 [live captures](holdout-live.jsonl) before the fix ran. Two fresh processes produced identical [records](split.jsonl).

| Last 4,608 tokens | E58 prediction | Source tokens matched | Mean negative log probability |
|---|---|---:|---:|
| Original, 3,840 + 768 | `07` | 4/7 | 2.2399 |
| Original, 3,072 + 1,536 | `02` | 4/7 | 2.2407 |
| Fixed, either split | `02` | 4/7 | 2.2264 |

Only E58 changed winner. Starting earlier also changes which cache entries the fix recomputes. Compare paths within each experiment, not against the scores from the 11,520-token prefix above. This result says nothing about differences introduced before token 7,680 or during decode.

### Live prefill repeated the first token

**All ten previously conflicting schedules agreed on the first token for each prompt.** The [signed TP3 run](prefill-live.jsonl) started from token zero. Its 150 uncached requests processed 1,460,136 tokens in 512 prefill launches and **zero decode launches**. This clears the first-token check only.

| One-token comparisons | Requests | Same schedule, exact | Different schedules, same winner or stop | Same top four scores, nonempty pairs |
|---|---:|---:|---:|---:|
| Three prior conflicts | 20 | 10/10 | 48/48 | 48/48 |
| All 26 inputs, including those three | 134 | 94/94 | 291/291 | 287/287 |

The table compares pairs of requests, not independent trials. Twelve requests stopped immediately. The other 16 requests scored the supplied tokens at temperatures 0 and 1. Repeats within each schedule matched exactly. At 520 IDs, splitting 512 + 8 instead of using one graph changed 7/519 probabilities, starting at index 513. The largest gap was 1.62 percentage points and the mean loss differed by 0.0000242 nats/token. At 2,048 IDs, four calls of 512 matched one call on all 2,047 scores.

**Reproduction.** Keep the [sum-only setup](#rounding-once-did-not-stabilize-the-first-token). Apply [warp.patch](warp.patch) after [direct.patch](direct.patch) in FlashInfer and [prefill.patch](prefill.patch) after [sum3.patch](sum3.patch) in the recipe. The variable-width path uses whole projection tiles, fixed gate and KV products, 20 mixer splits, a common warp router and one rounding of the three-rank sum. Keep the packed suffix intact. Inspect the signed graphs on all three ranks. Use the [schedule probe](schedule-probe.patch) with captures disabled and run [prefill_replay.py](prefill_replay.py) on the original 16 documents and the [seven withheld continuations](holdouts.py). Check each requested schedule against the actual launches. The same 135 read-only weight and Engram files served all requests. No temperature substitution, host cache hit, swap, OOM or thermal slowdown was recorded.

### Ordered decode still changed the function signature

**One client got seven different 64-token continuations in ten attempts.** All ten used the same 20 input IDs, slot 0, one `prefill256` and 63 `decode1` launches. The first different token was a newline choice at position 8. The variation survived removing all whitespace. Six replies shared the first 13 generated IDs. Three continued with `stable_topological_sort(graph)` and three with `stable_topological_sort(nodes, edges)`. The winning token at position 14 led by 1.47 to 11.36 percentage points. These are partial programs. We did not grade them.

| [Uncached probe](decode-live.jsonl), temperature and seed zero | What repeated | What changed |
|---|---|---|
| 64 two-token replies | IDs 9854 and 36490 every time | Token two had 27 distinct top-four score lists. The runner-up probability stayed below 0.00000004. |
| 10 solo coding replies | First seven IDs and first token's scores | 42 of 45 pairs differed in output IDs. |
| 16 documents, three replies each, up to 32 tokens | All 48 matched the prefill build's first ID and scores or immediate stop (12 stops). | Six documents changed later. Among nonempty pairs, 4/16 with matching schedules and 12/20 with different schedules changed. |

**The sampler chose the unique highest reported score on all 1,620 returned tokens** excluding warmup. Scores already varied on the first decode step, before the text diverged. The trace does not show which operation changed them. Pairs reuse requests and do not estimate a production failure rate.

**What the patch fixed.** The eight-row W4A8 full-layer kernel now sums 160 normalization fragments, 20 router partials and six FP32 weighted expert outputs in fixed order. In isolation, 13/14 active cases missed the reference router weights or varied between launches before the change, zero after. Each arm ran 32 launches per case, including two additional all-masked cases, at widths 1, 2, 4 and 8. The test used captured activations and checkpoint gates from layers 0 and 1, seeded synthetic expert weights, a CPU sum and guard bytes around the workspace. It did not exercise the full model.

Both signed kernel variants changed in all 360 full-layer calls across 40 layers, three ranks and three decode widths. All 48 prefill graph inventories matched the prefill build. Each new kernel still contains five vector atomic-add instructions. Instruction counts alone cannot tell us whether any changed the answer.

**Reproduction.** Start with the live prefill setup above. Apply [ordered-decode.patch](ordered-decode.patch) after `warp.patch` in FlashInfer and [planner.patch](planner.patch) after `prefill.patch` in the recipe. For the diagnostic server apply [decode-probe.patch](decode-probe.patch) after inference 0003 **instead of** the schedule probe. Reuse the same 135 files, 3,840-token chunks, 8,704 KV pages, disk Engram with a 32 GiB row cache and no drafts. On a fresh server run [decode_replay.py](decode_replay.py) with the [pinned 16-document inputs](audit_replay.py) and the run directory. It checks launch order, offsets and counters, and exits nonzero if answers change.

The server completed 123/123 requests including one warmup, processing 392,094 input tokens in 212 prefill and 1,540 decode launches. No cache hits, parameter substitutions, request failures, swap, OOM kills or thermal slowdowns were recorded. **Stop this round before HumanEval and E71.** No throughput or quality claim for this build.

### One rounded byte changed the next layer

**The three GPUs agreed with each other on every request. Across requests they returned 30 different score vectors for the second token.** The [first-step trace](decode-order.jsonl) used the same signed core as the combined run, with a separate instrumented server. After one warmup, all 64 uncached requests used the same 20 IDs, slot 0, `prefill256` and `decode1`. They returned the same two IDs, 9854 and 36490. The incoming continuation state, live KV entries, embedding and position repeated byte for byte.

Layer numbers start at zero. The first rank-local difference, at layer 0, disappeared when the three ranks added their results. The first **combined** difference came at layer 5. On rank 0, only logical column 2443 changed after the first attention output projection (`wo_a`). We replayed that layer on all three cards with the same inputs and weights. Changing only the order of its 14 FP32 additions reproduced both paths:

| Order | FP32 sum | After BF16 rounding × 1,024 | MXFP8 byte | Matching live requests | Distinct final score vectors in those requests |
|---|---:|---:|---:|---:|---:|
| Forward | 0.014190679416060448 | 14.5625 | 87 | 55 | 28 |
| Reverse | 0.014190673828125 | 14.5 | 86 | 9 | 2 |

The scale stayed fixed. In E4M3 the tie at 14.5 rounds to 14, while 14.5625 rounds to 15. Across **all 64** requests the corresponding replay matched the summed attention output, expert input, combined output and next residual. The two paths differed in 81 attention values, 32 expert inputs, 1,884 combined outputs and 1,682 next-layer residuals per GPU. Reversing the same operation on layer 4 left the combined result unchanged.

This isolates a mechanism, not the exact order in which the live GPU blocks finished. The two groups each contain multiple final score vectors, so this one change cannot explain everything. The trace also sampled reused mixer buffers after launch. In two trials one contained the preceding layer's coefficients. We did not treat those snapshots as proof of what the next kernel consumed. The order comparison held those inputs fixed.

**Isolated replay.** [The experimental patch](ordered-projections.patch) gives each projection split its own FP32 storage, folds the splits in a fixed order, and holds the expert split count and mixer arithmetic constant across batch widths. The eight-row workspace grows from 5,062,144 to 16,203,264 bytes per rank. With just the projection and expert changes, padding one active row to four changed 2,913 mixer values and four next residuals on the layer 5 example. Using the solo mixer at both widths removed those differences.

Across 12 captured cases, 64 calls each, the control varied internally in ten cases and changed the combined output in seven. The patch repeated all 12 in two processes. Per process, a separate projection calculation matched 2,285,568 partial values. Two local values unseen in the captures were possible under other orders of the four `wo_b` contributions; all 24 orders gave the same three-rank sum at those columns. All 576 active row comparisons across mixed batches matched solo, with eight launches per batch. This is a targeted sample, not a replay of the entire model.

### All 40 layers repeated in isolation

**Two fresh processes produced identical [results](decode-rows.jsonl), with no differences in 19,520 row comparisons each.** Each layer ran on three GPUs with real checkpoint weights. Seeded inputs enter each layer independently. A row must match its first solo result byte for byte, including the next layer's inputs where fused. Each rank must agree, inactive rows must contribute zero and the workspace guards must stay intact.

| Decode kernel | Changed solo repeats | Changed rows in mixed batches | Changed rows with 6–8 copies routed together |
|---|---:|---:|---:|
| [First combined build](ordered-decode.patch) | 97/2,240 | 9,899/10,560 | Not run |
| Ordered projections, before synchronization | 0/2,240 | 110/10,560 | See two-layer test below |
| [Ordered projections with synchronization](ordered-projections.patch), each process | 0/2,240 | 0/10,560 | 0/6,720 |

All 110 remaining mismatches came from layer 19. Seven rows shared expert 370. The first differing partial results were in its first projection (FC1). The new ordered path could overwrite shared memory while another warp was still reading the last scale tile. Forcing six, seven or eight copies of one row through the same experts at layers 19 and 0 changed **48/96, 112/112 and 128/128** rows. Adding a block barrier before reuse and rebuilding the kernel cleared all three cases. This race was in the experimental path. It does not explain the original live server's single-client failure.

The synchronized kernel also reproduced the 12 captured cases above. Clearing the workspace only at startup instead of before every launch gave the same 2,440 results on layers 0, 5, 13, 19 and 39. The first solo results differed from the original control in **14 of 40 layers**. Stability within one implementation does not establish equal arithmetic across implementations, coding quality or serving speed.

**Reproduction.** Use the three-GPU environment from the combined build. Apply `ordered-projections.patch` after `ordered-decode.patch` in FlashInfer and use a separate compile cache per variant. Run `python -B evidence/e69/decode_rows.py "$SNAPSHOT"` without `-O`. The probe uses seeds 6925–6964, eight independent rows per layer and eight CUDA graph replays per layout. It covers reordered, padded, duplicated and missing rows. The crowded test is deliberately harsher than the four-slot server. Counts are repeated comparisons, not independent requests.

### Short code repeated while seven documents still diverged

**All ten solo requests returned the same 64 tokens and scores.** Each fragment used `def stable_topological_sort(graph):`. This tests one incomplete program. It does not tell us whether the implementation works. Across all non-warmup responses, the sampler selected the unique highest reported score **1,640/1,640** times.

| One client, temperature and seed zero | [Ordered decode](decode-live.jsonl) | [With synchronized projections](decode-sync.jsonl) |
|---|---:|---:|
| Distinct top-four lists at token two, 64 short replies | 27 | 1 |
| Distinct code fragments / score sequences, ten replies | 7 / 10 | 1 / 1 |
| Document replies matching the prefill control at token one or immediate stop | 48/48 | 48/48 |
| Documents with different answers across three attempts | 6/16 | 7/16 |
| Nonempty pairs with different answers, matching prefill schedule | 4/16 | 7/15 |
| Nonempty pairs with different answers, different schedules | 12/20 | 11/21 |

Four documents stopped immediately on every attempt. On all 12 with text, the new build gave the same second token but three different top-four score lists per document. The earliest answer change came at token three on `new-e61` across different schedules. Restricting both builds to the 34 nonempty pairs with the same recorded schedules across builds gave 16 disagreements before and 18 after. Pairs share requests. This establishes a remaining failure, not a change in the failure rate.

**Earliest change with the same schedule.** Requests 98 and 114 used the same [5,939 input IDs](../e52/a/nll/baseline/07-serve-hybrid-sh.json), slot 0, `terminal_prefill3840` (3,840 live rows), `terminal_prefill3072` (2,099) and four `decode1` calls through token five. Scores first differed at token two. Both returned `[1718, 128825, 10767, 1018]` before the split. The `earliest_same_plan` record preserves both rankings.

| Request | Probability of ID 30 at token five | Probability of ID 1718 | Selected ID | End |
|---:|---:|---:|---:|---|
| 98 | 58.45% | 41.53% | 30 | 32-token limit |
| 114 | 22.72% | 77.25% | 1718 | Normal stop after 12 tokens |

Neither token ranking was a tie. We did not capture the cache for these two requests. The trace below reproduced the split on the same signed core.

**Reproduction.** Repeat the [ordered decode probe](#ordered-decode-still-changed-the-function-signature) with [ordered-projections.patch](ordered-projections.patch) and a fresh compile cache. The signed `gb202-tp3-202612210452` export used both executable sections from the 40-layer replay. All 360 full-layer nodes changed across three ranks and three decode widths. All 48 prefill inventories matched. The server binary, 135 payload files, disk Engram with 32 GiB cache, 8,704 GPU pages and draft-free settings stayed fixed.

The server completed 123/123 requests including warmup, with 392,094 input tokens, 212 prefill and 1,558 single-row decode launches. No prefix hits, clamps, failed requests, container swap, OOM kills or sampled thermal slowdowns. The [probe](decode_replay.py) exited nonzero because answers changed. That stopped the run before graded coding and E71. The [hybrid Engram performance numbers](../e71/README.md) belong to a different build.

### Decode chose different positions from the same cache

**The first difference came from the sparse attention selector at layer 2, counting from zero.** In a [new trace](decode-cache.jsonl), 12 requests for the same 5,939 IDs matched the failing schedule above. All 36 rank snapshots agreed byte for byte on the incoming continuation state and all eight live cache and index regions across 47 logical pages. Physical allocations differed. Drafts were off.

At the first decode step, 487 of 2,970 positions scored above the cutoff. **27 tied at −1.1484375 for the last 25 places.** The three GPUs picked three different sets in each of the 12 requests, 14 sets in total. Equal scores need not point to equal values. After the ranks combined their results, the token-two scores agreed across ranks within each request but differed across all 12 requests. Eleven picked 1718 at token five and one picked 30.

**Control.** After one warmup, run four cycles of a 20-ID coding prompt, four copies of `07-serve-hybrid-sh` and one `08-bench-decode-py`, with output limits 2, 5 and 2. Use a fresh salt each time. The instrumented server completed 25 requests and 72 single-row decode steps. Replaying the signed layer-2 attention kernel with each recorded selection reproduced **216/216** outputs. Holding positions fixed made the result byte-identical on each GPU. Nearby lengths without a split tie also repeated. This isolates a cause of attention variation without assuming it explains all seven document failures.

### Ordering ties fixed all seven fused selectors in replay

The [TP2 rule](../../patches/sglang/0055-dsv4-topk_v2-exact-deterministic-top-k-ties-by-lowes.patch) ranks higher scores first and breaks exact ties by lower logical position. Sorting the output after selection cannot recover a discarded position. In FlashInfer, [apply the rule](decode-topk.patch) both when a block trims its list and when blocks merge. Refine only a split cutoff, one byte of the inverted position at a time. [Candidate lists](decode-candidates.patch) need the same rule: a list of 16,384 entries can point past position 65,535, so use the cache length to bound the search.

The signed selector and the rebuilt automatic path used the cooperative merge on the saved case. Forcing the serial path and doubling its temporary buffer to 1,024 fixed that case but missed the reference 384/384 times on 1,311 equal scores. Changing only the cooperative merge failed at 87,553 tied positions, just beyond 171 blocks × 512 slots. With local trimming fixed too, the single-row test passed 4,608 selection checks, 2,688 attention checks and 2,400 synthetic stress checks through 524,288 keys.

**[All three widths](decode-widths.jsonl).** The original compiled executables matched all four distinct signed selectors. For layers 2, 8, 14, 24, 28, 32 and 36, recovering scores in chunks of 512 and 384 gave identical values across chunks and ranks for each input. The live ranks disagreed on positions in 387/504 step-layer comparisons. Layer 20 uses a separate hierarchical path and had no rank disagreement in 72 steps.

| Offline batch width | Original selections differing from reference | Patched | Rows varying across eight calls, original → patched |
|---:|---:|---:|---:|
| 1 | 8,919 / 12,096 | 0 / 12,096 | 1,204 → 0 |
| 2 | 8,874 / 12,096 | 0 / 12,096 | 1,207 → 0 |
| 4 | 8,820 / 12,096 | 0 / 12,096 | 1,209 → 0 |

Each width repacked the same 1,512 captured rows (72 steps × 3 ranks × 7 layers). Of those, 1,212 had a split tie. All calls retained the correct score multiset. The **26,613 → 0** differences count position sets against a stable CPU sort, not independent requests, coding errors or live multi-client trials.

**Cost.** Time the single-row selector plus reset in both orders, 21 samples of 64 calls per arm per GPU. The extra median time was 4.51–4.76 µs on the 2,970-key row and 0.07–0.12 µs at 2,965 keys without a split. At 131,072 synthetic keys it was 4.96–5.12 µs for shuffled tiles and 76.91–79.48 µs when every score tied. These timings exclude the rest of decode.

**Checkpoint-free regression.** Use the [pinned FlashInfer setup through `two-way.patch`](#resolving-only-cutoff-ties-cost-6-in-the-isolated-kernel). Run `CUDA_VISIBLE_DEVICES=0 python -B evidence/e69/decode_topk.py` with a fresh compile cache per variant. The [probe](decode_topk.py) uses seed 6903, shuffled physical pages and candidate IDs, mixed lengths and dirty scratch. The original missed 1,561/2,688 checks on GPU 0. After `decode-topk.patch`, 779 misses remained, all on candidates. Apply `decode-candidates.patch` next. All 8,064 checks passed across GPUs 0, 1 and 2.

### Stable cutoffs repeated all 16 document continuations

**The same 36 pairs went from 18 different answers to zero.** The [live comparison](decode-cut.jsonl) matched the synchronized build's prefill plans on all 48 requests. All 12 documents that produced text repeated their answers and top-four scores across three attempts. Four stopped immediately every time. The 5,939-ID example now chose token 1718 at position five and stopped at 12 tokens. All ten short coding fragments matched. Across 123 requests including warmup, greedy chose the unique maximum on 1,620/1,620 returned tokens after warmup.

Repeat the [synchronized export](#short-code-repeated-while-seven-documents-still-diverged) with just the two decode selector patches above. Verify the **selected** executable sections, not just their presence in the cache. The signed `gb202-tp3-202612211358` used two other tuning variants. With those choices, the unpatched control missed 26,592/36,288 captured comparisons. The signed variants passed all 36,288 and all 8,064 synthetic checks. A separately retuned copy at width four passed 24/24 payload and guard checks. Use the same 32 GiB disk-cache configuration for this comparison. The seven selectors tested here do not cover every intermediate trim in layer 20.

**[Same core, 112 GiB hybrid Engram](decode-qualification.jsonl).** Three scoring passes repeated all 130,182 supplied-token probabilities. All six pooled screens passed. The separate schedule challenge still moved 7/519 probabilities by up to 1.622 percentage points on one 520-ID input when split after 512. Greedy chose the maximum on 4,096/4,096 unpenalized tokens. Raw log probabilities precede penalties and masks. Compare against the allowed, adjusted distribution when those features are active.

| Four coding clients, temperature and seed zero | Pass 1 | Pass 2 |
|---|---:|---:|
| HumanEval | 160/164 | 160/164 |
| Output tokens / wall seconds | 29,762 / 85.56 | 29,762 / 85.03 |
| Wall tok/s / correct programs per generation hour | 347.84 / 6,732 | 350.04 / 6,774 |
| Median first text | 87 ms | 87 ms |

Both passes on one untraced launch returned the same text, extracted program, parse result and verdict on every task, including the same misses on 130, 132, 140 and 145. These independent short prompts earned [E71 workload tests](../e71/README.md). They do not establish invariance to reusing conversation history or competing requests. The selector trace, scoring trace and untraced server have different binary hashes. All three loaded the same signed model core.

### Every trim must use the same tie order

**A final sort cannot recover a position lost earlier.** Layer 20 first reduces local lists, then merges partial results. Five intermediate selections still broke cutoff ties by arrival order. On the signed kernels a 2,049-entry merge sometimes dropped logical position 13 in favor of 448. Both had the same score. This is a reproducible kernel defect, not evidence that ordinary requests hit it often.

| Selection against descending BF16 score, then ascending logical ID | [Before](trim-before.jsonl) wrong / checked | [After](trim-after.jsonl) wrong / checked |
|---|---:|---:|
| Deliberate ties crossing a local, submerge or carry cutoff | 299 / 416 | 0 / 416 |
| Clear boundaries or no intermediate trim | 0 / 640 | 0 / 640 |
| Captured prefill and decode rows | 0 / 5,664 | 0 / 5,664 |

Use the actual exported kernels, keeping candidates fixed for merge-only tests. Compare retained **sets**, not write order. Repeat each synthetic case 16 times at the applicable widths 1, 2, 4, 128, 256 and 512. Exercise both sides of the 2,048-entry carry, the 16-way submerge, streaming and final local trims. Replay 480 prefill rows ten times and 216 decode rows four times. These are repeated checks, not 6,720 independent prompts.

**Smallest merge case for maintainers.** Use one decode row with 2,049 positions. Give positions `2 + 3*i` for `i = 0..510` score 8,192, positions 13 and 448 score 4,096, and all others zero. All three scores are exact in BF16. Freeze the local candidates. Run the merge 16 times, keeping 512 positions. The first 511 winners leave one place for 13. The original width-one kernel returned 448 instead on [13/16 calls](trim-before.jsonl), the replacement on [0/16](trim-after.jsonl). Repeat with 2,048 positions and with 512 clear winners as controls. This tests the hierarchical merge without sampling or a language task.

[Pass the logical IDs at all five sites](all-trims.patch) and version the cache keys for both local and merge kernels. Re-export into an isolated cache. The [kernel inventory](trim-kernels.jsonl) also found 11 retuned variants per rank. Do not attribute an end-to-end timing difference solely to the five edits. Across [123 live requests](trim-live.jsonl), all 36 nonempty document pairs again matched in text and top-four scores. The [untraced qualification](../e71/README.md) used the same signed core with the request guard enabled.

### Separating kernels cost 15% of correct programs per hour

Repeat the two four-client coding passes on untraced hybrid Engram (112 GiB), one launch per export. Pool total tokens or passing tasks over the sum of generation times, including failed attempts. Both launches used the same server binary. **FFN-only has no coding or speed measurement.**

| Greedy coding | Full layer | Separate kernels |
|---|---:|---:|
| Passed, first / second | 160 / 159 | 159 / 160 |
| Changed programs / syntax trees / test outcomes | 29 / 26 / 1 | 7 / 7 / 1 |
| Output tokens / generation seconds | 59,061 / 165.82 | 59,586 / 196.00 |
| Wall tok/s / correct programs per hour | 356.17 / 6,926 | 304.01 / 5,859 |
| Median first token, first / second | 85 / 85 ms | 89 / 89 ms |

The separate path repeated the short answer and scores from the traced launch, picked the best token on 4,096/4,096 greedy decisions and passed all 24 stop checks. Yet seven of 16 documents still changed text, and task 130 produced the **same two programs in reverse order**. Both paths passed 319/328. The observed 15.4% cost bought fewer edits between runs, with no gain in correct answers. Do not promote either change or infer a general speed ratio from this single comparison.

### Reproduce the greedy experiment

Use private checkouts at the [E69 pins](#check-graph-coverage-before-loading-weights). Apply inference patches 0001–0003. For the original greedy build use recipe patches 0001–0003. For the replacement use [#478 plus 0002](#use-upstream-fixes-for-new-tp3-exports) instead. Both need recipe patch 0005. In the pinned FlashInfer fork apply [ordered.patch](ordered.patch) then [hierarchical.patch](hierarchical.patch). Rebuild the exporter and server, then repeat the [fixed-order export](#fixed-order-expert-sums-stabilize-short-prompts-only) with `--no-mtp`, private graph caches and the original 135 read-only weight and Engram files. Verify the new signed range of 0–1 and default of 1. Do not edit the old core. The build used 3,840-token chunks, 8,704 GPU pages, four slots and no host KV. Its full-window capacity and sustained speed have not been qualified.

Run the added sampler tests with `FLARE_RUN_CUDA_TESTS=1` and an assigned GPU. They exercise captured and ahead-of-time compiled graphs at widths 1–4, exact and one-step ties, masks, repetition penalties, empty support and sampled neighbors. Repeat [HTTP admission](#e69a34-reject-unsupported-values-before-generation) with negative, underflowing and above-range temperatures as invalid cases and explicit zero as valid. For the mixed test alternate sky and sort prompts over eight rounds at each width. Use zero except for the last client on odd rounds, which uses 1. Request 64 tokens and the top four scores. Test natural stop, a `BETA` stop and length cap at 0, 0.2, 0.6 and 1 in both streaming modes.

## Larger chunks help long prompts but delay four 16K clients

**Keep 3,840 for E70.** Doubling the prefill chunk improved fresh 64K and 128K throughput by 7.8–8.2% in both orders. But the last of four 16K clients waited 9% longer for its first token both times. Short decode throughput changed by less than 1% at C4.

| Temperature 1, drafts off | 3,840 A | 7,680 A | 7,680 B | 3,840 B |
|---|---:|---:|---:|---:|
| C1 / C2 / C4 wall tok/s | 163.74 / 269.80 / 405.86 | 163.90 / 270.76 / 407.02 | 162.56 / 266.44 / 397.42 | 161.23 / 265.17 / 394.77 |
| C4 last first token / p95 gap, ms | 207 / 9.57 | 192 / 9.57 | 308 / 9.60 | 355 / 9.56 |
| Fresh 16K input tok/s · TTFT, s | 23,175 · 0.693 | 21,764 · 0.738 | 22,561 · 0.712 | 23,246 · 0.691 |
| Fresh 32K input tok/s · TTFT, s | 25,681 · 1.245 | 26,673 · 1.199 | 26,666 · 1.200 | 25,702 · 1.245 |
| Fresh 64K input tok/s · TTFT, s | 26,624 · 2.399 | 28,719 · 2.225 | 28,720 · 2.224 | 26,652 · 2.397 |
| Fresh 128K input tok/s · TTFT, s | 26,961 · 4.733 | 29,169 · 4.378 | 29,188 · 4.376 | 26,972 · 4.731 |
| Separate 16K × 4, last first token, s | 2.545 | 2.773 | 2.767 | 2.539 |
| Exact 262K × 4, last first token / wall, s | 39.18 / 48.75 | 36.46 / 46.03 | 36.54 / 46.17 | 39.14 / 48.71 |
| Exact 262K × 4, overlap / worst gap | 9.28 s / 185 ms | 9.20 s / 315 ms | 9.25 s / 315 ms | 9.28 s / 185 ms |
| Score screens passed out of six | 6 | 4 | 3 | 5 |

**The tradeoff occurs while clients are still starting.** The exact test used 144 rather than 280 prefill graph launches for the same 1,044,480 input tokens. Engram read 77.8–78.0 GB in each run. Once every client had received a token, the longest remaining gap in those four tests was 11.8 ms or less. The shorter-output 262K stress test had a 625 ms gap on the first control and 180 ms on restart. The larger chunk did not lose every comparison. A future scheduler test should vary the chunk limit with both remaining input and already-streaming peers. The aggregate launch counts cannot identify which graph caused a pause.

**The score flags were asymmetric.** Four of the five misses at 7,680 and the only miss at 3,840 were improvements on the additional set outside the two-sided z limit. The other miss at 7,680 was a +0.002346 nats/token regression on the original set. These screens reuse the same documents. They do not establish a drop in coding quality. The repeatable latency cost alone rules out a general switch.

**Reproduction.** Use the [range recipe](#e69a2-positive-temperatures-work-on-tp3), ordinary expert sums and the same 8,704 pages. Re-export with `--reuse-weights --prefill-chunk-size 7680`. All other signed preparation parameters and all 135 weight and Engram files matched. Each rank had 36 graphs and 46,080 routed projection slices. Compare the [existing 3,840 A run](stability.jsonl), `native-rctrl-cost`, with [the new starts and counters](chunks.jsonl) in table order. Use the [same traffic](#fixed-order-kept-four-slots-but-used-more-memory), with a first sweep before scoring and a separate three-prompt median per size after stress. First-sweep 16K TTFT was 0.872 / 0.923 / 0.922 / 0.869 s. Use the four seed-6940–6943 prefill prompts for the final 16K check. Time from first dispatch to the last client's first content. Match prompt hashes and token counts across starts. The first control is reused, not another repeat.

Each server completed 171 requests through confirmation without prefix hits or substitutions. The three new starts then passed 18/18 stop checks each and still clamped every zero request. All four starts returned 6/6 pairs at both retrieval sizes. Each full-window test held at least 1,044,992 tokens with no host KV and at least 940 updates per client between shared samples. Minimum free memory was 3,115 vs 3,059 MiB per card. No container swap, OOM or sampled thermal slowdown. Host compaction during startup did not recur during timed stress or decode.
