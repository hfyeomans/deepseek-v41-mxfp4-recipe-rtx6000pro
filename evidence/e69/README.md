# E69: native Flash-1214 on three 300 W GPUs

**All 15,360 routed experts fit on the GPUs. Four requests streamed together at exactly 262,144 tokens each on two starts.** The first cache budget only admitted three at that size. Use the [larger pool](#four-full-contexts-need-more-than-four-windows-of-cache) for TP3 experiments. Sampling and score consistency still block qualification. The [TP2 launcher](../../docs/CONFIG.md#choose-a-tp2-profile) is unchanged.

## Check graph coverage before loading weights

The runs used [Hyperflare](https://github.com/NVIDIA/hyperflare-inference/tree/f8be69c0a6ad9082b40cc343681c7c7e7b682e80), [the community recipe](https://github.com/local-inference-lab/hyperflare-recipes/tree/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a) and [the same 48 checkpoint shards as TP2](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe). Use the [E68 build](../../plan/RESEARCH.md#hyperflare-on-two-and-three-cards) with separate staging, kernel and core caches. No expert offload, row sharding or speculation.

| Chunk | Required encoder-only sizes | Export observation |
|---:|---|---|
| 4,096 (default) | 3,072 / 3,584 / 4,096 | Stopped before tuning. Its prefill graphs jump from 3,072 to 4,096. |
| 3,840 | 3,072 / 3,584 / 3,840 | All three present. Graph construction finished in 52.1 s. |

The [TP3 policy](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/deepseek41/tp3_policy.py#L117-L141) requests extra graphs for chunks that do not need the final decoder work. [Ignition](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/ignition/components/capacity.py) changes the spacing between sizes from 512 to 1,024 at 4,096. The [validator](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/deepseek41/decoder_prefill.py#L77-L88) rejects the missing size. Changing the chunk preserves that check and requires no patch.

[CPU-only replay](graphs.jsonl) reproduced the failure with and without row sharding. It also found that 7,680 passes the size check. Test it against 3,840 with the same settings before changing how ranks share work. A larger chunk may shorten long prompts but delay a peer's next token.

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

## Graph capture needs both PCIe channels

With scoring fixed, all 36 graphs compiled. Capture failed before recording the first one. [The resident recipe](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/deepseek41/bootstrap.py#L3402-L3409) hands over a pair of communication channels: one for decode and one for larger prefill transfers. [Ignition](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/ignition/preparation/capture.py#L1259) calls `.capture(stream=...)` on a single object. The earlier offloaded TP2 export used one channel and never exercised this branch.

The [capture patch](../../patches/hyperflare-recipes/0003-capture-both-pcie-channels.patch) opens both capture contexts on the same stream and closes them in reverse order. A CPU replay reproduced the tuple error and checked separate, shared, single and absent channels, including cleanup on failure during entry and recording. The scratch, host and cleanup checks passed together (46 tests).

Apply the three patches in order to a **separate** checkout of the pinned Hyperflare recipes before export. The experiment mounted the resulting `bootstrap.py` and `decoder.py` read-only. It did not modify Helios, the sampling policy or the TP2 export.

```bash
git -C "$HYPERFLARE_RECIPES" apply --check "$PWD"/patches/hyperflare-recipes/*.patch
git -C "$HYPERFLARE_RECIPES" apply "$PWD"/patches/hyperflare-recipes/*.patch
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

### E69a.2 preflight only

The [0.2–1.0 recipe change](../e68/README.md#the-cached-tp2-weights-passed-preflight) passed the offline weight-reuse check against **TP3** SM120 and failed the TP2 SM120 and TP3 SM90 negative controls. The candidate matched all 21 preparation parameters and the checkpoint revision. Only the recipe source digest changed. The private cache uses independent metadata and hard links to [immutable payloads](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/core/cache.rs#L6-L22). No new download. The new export, effective temperatures and stopping behavior remain unverified. [Zero is explicitly unsupported by the pinned runtime](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/model.rs#L263-L274).

## Rank timing favors testing prefill first

GPU 0 often started the explicit collective kernel last, but **the start spread covered less than 1% of the decode graph time** in both passes at both widths. No evidence here justifies changing which GPU owns the work.

| [Second instrumented pass](ranks.jsonl), median | Full-width graphs | Graph duration | W4A8 kernels active | No recorded work on any GPU | Collective start spread | Last start to last end |
|---|---:|---:|---:|---:|---:|---:|
| C1 decode | 127 | 6.13 ms | 3.72 ms | 64 µs | 2.27 µs | 17.15 µs |
| C4 decode | 127 | 9.60 ms | 6.82 ms | 62 µs | 1.88 µs | 15.65 µs |

Match ranks by graph replay order, overlapping times and kernel counts. Within each graph match one-shot, two-shot and head-gather kernels by node order and family. At C4, ranks 0 / 1 / 2 started last 511 / 131 / 247 times. The union of first-to-last start intervals covered 0.38% of graph time. The interval after the last start includes synchronization and work, not just transfer. W4A8 kernels can synchronize internally. Kernel times do not separate useful arithmetic from waits or the cost of padding eight attention groups to nine. No separate peer DMA copies appeared during steady decode. That does not imply zero PCIe traffic.

**Short prompts are the next thing to check during T8.0a.2.** In one trace a 50-token prompt used 1,538 recorded prefill activities on GPU 0 and no explicit peer copies. A repeat used 4,830 and transferred 2.21 GiB per GPU. Time to first token went from 62 to 86 ms. All four short prompts (31–166 tokens) used the larger activity pattern in the four-client trace. [Hyperflare chooses from measured graph costs](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/docs/scheduling-runtime-design.md#L282-L295). Verify the selected capacities directly without profiling before attributing the delay to padding. Do not assume a larger maximum chunk improves every workload.

At 16K × 4 the repeat recorded 47.53 GB of peer copies per GPU during prefill. The first pass read 7.63 GB of Engram data from disk, the second read none. Both used fresh cache salts. Across the two **unprofiled baseline** launches the engine's [embedding readiness counter](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/server/metrics.rs#L1195) accounted for 4.38% / 4.35% of replay time in the initial 16K–128K sweep and 0.86% / 0.79% in the exact four-client test. Worker disk waits overlap. Do not add them to elapsed time or count every read as a stall.

Nsight Systems 2026.1.3 exited 139 during graph setup before traffic. CUDA 13.3 CUPTI activity recording succeeded with no reported drops. The two windows `traced` and `posttrace` mean first and repeat on both servers. Only `activity` recorded kernels and copies. `untraced` ran the same requests in the same order on a fresh start. The recorded run took 0.9% / 3.9% longer for the 128-token C1 batches and 8.4% / 10.0% longer at C4, mostly before the last client started receiving tokens. Scheduling can change between launches. Neither run contributes to the baseline. Timing arrays in `ranks.jsonl` are median and p95. Within a graph, take the union across streams and ranks for each category. Categories overlap.
