# E59: CPU handoff on packed TP2

**Waiting for CPU results explains much of the extra time at four streams.** At one stream (C1) the first GPU spends 1.67 ms per decode step waiting after its own experts finish. At four streams (C4) that rises to 8.10 ms. Exporting inputs and submitting work grows by only 0.19 ms. The wait already excludes CPU work hidden behind GPU computation.

## Measure each rank separately

One diagnostic launch, 2026-12-17. Flash-1214, packed Engram, el8, 219 GPU experts per layer, 16 CPU workers, D4, 262K × 4, chunk 8,192. Recipe `4978517`, overlay `396feb892`, GPUs 0 and 1 at 300 W. No placement changes. [Timing data](timing.json) in milliseconds:

| Streams | Rank | Step | Export | Exposed wait | Export + wait | Share of step |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 15.796 | 2.178 | 1.666 | 3.871 | 24.5% |
| 1 | 1 | 15.797 | 0.022 | 0.017 | 0.039 | 0.25% |
| 4 | 0 | 26.261 | 2.364 | 8.096 | 10.428 | 39.7% |
| 4 | 1 | 26.256 | 0.020 | 0.018 | 0.037 | 0.14% |

The combined column takes the median of the **per-step sums**. Adding two medians gives a different answer. Only rank 0 submits CPU work. Rank 1 records timing marks without submitting; it still has to reach the same collectives. The residual GPU bucket includes attention and collectives, so it cannot tell us how long rank 1 spent waiting. Neither percentage predicts a speedup.

Run `PROFILE=developer KT_TIMELINE=1 KT_TIMELINE_SAMPLE=16 KT_TIMELINE_MAX_RECORDS=512 KT_TIMELINE_DUMP_MAX=0 KT_TIMELINE_DUMP_LAYERS=''` with the packed directory. Run [E58 traffic](../e58/traffic.py) at width 1 then 4. Record monotonic nanoseconds in `start1`, `end1`, `start4`, `end4` around those calls. Copy `/tmp/kt-timeline` from the container to `raw/` after the [decode checks](../e58/server_check.py). Keep ticks inside each window and their matching `(key, n)` samples per file. Run [the reporter](../../scripts/kt-timeline-report.py) on both files with `--min-steps 100`. It measures adjacent replay starts on the same rank and excludes intervals starting with a sample synchronization.

Each width recorded 3,584 replays per rank and 224 samples. Drop one warmup sample. Both ranks matched on replay numbers, and the bucket sum differed from the replay period by at most 1.11%. All 1,280 probe token IDs and log probabilities matched uninstrumented el8. No thermal slowdown samples or kernel alerts. These are diagnostic timings, not replacement benchmark rates.

## Most apparently empty four-stream handoffs still carry work

A second launch captured all 40 layers every 64th replay. With D4, the two highest-weight selections per token are protected across the batch. KT can defer the other CPU experts into the **next** layer's output. A layer with no new CPU routes must still consume that contribution. [Offline replay](handoffs.py) predicted whether that contribution existed from the preceding layer's IDs and weights. Every prediction matched the recorded output for layers with no current CPU routes.

| Streams | Sampled layer calls | No current CPU route | Inherited nonzero output | Eligible to skip | Mean export + wait on eligible calls per step |
|---|---:|---:|---:|---:|---:|
| 1 | 2,240 | 1,062 | 407 | 655 (29.24%) | 0.799 ms |
| 4 | 2,240 | 153 | 125 | 28 (1.25%) | 0.036 ms |

The [matched observations](handoffs.json) come from 56 sampled steps per width. Repeat the timing protocol with `KT_TIMELINE_SAMPLE=64`, `KT_TIMELINE_DUMP_MAX=96` and `KT_TIMELINE_DUMP_LAYERS` set to the comma-separated IDs 0 through 39. Run `python3 evidence/e59/handoffs.py results/e59/routes` inside the recipe image with the run directory mounted. This replay uses no GPU. Keep the tensor dumps local.

The dump copies perturb timing. The last column measures time in those calls, **not** achievable savings. Do not join individual steps across launches. All eight C1 stream digests matched between launches, but only 16/32 mixed C4 digests matched. The unmodified E58 controls also varied (12/32 matched). Both E59 launches reproduced all fixed greedy probes exactly. Use fixed input order and batch shapes for parity checks.

## An empty job is more common than an empty layer

KT normally queues two jobs per layer, one immediate and one deferred. The last layer queues only one. Even when the layer has work to do, one of those jobs can have zero CPU experts. The [same replay](handoffs.json) counted each job separately across 56 steps per width.

| Streams | Empty jobs in the 39 paired layers | Nonempty jobs, all layers | Contiguous split uses both pools | Striped split uses both pools |
|---|---:|---:|---:|---:|
| 1 | 2,994 / 4,368 (68.54%) | 1,403 | 183 (13.04%) | 167 (11.90%) |
| 4 | 1,383 / 4,368 (31.66%) | 3,033 | 1,154 (38.05%) | 1,172 (38.64%) |

The [contiguous split](../../docs/research/T322-DESIGN.md#41-partition) gives the first pool compact expert IDs 0–82, the second 83–164. The first gets 48.57% / 47.85% of routes overall. But at C1, 1,096 of 1,403 nonempty jobs use only one expert. No whole-expert partition can put both pools to work **within** those jobs. Alternating even and odd IDs barely changes the picture. Jobs can overlap across layers, so this is not a prediction of CPU utilization or speed.

C4 had 7,109 CPU selections and 6,150 distinct expert-job pairs. KT's MXFP4 `moe_base.hpp::forward_prefill` already groups rows by expert when batch size exceeds one. The 959 repeats are not 959 unclaimed weight reads. Compare execution time at 16 total workers before changing ownership. For C1, splitting work **within** a hot expert may matter more than distributing whole experts.

## Isolate callback cost from empty work

These patches are for a separate CUDA experiment image only. Apply [native.patch](native.patch) to the pinned KTransformers source after patch 0003 and rebuild the AVX512 BF16 extension with the [recipe flags](../../config/Dockerfile.dsv41-kt). Apply [python.patch](python.patch) from the installed `site-packages` directory of the recipe image. Compile [check.cpp](check.cpp) with `g++ -std=c++17 -O2 -Wall -Wextra -Werror -I <patched-source-root>` and run it to check both modes, slot reuse and all four batch widths. Leave the qualified image untouched.

Compare stock with `EXTRA_DOCKER_ENV=E59_MODE=pair` (one CUDA host callback still queues both jobs) and `EXTRA_DOCKER_ENV=E59_MODE=skip` (same callback omits each empty job). Both use `PROFILE=developer`. Only captured D4 calls change. The callback reads the pinned IDs after the device copy, so Python never waits for a per-layer GPU predicate. If the immediate job is empty, keep any inherited contribution. If the deferred job is empty, clear its destination to prevent stale output on reuse. The wait can leave one job outstanding **only if** this callback actually queued the deferred job. The final layer drains the queue as usual.

Require all 39 pairs at each captured width, exact [greedy probes](../e58/server_check.py) and corpus identity against packed el8, then same-prompt checks at widths 2–4 against width 1. Screen uninstrumented [traffic](../e58/traffic.py) in reverse launch orders before profiling the remaining wait. Compare one pool against two rank-local pools at 16 total workers if export plus exposed wait still exceeds 1.5 ms/step. No runtime bypass or rank split has shipped.

## Skipping empty jobs did not beat pairing consistently

Flash-1214 on recipe `bb86e0c`, same overlay and settings as above, timeline off. The [launch records](dispatch.jsonl) report eight batches at each width, 448 tokens per request. Wall counts all tokens over elapsed request time, including prefill. Decode is the median sum of stream rates per batch. Gaps are the 95th percentile between client stream events. Rows follow launch order. An earlier stock run stopped after the greedy probes when I edited its running shell script. It contributed no timing. All six runs below used a frozen script.

| Launch | C1 wall | C4 wall | C1 decode | C4 decode | C1 / C4 p95 gap (ms) |
|---|---:|---:|---:|---:|---:|
| Skip 1 | 61.43 | 140.57 | 63.92 | 149.29 | 17.63 / 33.95 |
| Pair 1 | 61.55 | 140.32 | 63.70 | 147.91 | 17.60 / 34.24 |
| Stock 2 | 60.50 | 133.50 | 62.11 | 146.45 | 18.02 / 38.02 |
| Stock 3 | 60.96 | 127.41 | 62.74 | 132.87 | 17.85 / 38.75 |
| Pair 2 | 61.66 | 138.52 | 64.09 | 147.56 | 17.55 / 34.80 |
| Skip 2 | 61.92 | 131.39 | 64.09 | 142.94 | 17.43 / 38.62 |

Against stock, pairing improved C1 wall by 1.73% / 1.15% and C4 wall by 5.10% / 8.72%. C4 p95 gaps fell 9.94% / 10.17%. **Skipping on top of pairing** changed C4 wall by +0.18% / −5.15% and p95 by −0.85% / +10.96%. Keep the simpler candidate for investigation. Two launches per arm cannot establish a stable effect. In the first comparison the last five C4 batches delivered 145.53 tok/s paired versus 143.99 stock. Keep all eight in the score.

Every launch matched 1,280 fixed token IDs and log probabilities and all 65,653 corpus scores. The shortest pairwise same-prompt prefixes at widths 2/3/4 were 544/257/178 characters in every launch. The batch gate checks shared prefixes, not byte identity across independently scheduled streams. No thermal slowdown samples or kernel alerts. These short probes do not qualify a default: C2 speed, 16K/32K TTFT, stress, recovery, long-context retrieval and completed-work performance remain untested on this change.

## The client gain needs a fixed-route test

Two additional launches used the **same rebuilt image** as Pair with `E59_MODE=plain` to retain the original two callbacks. Both passed the same checks without capturing any pairs. C1 wall was 60.11 / 59.73 tok/s and C4 wall was 134.88 / 127.28 tok/s, close to stock. C4 p95 was 37.87 / 39.16 ms. This weakens the case that the rebuild alone caused the gain. These late controls were not interleaved with the uninstrumented Pair runs.

Between those controls, a separate [Pair timeline](pair-timing.json) used the same sampling as the stock profile. Both ranks recorded 3,584 replays and 223 retained samples per width. All fixed greedy probes matched. The sampled buckets and replay periods agreed within 2.51%.

| Streams | Rank 0 export | Exposed wait | Median export + wait | Step, Pair | Step, stock |
|---|---:|---:|---:|---:|---:|
| 1 | 2.20 ms | 1.81 ms | 3.99 ms | 15.85 ms | 15.80 ms |
| 4 | 2.31 ms | 8.78 ms | 11.17 ms | 26.72 ms | 26.26 ms |

The timeline did not show shorter steps. The two profiles used separate launches, and mixed requests can take different routes. Both widths exceeded the 1.5 ms trigger for testing split ownership.

## One pool beat two on every recorded step

**Keep the 16-worker pool.** [E59b](ownership.py) replayed the same 56 steps per width through the real 1214 CPU experts. Each step covers all 40 layers. These are CPU path times, **not** extra time on top of GPU work. Each cell is the median of the 56 step medians after one warmup pass and five timed passes. The second pair reversed launch order.

| Streams | First pair: 16 → 8 + 8 | Second pair: 8 + 8 → 16 | Split penalty, ratio of medians |
|---|---:|---:|---:|
| 1 | 5.71 → 7.84 ms | 7.82 → 5.69 ms | +37.34% / +37.55% |
| 4 | 22.17 → 23.88 ms | 24.24 → 22.90 ms | +7.70% / +5.85% |

The single pool reproduced all 57,344,000 recorded BF16 values. The split gave cores 0–7 compact experts 0–82 and cores 8–15 experts 83–164. Each process held only its own weights. We verified all worker affinities before and after replay. Rank 0 timed both submissions through the slower required finish at each layer, including the shared-memory handshake. Both processes could leave one deferred job pending except at the final layer. This excludes GPU transfers, GPU overlap and the final addition. It does not test two live TP ranks.

Both split launches produced identical output hashes, but 272/2,240 C1 and 744/2,240 C4 layer outputs differed from stock. Relative L2 error was 0.049% / 0.272%. The largest C4 change was −688 to −692, one BF16 increment at that magnitude. Running the two halves serially on the original 16-worker pool with unchanged IDs and adding the BF16 partials reproduced **both split hashes**. That isolates the effect of rounding partial sums here. It doesn't measure model quality. The timing loss alone rules out a rank-local serve on this partition.

## Faster row execution exposed a kernel opportunity

[E59c](graph.py) first captured the transfers, CPU callbacks and waits for all 40 layers on GPU 0. It used the same rebuilt extension, inputs, pinned buffers and tasks across modes. Each graph replay used a different recorded step. Six measured passes followed one warmup, alternating forward and reverse order. The timing excludes routing, attention, GPU experts and collectives. All three modes reproduced the recorded outputs.

| CUDA graph, ms per 40 layers | Two callbacks | Paired | Paired, skip empty jobs |
|---|---:|---:|---:|
| 1 stream | 6.383 | 6.335 | 6.244 |
| 4 streams | 22.923 | 22.973 | 22.675 |

Pairing alone took 0.050 ms **longer** at C4. This test cannot explain the earlier client gain. Neither shortcut earns a default change.

We then removed CUDA and compared how KT handles the four rows of each job. Every arm got the active row list and cleared outputs for free. Each kept the D4 split and waited for all required work. The six passes used the same alternating order as the callback test.

| C4 CPU policy | Median ms | Elements different from stock, out of 45,875,200 |
|---|---:|---:|
| Keep grouped calls for every nonempty job | 22.542 | 0 |
| Use the single-row path only for jobs with one active row | 21.623 | 5,035 |
| Submit each active row separately | 20.874 | 25,059 |

Individual rows saved 7.4% but changed arithmetic. The source explains why grouping by expert alone isn't enough. For this batch size KT's `fp4_mat_vec_kgroup` loops over rows and decodes the weights inside that loop. The single-row path uses a different unpacker and permutes activations, changing which BF16 values the CPU pairs in its dot products. Rather than change the batch or the sums, test a faster unpacker in the grouped path.

## Ordered unpacking cut four-stream replay time by 11%

The [experiment patch](ordered.patch) widens each packed byte into one 32-bit lane. A shift and OR put the high nibble at the start of the second 16-bit word. A duplicated 16-entry lookup table lets one AVX-512 word permutation decode both halves in their original order, including signed zero. It leaves scales, activations, dot-product pairs, summation order and the existing C1 fast path alone. All 256 packed byte values in each of 16 positions matched the scalar BF16 bit patterns (8,192 checks).

Both arms used the two original callbacks in fresh processes. We compared the paired-callback build in plain mode to that same build plus ordered unpacking. The [timings and output hashes](replay.jsonl) use six passes after one warmup. Take the median for each recorded step, then the median over steps. Percentages compare those medians.

| Streams | First pair: original → ordered | Second pair: ordered → original | Ordered time change |
|---|---:|---:|---:|
| 1 | 6.479 → 6.489 ms | 6.462 → 6.386 ms | +0.16% / +1.20% |
| 4 | 22.493 → 20.064 ms | 19.815 → 22.445 ms | −10.80% / −11.72% |

All 56 four-stream step medians fell in both orders. Taking the percentage change **per step** first gives a median reduction of 8.49% / 8.86%. Every output matched the recording in every pass. These are timings for the isolated CPU path inside a CUDA graph. A live TP2 serve can hide some of the savings behind other work. Test that separately before changing the recipe.

### Reproduce the fixed-route comparisons

Use the rank-0 captures above with the same 1214 snapshot, map and overlay. The recipe image needs GPU 0 visible even for CPU timing because KT pins its CPU mask. Set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. Mount the model cache entry at `/model`, shared Hub blobs at `/blobs` if linked, `config` at `/config`, `results/e59/routes` at `/routes` and `evidence/e59` at `/bench`, all read-only. Mount an empty writable directory at `/out` and reuse it across runs. On `PYTHONPATH`, expose the overlay's `kt_*.py` files under `sglang/srt/layers/moe/` as namespace packages without package initializers. Use 2 GiB of shared memory and a quiet host with cores 0–7 and 8–15 on separate chiplets.

1. In separate recipe containers run `python /bench/ownership.py single single1`, then `split split1`, `split split2`, `single single2`. Run under `timeout 600` so a lost peer cannot leave the other process spinning. Each launch loads 165 experts per layer in total, about 136 GiB of packed weights.
2. In the E59a callback image run `python /bench/graph.py` without arguments. This checks both split hashes independently and runs the callback and row comparisons. `plain`, `pair`, `skip` are CUDA timings. `group`, `sparse`, `rows` are CPU timings. Compare only within a group.
3. Run [the lane check](check-unpack.sh) with `bash evidence/e59/check-unpack.sh <KT-source-root>` before and after applying `ordered.patch` to the E59a source. Rebuild only the AVX512 BF16 extension.
4. Run `python /bench/graph.py baseline1`, then `ordered1`, `ordered2`, `baseline2` in fresh containers, using the new extension only for `ordered*`. The argument names the result, **not** the loaded kernel. Check the extension hashes in the records. Each `ms` array contains timed passes in recording order, not independent workload samples.

## Live throughput missed the repeatability target

**Keep the original kernel.** Ordered unpacking improved C4 wall throughput by **0.37% / 7.56%**. Only the second comparison cleared 5%. The candidate finished 3/8 then 8/8 matched batches faster. C1 wall fell 0.81% / 1.41% and C1 p95 gaps rose 2.59% / 2.92%. Two launch pairs cannot separate a small change from launch variation.

| Launch | C1 wall | C4 wall | C1 / C4 decode | C1 / C4 p95 gap (ms) | C1 / C4 short TTFT (ms) |
|---|---:|---:|---:|---:|---:|
| Ordered 1 | 60.68 | 139.94 | 62.44 / 147.44 | 18.10 / 34.91 | 212 / 571 |
| Original 1 | 61.17 | 139.42 | 63.33 / 145.41 | 17.64 / 34.75 | 230 / 628 |
| Original 2 | 61.14 | 135.97 | 63.31 / 142.22 | 17.71 / 37.31 | 230 / 649 |
| Ordered 2 | 60.28 | 146.26 | 62.22 / 156.23 | 18.23 / 34.67 | 221 / 548 |

**A separate lead:** C4 median time to first token fell 9.19% / 15.52%. All 16 matched C4 batches had lower within-batch median TTFT. The table uses the median over individual requests. These prompts had **32–57 input tokens**. This exploratory result says nothing about 16K/32K prefill. [E60](../../plan/EXPERIMENTS.md#dual-profile-experiments) will check short requests separately.

For [these launches](ordered.jsonl), use recipe `a79fd89`, overlay `396feb892`, packed el8 and `EXTRA_DOCKER_ENV=E59_MODE=plain` throughout. Use the same extensions as in the last replay (`base` original, `lut` ordered). Run the E59a checks, then [traffic.py](../e58/traffic.py) with the timeline off, eight batches per width, 448 tokens per stream. No extra warmup or discarded batches. The output hashes matched in 8/8 C1 requests in both pairs, but only 8/32 and 16/32 mixed C4 requests. The two ordered launches themselves matched only 8/32 at C4. They did not replay fixed routes.

All four launches matched every fixed greedy ID and log probability and all 65,653 corpus scores. Same-prompt C2–4 checks passed. No kernel alerts or sampled thermal slowdowns. Minimum free VRAM was 3,168 / 3,177 MiB. The host swapped pages in but none out during timed traffic. We stopped before the wider qualification suite. No E59 change carries into the E60 scheduling control.
