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

**Keep stock.** The timeline did not show shorter steps. The two profiles used separate launches, and mixed requests can take different routes. Both widths still exceed the 1.5 ms trigger. Next compare one 16-worker pool with two eight-worker pools on separate chiplets using the same saved inputs, expert IDs and weights. Charge both submissions and the slower finish. Retest promising dispatch changes on identical routes before attributing the client gain to CPU savings.
