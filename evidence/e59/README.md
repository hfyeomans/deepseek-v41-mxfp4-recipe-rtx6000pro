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

**Next: test an empty path for C1 and reduce real CPU work for C4.** Preserve the deferred slot, return zero for genuinely empty calls and prevent stale data on reuse. Reject a per-layer host synchronization to read the GPU predicate. Verify output identity before measuring an uninstrumented serve. Even excluding eligible calls, export plus wait averaged 3.33 / 11.59 ms on the diagnostic run. That warrants a separate comparison of one pool versus two rank-local pools at 16 total workers if the residual still exceeds 1.5 ms in the served test. No runtime bypass or rank split has shipped.
