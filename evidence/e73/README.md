# Better forecasts cannot make the current TP2 moves pay

**Keep fixed `el8` and four deferred experts.** Remembering recent demand helped in every replay. Even granting perfect foresight and free transfers, at least **8.203–8.270%** of selections still went to the CPU. The [live trial](../../plan/EXPERIMENTS.md#profile-experts-without-changing-routing) requires under 8% plus safe recovery. This bound applies to the two decision windows below, not every placement design.

## Contribution measures something different from waiting

Rank 0 can finish some expert jobs during the next layer. Count the jobs due now, including work inherited from the previous layer. Counting only the CPU selections in this layer misses that overlap.

| Four-stream decode, mean absolute error in exposed wait per step | Live32, 128 samples | Translation, 29 | Editorial briefs, 28 |
|---|---:|---:|---:|
| Count this layer's CPU selections | 2.141 ms | 22.257 ms | 8.009 ms |
| Count jobs due | **0.817 ms** | **7.113 ms** | **3.301 ms** |
| Add repeated experts | 0.804 ms | 7.958 ms | 3.510 ms |
| Also count repeated pairs | 0.806 ms | 7.916 ms | 3.516 ms |
| Also add router weights | 0.750 ms | 8.391 ms | 3.929 ms |
| Also add past weighted output norms | 0.752 ms | 8.288 ms | 4.004 ms |
| Jobs due plus past norms alone | 0.818 ms | 7.065 ms | 3.265 ms |

The full predictor improved 14/16 Live32 waves and lost **all eight** new ones. Adding only norms to the due counts reduced pooled error by **12 µs**, not latency. The [REAP-inspired statistic](../../plan/RESEARCH.md#reap-measures-contribution-not-time-saved) needs expert outputs. The offline reference took 85 s for 231,360 selections across 12,639 distinct layer/expert pairs. No second expert evaluation ran in the server.

| Fixed `el8` samples | CPU selections | Mean rank-0 wait per step |
|---|---:|---:|
| E59 fit, code and math | 7,109/53,760 (13.22%) | 9.22 ms |
| Live32, original map only | 8,402/61,440 (13.68%) | 10.26 ms |
| Translation | 11,238/27,840 (40.37%) | 47.72 ms |
| Editorial briefs | 5,950/26,880 (22.14%) | 22.56 ms |

The new prompts used one serial launch with checkpoint Engram. The earlier launches used packed rows and shorter prompts. Even restricting the new run to the earlier `candidate_all` graph, translation and brief shares were 41.61% and 23.76%. These are sampled profiles, not a controlled comparison of storage formats or a measure of translation quality.

## Resetting the map is more expensive than forgetting counts

Use the same [32 E56 requests in 17 orders](../e58/README.md#e58l5-a-clean-boundary-costs-the-learned-placement). Each order has eight synthetic four-client waves of 448 steps. Restore `el8` at every boundary. Allow 80 exchanges per decision, one per step, no slot reuse and at most 11 pairs per layer per wave.

| Policy | Decision steps | Median CPU share | Median pairs per order |
|---|---|---:|---:|
| Fixed | None | 12.01% | 0 |
| Forget history | 64, 320 | 9.80% | 1,266 |
| Keep the last 256 steps | 64, 320 | 9.71% | 1,280 |
| Keep history and act earlier after wave one | 0, 256 | 9.35% | 1,280 |

The [bound](restart.py) credits every future use of a promoted expert starting at the decision, with no eviction loss. Charge a price per early choice. For each nonresident expert take the larger of early hits minus that price or late hits. Retain the best 11 per layer, then the best 160 overall. Refund 80 times the price. This overcredits every legal plan because it refunds at least as much as it charged. Minimize that upper bound on saved hits, then subtract it from static misses. All 17 [orders](clean.jsonl) miss the target even with this advantage. Exhaustive checks on 288 small problems found no violation.

Separately, [16 sampled waves](sample.jsonl) compared rankings at identical move counts. Score only earlier observations, scale by sampling stride and use the same [proposal rule](../e58/deadline.py). Normalize weights or weighted norms to mean one per sampled step. Using native weights alone instead of due cost projected **234 µs less wait per step** on average, winning 13/16 waves. Weighted norms instead added 95 µs. This uses the due-count fit to price unchanged routes. Neither is a measured saving.

## Queue and recovery costs still count

In [Live35](../e58/pages.jsonl), time from first send through the fifth request and its repeat includes tracking, migration, synchronization, repair and cache reuse. Compared with `fixed`, `home` took **337 ms longer / 312 ms less** for a shared prefix and **754 / 2,044 ms longer** for fresh prompts. Both arms ranked candidates. The [78 ms repair](../e58/README.md#e58l4-the-pages-came-back-but-the-fifth-caller-waited) is already inside those times. Do not subtract it again or combine these times with the simulated gains.

Rechecking [E55g](../e55/adaptive/README.md) found **144/144** adopted reads ready at use. The queue rule gained just 1.34% / 1.30% on first token. We have no separate discarded-byte count or simultaneous swap trace. There is no demonstrated missed deadline for expert scores to predict. Do not infer Engram row demand from expert IDs. Resident TP3 has no CPU expert exchanges.

## Audit the observations

Flash-1214 `8108c1f4`, TP2 219/165, 16 CPU workers, D4, no drafts. Fit [E58's linear model](../e58/wait_cost.py) once to 56 E59 steps. Clip negative layer forecasts at zero, sum over 40 layers, then take absolute error per step. [Records](wait.jsonl) group samples by whole wave, with manifest and graph IDs. Live32 includes original and frozen maps. Invert each permutation before reading checkpoint weights. Both ranks matched on IDs, weights and hidden inputs at all 9,640 sampled layer calls. Count each selection once. No prefill or speculative rows enter this fit.

For each layer, track reappearance since the previous sample and pairs selected together within a single token, not just a batch. Use mean prior router-weighted norm per expert within the wave, zero before first observation. Compute the full selected [reference output](../e60/activation.py) before taking the norm. Twelve split-output checks agreed within 0.2% relative plus 0.00001 absolute tolerance.

The new 32 requests used 358–385 input tokens and 448 fixed greedy outputs each. Run translation, brief, brief, translation twice, reversing the lead client for the second half of each block. Sample every 64th use of each graph. Peak 70.18 °C, 177.8 W, no sampled thermal slowdown or timed swap-outs. Server startup and shutdown are outside these intervals. Raw activations stay local.

With the original E56 dumps in the recipe image, reproduce the [clean restart table](clean.jsonl) and check the earlier read deadlines:

```bash
PYTHONPATH=.:scripts python3 evidence/e73/restart.py results/e56/a | diff - evidence/e73/clean.jsonl
python3 evidence/e55/paired55g.py
```
