# TP2 spends about 12 ms of a 31 ms step waiting for CPU experts

**Keep four deferred experts (D4) and the 1,024-row GPU prefill cutoff.** Eliminating deferral increased the wait and cut throughput. The third GPU removes expert transfers in Hyperflare, but also changes compute and communication. Subtracting TP2 from TP3 cannot price a TP2 redesign.

## Deferral already hides part of the wait

Two [instrumented starts](architecture.jsonl), `timeline` records 3 and 5. Both ranks ran the same 128 four-client steps per wave. We sampled every seventh step, 37 per setting, all quiet for compaction. D4 lets the next layer finish lower-weight expert work. D0 requires every result at the current layer.

| Mean ms per C4 step, first / second wave | D4 | D0 |
|---|---:|---:|
| Rank 0 graph | 31.61 / 31.24 | 37.07 / 36.47 |
| Waiting at the CPU join | 12.47 / 11.95 | 19.18 / 18.49 |
| Exporting inputs | 2.59 / 2.58 | 1.32 / 1.31 |
| Copying results back | 0.26 / 0.26 | 0.26 / 0.25 |
| Resident experts | 6.35 / 6.51 | 6.41 / 6.55 |
| Gaps at Engram boundaries | 1.24 / 1.23 | 1.11 / 1.18 |

Rank 1 spent about 0.017 ms at the same hook but finished alongside rank 0. Count the join once. The 18.8 / 18.5 ms from submission to join includes overlapping GPU work. It does not measure CPU service. [E58 measured immediate and inherited jobs](../e58/README.md#e58l1-cpu-jobs-explain-most-of-the-four-stream-wait) separately. These traces lack worker queue depth and per-job DRAM counters.

Removing every sampled D4 wait at no cost would raise wall throughput by at most **46.3 / 44.0%** in these C4 waves, versus **12.6 / 13.6%** solo. Estimate saved time as mean rank-0 wait × steps of that shape. Divide saved time by remaining wall time. This optimistic calculation motivates a placement test, not a speed claim.

## The effect repeated without probes

| Four fresh starts: D4 → D0, then D0 → D4 | D4, first / reverse | D0, first / reverse |
|---|---:|---:|
| Solo wall tok/s, 128 outputs | 52.85 / 52.79 | 47.95 / 47.60 |
| C4 wall tok/s, 128 outputs each | 105.60 / 102.17 | 91.34 / 89.29 |
| C4 coding, correct programs/hour | 2,082 / 2,141 | 1,887 / 1,785 |
| First program finished, s | 4.44 / 4.28 | 4.55 / 4.81 |
| Last of 12 finished, s | 20.75 / 20.18 | 22.89 / 24.20 |
| Median coding time to first text, ms | 515 / 490 | 543 / 574 |

D4 delivered **15.6 / 14.4% more C4 wall tok/s**. Pool both fixed-output waves by total tokens and total duration (`batch` 1+4 solo, 3+5 C4). Count prefill and drain. Do not compare these short waves with the [longer freeze benchmark](../e72/README.md#tp2-freeze). Host-wide DRAM averaged 85.6–98.0 GB/s in the four D4 waves. Neither this average nor the sampled PCIe rates establish a bandwidth limit.

## A new prompt can stop an existing stream for two seconds

Send one greedy request after update 32 of a 128-token reply. The newcomer asks for one token. Each range spans two leaders, opposite arrival-size orders and two uninstrumented D4 launches. All 28 interrupted leaders matched their no-arrival control through update 62. Later text changed, so compare the interruption, not full-reply quality.

| Uncached rows | Longest gap on the existing stream, ms | New request to first text, ms |
|---:|---:|---:|
| No arrival | 25–26 | |
| 512 | 1,101–1,211 | 1,219–1,342 |
| 896 | 1,877–2,057 | 2,079–2,274 |
| 1,023 | 2,106–2,300 | 2,338–2,549 |
| 1,024 | 1,139–1,140 | 1,279–1,280 |
| 2,048 | 1,197–1,225 | 1,342–1,367 |
| 4,096 | 1,320–1,342 | 1,472–1,507 |
| 7,936 | 1,548–1,554 | 1,729–1,749 |

The trace places the jump **inside prefill**. At 1,023 rows the CPU still runs the host experts. At 1,024 both GPUs stream those weights. The two ranks took 2,300–2,304 versus 1,236–1,237 ms on device. Dispatch took 17–29 ms and the second returning update followed device completion by 30–46 ms. The first returning update can come from already submitted work. Do not add overlapping host and device intervals.

Only **11 of 267** [E61f](../e61/README.md#e61f-independent-coding-agents-at-262k--4) batches fell in the 896–1,023 band. The server logs rounded sizes. Match requests by send and first-text times, round each input up to 256 to check the log, then subtract cached rows from the **unrounded** sum. No ambiguous assignment changed eligibility. Even crediting the entire longest TTFT in each affected batch against elapsed time projects only 1.25–2.95% more work/hour across the six runs. This excludes indirect changes to later arrivals. [640 missed quality and timing limits](../e60/README.md#e60d-confirmation-keep-1024). No further cutoff change.

## Compaction remains a risk, not a reason to change Linux

The fixed-output controls were quiet. We could not remeasure the penalty at matched positions. Apply [E60f's 3.56744 ms extra join per busy step](../e60/e60f-ranks.jsonl) to observed busy four-way intervals, weighting each client by the inverse number streaming. This projects 6.76 / 6.67% upside for coding alone, 4.51 / 4.36% including the fixed-output waves, and **3.05 / 2.94%** including the fresh 16K × 4 wave. Even charging mixed intervals and narrower tails gives 4.36 / 4.40% over the full workload. Neither order clears [5%](../../plan/EXPERIMENTS.md#when-to-revisit-tp2-architecture). Stop without a host change. This does not establish that compaction is fixed.

## Resident TP3 removes a different wait

The signed [E68](../e68/README.md) TP2 offload and [E69](../e69/README.md) TP3 resident controls both used **262,144 KV tokens total**, no drafts, four slots, disk Engram with 4 GiB cache and no host KV. Only TP2 used a 144 GiB host pool. These diagnostic exports differ from both installed recipes.

| Hyperflare, four clients, first / second wave | TP2 offload | TP3 resident |
|---|---:|---:|
| Host + disk expert transfers, GB per whole wave | 166.404 / 118.688 | 0 / 0 |
| Engram disk reads, MB per whole wave | 130 / 68 | 133 / 65 |
| Tokens committed in full-width decode | 500 / 500 | 500 / 508 |
| All ranks in expert wait kernels together, ms | 889 / 522 | 0 / 0 |
| Union of collective start skews, ms | 21.6 / 19.5 | 12.4 / 9.3 |

Match CUPTI graph intervals to server rounds. Intersect wait kernels across ranks, then merge overlaps in time. The collective column uses the union of first-to-last starts for matched PCIe kernels. It can overlap waits. No peer DMA appeared inside full-width decode graphs; PCIe kernels can still communicate. The `activity` records keep whole-wave counters separate from `full` intervals. A polling kernel is not a direct measure of recoverable wall time.

**Controls:** 418 requests on eight starts, 300 W per card, Flash-1214, thinking and drafts off. The common panel used fresh prompts, temperature 1, matched seeds, [decode fixtures](../../scripts/bench-decode.py) from offset 6 and refilled HumanEval 0–11. All 16 coding batches passed 12/12 base and Plus. We graded 47 distinct programs twice in isolation. Replies can vary. No service errors or sampled thermal slowdowns. Only the separate arrival test used greedy sampling.
