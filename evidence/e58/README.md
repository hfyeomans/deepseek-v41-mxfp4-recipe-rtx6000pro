# E58: move one pair at a time

**Advance the staggered policy to a server test. Keep el8 in the launcher.** With recent routing history alone, the candidate reduced the CPU share from 12.06% to 7.92% on alternating tasks in replay. Two real GPU workers exchanged an expert pair in about 1.05 ms and restored the original weights. We have not measured end-to-end speed or quality with live placement.

## Fewer moves beat chasing every hot expert

We [replayed](protocol.md) the 32 unseen E56 tasks in two orders, carrying the map across requests. These are the same recorded routes, not new generations. Labels never enter the policy. Each step selects 6 experts × 40 layers. A pair promotes one CPU expert and demotes one GPU expert in the same layer, keeping 219 GPU slots. Five of 16 burst policies started from el8, beat the 8% aggregate target and improved all four families on alternating traffic. Five of 16 passed with moves spread across steps too.

| Alternating C1 traffic | CPU routes | Layers touching CPU per step | Pairs moved | Peak pairs per step | Modeled break-even per saved CPU route |
|---|---:|---:|---:|---:|---:|
| Static el8 | 12.06% | 20.73 | 0 | 0 | n/a |
| Static balanced / blend | 10.03% / 8.65% | 16.23 / 15.89 | 0 | 0 | n/a |
| Burst: 128 steps, 4 pairs/layer, margin 0 | 6.70% | 12.77 | 20,318 | 160 | 80.68 µs |
| Burst: 1,022 steps, 4 pairs/layer, margin 16 | 7.92% | 14.69 | 2,070 | 160 | 10.65 µs |
| **Spread: 1,022 steps, 4 pairs/layer, margin 16** | **7.92%** | **14.69** | **2,070** | **1** | **23.27 µs** |

With free moves the 128-step burst saves the most CPU routes. It also moves almost ten times as many weights. The last column charges 37,601,280 bytes per pair at 114 GB/s, 0.5 ms repacking per pair and 1 ms per nonempty update. These are assumptions. The staggered version pays that last charge on every move. It orders proposals by the previous window's advantage and drops stale proposals at the next window. It saves 162,773 of 473,464 CPU selections, slightly more than the equivalent burst. A 1,022-step window spans exactly two of these tasks. Test unequal lengths before relying on it.

| Order and policy | Python | Rust | Go | Thinking math | Total |
|---|---:|---:|---:|---:|---:|
| Static el8, either order | 9.41% | 13.75% | 14.15% | 10.94% | 12.06% |
| Spread, alternating | 6.18% | 8.20% | 7.11% | 10.18% | 7.92% |
| Spread, grouped | 7.25% | 6.25% | 5.05% | 9.91% | 7.11% |

The aggregate clears 8% narrowly. Rust and math individually remain above it on alternating traffic. Starting the burst from blend instead gives 7.00%, but [blend failed E57](../e57/README.md). The [complete grid](grid.jsonl) includes both starting points and all static controls. All 70 original rows reproduced after adding the 32 staggered rows.

## The window is sensitive to task boundaries

We [shuffled](sensitivity.py) the same 32 tasks 64 times with seed 58. Each order ran at full length and again with random 256–511-step prefixes, against el8 on the same inputs. All 512 replays improved every family's route count. The table shows how often aggregate CPU share fell below 8%, and the median share. These are repeated uses of one dataset, not independent samples of new traffic.

| Window | Full tasks | Variable lengths |
|---:|---:|---:|
| 896 | 64/64 · 7.55% | 61/64 · 7.70% |
| 1,022 | 36/64 · 7.97% | 63/64 · 7.63% |
| 1,024 | 59/64 · 7.76% | 62/64 · 7.64% |
| 1,152 | 64/64 · 7.43% | 61/64 · 7.63% |

At 1,022 steps, full-task CPU share ranged from 7.18% to 8.49%. Aligning every update with a request boundary can make a replay misleading. Keep the original candidate as a control. Compare cadence on fresh traffic before choosing a policy. To reproduce, use the offline command below with `sensitivity.py` in place of `swaps.py`.

## The existing kt arena supports reversible writes

Two independent launches, GPU 0 (`01:00.0`) and GPU 1 (`C1:00.0`), 300 W each. Flash-1214 snapshot `8108c1f4`, image `314749b5a268`, overlay selector `396feb892`. Each process mapped and pinned the same anonymous host allocation. The [probe](roundtrip.py) used real layer 3 weights and patch 0003 offsets. Each rank staged its half of the gate/up rows and down columns, reversed the FlashInfer scale permutation for the outgoing expert and interleaved the incoming scales. It then updated a fixed-address route table in place. Both processes fenced before and after writing. No shard reads during timed moves, no kt rebuild and no edits to the serving overlay.

| Pairs exchanged in one layer | Median, ms A / B | p95, ms A / B | Max, ms A / B |
|---|---:|---:|---:|
| 1 | 1.046 / 1.049 | 1.057 / 1.081 | 1.340 / 1.368 |
| 2 | 1.986 / 1.946 | 2.080 / 1.984 | 2.128 / 2.114 |
| 4 | 3.928 / 3.823 | 3.999 / 3.902 | 4.058 / 3.925 |

[Samples](roundtrip.jsonl): 60 exchanges per size per launch, taking the slower rank per exchange and nearest-rank p95. Sizes ran in ascending order. Setup and copy descriptors were prepared outside the timer. NUMA binding was denied in the container; the host exposes one NUMA node. Replacing the **entire** scenario charge with the measured one-pair median puts break-even at **13.30 / 13.34 µs per CPU route saved**, about 0.13 ms of movement per decode step on average. This excludes tracking, selecting moves, the per-layer lookup and draining an active server. A saved CPU route can be fully hidden by GPU work.

Both ranks matched independently loaded GPU bytes and original CPU arena bytes after exchange and rollback. Rank 0 also checked kt outputs. The [graph test](capture.py) replayed the same captures before, during and after a one-pair placement change: batches 1–4, four routing cases, both ranks, 96 checks per launch. It used six selections, four deferrable positions, the overlay's compact selector and a follow-on kt task accumulating into the deferred slot. Captured results matched eager reference outputs for the same placement. An earlier negative control moved weights without updating the table and failed on the first changed route.

**Excluded setup failure:** at 16:47:20 local time, an early single-process layout check raised `cudaErrorIllegalAddress` and GPU 0 logged Xid 31 before the first exchange. The process exited. Selecting each rank's CUDA device explicitly fixed the layout check. The final probe uses one process per rank and sets the device before building any resident tensors. No further Xid appeared through both measured runs. This was outside the serving process.

## Next: one reversible server move

This probe uses a subset of one layer, synthetic activations and a synthetic follow-on task. It does not run SGLang scheduling, the TP output reduction, streamed prefill or an entire model. Before enabling cadence, test an identity table on the packed TP2 server, drain both ranks and all kt and prefill work, then exchange a known pair. Compare with a static placement of those same experts, roll back and require identity with el8. Reject rank disagreement or interrupted writes by stopping the experimental server. Only then compare alternating C1/C4 wall time, actual routes, gap tails, corpus loss and finished tasks against el8. No launcher promotion from a replay or microbenchmark.

Run `bash evidence/e58/probe.sh` from the repository root on an idle pair with the local cache and overlay. For the [offline replay](swaps.py), run `PYTHONPATH=.:scripts python3 evidence/e58/swaps.py results/e56/a` in the recipe image with the original local route dumps. The script verifies their hashes against E56. The raw traces stay local.
