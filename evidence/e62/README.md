# E62: can a third card take work from the CPU?

**The worker cut median four-stream time by 34% in one layer but changed every affected output row.** Stop before E63. This was a replay of two adjacent output buffers, not a 34% gain in server throughput.

This is the fallback for [missing greedy support in Hyperflare](../e71/README.md). The usual SGLang tensor-parallel pair keeps 219 experts per layer. A separate GPU owns the next most frequent experts. The CPU handles the remainder. This differs from [native TP3](../e69/README.md), where the three GPUs split all 384 experts and the CPU handles none.

## Fewer routes still leave frequent handoffs

| Extra experts per layer | Worker weights, GiB | CPU routes | CPU share of all routes | C1 CPU layers | C4 CPU layers | C4 worker layers | C4 both | C4 payload, KiB/step |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 413,149 | 12.01% | 20.68 | 37.63 | 0 | 0 | 0 |
| 90 | 63.03 | 118,653 | 3.45% | 7.59 | 22.49 | 34.60 | 19.45 | 1,294 |
| 100 | 70.04 | 99,009 | 2.88% | 6.47 | 20.13 | 35.23 | 17.71 | 1,355 |
| 120 | 84.05 | 63,606 | 1.85% | 4.27 | 14.47 | 36.27 | 13.10 | 1,465 |

[Replay](replay.py) the first 448 decode rows of each of the 32 unseen [E56](../e56/README.md) requests using the original EL8 prior. Keep all six selections at all 40 layers. That gives 14,336 single rows and 3,440,640 routes. Use [E58's aligned batches](../e58/width.py) for 3,584 synthetic four-stream steps. Each layer column is the mean per step, then the median across the original order and 16 permutations at C4. These are the same requests regrouped, not 17 live runs. At 100 extra experts the C4 CPU count ranged from 20.05 to 20.22 layers. The original EL8 totals and layer counts match E58 in all 17 orders.

The [payload estimate](static.jsonl) counts one 5,120-element BF16 input and one summed response per affected row and layer, even if several experts fire. It excludes metadata, empty rows, padding and any second response for deferred work. Weights include three 5,120 × 2,304 matrices at four bits plus a scale byte per 32 values: 18,800,640 bytes per expert. Putting all 165 remaining experts on this worker would need 115.56 GiB before scratch space. This calculation does not establish that the smaller layouts fit or run faster.

Run from the recipe root inside the CPU-only recipe image with the original E56 dumps at `/data`: `PYTHONPATH=.:scripts python evidence/e62/replay.py /data`. The loader checks both ranks against the recorded hashes. The published rows contain counts only.

## A faster handoff failed the output check

At 219 + 100 + 65 the worker takes 76% of the recorded CPU routes. Test the split on [layer 3](layer.py) using 56 recorded steps per width. The first buffer combines layer 2's deferred contribution with layer 3's immediate one. The second combines layer 3's deferred contribution with layer 4's immediate one. Keep both neighbors, including when layer 3 sends nothing to KT. Use GPU 0 for the owner and GPU 2 for the worker. GPU 1 has no role in this isolated replay.

| [Graph medians](layer.jsonl), µs, two starts | C1 | C4 | Changed rows, C1 / C4 |
|---|---:|---:|---:|
| Original KT | 235 / 238 | 972 / 923 | 0 / 0 |
| Deliberately omit the worker | 77 / 73 | 627 / 587 | 26 / 93 |
| Compute both parts in KT, then add | 287 / 287 | 1,043 / 993 | 5 / 27 |
| GPU worker, including transfers and addition | 231 / 228 | 642 / 606 | 26 / 93 |

At C4 the peer finished sooner on **52/56 and 54/56 steps**. The median paired saving was 229 and 227 µs. At C1 it won only 24 and 23 steps. The median paired change was a 10 and 9 µs slowdown even though the medians of the two arms favored the worker. Do not extrapolate either result across 40 layers or assume a busy serving rank hides the same work.

The original path reproduced all 2,867,200 BF16 values. The omitted-worker control changed exactly the affected rows. The GPU version differed from omission on every such row and left every other row intact. Splitting the sum **even on CPU** caused a small difference (0.18% / 0.20% relative L2 across both buffers). With GPU execution the difference reached **2.45% / 1.90%** versus stock and 2.45% / 1.89% versus split KT. The [GPU kernel](../../scripts/kt-export-bench.py) quantizes activations to MXFP8. Splitting the sum alone cannot explain the full difference. This is neither a missing-route diagnosis nor a measured loss in answer quality. It fails the [specified parity test](../../plan/EXPERIMENTS.md#third-card-worker-fallback).

### Reproduce the replay

Use the [E59 captures and KT namespace setup](../e59/README.md#reproduce-the-fixed-route-comparisons) in the recipe image with physical GPUs 0 and 2 visible in that order. From the mounted recipe root run `PYTHONPATH=/stub:.:scripts:evidence/e59 taskset -c 16-31 python3 -Bu evidence/e62/layer.py`. Use `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, 2 GiB shared memory, 48 GiB host limit with no swap, and the local 1214 checkpoint. Keep KT IDs on CPU and compact only the worker's GPU IDs. Verify all 16 KT workers on cores 0–15. The container denied NUMA memory binding on this single-node host. The worker stream must wait on the owner **before** the first device copy and join it after the return. Omitting the fork caused a CUDA capture isolation error. Exclude that attempt.

Stage inputs before the timer. Time the graph including CPU work, route mapping, copies, GPU computation and both additions. Reverse order on alternate passes. Discard one warmup and take each step's median of six passes, then the median over steps. Every pass and launch reproduced the same per-arm output hashes. `recipea` and `recipeb` use the launcher's host CPU set. In the diagnostic `joined` run, pinning the submitter to CPU 16 alone gave nearly identical 4.95 ms C1 and 1.94 ms C4 times even for omission. Removing that pin (`free`) restored separation. Neither diagnostic sets the serving estimate. No sampled thermal slowdown or kernel error on any completed run.
