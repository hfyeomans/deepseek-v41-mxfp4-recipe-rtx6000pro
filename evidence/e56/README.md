# E56: better placement for code, worse for math

**Keep el8 as the general map.** On 24 held-out code reviews, [balanced](balanced.json) cut the share of decode routes assigned to CPU from 12.44% to 6.30%. It also nearly doubled the CPU share on math with thinking enabled. The [50:50 blend](blend.json) gave up some of the coding gain but came much closer to el8 on math. Test both in E57. **These are replay estimates, not measured speedups.**

## Fewer layers would need CPU experts during code review

Each decode step selects six experts in each of 40 layers. CPU share counts how many of those 240 selections fall outside the 219 GPU slots per layer. The second measure counts each layer once if any selection lands on CPU. Fewer such layers may reduce synchronization, but the actual cost depends on overlap, deferral and batching.

| Scored workload | CPU share: el8 | Balanced | Blend | Layers touching CPU per step: el8 / balanced / blend |
|---|---:|---:|---:|---:|
| Later half of 24 familiar tasks | 16.19% | 8.57% | 9.47% | 24.18 / 15.05 / 16.57 |
| Unseen SGLang Python | 9.41% | 5.04% | 6.13% | 17.06 / 9.89 / 11.85 |
| Unseen Rust | 13.75% | 6.12% | 8.40% | 22.67 / 11.96 / 15.87 |
| Unseen Go | 14.15% | 7.75% | 8.63% | 23.75 / 14.60 / 16.08 |
| **Unseen code subtotal** | **12.44%** | **6.30%** | **7.72%** | **21.16 / 12.15 / 14.60** |
| Unseen math, thinking on | 10.94% | 21.23% | 11.43% | 19.44 / 28.48 / 19.77 |
| **All 32 unseen tasks** | **12.06%** | **10.03%** | **8.65%** | **20.73 / 16.23 / 15.89** |

Both candidates beat el8 on all 24 unseen code prompts. Across those prompts, balanced saved 6.14 percentage points (95% paired bootstrap interval 5.70–6.54) and the blend saved 4.72 points (4.44–5.00). The [readout](readout.py) resamples whole tasks within families 10,000 times. These intervals describe this mix on one capture. The code excerpts and languages were new, but the review instruction was familiar. Math changed both task type and thinking mode, so this does not isolate the cost of thinking.

On the same unseen code **inputs**, prefill CPU-slot shares were 18.95% / 18.25% / 16.08%. These count slots. At 1,024 tokens and up this recipe can stage the CPU experts on GPU for prefill. Do not infer time to first token from those shares.

## The maps were fixed before scoring

[Protocol](protocol.md) pinned before launch. Flash-1214, TP2 on cards 0 and 1, 262K × 4, packed Engram, chunk 8192, 219 GPU and 165 CPU experts per layer. Only el8 served traffic. We recorded 50,218 input tokens and 28,616 output-producing decode steps at C1. All 56 responses reached the 512-token cap. The first output comes from prefill. We did not grade truncated answers.

We trained on 6,120 steps from early recipe reviews, C++ implementations and distinct prompts. We scored the 6,144 remaining steps on those tasks separately from the 16,352 steps on unseen tasks. Balanced replaces 1,861 of 8,760 GPU slots. The blend replaces 913. Neither changes the number of resident experts. A second calculation directly in physical slot order reproduced both maps and all per-task [scores](scores.json).

[Traffic](traffic.json) contains 55 pairs of identical route tensors and one single dump (`distinct-5`): both ranks logged the same timestamped filename. We checked route totals on all 56 dumps, counted each all-reduce only once and verified the restored el8 scores against the CPU slot boundary. Raw tensors stay local. The [functional screen](verify.json) passed. No kernel alerts or OOM kills occurred. Host swap counters moved during launch and capture combined (7,329 pages in, 9,072 out). During recording, minimum free VRAM was 582 / 615 MiB, busy median power 214 / 216 W and peak temperature 86.03 / 79.13 °C, with [no sampled thermal slowdown](thermal-summary.json).

## E57 must measure the tradeoff on fresh tasks

Compare el8, balanced and blend with the recorder off. Measure C1 and C4 coding speed, correctness, reasoning and mixed-load latency. Changing the expert tier can change rounding and generated tokens. Keep el8 for general service unless a candidate clears all gates. A coding-only win can justify a separate opt-in.
