# E52: 1214 versus 1017 on two cards

**The 262K × 4 results meet the performance parity target.** The 64K and reasoning comparisons need repeats. The [promotion rule](../../plan/EXPERIMENTS.md#e52--should-1214-replace-1017) requires no speedup.

## Four-slot measurements, December 15 UTC

Driver 620.70.10, GPUs 0 and 1 at 300 W each, overlay `deec7a6f`, image `314749b5a268`, 219/165 el8, D4, chunk 8192, 16 workers, no speculation. The only recipe changes were the local model path and snapshot. Each row gives medians within one launch. C1 had six runs, C2/C4 and each prefill size three. Rates are wall tok/s including first-token latency. Gaps are medians of per-run p95 stream gaps. TTFT uses fresh prompts after stress, not cold storage.

| Pin and launch | C1 / C2 / C4 | Gaps, ms | 16K / 32K TTFT, s | Free MiB under stress, GPU 0 / 1 |
|---|---|---|---|---|
| [1017 B](../e50/b/manifest.json) | 58.61 / 82.93 / 118.05 | 18.49 / 27.88 / 38.61 | 3.773 / 7.265 | 96 / 101 |
| [1017 D](../e50/d/manifest.json) | 58.95 / 82.62 / 118.80 | 24.58 / 29.38 / 42.02 | 3.698 / 7.151 | 100 / 165 |
| [1214 A](a/manifest.json) | 59.16 / 82.41 / 119.73 | 18.31 / 27.61 / 38.00 | 3.652 / 7.055 | 78 / 163 |
| [1214 B](b/manifest.json) | 59.36 / 82.65 / 119.18 | 18.00 / 27.64 / 39.00 | 3.642 / 7.162 | 80 / 105 |
| [1017 64K](../e50/64k/manifest.json) | 57.95 / 74.87 / 106.03 | 19.01 / 31.01 / 44.31 | 3.503 / 6.929 | 1910 / 1895 |
| [1214 64K](64k/manifest.json) | 59.07 / 84.24 / 119.96 | 18.04 / 27.21 / 37.66 | 4.260 / 8.210 | 1868 / 1913 |

At 262K, 16K/32K prefill averaged 4,302/4,443 versus 4,406/4,501 tok/s. Two launches cannot establish a small speedup. At 64K, [1017](../e50/64k/prefill-16k.json) started the 16K test with 43.1% of the Engram shards in RAM, [1214](64k/prefill-16k.json) with 21.1%. Both 262K candidates started near 40–42%. The checkpoints also live on different drives. Repeat 64K in reverse order with fresh seeds before assigning the 22% latency increase to weights.

## Quality and reproducibility

- [1214 baseline](a/nll/baseline/pooled.json), [repeat](a/nll/repeat/pooled.json) and [confirmation](a/nll/confirm/pooled.json) agreed on all 65,653 scored tokens. Mean NLL was 1.554143, +0.000297 nats/token versus 1017. Cross-checkpoint identity is not expected. Each subsequent smoke used its own checkpoint's reference.
- HumanEval [C1](a/humaneval-c1/report.json) and [C4](a/humaneval-c4/report.json) each passed 160/164, up from 158. Generation took 535.6/281.5 s versus 526.1/286.7 s. Tasks 32, 132 and 145 failed at both loads, 140 only at C1 and 50 only at C4. All five also failed in at least one 1017 run.
- [Missing facts](a/absent.json): 39/40 at 32K and 36/40 at 262K versus [38 and 35](../e50/b/absent.json). At 262K, invented answers rose from three to four while two truncated denials disappeared. Cases 01 and 34 now gave numbers, 28 stopped doing so, 07 and 33 persisted. The aggregate change does not establish better factuality.
- [1017 D](../e50/d/reasoning.json) and [1214 B](b/reasoning.json) each answered 6/6 scored prompts. One unscored prompt in each hit 16,384 tokens. The eight-request C4 workload took 311 versus 331 s for 26,949 versus 27,180 tokens. Repeat before drawing a conclusion about reasoning throughput.
- [Live API](../e51/README.md#live-1214-reproduced-the-same-differences): ordinary chat, numeric effort, parallel calls and red image passed. Both checkpoints mishandle literal control markers on the same overlay.
