# E52: 1214 qualification on two cards

**1214 passed all four TP2 context sizes.** The [migration decision](../../plan/EXPERIMENTS.md#e52--should-1214-replace-1017) depends on 1214's own correctness, stability and context capacity. The timings below inform later tuning.

## Launcher default

On December 15, [recipe `38c86ab` and overlay `ffd2f9de`](headline/manifest.json) started 1214 on GPUs 0 and 1 with no overrides. The [full smoke](headline/gates.txt) passed with [patch 0062](../e51/README.md). The 64K, 512K and 1M runs below predate the patch.

| Concurrent requests | Wall tok/s, total | Median p95 stream gap, ms |
|---|---:|---:|
| [1](headline/c1.json) | 59.08 | 18.62 |
| [2](headline/c2.json) | 82.27 | 27.63 |
| [4](headline/c4.json) | 118.58 | 38.96 |

Fresh [16K](headline/prefill-16k.json) and [32K](headline/prefill-32k.json) prompts took 3.74 and 7.28 s to first token (4,290 and 4,397 tok/s). All [four stress requests](headline/stress-kv.json) processed 253,242–253,924 prompt tokens each and generated 256 each. Minimum free VRAM was **98 / 163 MiB**. [Peak temperatures](headline/thermal-summary.json) during smoke were 89.92 / 86.33 °C with no thermal slowdown samples. Keep the GPUs exclusive.

[Retrieval](headline/verify.json) found 6/6 facts at 255,388 tokens. All [65,653 scored tokens](headline/corpus/pooled.json) matched the 1214 reference exactly. The separate same-prompt test passed its 40-character prefix threshold at C1–C4. Outputs were not byte-identical across rows at [C3](headline/same-prompt-c3.json) or [C4](headline/same-prompt-c4.json) (minimum shared prefixes 257 and 178 characters).

## Long contexts require a single slot

Both launches ran the original overlay `deec7a6f`, chunk 8,192, one slot and static fraction 0.962. Both reproduced all 65,653 reference scores exactly and recorded zero thermal slowdown samples. The 1M stress left only 245 MiB on the tighter card. Do not extrapolate either result to multiple simultaneous requests.

| Context | Stress prompt + output | Retrieval | Minimum free MiB, GPUs 0 / 1 | C1 wall tok/s |
|---|---:|---:|---:|---:|
| [512K × 1](512k-1/gates.txt) | [508,445 + 256](512k-1/stress-kv.json) | [6/6 at 511,145](512k-1/verify.json) | 1,596 / 1,485 | [59.23](512k-1/c1.json) |
| [1M × 1](1m-1/gates.txt) | [1,019,251 + 256](1m-1/stress-kv.json) | [6/6 at 1,022,456](1m-1/verify.json) | 256 / 245 | [59.10](1m-1/c1.json) |

The decode column uses separate short code prompts, not the stress prompts. See [512K](512k-1/thermal-summary.json) and [1M](1m-1/thermal-summary.json) for full-run power and temperature.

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

At 262K, 16K/32K prefill averaged 4,302/4,443 versus 4,406/4,501 tok/s. Two launches cannot establish a small speedup. At 64K, [1017](../e50/64k/prefill-16k.json) started the 16K test with 43.1% of the Engram shards in RAM, [1214](64k/prefill-16k.json) with 21.1%. Both 262K candidates started near 40–42%. The checkpoints also live on different drives.

## Measurements for tuning on 1214

The [reverse](64k-reverse/paired.json) and [confirmation](64k-confirm/paired.json) launches used 14 conditioning prompts of about 49K tokens each. At 64K × 4, the first fresh 32K set took 7.12 and 7.11 s to first token. The second set took 7.49 and 7.64 s. Its historical controls took [7.07](../e50/64k-reverse/paired.json) and [7.19](../e50/64k-confirm/paired.json) s. The first confirmation set missed the three-point residency match. E55 should measure storage waits alongside latency on 1214 before attributing a cause.

Both [reasoning repeats](reasoning-reverse/reasoning-1.json) passed all six scored checks. Per-stream medians were 39.84 and [39.73 tok/s](reasoning-reverse/reasoning-2.json). The earlier comparison stopped on this metric. The second repeat generated 21,559 tokens instead of 27,817 and finished every request, so task time and per-stream rate answer different questions. Use fixed-length thinking streams alongside natural completions when testing placement. The [mixed soak](reasoning-reverse/mixed.json) completed 20,480 tokens across C1–C4.

## Quality and reproducibility

- [1214 baseline](a/nll/baseline/pooled.json), [repeat](a/nll/repeat/pooled.json) and [confirmation](a/nll/confirm/pooled.json) agreed on all 65,653 scored tokens. Mean NLL was 1.554143, +0.000297 nats/token versus 1017. Cross-checkpoint identity is not expected. Each subsequent smoke used its own checkpoint's reference.
- HumanEval [C1](a/humaneval-c1/report.json) and [C4](a/humaneval-c4/report.json) each passed 160/164, up from 158. Generation took 535.6/281.5 s versus 526.1/286.7 s. Tasks 32, 132 and 145 failed at both loads, 140 only at C1 and 50 only at C4. All five also failed in at least one 1017 run.
- [Missing facts](a/absent.json): 39/40 at 32K and 36/40 at 262K versus [38 and 35](../e50/b/absent.json). At 262K, invented answers rose from three to four while two truncated denials disappeared. Cases 01 and 34 now gave numbers, 28 stopped doing so, 07 and 33 persisted. The aggregate change does not establish better factuality.
- [1017 D](../e50/d/reasoning.json) and [1214 B](b/reasoning.json) each answered 6/6 scored prompts. One unscored prompt in each hit 16,384 tokens. The eight-request C4 workload took 311 versus 331 s for 26,949 versus 27,180 tokens.
- [Live API](../e51/README.md#live-1214-reproduced-the-same-differences): ordinary chat, numeric effort, parallel calls and red image passed. Both checkpoints mishandle literal control markers on the same overlay.
