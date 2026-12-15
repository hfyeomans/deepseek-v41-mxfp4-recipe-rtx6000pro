# E50: two-card control on driver 620

**1017 reproduced October's 262K × 4 throughput within 2%.** The fresh-prompt TTFT medians were within 3%. This is a control for 1214, not a new speed claim. The third GPU was installed but outside the container and both samplers.

## December 15, 2026 UTC

[Launch B](b/manifest.json) at `e40ae245`, overlay `deec7a6f`, image `314749b5a268`, driver 620.70.10, GPU pair 0,1 at 300 W each, 219 GPU / 165 CPU experts per layer, el8, D4, 16 workers, chunk 8192, speculation off. The two Engram shards started 39.62% / 39.73% resident. Readiness released 80.5 GiB of other shard pages and primed 9,205 tokens. The prefill tests used distinct prompts **after** stress, not a cold drive.

| Measure | [October](../t1017/headline/) | A (diagnostic) | [B (clean)](b/gates.txt) |
|---|---:|---:|---:|
| C1 wall tok/s | 57.70 | 57.48 | 58.61 |
| C2 wall tok/s | — | — | 82.93 |
| C4 wall tok/s | 118.72 | 118.29 | 118.05 |
| 16K TTFT, s | 3.673 | 3.722 | 3.773 |
| 32K TTFT, s | 7.097 | 7.217 | 7.265 |
| Four-slot stress, s | 276.7 | 279.8 | 278.7 |

Follow [E50](../../plan/EXPERIMENTS.md#e50--can-1017-reproduce-the-october-control-on-driver-620) with `--output-dir results/e50/b`. After the full smoke, repeat the flushed same-prompt gate for C1, C2 and C3 and use the C4 decode command with `--concurrency 2`. C1 had six runs, C2 and C4 three each, 512 completion tokens per stream. The medians of per-run p95 gaps were **18.49 / 27.88 / 38.61 ms** respectively. Each run pools the intervals between successive nonempty deltas within each stream, excluding TTFT. This measures client-visible pauses, not individual kernel times or exact token intervals. Only B completed the full script cleanly; no independent-launch confidence interval yet.

## What passed and what nearly ran out

- [All four prompts](b/stress-kv.json) reached 253,242–253,924 tokens and each returned 256 tokens. Their first tokens arrived at 79.8, 148.2, 212.5 and 271.9 s. Four slots fit, but simultaneous long prompts wait for prefill. [Retrieval](b/verify.json) found all six records in 255,388 tokens. Thinking, arithmetic and tool calls passed.
- [All 65,653 log probabilities](b/corpus/pooled.json) match 1017's reference exactly. Flushed C1–C4 passed the existing 40-character prefix gate. C4 shared only 45 characters, but its four full responses are the same multiset as October's: three copies of one wording and one of another. This is not greedy byte identity across batch shapes.
- After capture, the cards had 668 / 653 MiB free. Under stress, **96 / 101 MiB** remained at the lowest of 273 samples. Subtracting used from total would report 673 / 681 MiB because it includes driver reservations. Use `memory.free` directly. Do not budget another expert or enlarge the chunk from the old estimate.
- [Thermal samples](b/thermal.csv) during stress peaked at 89.24 / 85.84 °C and 288.33 / 288.58 W. Neither card reported thermal slowdown in those 272 paired samples. [Decode and prefill](b/power-summary.json) also saw no thermal slowdown. Prefill hit power caps. This does not clear three-card cooling or power.

Launch A (`1b00614a`, manifest `db212dbb82c2`) recorded all individual passes, but editing the running shell script displaced Bash's read offset and it exited 2 at the final `fi`. The host also logged `NV_ERR_NO_MEMORY` in the NVIDIA system-memory allocation path four seconds after start, before the first server log. No Xid or container OOM followed. B used unchanged scripts throughout and had no such kernel entries through the extra checks. The cause of A's driver warning is unresolved. Keep A out of promotion statistics.

## Four streams finished the coding set 1.84× faster

`bench-humaneval.py` ran the same 164 prompts at temperature 0, thinking off, 4,096-token cap, C4 then C1 on launch B. Both stopped naturally on every task. Generation time excludes sandbox scoring. This was one run each, without a cold-cache reset between them.

| Run | Passed | Generation | Output tokens | Median stream tok/s | Median TTFT | Failed tasks |
|---|---:|---:|---:|---:|---:|---|
| [C1](b/humaneval-c1/report.json) | 158 | 526.1 s | 29,133 | 63.69 | 405 ms | 32, 50, 103, 132, 140, 145 |
| [C4](b/humaneval-c4/report.json) | 158 | 286.7 s | 30,107 | 27.98 | 455 ms | 32, 83, 103, 132, 140, 145 |

Compare failures as well as totals: C1 repeated October's confirmation set, C4 repeated October's first set. Four simultaneous jobs improved batch completion time, not individual stream speed. No NaN, Xid or thermal slowdown appeared during the coding runs. These are short functions, not a long reasoning or agent benchmark.

## Launch B: missing facts at two lengths

The [80 uncached requests](b/absent.json) use the derivative lab's r02 greedy pairs (`e3be077`, `absent262k.py`), one at a time, temperature 0, 64 new tokens, stop ID 1. Each pair asks for the same absent key with different amounts of filler. Compare E52 by job ID, using the recorded prompt and tokenizer hashes.

| Context | Correct rejection | Gave a number instead | Rejected but hit the length cap |
|---|---:|---:|---:|
| 32K | 38/40 | 1 | 1 |
| 262K | 35/40 | 3 | 2 |

Case 07 gave a number at both lengths. Cases 28 and 33 did so only at 262K. The other three failures explicitly reported the missing fact but ran out of output tokens. [Power sampling](b/absent-power.txt) recorded peaks of 90.10 / 87.71 °C without reported thermal slowdown.

## Launch C: exclude from promotion

[Application checks](c/gates.txt) passed, including all four stress requests and [65,653 unchanged log probabilities](c/corpus/pooled.json). The separate [host check](c/kernel.txt) caught `NV_ERR_NO_MEMORY` in the NVIDIA system-memory path on GPU 0 at 02:24:10.856 UTC during prefill. The queue stopped before C2 and reasoning. No Xid or host OOM kill appeared in the run window.

The [VRAM query](c/stress-kv.json) recorded a timeout 4 ms after the first kernel message. The surrounding successful samples were 16.24 s apart, both with 100 / 165 MiB free. The [power trace](c/telemetry-gap.csv) also paused (timestamps UTC−5), while the server kept logging prefill batches. This does not establish that VRAM ran out or that the sampler caused the allocation failure. Repeat the unchanged control with host memory and allocation pressure recorded. Keep both A and C out of the speed comparison.

**External interference confirmed, causality unresolved.** A concurrent hardware audit called `cuInit` and queried peer capabilities. Its output file was created at 02:23:56.181 UTC and last written at 02:24:10.900 UTC, 44 ms after the first kernel error. Those file times bracket the query, not individual driver calls. The journal identifies no allocating process. The overlap alone disqualifies C under the quiet-host rule. It does not explain launch A.

## Launch D completed the control

[D](d/gates.txt) and [64K × 4](64k/gates.txt) passed the full smoke and host checks with uninterrupted stress telemetry. D reproduced B within 1% on wall decode at C1, C2 and C4, but C1 p95 stream gaps varied from 18.49 to 24.58 ms. Use B and D together for the [1214 comparison](../e52/README.md). No other agent ran a known concurrent GPU probe during these repeats.
