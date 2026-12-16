# E55f qualification: packed Engram on Flash-1214 TP2

**Use packed rows for E55g and for 262K × 4 coding workloads with frequent cold prompts.** [Enable it explicitly](../../../docs/CONFIG.md#packed-engram-on-flash-1214). The original path stays the no-build default. Packing trades 195.32 GiB of extra NVMe space for lower first-token latency. It did not consistently accelerate decode.

## The clean 262K × 4 run passed all 12 release checks

[Clean overlay `396feb892`](qual/manifest.json), no diagnostic hooks, GPUs 0 and 1 at 300 W, 219/165 experts, chunk 8192, D4, CPUINFER 16. The [release suite](qual/gates.txt) uses different prompts from the cold-file comparisons below. At prefill time 35–36% of each packed file was already resident. These numbers describe a running server after stress. They do not show a 10% gain on the standard fixture.

| Measurement | Packed | [Original E54](../../e54/README.md#qualified-tp2-default) |
|---|---:|---:|
| [C1](qual/c1.json) / [C2](qual/c2.json) / [C4](qual/c4.json) wall tok/s | 59.35 / 82.47 / 119.13 | 57.98 / 82.06 / 118.70 |
| Median p95 gap, ms | 18.12 / 29.19 / 38.02 | 18.66 / 27.63 / 38.10 |
| [16K](qual/prefill-16k.json) tok/s and TTFT | 4,545 in 3.54 s | 4,524 in 3.55 s |
| [32K](qual/prefill-32k.json) tok/s and TTFT | 4,615 in 6.94 s | 4,602 in 6.95 s |

All [four requests](qual/stress-kv.json) took 253,242–253,924 prompt tokens and generated 256 each. Wall time was 239.3 s. Free VRAM reached **98/83 MiB**. Keep the GPUs exclusive. [Peak temperature](qual/thermal-summary.json) was 89.95/88.26 °C, peak power 289.4/297.3 W, no thermal slowdown samples.

[Retrieval](qual/verify.json) found all six facts at 255,388 tokens. [All 65,653 token scores](qual/corpus/pooled.json) matched exactly. Every C1–C4 same-prompt slot matched its E54 counterpart. As in E54, rows within [C3](qual/same-prompt-c3.json) and [C4](qual/same-prompt-c4.json) differed after 257 and 178 common characters. [Parallel tools and image input](qual/api.json) passed. [Disconnect](qual/disconnect.json) freed a slot in 0.3 s. Four coding smoke tasks passed at [C1](qual/code-c1/report.json) and [C4](qual/code-c4/report.json). The [paired answers](qual/paired.json) matched E54, including its wrong value on context 00. This is not a rerun of all 164 tasks or the other context sizes.

The [20,480-token soak](qual/mixed.json) completed at all four concurrency levels. C2 gaps were 5.64% worse in the initial three runs, then 0.75% better in the four-run soak with the same settings. [Reasoning](qual/reasoning.json) passed the six scored checks, but the unscored LRU review spent the full 16,384 tokens on reasoning and returned no answer. Both observations prompted another clean pair.

## The original reader also exhausted the coding budget

Two fresh launches used the same clean overlay, with only `ENGRAM_PACKED_DIR` different. Both began at zero resident bytes, ran `wait-ready.py`, then seven C2 trials (512 tokens, one warmup, distinct prompts, offset 6, seed 4242) and the eight C4 reasoning tasks (seed 0, 16,384 tokens). No stress run preceded this pair, so compare these rows to each other.

| Reader | C2 wall tok/s | Median p95 gap | Reasoning checks | LRU answer |
|---|---:|---:|---:|---|
| [Original](original-tail/c2.json) | 77.28 | 30.72 ms | [6/6](original-tail/reasoning.json) | None |
| [Packed](packed-tail/c2.json) | 74.47 | 31.70 ms | [6/6](packed-tail/reasoning.json) | None |

Packed lost 3.63% in C2 throughput and increased gaps 3.18% in this pair. Both are inside the 5% limit. Keep measuring C2. The six scored answers matched byte for byte. The unscored array task produced different answers and the LRU task exhausted the cap with the same 49,192 reasoning characters on both paths. That failure is real, but switching back to original files did not fix it. Count empty answers as failures in [E65](../../../plan/EXPERIMENTS.md#p6p10-protocols).

## Packing saved about a second on a cold 32K code prompt

Packed was faster on all 48 matched requests in this repeat. Cold TTFT fell **11.82% and 9.09%** across the two launch pairs. Warm edits alone saved **0.92% and 0.93%**. Including the original request, the warm-edit task saved **6.18% and 5.81%**. After eviction the two requests together saved **11.68% and 8.80%**. Those percentages are medians of paired changes, not ratios of the table medians.

Each row is a fresh launch, in order. Cold columns show seconds to first token / effective prompt tok/s, measured at the client. Edit columns show 16K / 32K seconds. The two targets are character budgets, not exact tokenizer lengths.

| Launch | Cold 16K | Cold 32K | Warm edit | Evicted edit | GiB read |
|---|---:|---:|---:|---:|---:|
| [Original 1](mmap1/prefill.json) | 4.079 / 3,752 | 7.960 / 3,912 | 3.453 / 6.901 | 4.042 / 7.712 | 89.62 |
| [Packed 1](packed1/prefill.json) | 3.612 / 4,318 | 7.027 / 4,424 | 3.407 / 6.868 | 3.583 / 7.021 | 48.70 |
| [Packed 2](packed2/prefill.json) | 3.606 / 4,332 | 7.030 / 4,434 | 3.407 / 6.863 | 3.583 / 7.005 | 48.70 |
| [Original 2](mmap2/prefill.json) | 4.014 / 3,819 | 7.640 / 4,075 | 3.449 / 6.913 | 4.034 / 7.571 | 89.61 |

The [original screen](../storage.md) and this repeat each used six repository prompts, each twice from cold. There are two independent launch pairs here, not 48 independent samples. Prompt hashes, token counts and one-token answers matched across the four launches. The fixture uses tracked scripts, so compare within a series, not against the earlier checkout. The prefix cache was flushed before every request. Both files reached zero resident bytes at all 72 cold boundaries, with one retry. Eviction approximates losing cached data under memory pressure. Partition reads include other processes.

## Four-agent streaming gaps stayed inside the 5% limit

Decode cells are wall / summed stream tok/s, three 256-token trials per concurrency. The last column shows median p95 inter-token gaps in milliseconds. There was no consistent single-agent decode gain. The earlier screen's 4.5% increase in C4 gaps did not repeat.

| Launch | C1 | C2 | C4 | Gaps C1/C2/C4 |
|---|---:|---:|---:|---:|
| [Original 1](mmap1/decode.json) | 57.96 / 64.19 | 91.35 / 100.98 | 114.76 / 124.68 | 16.59 / 22.36 / 40.85 |
| [Packed 1](packed1/decode.json) | 58.78 / 65.18 | 91.03 / 100.60 | 117.59 / 128.04 | 16.21 / 22.73 / 37.93 |
| [Packed 2](packed2/decode.json) | 57.58 / 63.68 | 92.08 / 103.87 | 117.19 / 127.45 | 16.54 / 21.69 / 38.21 |
| [Original 2](mmap2/decode.json) | 58.57 / 64.88 | 92.04 / 101.53 | 116.57 / 126.70 | 16.34 / 22.19 / 40.22 |

Cold p99 worker wait fell from 378–436 ms to 208–238 ms. No worker major faults or prefill swap-outs. Startup and decode are outside that window: whole-launch swap-outs reached 41,309 pages on Original 2. All 35,640,000 CPU expert pages were resident at each endpoint, which cannot exclude transient eviction. Minimum free VRAM on GPU 0/1 was 190/117 MiB. Power peaked at 269.5/265.7 W and temperatures at 89.09/82.93 °C with no sampled thermal slowdown.

## Reproduction

Use recipe `27e19f3` for the prompts and the [cache builder](../../../scripts/packed_engram.py). That revision predates the export of patch 0064. Prepare the [64-patch overlay](../../../patches/sglang/README.md#apply) separately and select it with `OVERLAY_DIR`. The build took 333 s including verification. SHA-256 of the packed files in shard order:

```text
47  a070ea954191ed39ccbf54c1c1e7a764f26c9a0fc4caeb63dcaa0ad0d47e2cc4
48  5f8869fe648f26027f130cc8bbbd163d987e3e111ec91cd029883869da2af4c8
```

The [reader test](../storage-test.py) compared both ranks of layers 1 and 14 against direct checkpoint reads, including repeated IDs, edges, random rows, a partial chunk hit and dropped work. Both original and packed gathers returned exact weight and scale bytes. The [builder tests](../../../scripts/tests/test_packed_engram.py) cover interrupted publication, damaged and missing files, source replacement, integrity checks and refusal to overwrite.

For clean qualification, export the absolute cache path as `ENGRAM_PACKED_DIR` and use a fresh output directory for each launch:

```bash
out=results/e55/repeat/qual
bash scripts/serve-hybrid.sh
bash scripts/release-smoke.sh serve --full --output-dir "$out"
python3 scripts/bench-decode.py --url http://127.0.0.1:8000 --concurrency 1,2,3,4 --max-tokens 512 --runs 4 --warmup 1 --distinct-prompts --fixture-offset 6 --seed 4242 --output "$out/mixed.json"
python3 scripts/bench-reasoning.py --concurrency 4 --max-tokens 16384 --output "$out/reasoning.json"
```

For the four paired launches only, apply [the timing and eviction probe](../packed-probe.patch) to clean overlay `396feb892` (resulting probe tree as in `c41acf832`). Use [the screen protocol](../storage.md#how-to-repeat-the-screen) with `E55_STORAGE=mmap` and empty `ENGRAM_PACKED_DIR`, or `E55_STORAGE=packed` and the absolute cache path. No arm marker or direct I/O library is needed. Run `python3 evidence/e55/paired55f.py evidence/e55/repeat` to check and recalculate the paired results.
