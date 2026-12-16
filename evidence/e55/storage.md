# E55f: packing weights with scales cut cold TTFT by 9%

**Take packed rows into qualification for E55g. Keep E54 as the launcher default.** Packing beat mmap on all 48 matched requests across two launch pairs, including all 12 warm edits. Direct reads almost tied on cold prompts without the extra 195.32 GiB of disk space, but lost on all 12 warm edits. Double buffering worked with CUDA graphs and gave no repeatable speedup.

This is a prefill result. We saw no consistent decode gain. Before shipping packed rows, bind the cache to the checkpoint and layout, verify its contents, publish it atomically and test missing, stale and interrupted builds. Keep ordinary mmap usable without a build. Repeat the [qualification gates](../../plan/EXPERIMENTS.md#dual-profile-experiments) on a clean candidate without the test hooks. The current size check alone cannot detect a wrong file of the right length.

## Packing won even after charging for the original prompt

Each cell shows the median percentage change in client time to first token (TTFT) for matched prompts versus the corresponding mmap launch. Negative is faster. Sum both requests before comparing task totals. [Recalculate](paired55f.py) from the eight launches. Only two independent launch pairs, so the small cold differences between packed and direct do not establish a winner on cold prompts alone.

| Arm | Cold original | Warm edit | Evicted edit | Original + warm edit | Original + evicted edit |
|---|---:|---:|---:|---:|---:|
| Packed 1 | −9.20% | −1.28% | −8.66% | −5.84% | −8.78% |
| Packed 2 | −9.51% | −0.98% | −9.65% | −5.66% | −9.88% |
| Direct 1 | −8.82% | +3.22% | −8.51% | −3.35% | −8.65% |
| Direct 2 | −9.11% | +3.13% | −9.67% | −3.62% | −9.97% |
| Stage 1 | +0.99% | +0.03% | +0.82% | +0.35% | +1.09% |
| Stage 2 | +0.53% | −0.09% | +0.45% | +0.56% | +0.16% |

## The original and the edit put different demands on storage

Cold columns show median seconds / effective prompt tok/s. Edit columns show 16K / 32K seconds. Actual token counts vary by script. Each median uses six originals or three edits per target size. The last column counts reads across all 24 requests, excluding startup.

| Launch | Cold 16K | Cold 32K | Warm edit | Evicted edit | GiB read |
|---|---:|---:|---:|---:|---:|
| [mmap 1](mmap1/prefill.json) | 3.984 / 3,864 | 7.703 / 4,052 | 3.472 / 6.892 | 4.028 / 7.565 | 89.60 |
| [Packed 1](packed1/prefill.json) | 3.613 / 4,324 | 7.033 / 4,441 | 3.409 / 6.851 | 3.587 / 7.042 | 48.69 |
| [Direct 1](direct1/prefill.json) | 3.615 / 4,280 | 7.058 / 4,419 | 3.611 / 7.061 | 3.599 / 7.052 | 20.87 |
| [Stage 1](stage1/prefill.json) | 4.078 / 3,796 | 7.614 / 4,053 | 3.445 / 6.898 | 4.009 / 7.630 | 89.68 |
| [Stage 2](stage2/prefill.json) | 4.072 / 3,838 | 7.655 / 4,032 | 3.448 / 6.895 | 4.076 / 7.565 | 89.61 |
| [Direct 2](direct2/prefill.json) | 3.629 / 4,313 | 7.039 / 4,436 | 3.606 / 7.055 | 3.593 / 7.041 | 20.85 |
| [Packed 2](packed2/prefill.json) | 3.595 / 4,334 | 7.023 / 4,444 | 3.407 / 6.853 | 3.583 / 7.029 | 48.69 |
| [mmap 2](mmap2/prefill.json) | 4.091 / 3,804 | 7.727 / 4,077 | 3.453 / 6.899 | 3.990 / 7.751 | 89.60 |

Direct transferred the fewest bytes, but warm edits still required about 275K partition reads/s versus 29K for packed. The p99 wait for a warm worker result was 231–239 ms with direct, 26–27 ms with packed and 78–79 ms with mmap. On cold originals the corresponding ranges were 233–241, 208–230 and 379 ms. Reducing bytes alone did not minimize wait time.

## Decode stayed within the screen's 5% limits

Each cell shows wall / summed stream tok/s across three 256-token trials. Gaps are median p95 milliseconds. Packed 1 came closest to the limit: C4 gaps increased 4.5%. Check this again during qualification.

| Launch | C1 | C2 | C4 | Gaps C1/C2/C4 |
|---|---:|---:|---:|---:|
| [mmap 1](mmap1/decode.json) | 58.49 / 64.85 | 91.33 / 101.38 | 116.91 / 127.13 | 16.24 / 22.46 / 39.11 |
| [Packed 1](packed1/decode.json) | 59.06 / 65.49 | 91.78 / 101.91 | 114.76 / 124.62 | 16.23 / 21.83 / 40.87 |
| [Direct 1](direct1/decode.json) | 58.50 / 64.92 | 92.96 / 103.20 | 117.18 / 127.66 | 16.21 / 21.95 / 39.19 |
| [Stage 1](stage1/decode.json) | 58.42 / 64.72 | 92.74 / 102.41 | 117.62 / 128.08 | 16.29 / 22.09 / 38.29 |
| [Stage 2](stage2/decode.json) | 58.51 / 64.84 | 91.76 / 101.34 | 115.99 / 126.14 | 16.39 / 22.13 / 40.45 |
| [Direct 2](direct2/decode.json) | 58.97 / 65.56 | 92.48 / 102.26 | 118.22 / 128.88 | 16.03 / 21.95 / 38.43 |
| [Packed 2](packed2/decode.json) | 58.09 / 64.35 | 92.16 / 101.70 | 116.75 / 127.23 | 16.62 / 22.17 / 39.31 |
| [mmap 2](mmap2/decode.json) | 58.41 / 64.76 | 91.73 / 101.16 | 116.43 / 126.53 | 16.51 / 22.71 / 40.18 |

All eight launches passed the short functional checks. Prompt hashes, lengths and one-token answers matched. Both ranks completed graph capture. All 144 cold boundaries reached zero resident bytes on both files after four extra eviction attempts in total. No measured worker major faults or prefill swap-outs. Every endpoint sample found all 35,640,000 CPU expert pages resident. These samples cannot exclude transient eviction. Whole-launch swap-outs reached 49,685 pages on Direct 1.

GPU 0/1 free memory minima were 172/217 MiB. Peaks were 272.9/268.0 W and 89.18/83.48 °C. No sampled thermal slowdown, OOM or kernel error. This screen did not include the full NLL, soak, batch identity or long-context tests.

## What changed in each launch

We served Flash-1214 on GPUs 0 and 1 at 300 W, 262K × 4, chunk 8192, 219/165 experts and no speculation. The order was mmap, packed, direct, stage, then the reverse. Each launch ran [the same client](prefill55f.py) on six repository prompts. Each prompt ran twice from cold, once before a warm edit and once before an evicted edit. Every request flushed the prefix cache. The edits retain the first 75% of the original character budget. The two trials per prompt are repeats, not independent samples.

| Arm | Change relative to mmap |
|---|---|
| mmap | E54: advise every page of both tensors, then gather into newly requested pinned buffers. |
| packed | Put 15 weights in the first 3,840 bytes of each 4 KiB page and their 15 scales in the next 120 bytes. Each lookup needs one page. Keep mmap, advice and both gathers. The two separate files cost **195.32 GiB** and took 189 s to build once on this host. |
| direct | Read the original shards through Linux AIO and `O_DIRECT`. Sort by offset and share requests with the same starting sector, up to 256 reads per batch. Read 512 or 1,024 bytes as needed, including rows that cross a sector. No page-cache reuse. |
| stage | Keep original mmap reads. Rotate two pinned buffers per table and rank. Reserve the lookahead slot across decodes and wait for the prior CUDA event before overwriting either buffer. This reuses host memory across graph breaks. It does not capture disk reads inside a CUDA graph. |

We released both ranks' mappings before evicting **only** the two active files. We checked for zero resident bytes on both before every original and evicted edit. For packed we measured the new files, not the original checkpoint. “Warm” means an edit immediately after the original with no eviction. Direct reads left zero bytes cached even then. Eviction is a proxy for losing cached data under pressure, not a host-wide memory stress test. Partition counters include unrelated reads.

## How to repeat the screen

1. Use recipe `540ee3d` and a detached overlay at `6491d339` with [worker timings](../e54/worker.patch) then the [test-only overlay](storage.patch) (`071012d1f`). The overlay reads its mode once from `python/sglang/build/e55/arm`. Keep that directory private and out of Git. Never apply the marker-based eviction hook to a production server.
2. In the recipe image run [pack-test.py](pack-test.py), then `python3 pack55f.py SNAPSHOT OUTPUT` with the read-only 1214 snapshot and the above build directory as output. Use an empty directory on the same NVMe. Run `g++ -O3 -std=c++17 -fPIC -shared -Wall -Werror direct.cpp -o direct.so` next to [direct-test.py](direct-test.py) on the same filesystem, run that test and copy the library into the build directory. [Source](direct.cpp). The device here accepts 512-byte direct I/O. The test checks valid short reads at EOF and rejects a missing byte.
3. Write one arm name to `arm`. Run [storage-test.py](storage-test.py) with the snapshot as argument in a CPU-only recipe container with this overlay and `SGLANG_DSV41_ENGRAM_FILE_PREFETCH=ahead`. It checks both ranks and tables against independent `pread` calls, including duplicates, the last row, shorter adoption, intervening decode, replacement and fallback. The first packed check refused an unfinished shard. Both files passed after the writer finished.
4. Follow the [eviction procedure](eviction.md#reproduce-the-eviction-boundary) with `ENGRAM_ROW_CACHE_MB=0` throughout. Drop both sets of files before launching. Set `E55_STORAGE` to match `arm` and `OVERLAY_DIR` to the detached checkout. Confirm the four `E55f` startup lines identify the selected mode on both ranks and layers. Use `prefill55f.py` in place of `prefill55e.py`. Preserve the server log and collect the same arena, host, partition, GPU and decode samples. Run [readout55.py](readout55.py) on local logs, then [paired55f.py](paired55f.py) beside the reviewed evidence.
