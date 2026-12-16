# E55e: the row cache helped edits after eviction but cost more on fresh prompts

**Leave the 8 GiB row cache off.** It cut time to first token (TTFT) on all 12 edits after Linux lost its cached Engram pages. It also slowed all 24 original requests. Charging both requests to the same task leaves less than a 5% saving even when we deliberately evict the files between them. This tests a specific consequence of memory pressure. It does not establish how often eviction happens in normal use.

| Median paired TTFT change with the cache | M1b → R1 | M2 → R2 |
|---|---:|---:|
| Original prompt, both caches cold | +6.14% | +6.03% |
| Edit, Linux cache warm | −0.86% | −1.17% |
| Original + warm edit | +2.48% | +2.75% |
| Edit, Linux cache evicted | −12.75% | −11.17% |
| Original + evicted edit | −2.94% | −3.38% |

[Recalculate from the committed runs](paired55e.py). Each pair compares matching prompts, then takes the median of the percentage changes. A task sums the two client TTFTs before taking the ratio, excluding test setup. The same six code edits appear in both conditions. Each starts from its own fresh copy of the original. Only two independent launch pairs.

## Measured prefill

M uses mmap alone. R adds the application cache. Cells show median seconds to first token / effective prompt tok/s over three scripts per size, with two original requests per script. Each edit kept the first 75% of the original character budget. We flushed the prefix cache before every request. Prompt hashes, actual token counts and one-token replies matched across launches and between the two edit conditions.

| Request | [M1b](m1b/prefill.json) | [R1](r1/prefill.json) | [R2](r2/prefill.json) | [M2](m2/prefill.json) |
|---|---:|---:|---:|---:|
| Original 16K | 3.960 / 3,886 | 4.296 / 3,623 | 4.333 / 3,573 | 4.012 / 3,831 |
| Warm edit 16K | 3.443 / 4,526 | 3.408 / 4,573 | 3.406 / 4,576 | 3.448 / 4,521 |
| Evicted edit 16K | 4.004 / 3,893 | 3.429 / 4,546 | 3.428 / 4,546 | 3.979 / 3,910 |
| Original 32K | 7.656 / 4,096 | 8.022 / 3,871 | 8.085 / 3,884 | 7.534 / 4,102 |
| Warm edit 32K | 6.893 / 4,529 | 6.855 / 4,555 | 6.851 / 4,557 | 6.892 / 4,530 |
| Evicted edit 32K | 7.677 / 4,114 | 6.864 / 4,549 | 6.865 / 4,548 | 7.569 / 4,111 |

## The same hit rate bought different amounts of time

R reported 90.0% / 91.4% hits at 16K / 32K for **both** warm and evicted edits. Those counts include masked row zero on the other rank. The partition already read only 0.90 GiB per warm edit at the median, with or without R. After eviction the median went from 4.61 to 1.17 GiB. Prefetch timing and row retention are separate decisions. Keep the row cache fixed off when testing [adaptive workload-aware prefetch](../../README.md#adaptive-workload-aware-prefetch).

| Launch | Evicted edit read IOPS | p99 worker join, ms (original / warm / evicted) | Prefill GiB read | Prefill swap pages in / out |
|---|---:|---:|---:|---:|
| [M1b](m1b/diagnostics.json) | 211,679 | 384 / 72 / 377 | 89.60 | 344 / 0 |
| [R1](r1/diagnostics.json) | 62,246 | 446 / 25 / 39 | 69.05 | 374 / 0 |
| [R2](r2/diagnostics.json) | 62,178 | 441 / 26 / 41 | 69.05 | 176 / 0 |
| [M2](m2/diagnostics.json) | 213,786 | 401 / 70 / 357 | 89.62 | 2,042 / 0 |

Partition counters include other reads. IOPS is the median of per-request rates. Both ranks recorded zero major faults in timed fetches. Each launch had all 35,640,000 CPU expert pages resident at both endpoints. These samples cannot rule out transient displacement. M2 had 36,330 host swap-outs over the whole launch, none during the measured prefill interval.

## Decode and health

Cells show wall / summed stream tok/s over three 256-token trials. Gaps are median p95 in ms. All four passed the short functional checks. GPU 0/1 sampled free memory minima were 172/217 MiB, peaks 269.9/262.4 W and 86.7/80.3 °C. No sampled thermal slowdown, kernel error or OOM. No full qualification or promotion.

| Launch | C1 | C2 | C4 | Gaps C1/C2/C4 |
|---|---:|---:|---:|---:|
| [M1b](m1b/decode.json) | 58.48 / 64.81 | 92.77 / 103.23 | 116.17 / 126.72 | 16.36 / 21.87 / 38.86 |
| [R1](r1/decode.json) | 57.57 / 63.64 | 91.68 / 101.08 | 117.65 / 127.92 | 16.54 / 22.48 / 40.27 |
| [R2](r2/decode.json) | 58.05 / 64.28 | 92.13 / 101.65 | 116.86 / 127.12 | 16.30 / 22.43 / 39.55 |
| [M2](m2/decode.json) | 58.35 / 64.64 | 93.23 / 102.99 | 117.28 / 127.58 | 16.27 / 22.04 / 39.09 |

## Reproduce the eviction boundary

1. Use recipe `e5d6404` and the [E55b cache procedure](README.md#reproduce-the-cache-screen) with [evict.patch](evict.patch) added to `bddf72a46` for both arms (`d3ac9e37b`). The [CPU test](evict-test.py) exercises the scheduler on two mappings per file. Releasing just one left all 128 pages per file. Releasing both and advising eviction left zero while the unrelated file kept all 128.
2. Run M1b, R1, R2, M2 at 0, 8192, 8192, 0 MiB on 1214 TP2, 262K × 4, 300 W/card. Use [prefill55e.py](prefill55e.py) with `E55_CONTAINER` set to the launched container ID. The idle scheduler releases only its Engram mappings when the test marker is present. Reset also clears application tags before each original. Eviction retains the tags before an edit. The host then requests eviction of the two files and checks both with `fincore`. Never drop the host cache.
3. Keep `server.log` and run `python3 evidence/e55/readout55.py m1b r1 r2 m2` on local logs. Each launch verified 72 releases (18 boundaries × two ranks × two tables). All 72 cold boundaries across the four launches showed zero bytes on both files before timing. Run `python3 evidence/e55/paired55e.py` for the paired changes.

Excluded pilot M1 stopped before request 19: one 4 KiB page per file remained despite a displayed 0.00% residency. A second targeted eviction cleared them. The client now records up to three attempts and refuses any nonzero remainder. All four complete launches needed just one attempt per boundary.
