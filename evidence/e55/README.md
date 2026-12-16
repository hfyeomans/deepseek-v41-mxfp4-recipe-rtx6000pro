# E55: what should stay in host RAM?

**Keep [E54](../e54/README.md) as the TP2 default.** Locking Engram scales saved about half a second on the first measured 16K prompt in both launch pairs. The benefit faded as the control warmed up. Fresh repository 32K prefill changed by +4.5% and −1.5%. That does not justify reserving 5.72 GiB on every launch. These runs did not qualify a new default.

The [8 GiB cache](#the-8-gib-cache-slowed-fresh-prompts) slowed 23/24 fresh prompts. [Early reads at admission](admission.md) saved about 250 ms after a slot opened, but lost time on all 12 idle requests.

[Releasing ordinary shards during startup](restart.md) left just 0.020% of the seeded Engram pages resident at readiness, exactly the same as the control.

[Verified eviction](eviction.md) revealed a narrower win: the row cache saved 11–13% on edits after eviction, but only 3% including the original prompt. Keep it off.

[Packing each weight with its scales](storage.md) cut cold TTFT by 9% and beat mmap on every warm edit. It needs 195.32 GiB of extra disk. Qualify it before the adaptive prefetch trial.

## Resident scales helped most just after startup

Four independent launches used 1214, 262K × 4, GPU 0 and 1 at 300 W, chunk 8192, 219 GPU experts per layer, no speculation. B is E54 with worker timings. S requests `mlock` on each rank's share of both scale arrays before disabling readahead, then issues page hints only for weights. This measures the combination, not the effect of locking alone. Both arms start with zero Engram pages resident. Readiness includes a 9,205-token priming request before the measured prompts.

Cells show **seconds to first token / prompt tok/s**. Except for the first row, each is a pair of independent medians over three prompts. Repository lengths vary. The repeat uses the same text after flushing SGLang's prefix cache. All 18 prompt hashes, lengths and one-token outputs matched across launches.

| Prompt | [B1](b1/prefill.json) | [S1](s1/prefill.json) | [S2](s2/prefill.json) | [B2](b2/prefill.json) |
|---|---:|---:|---:|---:|
| First standard, 15,978 tokens | 4.288 / 3,726 | 3.745 / 4,267 | 3.730 / 4,284 | 4.236 / 3,772 |
| Standard 16K | 3.960 / 4,057 | 3.613 / 4,446 | 3.730 / 4,284 | 3.884 / 4,136 |
| Standard 32K | 7.624 / 4,201 | 6.995 / 4,577 | 7.067 / 4,529 | 7.269 / 4,393 |
| Repository 16K | 4.252 / 3,819 | 3.650 / 4,278 | 3.651 / 4,240 | 4.052 / 3,861 |
| Repository 32K | 8.904 / 4,015 | 8.508 / 4,194 | 8.467 / 4,041 | 8.568 / 4,104 |
| Repeat 16K | 3.570 / 4,441 | 3.469 / 4,530 | 3.501 / 4,523 | 3.533 / 4,471 |
| Repeat 32K | 8.509 / 4,224 | 8.333 / 4,278 | 8.327 / 4,254 | 8.394 / 4,253 |

S won 12/12 fresh prompts in pair 1 and 9/12 in pair 2. Median paired throughput gains were 8.1% and 3.6%. These are two pairs, not 24 independent replications. B1 saw 696 ms of full host memory stalls during prefill versus 2–3 ms on the other launches. B2 is the cleaner comparison. Don't credit the B1 decode dip to the overlay.

## Reads shifted from requests to startup

| Launch | Ready + prime, s | Startup / prefill GiB read | Fresh read IOPS | p99 join, ms | Worker major faults | Swap pages in / out during prefill |
|---|---:|---:|---:|---:|---:|---:|
| [B1](b1/diagnostics.json) | 191.0 | 286.05 / 34.14 | 113,154 | 376 | 1 | 31 / 16 |
| [S1](s1/diagnostics.json) | 191.2 | 291.09 / 29.73 | 116,863 | 226 | 502 | 134 / 0 |
| [S2](s2/diagnostics.json) | 201.2 | 291.62 / 29.75 | 115,877 | 260 | 1,238 | 443 / 0 |
| [B2](b2/diagnostics.json) | 210.7 | 285.32 / 34.14 | 117,597 | 333 | 0 | 54 / 0 |

Read counters cover the checkpoint partition, including unrelated reads. IOPS is the median rate over fresh requests. Prefill bytes and worker faults include repeats. The p99 covers 156 timed joins per launch on fresh requests, both ranks and both tables, excluding fetches of 256 rows or fewer. Waits fell even though faults rose. The counters cannot attribute those faults to a particular tensor.

All four lock calls succeeded on each S launch. During S2 host `Mlocked` fell from about 6,002,324 KiB after loading the scales to 5,139,624 KiB during prefill. Host totals cannot establish which pages remained locked. Before considering a default, check per-mapping residency under sustained cache pressure and rule out displacement of CPU experts. No dedicated pressure run, full NLL or soak in this screen.

## Decode did not show a repeatable gain

Cells are wall / summed stream tok/s. Gaps are median per-run p95 in ms. Card pairs give sampled minima for free memory and peaks for watts and busy temperature. No sampled thermal slowdown, OOM or kernel error.

| Launch | C1 | C2 | C4 | Gaps C1/C2/C4 | MiB free | W | °C |
|---|---:|---:|---:|---:|---:|---:|---:|
| [B1](b1/decode.json) | 56.16 / 62.86 | 93.67 / 103.49 | 102.60 / 111.62 | 16.96 / 21.85 / 43.15 | 146 / 97 | 268 / 263 | 86.3 / 79.6 |
| [S1](s1/decode.json) | 58.24 / 64.48 | 92.98 / 102.83 | 117.96 / 128.52 | 16.36 / 21.98 / 38.89 | 142 / 97 | 266 / 263 | 86.7 / 80.2 |
| [S2](s2/decode.json) | 58.01 / 64.20 | 92.33 / 102.15 | 116.46 / 126.57 | 16.48 / 22.22 / 39.81 | 146 / 97 | 267 / 265 | 86.6 / 80.4 |
| [B2](b2/decode.json) | 59.28 / 65.78 | 91.74 / 101.39 | 116.18 / 126.24 | 16.07 / 22.08 / 39.42 | 146 / 97 | 266 / 263 | 86.1 / 79.9 |

## Reproduce the scale screen

Use the text files at recipe `e1975c7`. Apply [worker diagnostics](../e54/worker.patch) on overlay 0063 for B (`a7406288`), then [resident.patch](resident.patch) for S (`fea88e6b`). Follow [E54's procedure](../e54/README.md#reproduction) in B1, S1, S2, B2 order, substituting [prefill55.py](prefill55.py) with the checkpoint partition's `stat` path. Collect the partition counters and epoch seconds before launching and after priming. [readout55.py](readout55.py) describes the raw log inputs and aggregation. Raw machine logs stay local. [scale-test.py](scale-test.py) takes the snapshot directory in the CPU-only recipe image with `--ulimit memlock=-1` and ahead prefetch. It checked 6,144,217,088 page-rounded bytes locked and 72 exact groups, including empty, crossing and repeated rows.

## The 8 GiB cache slowed fresh prompts

**Leave the row cache off.** It lost on 11/12 and 12/12 fresh prompts, with median paired throughput changes of −4.3% and −4.4%. Exact repeats gained 0.8% and 1.1%. Edits sharing 75% of the source characters gained 0.6% in each pair. The extra copies and indexing bought almost no reduction in partition reads. Two independent pairs establish the direction here, not a general penalty for caching.

The [old experiment](../t348/README.md) set the knob to 8192 MiB. Each TP process split that across two tables, rounded capacity **up** to a power of two, then added tags. Four allocations of 16,777,216 rows × 272 bytes amount to 17 GiB of tensor capacity, not a measured resident set. Don't use that result as an 8 GiB comparison.

The [independent cache candidate](cache.patch) applies to 0063 without worker diagnostics or scale locks. It divides the budget across tables and ranks, counts tags and resolves duplicate destination slots once for all three tensors. The [CPU test](cache-test.py) in the recipe image measured 2,228,224 bytes for a 1 MiB budget before the fix and 1,047,744 after. Mixed hits, collisions and refills matched the mapped rows byte for byte. Both live cache launches allocated four tables of 7,895,160 slots each.

Z disables the cache. C sets 8192 MiB. Cells are median seconds to first token / effective prompt tok/s over three requests. All 24 prompt hashes, lengths and first token texts matched across launches. This checks the screen, not full output equivalence. The script corpus differs from the scale trial. Compare only within this table.

| Prompt | [Z1](z1/prefill.json) | [C1](c1/prefill.json) | [C2](c2/prefill.json) | [Z2](z2/prefill.json) |
|---|---:|---:|---:|---:|
| Standard 16K | 3.801 / 4,226 | 3.961 / 4,055 | 4.089 / 3,928 | 3.860 / 4,161 |
| Standard 32K | 7.227 / 4,419 | 7.722 / 4,147 | 7.765 / 4,124 | 7.374 / 4,343 |
| Repository 16K | 3.608 / 4,158 | 3.697 / 3,992 | 3.769 / 3,871 | 3.596 / 4,130 |
| Repository 32K | 7.036 / 4,465 | 7.257 / 4,319 | 7.278 / 4,329 | 7.020 / 4,459 |
| Repeat 16K | 3.444 / 4,544 | 3.414 / 4,584 | 3.407 / 4,593 | 3.456 / 4,528 |
| Repeat 32K | 6.901 / 4,521 | 6.855 / 4,551 | 6.845 / 4,558 | 6.887 / 4,531 |
| Edit 16K | 3.455 / 4,511 | 3.434 / 4,539 | 3.433 / 4,540 | 3.455 / 4,511 |
| Edit 32K | 6.884 / 4,535 | 6.854 / 4,555 | 6.854 / 4,554 | 6.893 / 4,529 |

| Launch | Ready + prime, s | Startup / prefill GiB read | Fresh read IOPS | p99 join, ms | Prefill swap pages in / out |
|---|---:|---:|---:|---:|---:|
| [Z1](z1/diagnostics.json) | 192.3 | 286.01 / 33.54 | 112,743 | 283 | 3,051 / 0 |
| [C1](c1/diagnostics.json) | 201.0 | 285.77 / 33.52 | 107,404 | 368 | 9,279 / 0 |
| [C2](c2/diagnostics.json) | 210.9 | 286.85 / 33.52 | 105,545 | 373 | 101 / 0 |
| [Z2](z2/diagnostics.json) | 201.4 | 286.55 / 33.52 | 111,283 | 314 | 17 / 0 |

The cache reported 63.8% / 69.2% hits on fresh repository 16K / 32K and 99.5% / 99.0% on repeats. These are submitted Engram rows in timed fetches, including the other rank's indices masked to row zero. They are neither useful-row nor MoE expert hit rates. The control also read nearly nothing on repeats. Worker major faults were zero across all four runs.

**The edit test stayed warm.** Targeted `POSIX_FADV_DONTNEED` left 33.78 GiB resident from 33.78–33.79 GiB. All 35,640,000 CPU expert pages in 40 arenas were resident before and after each workload. Those snapshots do not rule out transient eviction. To test pressure, release only the two Engram mappings on both ranks, verify eviction with `fincore`, then replay edits. Never flush the host.

Decode cells are wall / summed stream tok/s. The gaps and card columns use the same definitions as the scale screen. No sampled thermal slowdown, kernel errors or OOM.

| Launch | C1 | C2 | C4 | Gaps C1/C2/C4 | MiB free | W | °C |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Z1](z1/decode.json) | 57.94 / 64.16 | 92.67 / 102.55 | 118.02 / 128.39 | 16.39 / 22.09 / 39.18 | 232 / 77 | 263 / 262 | 85.6 / 80.2 |
| [C1](c1/decode.json) | 57.97 / 64.17 | 92.98 / 102.65 | 117.22 / 127.36 | 16.51 / 21.85 / 38.21 | 230 / 77 | 265 / 265 | 87.2 / 80.9 |
| [C2](c2/decode.json) | 58.10 / 64.34 | 91.92 / 101.37 | 117.45 / 127.75 | 16.42 / 22.30 / 39.29 | 230 / 77 | 268 / 264 | 87.1 / 80.7 |
| [Z2](z2/decode.json) | 58.11 / 64.40 | 90.93 / 102.07 | 115.35 / 125.30 | 16.33 / 21.64 / 40.10 | 230 / 77 | 269 / 265 | 87.5 / 80.8 |

### Reproduce the cache screen

Use recipe `7148767` for the prompts. Apply [cache.patch](cache.patch) then [cache-worker.patch](cache-worker.patch) to overlay 0063 (`bddf72a46` with probes). Follow the scale procedure above in Z1, C1, C2, Z2 order with `ENGRAM_ROW_CACHE_MB=0` or `8192`. Set `SNAPSHOT_DIR` to the 1214 snapshot and run [prefill55b.py](prefill55b.py) with `PYTHONPATH=scripts` and the output path. Run [arenas.py](arenas.py) via `docker exec -i dsv41-kt python3 -` before prefill and after decode, appending to `arenas.jsonl`. Extract `E55b layer=` lines to `capacity.txt` and `E54 ` lines to `worker.txt`. Run `python3 evidence/e55/readout55.py z1 c1 c2 z2` on the local logs.
