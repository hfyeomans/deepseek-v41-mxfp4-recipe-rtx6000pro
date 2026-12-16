# E55: what should stay in host RAM?

**Keep [E54](../e54/README.md) as the TP2 default.** Locking Engram scales saved about half a second on the first measured 16K prompt in both launch pairs. The benefit faded as the control warmed up. Fresh repository 32K prefill changed by +4.5% and −1.5%. That does not justify reserving 5.72 GiB on every launch. These runs did not qualify a new default.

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

## Next: a real 8 GiB row cache

The [old experiment](../t348/README.md) set the knob to 8192 MiB. Each TP process split that across two tables, rounded capacity **up** to a power of two, then added tags. Four allocations of 16,777,216 rows × 272 bytes amount to 17 GiB of tensor capacity, not a measured resident set. Don't use that result as an 8 GiB comparison.

The [independent cache candidate](cache.patch) applies to 0063 without worker diagnostics or scale locks. It divides the budget across tables and ranks, counts tags and resolves duplicate destination slots once for all three tensors. The [CPU test](cache-test.py) in the recipe image measured 2,228,224 bytes for a 1 MiB budget before the fix and 1,047,744 after. Mixed hits, collisions and refills matched the mapped rows byte for byte. This is preflight only. Compare 0/8192 MiB on identical launches before deciding whether to use it.
