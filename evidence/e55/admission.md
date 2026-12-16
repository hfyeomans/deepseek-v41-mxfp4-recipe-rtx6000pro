# E55c: early reads helped only behind a full queue

**Keep admission prefetch off.** Starting the first chunk's Engram reads early cut median paired time to first token (TTFT) by 3.95% and 2.07% when all four slots were busy. That misses the 5% target. All 12 idle requests slowed down, by 4.12% and 5.27% at the paired medians. Keep [E54](../e54/README.md) for both workloads. Its existing prefetch of subsequent chunks stays on.

## The earlier test missed two conditions

The [October trial](../t349/README.md) sent the long prompt during one decode. With four slots that does not establish a queue. The [E53 fixture](../e53/README.md) exercised the old hook with a prepared token list and an unwrapped model. On 1214 the hasher lives on `model.model` and **both ranks saw empty fill lists on every measured arrival**. The original request already contains the tokens. The historical timing cannot establish adoption.

The [CPU test](admission-test.py) used an actual request, a stand-in hasher and byte-checked gathers. On the initial port (`842482410`) only the prepared, unwrapped case worked. Reading the backbone and falling back to the original tokens fixed all four cases (`fd3ec8f23`). That version still queued demand behind speculative reads. In the [isolation test](isolation-test.py) a stalled speculative fetch kept an unrelated demand read waiting past the one-second limit. A separate worker per rank, with one outstanding admission slot per table, let demand and the later arrival return while the first read remained stalled. We screened this version instead. It skips prompts shorter than one chunk.

## A ready first chunk saved a quarter second after a slot opened

O disables the hook. P enables it. Each launch used the same instrumented overlay, core settings and zero initial Engram residency. Each row shows median seconds to first token / effective prompt tok/s for three disjoint repository slices per launch. The 16K and 32K targets yielded 14,696–18,877 and 28,330–34,980 actual tokens. **Queued times include waiting behind four decodes.** The median rate and median latency can come from different prompts. Compare the same row across arms, not idle against queued text.

| Request | [O1](o1/prefill.json) | [P1](p1/prefill.json) | [P2](p2/prefill.json) | [O2](o2/prefill.json) |
|---|---:|---:|---:|---:|
| Idle 16K | 3.804 / 4,134 | 4.183 / 3,838 | 4.072 / 3,826 | 3.721 / 4,133 |
| Idle 32K | 7.203 / 4,218 | 7.476 / 4,052 | 7.552 / 4,056 | 7.202 / 4,231 |
| Queued 16K | 8.200 / 2,077 | 8.335 / 2,198 | 7.951 / 2,033 | 8.176 / 2,060 |
| Queued 32K | 12.080 / 2,728 | 11.536 / 2,681 | 11.315 / 2,830 | 12.041 / 2,798 |

Both ranks reported four active requests for every queued submission and zero for every idle one. P reused the first 8,192 tokens' rows on both ranks and both tables on every long request. At adoption, **48/48 queued fetches were complete, versus 0/48 idle**. O adopted none. With an idle server, two workers can issue reads for different chunks together. The much higher join times are consistent with contention, but this test did not isolate its cause.

Measured from the first peer finishing on the client, the long request reached its first token sooner in 12/12 queued pairs (median savings 251 and 250 ms). This is a proxy for slot release. From submission, only 4/6 and 5/6 improved. All long prompt hashes, token counts and one-token replies matched. All four peer outputs matched by digest in only 3/6 and 5/6 pairs. Even O1 produced different text for the same short fixture across rounds. The peers did different work despite fixed lengths. Do not claim output equivalence or attribute all queue variation to prefetch. No same-prompt qualification, NLL or soak on this candidate.

## The four running agents saw similar median gaps

Peer wall throughput includes their own prefill. Gap columns give the median of six pooled per-round p95s and the single longest gap. The last columns cover the long requests, including concurrent traffic on the checkpoint partition. Join p99 pools both ranks and tables. No timed worker major faults. All 35,640,000 CPU expert pages were resident at both endpoints.

| Launch | Peer wall tok/s | Peer p95 / max ms | Join p99 ms | Read GiB / median IOPS | Swap pages in / out |
|---|---:|---:|---:|---:|---:|
| [O1](o1/diagnostics.json) | 101.92 | 38.72 / 126.94 | 258 | 32.46 / 99,103 | 938 / 0 |
| [P1](p1/diagnostics.json) | 102.71 | 38.98 / 136.90 | 429 | 32.45 / 93,622 | 230 / 0 |
| [P2](p2/diagnostics.json) | 101.98 | 39.15 / 124.77 | 410 | 32.46 / 93,501 | 270 / 0 |
| [O2](o2/diagnostics.json) | 102.16 | 39.39 / 178.14 | 283 | 32.48 / 99,189 | 97 / 0 |

The separate short decode screen reports wall / summed stream tok/s, median p95 gaps in ms, sampled free-memory floors and power and temperature peaks. No OOM, kernel error or sampled thermal slowdown.

| Launch | C1 | C2 | C4 | Gaps C1/C2/C4 | MiB free | W | °C |
|---|---:|---:|---:|---:|---:|---:|---:|
| [O1](o1/decode.json) | 58.50 / 64.86 | 91.96 / 101.40 | 118.05 / 128.46 | 16.27 / 23.02 / 39.38 | 204 / 209 | 265 / 261 | 83.8 / 77.7 |
| [P1](p1/decode.json) | 58.40 / 64.71 | 91.79 / 101.88 | 115.58 / 125.60 | 16.42 / 21.94 / 39.34 | 232 / 209 | 261 / 259 | 84.1 / 78.3 |
| [P2](p2/decode.json) | 57.74 / 63.92 | 91.80 / 103.05 | 116.46 / 126.68 | 16.64 / 21.76 / 39.47 | 234 / 209 | 264 / 259 | 84.1 / 78.1 |
| [O2](o2/decode.json) | 58.39 / 64.68 | 92.19 / 101.94 | 117.31 / 127.60 | 16.36 / 22.17 / 39.23 | 162 / 209 | 262 / 260 | 83.9 / 78.8 |

## Reproduction and next decision

Apply [early.patch](early.patch) then [admit-worker.patch](admit-worker.patch) to 0063 (`45f7e0d76` then `46d41fd86`). Run `isolation-test.py` in a fresh CPU-only recipe container with that overlay and `SGLANG_DSV41_ENGRAM_FILE_PREFETCH=ahead`. Follow the [cache procedure](README.md#reproduce-the-cache-screen) without either cache patch or cache override. Use recipe `a3d2356` for the text, `ENGRAM_ADMISSION_PREFETCH` 0/1/1/0 and [prefill55c.py](prefill55c.py). The queued probe sends four distinct forced 128-token decodes, then the long request 1.25 s later. Capture `E55c ` lines in `admission.txt` instead of capacity logs. Run `readout55.py o1 p1 p2 o2` on the raw logs and [paired55c.py](paired55c.py) on the saved JSON.

[E55g](../../plan/EXPERIMENTS.md#dual-profile-experiments) is required after the storage comparison and before routing. Start with **full-queue-only** prefetch, hold peer work fixed with replay and confirm output identity before any promotion. Skipping idle requests alone cannot improve the queued results measured here.
