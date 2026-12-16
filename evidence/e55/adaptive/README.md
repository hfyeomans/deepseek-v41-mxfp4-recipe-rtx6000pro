# E55g: full-queue prefetch saved about 0.13 seconds

**Keep adaptive prefetch off.** With four agents streaming, starting the fifth prompt's first Engram read early cut median paired time to first token (TTFT) by **1.34% and 1.30%**. Both missed the [5% target](../../../plan/EXPERIMENTS.md#adaptive-workload-aware-prefetch). Use packed rows and ordinary next-chunk prefetch for E56. The diagnostic patch stays out of the recipe.

## The reads finished on time, but little time was at stake

Both candidate launches used all 72 first-chunk fetches while ready (18 queued prompts × 2 ranks × 2 tables). Neither used any with a free slot. On queued fresh prompts the slower rank's median cumulative wait for workers fell from 190–200 ms to under 1 ms. That wait was only about 2.5% of TTFT before the change. Warm edits had even less to save, just 23–27 ms. Worker waits are a diagnostic, not a sum of time saved on the critical path.

| Matched change, on vs off | [Off 1](off1/prefill.json) → [On 1](on1/prefill.json) | [Off 2](off2/prefill.json) → [On 2](on2/prefill.json) |
|---|---:|---:|
| TTFT, 0 / 1 / 3 peers | −0.06% / −0.20% / +0.01% | −0.01% / 0.00% / −0.17% |
| TTFT, 4 peers | −125 ms (14/18 faster) | −126 ms (13/18 faster) |
| 4 peers, fresh / warm edit / evicted edit | −129 / +14 / −154 ms | −140 / +24 / −165 ms |
| Submission to first peer finish | +23 ms | +28 ms |
| Submission to scheduler selection | +23 ms | +28 ms |
| Selection to first token | −160 ms | −163 ms |
| Peer wall tok/s, 4 peers | −0.60% | −0.71% |
| Peer p95 / longest gap, 4 peers | +0.59% / −1.86% | +1.06% / −0.12% |

The stage medians do not add. The scheduler selected the queued request about 2.6 seconds after submission. Measuring from selection alone would miss the slightly longer wait. Below are **fresh queued prompts** only, median seconds to first token / effective input tok/s. Each cell covers three repository slices. These numbers include queueing and should not replace the single-request headline.

| Prompt | Off 1 | On 1 | Off 2 | On 2 |
|---|---:|---:|---:|---:|
| 16K | 6.28 / 2,418 | 6.16 / 2,498 | 6.28 / 2,413 | 6.15 / 2,469 |
| 32K | 9.63 / 3,204 | 9.46 / 3,263 | 9.58 / 3,221 | 9.47 / 3,257 |

## A free slot exposed a multi-second pause

With a slot free, the new prompt could start while other agents were generating. With all four slots busy it had to wait. The table pools both arms because both showed the same pattern. For each arrival we measured the p95 and longest gap across the existing streams, then took medians across 36 arrivals per cell.

| Active peers | 16K p95 / longest gap | 32K p95 / longest gap |
|---|---:|---:|
| 1 | 16.5 ms / 1.84 s | 16.5 ms / 5.27 s |
| 3 | 25.3 ms / 1.85 s | 24.2 ms / 5.28 s |
| 4 | 27.1 ms / 87 ms | 26.9 ms / 97 ms |

The worst gap was 5.313 s with three peers. No full-queue gap exceeded 113 ms. SGLang ran with `prefill_decode_interval=0` and mixed chunks off. Consecutive prefill batches could explain these pauses. This trial didn't vary scheduling or test cancellation. E60 will isolate the interval before attributing the stalls to it.

## Controls and limits

All four launches passed the short functional checks. The long prompts, token counts, one-token answers and peer replay digests matched. The largest deviation from the intended peer offset was 0.32 ms. This was a performance screen. We stopped before NLL, stress and soak because neither pair met the TTFT target.

Across the 72 timed long requests per launch, partition reads totaled 134.18–134.19 GiB. Median read rates were 104.7–105.8k IOPS. The workers logged zero major faults. Both snapshots on each launch found all 35,640,000 CPU expert pages resident. The host swapped during the launches but recorded no swap-outs during the prompt matrices and no OOM kills. Minimum sampled free VRAM was 46 / 33 MiB. Peak temperatures were 89.24 / 83.97 °C with zero sampled thermal slowdowns. See [off1](off1/diagnostics.json), [on1](on1/diagnostics.json), [on2](on2/diagnostics.json) and [off2](off2/diagnostics.json) and the adjacent thermal summaries.

## Four launches separated queue time from model work

Each launch served Flash-1214 on GPUs 0 and 1 at 300 W, 262K × 4, 219 GPU / 165 CPU experts per layer, 16 CPU workers, D4 and 8,192-token chunks. Both arms used [packed rows](../repeat/README.md). The candidate hashes the first chunk on arrival only when all four slots are busy. Each rank uses a separate worker with one outstanding admission slot per table. Ordinary demand reads and subsequent chunk prefetch stay on the existing path.

Each launch used six repository slices at two target sizes, four peer counts and three storage states: 72 long requests and 144 peer streams. The client flushed the prefix cache every time. Both packed files had zero resident bytes before starting each fresh or evicted round. **Peers launch first and can warm some pages.** The warm edit kept 75% of the original character budget and ran immediately after the original. The evicted edit repeated the exact edit after releasing both ranks' mappings and evicting only those two files. This simulates losing cached pages, not sustained host memory pressure.

Peers started 50 ms apart and the long request followed the first peer by 1.25 s. The client checked each offset within 30 ms and required every peer to be streaming at submission. Unlike [E55c](../admission.md), peers replayed distinct 128-token code continuations after sampling, before the next step and the client copy. The client compared the returned text to independently decoded IDs. The long prompt generated one token normally. Peer rates here measure controlled load, not natural coding speed or answer quality.

Queue time runs from client submission to the later rank's first scheduler selection. This includes request processing. The first peer to finish on the client provides a second, approximate slot-release time. Neither clock measures the exact instant a KV slot becomes available. Effective prefill is prompt tokens divided by client TTFT, including the wait. Percentages are medians of matched changes. There are two independent launch pairs, not hundreds of independent trials.

## Reproduce the comparison

1. Use recipe `8e15569` for the prompts. Apply [the diagnostic patch](../adaptive-probe.patch) to a detached overlay at `396feb892` (0064), yielding the tree of `fd4c98ed6`. Keep the replay and eviction hooks off production servers. In a fresh CPU-only recipe container with the overlay mounted and `SGLANG_DSV41_ENGRAM_FILE_PREFETCH=ahead`, run [isolation-test.py](../isolation-test.py) with `--adaptive`. The old policy failed at 0/4. The new one skipped 0, 1 and 3, adopted at 4, and left demand unblocked with a stalled speculative worker.
2. Follow [the storage procedure](../storage.md#how-to-repeat-the-screen) for telemetry only. Use the [verified packed cache](../../../docs/CONFIG.md#packed-engram-on-flash-1214) with `ENGRAM_PACKED_DIR` exported on both arms. No marker-based storage selector or direct library. Launch in off1, on1, on2, off2 order with `ENGRAM_ADMISSION_PREFETCH=0/1/1/0` and zero initial residency. Prime and run the short functional checks on each. Set `E55_STORAGE=packed`, `E55_CONTAINER` to the current container ID and `PYTHONPATH=scripts`. Run [prefill55g.py](../prefill55g.py) with `results/e55/adaptive/<label>/prefill.json` as its argument. Check the partition in `prefill55f.py` on another host. Partition reads include concurrent traffic.
3. Run the distinct C1/C2/C4 decode screen (one warmup, three runs, 256 tokens), with [CPU expert residency](../arenas.py) sampled before the prompt matrix and after decode. Save `E55g ` lines to `admission.txt` and `E54 ` lines to `worker.txt`. Use `python3 evidence/e55/readout55.py adaptive/{off1,on1,on2,off2}` on the raw logs. Run `python3 evidence/e55/paired55g.py` to verify the saved matrix and recompute the comparisons.
