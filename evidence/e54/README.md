# E54: prefetch the whole Engram row

With a cold start, fetching both pages reduced time to first token on **all 24 paired fresh prompts**. At 32K the standard fixture gained 29–32% in prefill throughput. Repository text gained 19–22%. Warm repeats and decode showed no consistent speedup. These are two launch pairs with reused prompts, not 24 independent launch trials.

## Qualified TP2 default

Use [patch 0063](../../patches/sglang/0063-Advise-both-pages-of-unaligned-Engram-rows-E54.patch) for the 1214 TP2 recipe. [Qualification](qual/manifest.json) selected the clean candidate `6491d339` by `OVERLAY_DIR`, with no diagnostic patch and no other overrides. That exact commit became the local default overlay. To reproduce the previous default, apply through 0062 only. No image rebuild or weight changes are needed.

| Post-stress measurement | Result |
|---|---:|
| [C1](qual/c1.json) / [C2](qual/c2.json) / [C4](qual/c4.json) wall tok/s | 57.98 / 82.06 / 118.70 |
| Median p95 gap, ms | 18.66 / 27.63 / 38.10 |
| [16K prefill](qual/prefill-16k.json), TTFT | 4,524 tok/s, 3.55 s |
| [32K prefill](qual/prefill-32k.json), TTFT | 4,602 tok/s, 6.95 s |

The [release checks](qual/gates.txt) ran after the four diagnostic launches. This row and [E52](../e52/README.md#launcher-default) started the prefill tests with about 40% of each Engram shard in RAM. C1 was 1.9% lower than E52 and C4 within 0.1%. The paired runs below isolate prefetch; the release rows alone cannot isolate it across maintenance.

- All [four stress requests](qual/stress-kv.json) processed 253,242–253,924 tokens and generated 256 each. Free VRAM fell to 96 / 161 MiB. [Temperatures](qual/thermal-summary.json) peaked at 89.92 / 87.34 °C with no thermal slowdown samples. Keep the cards exclusive.
- [Retrieval](qual/verify.json) found 6/6 facts at 255,388 tokens. All [65,653 scores](qual/corpus/pooled.json) matched exactly. C1–C4 passed the same-prompt threshold, with the same non-identical [C3](qual/same-prompt-c3.json) and [C4](qual/same-prompt-c4.json) prefixes as E52 (257 / 178 characters).
- The [mixed soak](qual/mixed.json) generated 20,480 tokens. All eight [reasoning requests](qual/reasoning.json) finished normally, 21,453 tokens and 6/6 scored checks. [Parallel tools and image input](qual/api.json) passed the E53 checks. The [disconnect](qual/disconnect.json) freed a slot within 0.1 s of socket close.
- The four coding smoke tasks passed at [C1](qual/code-c1/report.json) and [C4](qual/code-c4/report.json). The [paired answers](qual/paired.json) exactly reproduced E53, including the wrong value in context 00. This does not requalify the other context sizes or rerun all 164 coding problems.

## What was missing

Layers 1 and 14 start their weight arrays 664 and 672 bytes into the shard. One of every 16 rows of 256 bytes therefore spans two 4 KiB pages. The old `WILLNEED` hints covered only the first. The eventual gather still read the correct bytes, but a thread could stall waiting for the other page. The 8-byte scale rows are aligned on 1214. The analysis tool also counted just the first page, and assigned the shared weight/scale page to scales even when only the weight touched it.

[Byte enumeration](spans.py) caught four real missing pages, one per rank and layer, and two artificial one-byte crossings. In both the offline estimator and the overlay, the mismatches went from 6 to 0 across 79 cases. All 76 gathered weight/scale pairs matched direct file reads before and after. Test rows individually: an adjacent row in the same batch can hide a missed page. The two launcher source files replayed twice through `engram-working-set.py` touched 637,938 and 637,984 distinct pages (4.87 GiB total, 47,470 tokens).

## Fresh prompts benefit even with the prefix cache flushed

Each entry is the median of three requests within one launch. Columns give **TTFT in seconds / prompt tok/s**. The two medians are independent because prompt length varies. Repository slices contain 15,504–19,492 and 30,523–36,064 tokens. Repeats use the identical slice immediately after the fresh request. All runs flush SGLang's prefix cache before every prefill.

| Prompt | [A1](a1/prefill.json) | [B1](b1/prefill.json) | [B2](b2/prefill.json) | [A2](a2/prefill.json) |
|---|---:|---:|---:|---:|
| Standard 16K | 5.076 / 3,165 | 3.856 / 4,165 | 3.769 / 4,264 | 4.858 / 3,306 |
| Standard 32K | 9.552 / 3,353 | 7.387 / 4,335 | 7.321 / 4,374 | 9.648 / 3,319 |
| Repository 16K | 5.512 / 3,291 | 4.066 / 3,868 | 4.094 / 3,853 | 5.322 / 3,387 |
| Repository 32K | 10.020 / 3,425 | 8.215 / 4,071 | 8.187 / 4,144 | 9.669 / 3,385 |
| Repeat 16K | 3.525 / 4,458 | 3.531 / 4,454 | 3.522 / 4,452 | 3.561 / 4,456 |
| Repeat 32K | 8.044 / 4,264 | 8.034 / 4,245 | 8.041 / 4,247 | 8.044 / 4,250 |

Worker major faults summed across the 12 fresh requests fell from [458,336](a1/diagnostics.json) and [457,659](a2/diagnostics.json) to zero in [B1](b1/diagnostics.json) and [B2](b2/diagnostics.json). Zero means the fetch threads did not fault in missing pages synchronously. The drive still performed reads. For fresh repository 32K, rank 1's median cumulative join time fell from 2.12 / 2.39 s to 0.45 / 0.40 s. This includes checking the pending rows and waiting for the worker. The ranks overlap, so do not add their waits or subtract them directly from TTFT.

## Decode and headroom

Each throughput cell is **wall / aggregate decode tok/s**. Gaps are median per-run p95 stream gaps in ms for C1 / C2 / C4. Power and temperature are sampled peaks on cards 0 / 1, temperature during busy samples. No thermal slowdown samples, kernel errors or OOMs. Both candidates used higher busy power during the combined workload. This does not establish an energy saving.

| Run | C1 | C2 | C4 | Gaps | Free MiB floor | W | °C |
|---|---:|---:|---:|---:|---:|---:|---:|
| [A1](a1/decode.json) | 58.11 / 64.33 | 92.16 / 102.48 | 115.49 / 125.44 | 16.39 / 21.59 / 38.48 | 190 / 177 | 264 / 264 | 85.0 / 79.4 |
| [B1](b1/decode.json) | 58.15 / 64.36 | 91.95 / 101.36 | 119.29 / 129.98 | 16.39 / 21.92 / 37.47 | 192 / 177 | 268 / 266 | 87.3 / 81.4 |
| [B2](b2/decode.json) | 57.54 / 63.68 | 90.57 / 100.75 | 113.23 / 122.75 | 16.55 / 22.28 / 39.79 | 190 / 177 | 268 / 265 | 87.8 / 81.5 |
| [A2](a2/decode.json) | 58.51 / 64.82 | 90.79 / 100.42 | 113.86 / 123.48 | 16.41 / 22.85 / 40.21 | 190 / 177 | 267 / 264 | 87.0 / 79.9 |

## Reproduction

Use recipe `75f7dcd` for the text slices. Start from overlay `ffd2f9de`. A uses [worker diagnostics](worker.patch) only. B applies [full spans](full-spans.patch) before the same diagnostics. Point `OVERLAY_DIR` at the desired clean checkout. Before **each** launch drop only the two Engram shards with `scripts/drop-engram-cache.py SNAPSHOT`. Both started at zero resident bytes on all four launches. Launch the 1214 default, run `wait-ready.py` and `verify.py --skip-needle --context 262144`, then `PYTHONPATH=scripts python3 evidence/e54/prefill.py OUT/prefill.json` and `scripts/bench-decode.py --url http://127.0.0.1:8000 --concurrency 1,2,4 --runs 3 --warmup 1 --output OUT/decode.json`. The latter uses 256 output tokens, unlike the 512-token release run. Initial priming and earlier requests warm some pages. Compare corresponding requests, not these medians against the post-stress release headline.

`diagnostics.json` groups E54 worker lines by client start/end nanoseconds, sums `RUSAGE_THREAD` major faults and sums join microseconds per rank. Count only fetches over 256 rows. All observed joins covered the prompt rows on each rank and shard, and the one-token outputs matched across launches. Host swap counters include startup. From first measured prefill to teardown, A1/A2 wrote 5/0 swap pages and B1/B2 wrote 0/0. Raw host traces and container logs stay local.
