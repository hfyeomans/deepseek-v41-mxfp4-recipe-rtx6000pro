# E55d: releasing shards during load did not keep Engram warm

**Keep cleanup at readiness.** Before each of four TP2 launches we put the same 9,351,637 prompt pages (35.67 GiB) into the Linux file cache. At readiness every launch had exactly **1,856 of those pages** resident (0.020%). The new loader added 54 and 21 seconds to readiness in the two pairs. Median paired fresh throughput changed by −0.21% and +0.11%.

W uses [E54](../e54/README.md) with worker timing. D also asks Linux to release each ordinary shard as the buffered iterator finishes yielding it. The blanket loader switch would include the two Engram shards. Instead, D skips any shard with Engram embedding weights or scales. Both ranks called the helper for shards 1–46 only, 92 calls per D launch. These are requests to Linux, not proof of eviction.

| Launch | Ready / primed, s | Ordinary GiB at cleanup | Startup / prefill GiB read | First 16K, s / tok/s | First 32K, s / tok/s |
|---|---:|---:|---:|---:|---:|
| [W1](w1/diagnostics.json) | 190.7 / 199.0 | 83.2 | 286.56 / 34.17 | 4.257 / 3,754 | 7.708 / 4,152 |
| [D1](d1/diagnostics.json) | 244.3 / 252.5 | 81.2 | 287.92 / 34.13 | 4.287 / 3,727 | 7.685 / 4,165 |
| [D2](d2/diagnostics.json) | 220.6 / 229.3 | 83.5 | 289.54 / 34.14 | 4.215 / 3,791 | 7.686 / 4,164 |
| [W2](w2/diagnostics.json) | 199.3 / 207.7 | 82.4 | 287.87 / 34.16 | 4.321 / 3,697 | 7.722 / 4,145 |

The first standard prompts used 15,978 and 32,004 tokens. The 32K request followed the 16K group. Startup includes the prime for partition reads, excludes seeding and uses a two-second readiness poll. A CPU-only fixture ran around the second pair's launch boundaries, overlapping W2's first seven seconds. Treat startup deltas as observations. All advice finished before KT released its weight mappings. We did not trace which component subsequently read or displaced a page.

The readiness probe itself generates a reply. A matching page might have been reloaded, so 0.020% is an **upper bound** on uninterrupted survival. After the 9,205-token prime, coverage reached 4.164%, then 99.989% after the workload. The seed did predict demand. Measuring only at the end would have missed the loss during startup.

## No repeatable served advantage

Repository cells are independent medians of three fresh requests, client seconds to first token / effective tok/s. Decode cells show wall / summed stream tok/s, then median p95 gap in ms. D won 5/12 and 7/12 fresh comparisons. Prompt hashes, token counts and first token text matched on all 18 requests across launches.

| Launch | Repository 16K | Repository 32K | C1 | C2 | C4 |
|---|---:|---:|---:|---:|---:|
| [W1](w1/prefill.json) | 4.045 / 3,880 | 8.518 / 4,117 | 58.44 / 64.74, 16.45 | 91.25 / 100.88, 22.41 | 117.39 / 127.67, 37.59 |
| [D1](d1/prefill.json) | 4.016 / 3,872 | 8.537 / 4,056 | 57.73 / 63.86, 16.60 | 90.95 / 100.17, 22.88 | 117.28 / 127.54, 38.73 |
| [D2](d2/prefill.json) | 4.062 / 3,873 | 8.545 / 4,041 | 57.55 / 63.66, 16.77 | 91.20 / 100.49, 22.32 | 116.63 / 126.93, 38.63 |
| [W2](w2/prefill.json) | 4.071 / 3,879 | 8.531 / 4,123 | 58.76 / 65.13, 16.32 | 92.71 / 102.32, 22.01 | 115.58 / 125.56, 39.31 |

All four passed alias, context, arithmetic, thinking and tool checks. Both endpoint samples found all 35,640,000 CPU expert pages. Free VRAM minima were 194/155 MiB on GPUs 0/1. Across launches, sampled peaks were 267.4/270.1 W and 86.0/80.2 °C. No sampled thermal slowdown, OOM or kernel error. This was a screen, not a new qualification.

## Reproduction

1. Use recipe `2b9b137`, 1214, 262K × 4, GPUs 0,1 at 300 W. Apply [worker timing](../e54/worker.patch) on overlay 0063 for W (`a74062888`), then [shard.patch](shard.patch) for D (`48f095d78`). [shard-test.py](shard-test.py) checks the iterator with ordinary, mixed and scale-only files in the CPU-only recipe container.
2. Run [seed55d.py](seed55d.py) there with `PYTHONPATH=scripts`, snapshot path as argument and an empty output directory at `/out`. It hashes prompt bodies without the chat wrapper. Keep both mask files locally. Before each launch, clear only the checkpoint files using `scripts/drop-engram-cache.py` and `drop_stale_shard_cache` from `scripts/wait-ready.py`. Run [warm55d.py](warm55d.py) on the host with snapshot, mask directory and `seed`. Append each measurement to `pages.jsonl`.
3. Follow the [scale procedure](README.md#reproduce-the-scale-screen) in W1, D1, D2, W2 order. Use `wait-ready.py --interval 2 --no-prime` with normal cleanup, save `wait.txt` and epoch seconds in `seen.time`. Measure `ready`, call the standard 8192-chunk prime, measure `prime`, verify and run [prefill55.py](prefill55.py) then decode. Measure `end`. Use the [cache procedure](README.md#reproduce-the-cache-screen) for arena snapshots. Keep `server.log` and run `python3 evidence/e55/readout55.py w1 d1 d2 w2`.
