# TP3 startup through first use

**Use 16 verification workers on this host.** The first correct answer arrived 11.2 seconds sooner in both launch orders. The engine verified the same five signatures and all 460.5 GiB. GPU loading took the same time. This is a [Hyperflare TP3 experiment](../../plan/EXPERIMENTS.md#tp3-startup-through-first-use), separate from [TP2 serial loading](README.md#tp2-freeze).

## More readers saved 10.4% through the first answer

| Launch order | Workers | First lookup | Verify, s | Load, s | HTTP ready, s | Complete answer, s |
|---|---:|---|---:|---:|---:|---:|
| A | 8 | Code | 67.6 | 33.7 | 107.10 | 107.69 |
| B | 16 | Code | 56.4 | 33.7 | 95.87 | 96.46 |
| C | 16 | Prose | 56.3 | 33.7 | 95.55 | 96.40 |
| D | 8 | Prose | 67.5 | 33.6 | 106.78 | 107.63 |

All four starts read 891.17–891.19 GB across the host NVMe devices through readiness. Under 3 MiB of the signed payloads were resident before each launch. The host retained at least 108 GiB available. The container reached its 218 GiB limit including file cache, but the peak working set excluding inactive file pages stayed near 127.3 GiB. No swap-out, container swap, OOM or sampled thermal slowdown. Each worker setting saw one host page swapped in across two starts. Full host memory pressure totaled 351–361 ms with 16 workers versus 387–397 ms with eight. Compaction stalls were 112, 37, 0 and 0 in launch order. Four starts cannot establish a change in compaction behavior.

## Skip the long prime on TP3

**The faster first code token saved 34 ms after a 400–498 ms warmup.** Prose saw no benefit. The first correct answer from launch came soonest without a prime in both orders. Keep a short correctness check before declaring readiness. The [TP2 prime](README.md#e72e-priming-halves-the-first-user-wait-but-costs-time-at-startup) still saves seconds on that engine.

| First lookup | Prime | Prime wall, ms | First TTFT, ms | Prime + first TTFT, ms | Second TTFT, ms | Launch to complete answer, s |
|---|---|---:|---:|---:|---:|---:|
| Code | None | 0 | 468 | 468 | 740 | 96.23 |
| Code | Synthetic | 400 | 435 | 834 | 742 | 96.56 |
| Code | Mixed | 498 | 434 | 933 | 742 | 96.65 |
| Prose | Mixed | 498 | 739 | 1,237 | 436 | 96.78 |
| Prose | Synthetic | 400 | 740 | 1,139 | 436 | 97.02 |
| Prose | None | 0 | 738 | 738 | 471 | 96.29 |

Rows E–J in the [ten launch records](tp3.jsonl) use 16 workers. Each prime had to answer `DONE` before either lookup. The mixed prime reduced first-request reads by 29.7 MB on code and 24.9 MB on prose, but read 695 MB itself. The synthetic prime saved less than 1 MB on each. Both primes reduced scheduler discovery executions from eight to one on the first lookup. Code replay time fell from 495 to 454 ms with either prime despite different cache reuse. The experiment cannot attribute that gain to the cache alone.

All 20 lookups and four primes passed without a prefix hit or sampling substitution. Neither the host nor the containers swapped out pages. Host compaction rose by 585 stalls on launch I during verification, before the prime. No startup run showed a thermal slowdown sample. Each table row is one launch, not a latency percentile.

## How to repeat the comparison

Use the [signed 3,840-token range export](../e69/README.md#e69a2-positive-temperatures-work-on-tp3) with ordinary expert sums and **no predictor weights**. Use the [one-table placement](../e70/README.md#one-resident-table-hid-nearly-all-the-wait), 8,704 GPU pages, no host KV and four slots. The storage comparison used a predictor export with drafts off. Do not attribute differences between those experiments to worker count.

Build the [HTTP rejection patch](../../patches/hyperflare-inference/0001-reject-unsupported-sampling.patch) on `hyperflare-inference` at `f8be69c0`. Apply the [verification patch](../../patches/hyperflare-inference/0002-verify-with-up-to-16-workers.patch) to a second copy. Build both with `cargo build --release --locked --manifest-path flare-cli/Cargo.toml --bin flare`. This changes the verification cap for every model that uses the second binary. The [reader](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/core/reader.rs#L390-L397) still limits workers by available CPUs and payload count. All nine reader tests passed with the higher cap, including corrupt and truncated payloads and cancellation.

Start the clock just before the launch checks and container creation, after offline inspection. Keep `--verify-weights` enabled. Poll `/health` every 100 ms, then stream the [pinned lookups](README.md#e72e-priming-halves-the-first-user-wait-but-costs-time-at-startup) at temperature 1 with thinking off and separate cache salts. Require `/engram-packed` from the 9,026-token code prompt and `1317` from the 9,623-token prose prompt. Stop the answer clock at the end of the first correct stream. Check the other answer before shutting down. No host-wide cache flush.
