# E60a: Can agents keep streaming during a long prefill?

[E55g](../e55/adaptive/README.md#a-free-slot-exposed-a-multi-second-pause) saw a typical longest pause of 5.27 seconds when a 32K prompt arrived alongside one active stream. The p95 gap was only 16.5 ms. Measure both: one long interruption can disappear from p95.

## Compare consecutive chunks with one decode round between them

Use the [E55g procedure](../e55/adaptive/README.md#reproduce-the-comparison) on recipe `8e15569` to preserve all 72 prompt hashes. Apply [cadence.patch](cadence.patch) **after** the E55g diagnostic patch. Leave admission prefetch off in every run. Use the recipe image, packed el8, 16 CPU workers, D4, 262K × 4, chunk 8,192, GPUs 0 and 1 at 300 W. No E59 kernel or callback changes.

Set `PROFILE=developer` and `EXTRA_SERVER_ARGS="--prefill-decode-interval 0"` or `1`. Run 0 → 1 → 1 → 0 in fresh containers. Verify the resolved interval in the server log. Repeat the prompt, peer, storage, thermal and residency checks from E55g. Match prompt hashes, token counts, peer digests and one-token answers across arms.

The probe logs one line per long chunk on each rank: wall-clock nanoseconds, prompt length, forward number, most recent decode forward number and its width. Between consecutive chunks numbered 10 and 12, the last decode must be 11 to count as an intervening decode. Compare both ranks. An idle scheduler iteration does not count. The client still has to receive the token sooner.

Evaluate 16K and 32K separately at one and three active peers. Zero and four peers are controls. Require smaller median longest gaps in both launch orders and no more than 5% loss in peer wall throughput, p95 gaps or time to first token. Keep the common qualification checks separate from this scheduling screen.
