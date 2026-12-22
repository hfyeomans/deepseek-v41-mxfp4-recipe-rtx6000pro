# What adapts during a request?

**Both defaults run without drafts.** The optional draft modes change how many proposed tokens the model checks at each step. The server never moves experts mid-session. Changing builds or profiles takes a restart.

| At launch | During generation | Measured tradeoff |
|---|---|---|
| [TP2 `PROFILE=adaptive`](CONFIG.md#choose-a-tp2-profile) | SGLang divides verification work among streams. The fixed map changes from 219 GPU / 165 CPU experts per layer to 204 / 180 to make room for DSpark. | With packed Engram, [521 → 680 correct programs/hour solo](../evidence/e61/README.md#e61f-independent-coding-agents-at-262k--4). Four independent agents gained 3% pooled. Four continuously busy streams lost 29% / 8%. |
| [TP3 `TP3_MTP=adaptive`](CONFIG.md#choose-a-tp3-build) | Hyperflare chooses a graph width and allocates up to five drafts per request. All 384 routed experts per layer stay on GPU. | [34–42% more correct programs/hour](../evidence/e64/README.md) on a refilled coding queue, but first text took 93–204 ms longer. Same predictor build in both arms. Requires a separate export and temperature 0.2–1. |

## How much should each stream verify?

Both schedulers reserve a row for each stream's pending token. A draft only helps if every earlier token in that proposal survives. Multiplying successive conditional confidences estimates the chance that the whole prefix passes. The schedulers can spend more rows on a promising stream without a user picking a workload type.

**TP2.** [Compact verification](../evidence/e61/README.md#e61d-the-planner-varied-the-work-and-preserved-the-tested-state) ranks the prefixes of five proposals per stream and chooses the budget with the highest expected tokens per second. Engram and attention must agree on request boundaries when replaying the graph. At four clients the [seventh row](../evidence/e61/README.md#e61d-four-graph-sizes-priced-54-budgets) triggered a 12-row graph and cost 158 ms instead of 87 ms. The [cost table](../evidence/e61/compact.json) accounts for those jumps. At 64K, the verifier checked 14% of proposals on fixed-length prompts and 83% on refilled code. [Giving a check to the slowest client](../evidence/e64/verification.md) reduced total progress in replay.

**TP3.** [Helios](../evidence/e70/README.md#drafting-helped-a-work-queue-more-than-four-fixed-streams) compares expected output with the cost of the entire graph. Width one maintains draft state without proposing any tokens. On fixed four-stream traffic it chose width one in 1,476 of 1,509 rounds. In a [coding queue](../evidence/e64/README.md) it accepted 23,128 of 25,593 checked drafts. Five is a ceiling, not a promise.

The remaining experiments tested **TP2**. C1 means one active stream, C4 means four. These are separate trials.

## C1 → C4: which experts should run on the GPUs?

The router picks six experts per token per layer. [E58](../evidence/e58/automatic.patch) counted selections without reading the text, training the model or changing routing. Moving an expert can still change later tokens through CPU/GPU rounding. The controller started on `el8` and proposed swaps only when C4 supplied at least 90% of a window of 1,024 or more decoded rows:

1. Pair the most frequently selected CPU experts with the least selected GPU experts in each layer. Keep up to two pairs per layer where the CPU expert had at least 16 more selections. Rank by that difference.
2. Swap at most one pair per C4 step, largest difference first. Pause at C2/C3, cap outstanding swaps at 1,024 and discard stale proposals each window.
3. Both GPU processes (ranks) must agree on the plan, drain GPU and deferred CPU work, [exchange weights and scales](../evidence/e58/active.patch) and update the routing table in place before resuming. Stop on disagreement.

The [earlier trigger](../evidence/e58/early.patch) waited 64 consecutive full steps, then checked every 1,024 rows. It considered eight pairs per layer, took the best 80 overall and capped outstanding swaps at 768. [CPU routing fell](../evidence/e58/README.md#earlier-placement-cut-cpu-traffic-in-both-live-comparisons) from 8.28% to 7.69% and 8.18% to 7.62%. Throughput gained 12.66% in one comparison and lost 4.92% in the other.

The GPU can work during deferred CPU jobs, but the next layer must wait for them. Counting urgent jobs plus deferred work due now predicted [6.54 / 6.28 ms less waiting per step](../evidence/e58/README.md#placement-saves-real-cpu-wait-but-cannot-repay-an-immediate-return) on two saved maps. We measured 7.13 / 6.36 ms less. Repaying the return transfer alone would take about 82 / 96 full steps.

## Still at C4: can we undo a swap in time?

The [recovery simulation](../evidence/e58/deadline.py) lets a new prompt start while later layers return to `el8`. It moves each expert at most once so each pair can return directly.

Restore in layer order. The cumulative pair limit **through** layer `i` is `min(768, floor((10 ms + prefill time before i) / time per pair))`. A swap at `i` consumes one place at every deadline from `i` onward. Reject it if any would overflow. The largest overrun beyond a layer's first use is the modeled stall.

The 10 ms allowance is 5% of about [206 ms to first text](../evidence/e58/solo.jsonl). One [isolated swap](../evidence/e58/README.md#the-existing-kt-arena-supports-reversible-writes) took 1.05 ms. [Reversing 1,008 swaps at idle](../evidence/e58/README.md#correct-programs-per-hour-rose-in-both-orders) took 1.14–1.15 s. Neither measures recovery during prefill.

| Replay | Result against <8% CPU routes and ≤10 ms stall |
|---|---|
| [Assume 0.5 ms per pair and 5 ms per layer](../evidence/e58/README.md#spend-the-recovery-budget-where-the-model-can-hide-it) | Allow 20 pairs through layer 0, 30 through layer 1 and 410 through layer 39. Deadlines passed 17/17 orders. A flat 410-pair cap passed none. At 1 ms per pair both failed. |
| [Measure the earlier GPU read on unchanged `el8` and the later copy completion](../evidence/e58/README.md#the-first-solo-request-still-waits) | Only 185 pairs fit, none through layer 2. **0/17** passed. Using an already delayed reader as the clock hides the wait. |
| [Charge each pair the time it adds to four parallel transfers](../evidence/e58/README.md#pricing-the-next-swap-fixes-the-timing-estimate-not-the-memory-budget) | All 17 met the delay limit. CPU routes still reached 8.58%. Blocking [host copies](../evidence/e58/README.md#restoring-the-host-copies-dominates-the-blocking-path) also delay new arrivals. |

## A fifth prompt queues: when should its rows be read?

Both TP2 profiles fetch the next chunk’s Engram rows during the current chunk. The first chunk has no such overlap. With all slots busy, the [E55g probe](../evidence/e55/adaptive-probe.patch) hashed the first 8,192 queued tokens into row IDs. Each rank allowed one outstanding read per table. A free slot, short chunk or busy buffer skipped the early read. Prefill reused matching rows or fetched normally. All early reads were ready, yet [32K first text improved only 125 / 126 ms](../evidence/e55/adaptive/README.md), about 1.3%.

[E65](../evidence/e65/README.md#no-expert-moves-to-coordinate) proposed pausing swaps during this read. Neither recipe has live swaps to pause. A joint test needs safe recovery and a trace showing that copies and reads compete.

## Back to solo: which map serves the first answer?

Both ranks must restore a layer before its earliest read, including a copy staged ahead of the router. Restoring weights alone cannot recover cached computation.

| Live recovery trial | What the next caller saw |
|---|---|
| [Reverse one swap per step from the 16th solo step](../evidence/e58/README.md#automatic-placement-won-at-four-streams-and-carried-over-to-one) | Undoing 965–967 swaps ran into the third request. All three answers differed. |
| [Restore only the final differences](../evidence/e58/README.md#the-first-solo-request-still-waits) | A 36-token prompt started in 204 ms on `el8`, 803 ms after compact restore or 789 ms with ordered restore during prefill. |
| [Restore during two idle seconds](../evidence/e58/README.md#idle-time-hides-transfers-but-cannot-recover-a-lost-prefix) | Fresh prompt: 202 ms. Repeat: 2.24–2.25 s vs 0.51 s. Clearing the cache alone reproduced the slowdown and changed text. |
| [Keep pages written before the first swap](../evidence/e58/README.md#keeping-clean-pages-helps-repeats-but-misses-queued-work) | Saved 768 tokens on the original prompt. The queued prompt lost its next page. Its repeat took 1.11 s vs 0.49–0.51 s despite a 164 ms head start. |
| [Restore before the fifth request reads the cache](../evidence/e58/README.md#e58l4-the-pages-came-back-but-the-fifth-caller-waited) | All eight answers matched. Three of four fifth callers waited over 5% longer for first text. |

## When is a move worth making?

Count CPU wait avoided over the rest of the burst. Subtract migration, synchronization, recovery and cache misses once each, excluding work hidden by overlap. Reject any move that misses a reader’s deadline, even when the burst would repay it.

* [GPU 1 waited 9.44 ms per step](../evidence/e60/README.md#e60d-where-the-second-gpu-waits) for GPU 0 at C4. [A separate trace](../evidence/e58/README.md#e58l1-cpu-jobs-explain-most-of-the-four-stream-wait) found CPU jobs active during 8.85 of 9.37 ms of GPU idle time. A [full 768-token cache hit](../evidence/e58/README.md#e58l1-80-moves-delayed-the-next-solo-reply) still paid 74–75 ms to restore 80 pairs.
* [Keeping originals on the host](../evidence/e58/README.md#e58l2-keep-the-originals-on-the-host) turns a swap back into a one-way copy and a map update. With 11 extra slots per layer and up to 16.77 GiB extra host storage, [one ordered worker per rank](../evidence/e58/README.md#e58l3-one-ordered-worker-per-rank-beat-a-two-layer-window) added only 1.67 / 3.70 ms to synthetic short reads. Streamed transfers took 4.9% longer. No live policy used this layout.
* [Eight waves on a continuous map](../evidence/e58/README.md#e58l5-a-clean-boundary-costs-the-learned-placement) sent 7.75% of routes to the CPU. Resetting at each clean prefill raised that to 9.80%. [Remembering 256 steps and acting earlier](../evidence/e73/README.md) reached 9.35%. Even perfect foresight missed 8% at this cadence. Adding past router-weighted output norms to the jobs due reduced prediction error by only 12 µs per step. The recipe never prunes experts.
