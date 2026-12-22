# Adaptive reads, expert placement and recovery on TP2

The [default profile](CONFIG.md#choose-a-tp2-profile) runs without drafts and keeps `el8` fixed at 219 GPU / 165 CPU experts per layer. `PROFILE=adaptive` trades 15 GPU slots per layer for draft stages and adapts **verification work** per stream. It keeps its 204 / 180 map fixed. Both profiles fetch Engram rows for the next prompt chunk while processing the current one.

[E61f](../evidence/e61/README.md#e61f-independent-coding-agents-at-262k--4) measured a 31% gain in correct programs/hour for one agent, but only 3% for four agents pooled across both orders. Four continuously busy streams slowed down in both orders. Switching profiles requires a restart. The controller cannot reclaim the draft memory and switch maps as agents arrive.

## How much should each stream verify?

[E61d](../evidence/e61/README.md#e61d-the-planner-varied-the-work-and-preserved-the-tested-state) proposes five tokens per stream. Multiplying successive conditional confidences estimates the probability of accepting each prefix. The planner ranks prefixes across requests, then chooses the verification budget with the most expected tokens per second using the [measured cost table](../evidence/e61/compact.json). Each stream keeps its anchor. Compact verification assigns the remaining rows unevenly. Engram and attention must use the same per-token request boundaries, including during graph replay.

With four active streams the verifier checked 14% of proposals on fixed-length prompts and 83% on refilled code in the 64K diagnostic. Fewer checks can save CPU expert work; more accepted tokens can finish a task sooner. The tradeoff is that readers can wait longer between updates. No user-selected workload label drives this decision.

Follow one stream (C1) as three more join (C4), a fifth prompt queues and the server returns to solo use. This connects **separate experiments**, not one measured run. None needs a workload preset.

## C1 → C4: which experts should run on the GPUs?

**Measured, E58 automatic placement.** The router picks six experts per token per layer. The controller counts those selections and changes where the experts run. It's a frequency-based cache policy with a cost to evict. It doesn't train the model, read prompt text or save new preferences across restarts. CPU and GPU rounding can still change later tokens.

Starting on `el8`, the [controller](../evidence/e58/automatic.patch) counts decoded tokens (one row per stream per step). It closes each window once it has at least 1,024 rows. It proposes swaps only if four-stream steps supplied at least 90% of those rows:

1. Pair the most frequently selected CPU experts with the least selected GPU experts in each layer. Keep up to two pairs per layer where the CPU expert had at least 16 more selections. Rank by that difference.
2. Swap at most one pair per C4 step, largest difference first. Pause at C2/C3, cap outstanding swaps at 1,024 and discard stale proposals each window.
3. Both GPU processes (ranks) must agree on the plan, drain GPU and deferred CPU work, [exchange weights and scales](../evidence/e58/active.patch) and update the routing table in place before resuming. Stop on disagreement.

**Measured, [E58j](../evidence/e58/README.md#earlier-placement-cut-cpu-traffic-in-both-live-comparisons).** We changed the rules. The [early variant](../evidence/e58/early.patch) starts after 64 consecutive full steps (256 rows), then checks every 1,024 rows. It considers eight pairs per layer, takes the best 80 overall and caps outstanding swaps at 768. The workload determines which experts move. For example, 60 CPU selections versus 20 GPU selections scores 40, ahead of 85 versus 70, which misses the 16-selection cutoff. The score estimates avoided CPU selections, not milliseconds saved.

CPU routing fell from 8.28% to 7.69% and from 8.18% to 7.62% against the previous controller. Four-stream throughput gained 12.66% in one comparison and lost 4.92% in the other. No automatic placement policy has qualified for the launcher.

**Measured, [work due at each layer](../evidence/e58/README.md#placement-saves-real-cpu-wait-but-cannot-repay-an-immediate-return).** The GPU can continue while the CPU handles lower-priority selections. The next layer must wait for them. Counting current urgent work and incoming deferred work separately predicted 6.54 / 6.28 ms less waiting per C4 step on two saved maps. We measured 7.13 / 6.36 ms less. That would take about 82 / 96 full steps to cover just the cost of moving back. This estimate helps evaluate a proposal offline. It does not change the live frequency ranking or guarantee a fast first reply.

## Still at C4: can we undo a swap in time?

**Simulated, E58 recovery deadlines.** A new solo prompt needs layer 0 immediately, but prefill (prompt processing) could start while later layers return to `el8`. The [simulation](../evidence/e58/deadline.py) limits swaps *before* making them. Unlike the early variant, it moves each expert at most once so each pair can return directly.

Restore in layer order. The cumulative pair limit **through** layer `i` is `min(768, floor((10 ms + prefill time before i) / time per pair))`. A swap at `i` consumes one place at every deadline from `i` onward. Reject it if any would overflow. The largest overrun beyond a layer's first use is the modeled stall.

- **Measured:** A [36-token solo prompt](../evidence/e58/solo.jsonl) took about 206 ms to first token on `el8`, allowing about 10 ms extra at 5%. An [isolated swap](../evidence/e58/README.md#the-existing-kt-arena-supports-reversible-writes) took about 1.05 ms. [Reversing 1,008 swaps at idle](../evidence/e58/README.md#correct-programs-per-hour-rose-in-both-orders) took 1.14–1.15 s. None measures recovery during prefill.
- **Assumed:** At 0.5 ms per pair and 5 ms per layer, the limits are 20 pairs through layer 0, 30 through layer 1 and 410 through layer 39. [All 17 trace orders](../evidence/e58/README.md#spend-the-recovery-budget-where-the-model-can-hide-it) met both targets (<8% CPU routes and ≤10 ms stall) with deadlines. None did with just the 410-pair cap. At 1 ms per pair neither policy succeeded.

**[Calibrated replay](../evidence/e58/README.md#the-first-solo-request-still-waits):** use the earlier GPU read on unchanged `el8` and the later of the two GPUs' actual copy completions. A delayed reader's own clock would hide the wait. The first launch's short prompts allowed only 185 pairs and none through layer 2. With that budget, **0/17** orders met both targets. The second launch's short prompts missed the delay limit even with deadlines. No 185-pair policy ran live.

**[Cost-aware replay](../evidence/e58/README.md#pricing-the-next-swap-fixes-the-timing-estimate-not-the-memory-budget):** four independent transfers can run in parallel. A layer with only one pair still pays the full single-pair price. The revised algorithm charges the extra time the next pair adds to its group before accepting it. It met the modeled delay limit in 17/17 orders but still sent 8.58% of routes to the CPU. Keeping copies of original experts helped only with much more memory than was free under stress. The [host copy alone is a problem](../evidence/e58/README.md#restoring-the-host-copies-dominates-the-blocking-path) if it blocks a new arrival.

## A fifth prompt queues: when should its rows be read?

**Measured, [E55g adaptive prefetch](../evidence/e55/adaptive/README.md).** A fresh 32K prompt has no previous chunk to hide its first read. With all slots busy, the [probe](../evidence/e55/adaptive-probe.patch) hashed the first 8,192 tokens into Engram row IDs. Each rank used a separate worker with one outstanding read per table. A free request slot, less than a full chunk or a busy buffer meant skipping the early read. At prefill the server reused matching rows or fetched normally. All reused reads were ready, but the time saved from submission to first token fell short of 5%.

**Proposed, [E65 coordination](../plan/EXPERIMENTS.md#one-policy-for-queued-reads-and-expert-swaps).** First establish that reads and reversible swaps compete. At sustained C4, reserve one early read for the oldest waiting prompt with a known uncached first chunk and free buffers on both ranks. Pause only **new forward swaps** until both ranks finish or the request is selected or cancelled. If a slot opens first, use only ready, matching rows and fetch the rest normally. Never delay rollback or revive expired proposals. Stop on rank disagreement. Keep the simpler policy unless coordination yields at least 5% more verified tasks per hour without hurting latency or quality.

## Back to solo: which map serves the first answer?

**Measured:** From the 16th consecutive C1 step, [E58 automatic placement](../evidence/e58/README.md#automatic-placement-won-at-four-streams-and-carried-over-to-one) discarded proposals and reversed one swap per step. Undoing 965–967 swaps took part of a third request. The first three answers differed even though the final map matched exactly.

**Measured, [E58i](../evidence/e58/README.md#the-first-solo-request-still-waits):** compact recovery undoes the final arrangement instead of reversing every swap. On a drained server with no head start, a 36-token prompt took 204 ms to first token on `el8`, 803 ms with compact recovery and 789 ms with ordered recovery during prefill. Both ranks must restore a layer before its first read, including copies staged ahead of the router. An answer can match exactly and still arrive too late.

**Measured, [recovery at idle](../evidence/e58/README.md#idle-time-hides-transfers-but-cannot-recover-a-lost-prefix):** after two idle seconds a fresh prompt was back to about 202 ms. A repeated prompt still took 2.24–2.25 s instead of 0.51 s. Clearing the cache without moving a single expert reproduced the slowdown and the changed text. The cache stores previous computation, so restoring weights alone cannot recover it.

**Measured, [keeping clean prefixes](../evidence/e58/README.md#keeping-clean-pages-helps-repeats-but-misses-queued-work):** start on `el8`, stop publishing cache entries at the first swap and keep reading earlier entries. This conservative rule protects the whole chain of earlier tokens a page depends on. Only restore after the queue and all readers drain. Cancelling three streams still left 94 solo steps on the changed map.

That rule saved 768 tokens of recomputation for the original prompt. It could not save the next page of a queued prompt processed after a swap. Repeating that prompt took **1.11 s instead of 0.49–0.51 s**, even though both ranks finished restoring about 164 ms before the repeat. An immediate repeat of the original prompt still waited 78–89 ms extra for recovery. Neither the queued case nor immediate solo use meets the recipe's latency target.

**Measured, [restore before lookup](../evidence/e58/README.md#e58l4-the-pages-came-back-but-the-fifth-caller-waited).** Stop publishing at the first swap. Wait for all four readers and their pending work to finish. Restore `el8` on both ranks before the fifth prompt reads the cache. That prompt can now extend the original three pages to four or write three fresh pages. All eight fifth and repeat answers matched, but three of four fifth callers paid more than 5% extra time to first token. Moving the wait to another caller is still a regression.

## When is a move worth making?

**Price the wait a move can actually remove.** On [fixed `el8` at C4](../evidence/e60/README.md#e60d-where-the-second-gpu-waits), GPU 1 waited 9.44 ms per step for GPU 0 at reductions. During 6.33 ms of that wait, GPU 0 showed no kernel or copy activity before CPU results started coming back. This points to the handoff. It does not tell us how much time moving an expert saves.

[Live33](../evidence/e58/README.md#e58l1-80-moves-delayed-the-next-solo-reply) isolated a return that hit all 768 cached tokens and reproduced the same answer. Restoring 80 pairs still delayed the first token by 74–75 ms. Two of four burst replies changed, so we cannot credit a shorter GPU wait to placement alone. [Live34](../evidence/e58/README.md#e58l1-cpu-jobs-explain-most-of-the-four-stream-wait) found active CPU jobs during 8.85 of 9.37 ms of C4 GPU idle time, including 2.73 ms of work from the previous layer. Removing outer synchronization would save less than half a millisecond on the return.

**Keep a second version on the host.** In a [single-layer test](../evidence/e58/README.md#e58l2-keep-the-originals-on-the-host) we left each original CPU expert in place. A promoted expert takes a GPU slot. Its displaced owner gets an extra CPU slot and a pinned backup in the GPU's weight format. Returning home now needs only a one-way copy to the GPU and an in-place routing table update. Both ranks must finish before the first reader, even when prefill stages the next layer early.

With 11 extra slots per layer, a worker on each rank can copy ahead in layer order. [In synthetic tests](../evidence/e58/README.md#e58l3-one-ordered-worker-per-rank-beat-a-two-layer-window) short reads took 1.67 / 3.70 ms extra, compared with 74–75 ms when waiting for every layer up front. Streamed transfers took 4.9% longer. This design costs up to 16.77 GiB of extra host storage on the replay. It has not run as a complete serving policy.

**The useful lifetime of a move matters.** [Replaying eight waves](../evidence/e58/README.md#e58l5-a-clean-boundary-costs-the-learned-placement) with one continuous map sent 7.75% of routes to the CPU. Starting over at each clean prefill raised that to 9.80%. [Remembering 256 steps](../evidence/e73/README.md) and acting earlier brought it to 9.35%. Even perfect choices missed 8% at that cadence. Changing which experts win a slot cannot fix how often the server must return it.

**A large contribution need not cause a long wait.** We measured the norm of each selected expert's output times its router weight offline. Adding past contribution to the count of immediate and deferred jobs reduced prediction error by just 12 µs per step. Keep the simpler timing model. The recipe never prunes or reroutes experts.

The proposed controller would estimate how many milliseconds of CPU wait a swap saves over the rest of the burst. Subtract the extra time users would spend on migration, synchronization, recovery and cache misses, counting overlapping work only once. Reject a move that would leave the next reader waiting past its deadline, even if the burst would repay it. Until both immediate and queued returns pass live, the launcher stays on `el8`.
