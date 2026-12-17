# E58: can recent routes pay for moving experts?

Use only E56’s 32 unseen Flash-1214 C1 traces. Each has 511 output-producing decode steps. Verify the dumps against the committed hashes, undo the physical permutation and reproduce each static E56 total. Freeze this screen before inspecting the outcome. It tests **where routes would land**, not how new rounding would change subsequent tokens or how four requests would interact.

1. Start from the qualified `el8` map. Compare to all three frozen maps. Replay the same 32 tasks grouped by family and interleaved (Python, Rust, Go, thinking math, repeat eight times). Carry state across requests. Task labels are for scoring only. Show `blend` as a sensitivity check, not as a qualified starting point.
2. Score each window **before** changing the map. Use raw frequencies from the most recent 128, 256, 511 or 1,022 steps. Pair the busiest host experts with the least-used residents in each layer, at most 0/2/4 pairs. Require a positive difference and at least 0 or 16 extra routes. Break ties by prior frequency, then index. Never move after the last window. Count CPU routes, layers touching CPU, swaps and the worst family. Prefill is excluded.
3. For each swap, model both directions at 114 GB/s aggregate (E4 pinned H2D, assume equal reverse and serialized transfers). Each direction carries three 5,120 × 2,304 matrices at 0.5 bytes per weight plus one byte per 32 weights. Charge 0.5 ms per pair to repack and 1 ms per nonempty boundary to synchronize as **scenario assumptions**, not timings. Report the break-even exposed microseconds per saved CPU route, and sensitivity to free moves. No assumption that route count predicts elapsed time.
4. Require <8% CPU routes on alternating traffic, with no family reversal vs el8, before advancing to a swap prototype. Examine grouped traffic separately. If replay misses even with free movement, retain static placement for E59. If it clears, measure actual copy, repack and fence costs before rebuilding or testing a reversible swap. The [live gates](../../plan/EXPERIMENTS.md#dual-profile-experiments) still apply.

## Follow-up after measuring the first exchange

The initial screen permits up to 160 pairs at one boundary. A single isolated move took about 1.1 ms. Before using a burst in service, repeat the el8 grid with a **global** budget of one pair per step. At each window boundary, take the same per-layer proposals, sort by descending past gain (ties by layer then pair), and apply one before each subsequent step. Drop unexecuted moves at the next boundary or end of trace. Charge each move its own fence. This is exploratory reuse of the same traces. Compare worst burst size, break-even cost and the same family screen. Do not infer a real inter-token gap from the model.

## Sensitivity after selecting the lowest-churn passing arm

The 1,022-step window aligns with two 511-step traces. Test the staggered 4/16 arm on 64 seeded permutations of the 32 whole tasks at 896, 1,022, 1,024 and 1,152 steps. Pair each with a second run using variable prefixes (256–511 steps per task) and recompute the static per-family controls on the exact same prefixes. Report how often each window passes both criteria. These permutations test sensitivity on the same data, not statistical confidence or generalization. Do not pick a new winner from this sweep.

## Server correctness before cadence

Use independent packed TP2 static controls: el8 and el8 with layer 3 checkpoint experts 117 and 116 exchanged. They are adjacent, so sorting the new sets changes only physical slots 64 and 271. Among adjacent pairs at this layer the smaller of their two calibration frequencies is highest. Require a measurable difference between controls. Run the same prompts through an isolated server with an identity table, then one move, then rollback. Change weights only on a successful idle cache flush with both ranks synchronized. Keep all 40 tables at fixed addresses across the run. Compare all 65,653 corpus log probabilities and deterministic decode token IDs and log probabilities against the matching static control. Check both short prompts and prompts above the 1,024-token streaming threshold. Stop on mismatch; this is a correctness experiment, not a speed benchmark.

## Active decode screen

Run unmodified packed el8, tracking with moves disabled, then tracking with staggered moves. Start from el8 each time. Test eight alternating Python, Rust, Go and reasoning batches at C1 followed by eight mixed C4 batches. Carry placement across batches and widths but flush the prefix cache between batches. Force 448 outputs per request. Measure total output tokens divided by summed batch wall time, median summed decode rates, pooled p95 and maximum stream gaps per width. Include the first window before any moves. This screen can reject a candidate; it cannot promote one without independent reverse-order repeats and the common gates.

Count actual graph decode steps including scheduler overlap, excluding prefill and padding. Score the physical destinations used at that step. Plan from the previous 1,022 steps with the same 4/16 rule, at most one pair per subsequent step. Require both ranks to agree before changing placement. Freeze the final map for the eight-text loss check, invert the move history and require identity with el8 after rollback. Stop on disagreement or failed rollback. Faster C1 and C4, <8% CPU routes and no tail or quality regression are required to advance. Inspect the cost of tracking even on a loss.

### Reproduce the live comparison

Use two launches per pair, one unmodified and one with [active.patch](active.patch) applied **instead of** `server.patch` to an isolated copy of `396feb892`. Keep packed Engram, el8 and the TP2 262K × 4 shape. On each launch run the ready check, verify the model, score the corpus and run [server_check.py](server_check.py) against the same unmodified el8 reference. Run the clients from the recipe root with `PYTHONPATH=scripts`. For the experimental launch generate `el8.npz` with the following code and copy it to `/tmp/el8.npz` inside the test container:

```python
import numpy as np
from evidence.e56.replay import calibration
prior, perm, _ = calibration()
np.savez('el8.npz', prior=prior, perm=perm)
```

Run [traffic.py](traffic.py) with a fresh output JSON path once per arm. Each command below means creating `/tmp/e58-<command>` inside the container, posting `/flush_cache` at idle and checking both ranks logged `E58 <command> verified`. No markers during timing. Ordinary cache flushes between batches log counters without clearing the map.

1. Control: run traffic on unmodified el8.
2. Tracking: `track`, traffic, `freeze`, require corpus identity.
3. Adaptive: `adapt`, traffic, `freeze2`, score the frozen map, `restore`, require corpus and decode identity.

Pair A runs 1 → 2 → 3. Pair B reverses the arms, 3 → 2 → 1. Both keep C1 first. Compare rank counters at every flush. Count a logical selection only once across ranks. The log's `static` counter scores the **same** selections under el8. It cannot predict which tokens el8 would have generated.

### Does a fresh map have time to learn?

After the active screen, use [cold.py](cold.py) on the hashed E56 routes to separate history from width at C1. Take the first 448 decode steps of each alternating task. Compare four independent eight-task sessions starting from el8 to carrying one map and its pending moves over the same 32 tasks. Keep four proposals per layer, one move per step. Compare 1,022/511/256/128 steps with margin 16 and again with the margin scaled to window length. Report CPU share, per-family reversals and movement cost in pairs, including the first window. This reuses old traces to diagnose timing, not to qualify a new policy.

## Fresh placement under load

Run the same fixtures one width at a time (`traffic.py OUTPUT.json 4` or `1`). Start every arm on el8 with empty counters and pending moves. Pair A: unmodified C4 then C1, then on a separate launch tracking C4, 1,022/16 C4, tracking C1, 1,022/16 C1 and 128/6 C1. Pair B: reverse the entire order with fresh launches. Keep the four-pair layer limit, one move per replay and all other settings fixed. Include the first 448-token batch. Report wall rates, route share, p95 and max gaps by width and launch, including comparisons against tracking. Do not pool C1 and C4.

Freeze each adaptive arm for a separate corpus check, restore and verify el8 scores and decode probes before another arm. Stop on failed identity, disagreement, hardware or service errors. Report a loss even if another arm wins. A 5% wall gain over el8 in both pairs, improvement over tracking, <8% CPU routes, no tail regression and the existing loss limits are necessary before advancing a candidate to completed tasks and common qualification. A faster C4 cannot compensate for a C1 loss.

### Follow-up: count observations, not scheduler steps

The first fresh C4 screen took 4,088 decoded rows to act. [Align](width.py) four E56 traces per batch and replay 1,024 rows (256 full steps) instead. Check the original order and 16 seeded permutations. Keep margin 16 and test two and four pairs per layer. This synthetic screen preserves each trace's routes, not concurrent generation or overlap.

Test the four-pair candidate live to isolate the clock change. Use two new experimental launches with the same fresh C4 fixtures and rollback checks. Compare tracking against moves at the same 1,024-row cadence, then reverse. Count rows actually decoded, not configured slots. Keep the earlier unmodified controls for context only. Require ≥5% over tracking, <8% CPU routes, no tail regression and passing corpus scores in both launches for a C4 lead. This is a diagnostic, not a promotion test.
