# E58: move one pair at a time

**Keep el8 in the launcher.** [Automatic placement](#automatic-placement-won-at-four-streams-and-carried-over-to-one) completed 20–25% more correct HumanEval programs per generation hour at four streams, including rollback. It also changed which problems passed, missed the post-code loss and CPU routing targets, and slowed the return to one stream. No policy qualified across workloads.

## Fewer moves beat chasing every hot expert

We [replayed](protocol.md) the 32 unseen E56 tasks in two orders, carrying the map across requests. These are the same recorded routes, not new generations. Labels never enter the policy. Each step selects 6 experts × 40 layers. A pair promotes one CPU expert and demotes one GPU expert in the same layer, keeping 219 GPU slots. Five of 16 burst policies started from el8, beat the 8% aggregate target and improved all four families on alternating traffic. Five of 16 passed with moves spread across steps too.

| Alternating C1 traffic | CPU routes | Layers touching CPU per step | Pairs moved | Peak pairs per step | Modeled break-even per saved CPU route |
|---|---:|---:|---:|---:|---:|
| Static el8 | 12.06% | 20.73 | 0 | 0 | n/a |
| Static balanced / blend | 10.03% / 8.65% | 16.23 / 15.89 | 0 | 0 | n/a |
| Burst: 128 steps, 4 pairs/layer, margin 0 | 6.70% | 12.77 | 20,318 | 160 | 80.68 µs |
| Burst: 1,022 steps, 4 pairs/layer, margin 16 | 7.92% | 14.69 | 2,070 | 160 | 10.65 µs |
| **Spread: 1,022 steps, 4 pairs/layer, margin 16** | **7.92%** | **14.69** | **2,070** | **1** | **23.27 µs** |

With free moves the 128-step burst saves the most CPU routes. It also moves almost ten times as many weights. The last column charges 37,601,280 bytes per pair at 114 GB/s, 0.5 ms repacking per pair and 1 ms per nonempty update. These are assumptions. The staggered version pays that last charge on every move. It orders proposals by the previous window's advantage and drops stale proposals at the next window. It saves 162,773 of 473,464 CPU selections, slightly more than the equivalent burst. A 1,022-step window spans exactly two of these tasks. Test unequal lengths before relying on it.

| Order and policy | Python | Rust | Go | Thinking math | Total |
|---|---:|---:|---:|---:|---:|
| Static el8, either order | 9.41% | 13.75% | 14.15% | 10.94% | 12.06% |
| Spread, alternating | 6.18% | 8.20% | 7.11% | 10.18% | 7.92% |
| Spread, grouped | 7.25% | 6.25% | 5.05% | 9.91% | 7.11% |

The aggregate clears 8% narrowly. Rust and math individually remain above it on alternating traffic. Starting the burst from blend instead gives 7.00%, but [blend failed E57](../e57/README.md). The [complete grid](grid.jsonl) includes both starting points and all static controls. All 70 original rows reproduced after adding the 32 staggered rows.

## The window is sensitive to task boundaries

We [shuffled](sensitivity.py) the same 32 tasks 64 times with seed 58. Each order ran at full length and again with random 256–511-step prefixes, against el8 on the same inputs. All 512 replays improved every family's route count. The table shows how often aggregate CPU share fell below 8%, and the median share. These are repeated uses of one dataset, not independent samples of new traffic.

| Window | Full tasks | Variable lengths |
|---:|---:|---:|
| 896 | 64/64 · 7.55% | 61/64 · 7.70% |
| 1,022 | 36/64 · 7.97% | 63/64 · 7.63% |
| 1,024 | 59/64 · 7.76% | 62/64 · 7.64% |
| 1,152 | 64/64 · 7.43% | 61/64 · 7.63% |

At 1,022 steps, full-task CPU share ranged from 7.18% to 8.49%. Aligning every update with a request boundary can make a replay misleading. Keep the original candidate as a control. Compare cadence on fresh traffic before choosing a policy. To reproduce, use the offline command below with `sensitivity.py` in place of `swaps.py`.

## The existing kt arena supports reversible writes

Two independent launches, GPU 0 (`01:00.0`) and GPU 1 (`C1:00.0`), 300 W each. Flash-1214 snapshot `8108c1f4`, image `314749b5a268`, overlay selector `396feb892`. Each process mapped and pinned the same anonymous host allocation. The [probe](roundtrip.py) used real layer 3 weights and patch 0003 offsets. Each rank staged its half of the gate/up rows and down columns, reversed the FlashInfer scale permutation for the outgoing expert and interleaved the incoming scales. It then updated a fixed-address route table in place. Both processes fenced before and after writing. No shard reads during timed moves, no kt rebuild and no edits to the serving overlay.

| Pairs exchanged in one layer | Median, ms A / B | p95, ms A / B | Max, ms A / B |
|---|---:|---:|---:|
| 1 | 1.046 / 1.049 | 1.057 / 1.081 | 1.340 / 1.368 |
| 2 | 1.986 / 1.946 | 2.080 / 1.984 | 2.128 / 2.114 |
| 4 | 3.928 / 3.823 | 3.999 / 3.902 | 4.058 / 3.925 |

[Samples](roundtrip.jsonl): 60 exchanges per size per launch, taking the slower rank per exchange and nearest-rank p95. Sizes ran in ascending order. Setup and copy descriptors were prepared outside the timer. NUMA binding was denied in the container; the host exposes one NUMA node. Replacing the **entire** scenario charge with the measured one-pair median puts break-even at **13.30 / 13.34 µs per CPU route saved**, about 0.13 ms of movement per decode step on average. This excludes tracking, selecting moves, the per-layer lookup and draining an active server. A saved CPU route can be fully hidden by GPU work.

Both ranks matched independently loaded GPU bytes and original CPU arena bytes after exchange and rollback. Rank 0 also checked kt outputs. The [graph test](capture.py) replayed the same captures before, during and after a one-pair placement change: batches 1–4, four routing cases, both ranks, 96 checks per launch. It used six selections, four deferrable positions, the overlay's compact selector and a follow-on kt task accumulating into the deferred slot. Captured results matched eager reference outputs for the same placement. An earlier negative control moved weights without updating the table and failed on the first changed route.

**Excluded setup failure:** at 16:47:20 local time, an early single-process layout check raised `cudaErrorIllegalAddress` and GPU 0 logged Xid 31 before the first exchange. The process exited. Selecting each rank's CUDA device explicitly fixed the layout check. The final probe uses one process per rank and sets the device before building any resident tensors. No further Xid appeared through both measured runs. This was outside the serving process.

## One live swap matched an independent static load

We started two unmodified servers separately: el8, then el8 with checkpoint expert 116 replacing 117 in layer 3. Sorting changed only slots 64 and 271. A third server started from el8 with the [experimental overlay](server.patch). Each rank captured all 40 identity tables before serving. At an idle cache flush both ranks checked for pending work, fenced the GPU and CPU reads, exchanged their slices and verified bytes and tables before resuming. We reversed the move at the next requested idle boundary without restarting the server.

| State | Static comparison | Changed corpus log probabilities / 65,653 | Changed generated IDs / 1,280 | Changed decode log probabilities / 1,280 |
|---|---|---:|---:|---:|
| Static replacement | Original el8 | 62,011 | 500 | 1,274 |
| Identity | Original el8 | 0 | 0 | 0 |
| Moved | Static replacement | 0 | 0 | 0 |
| Rolled back | Original el8 | 0 | 0 | 0 |

[Results](server.jsonl) include manifest hashes and digests of the four [decode cases](server_check.py): 110 and 2,024 prompt tokens at C1 and C4, 128 greedy outputs per request. These span the 1,024-token streamed-prefill threshold. The server logged captured decode at both widths. Each state also scored eight frozen texts. The diagnostic pair changed corpus loss by +0.001961 nats/token vs el8 (cluster z −2.81). It fails the absolute z limit of 2. Exact agreement with the matching static control proves that the move worked on these inputs, not that this pair is a good choice.

Controls used recipe `a86cd3d`, overlay `396feb892`. The first experimental launch stopped at identity because the client compared tuples to JSON lists. Its saved outputs matched. Recipe `5f79850` fixed only the comparison. The full rerun used the same experimental overlay `ed0a586`, image `314749b5a268`, Flash-1214 packed TP2 262K × 4, 219 GPU experts per layer. No kernel alerts during the server tests.

To reproduce in an isolated checkout, apply the patch to overlay `396feb892` and point `OVERLAY_DIR` at that copy. Use the original el8 map. After the identity comparison, create `/tmp/e58-move` inside the test container and POST `/flush_cache`. Require both `E58 move verified` rank messages before scoring. Repeat with `/tmp/e58-rollback`. Stop on any mismatch. The marker and flush are test controls only.

Run `bash evidence/e58/probe.sh` from the repository root on an idle pair with the local cache and overlay. For the [offline replay](swaps.py), run `PYTHONPATH=.:scripts python3 evidence/e58/swaps.py results/e56/a` in the recipe image with the original local route dumps. The script verifies their hashes against E56. The raw traces stay local.

## Automatic placement under load

The [experimental overlay](active.patch) counts logical selections and physical CPU destinations in the same Triton kernel that remaps the router IDs during captured decode. Every 1,022 steps both ranks check counts and slot assignments, then agree on the next moves. Tracking runs that same planner but discards its proposals. Adaptive placement exchanges at most one pair before each subsequent replay. All moves, synchronization and planning during a batch count against wall throughput. Host time inside a swap includes waiting for earlier work, so subtracting it from elapsed time would overstate the cost.

We [reversed arm order](protocol.md#reproduce-the-live-comparison) across two pairs of launches. Each arm generated 17,920 tokens: eight C1 requests followed by eight batches of four, mixing Python, Rust, Go and reasoning. Wall rates include first-token time and exclude the cache flush between batches. Each request generated exactly 448 tokens regardless of whether it finished the task. C4 rates are totals across streams.

| Pair A / B | Wall tok/s | p95 stream gap, ms | Max gap, ms | CPU selections |
|---|---:|---:|---:|---:|
| C1 el8 | 60.15 / 60.45 | 18.21 / 18.05 | 35.97 / 37.67 | uninstrumented |
| C1 tracking | 61.23 / 61.23 | 17.77 / 17.76 | 35.45 / 35.79 | 12.48% / 12.48% |
| C1 adaptive | 61.43 / 60.90 | 17.34 / 17.66 | 35.67 / 36.02 | 10.44% / 10.44% |
| C4 el8 | 127.22 / 127.98 | 38.83 / 38.74 | 99.33 / 99.44 | uninstrumented |
| C4 tracking | 134.15 / 138.33 | 37.69 / 34.96 | 82.60 / 72.89 | 13.10% / 13.03% |
| C4 adaptive | 176.44 / 169.62 | 25.18 / 27.04 | 68.52 / 76.54 | 6.42% / 6.76% |

Adaptive beat el8 by **38.7% / 32.5% at C4** but only 2.1% / 0.7% at C1. Tracking alone ran 5.4% / 8.1% faster than el8 at C4. We cannot credit that difference to moving experts. Against tracking on the same server, moves won all 16 C4 batches (+31.5% / +22.6% overall) and just 4/16 C1 batches (+0.34% / −0.53%). The pooled CPU shares of 7.23% / 7.49% hide the C1 miss because C4 accounts for 80% of selections.

**C4 inherited 471 moves.** In both runs the first mixed batch finished before the next planning window. The learned map sent 9.04% of that batch's selections to the CPU versus 14.03% for the same selections under el8. Another 494 swaps followed. We cannot attribute the four-stream result to concurrency alone. The C1 run spent its first 1,022 of 3,584 steps on the original map.

**Quality is still open.** Scoring the final frozen maps gave ΔNLL −0.001417 / +0.000571 nats per token, cluster z +0.77 / −1.32. Both meet the corpus limits. This checks neither intermediate maps nor task success. After rollback each run matched el8 on all 65,653 corpus scores and 1,280 greedy IDs and log probabilities. Tracking alone also preserved the corpus exactly.

The timed client issues independent streams. Tracking matched all eight C1 output hashes against each control but only 12/32 and 8/32 at C4. The two unmodified controls matched each other on just 16/32 C4 outputs. These timings do not establish arithmetic identity at C4. Check fixed batches separately before promotion.

The [per-batch results](active.jsonl) include manifest hashes, short-prompt TTFT, decode rates and rank-0 counters checked against rank 1. Power, temperature and VRAM cover both widths per arm. Peak temperature was 87.77 °C, with no thermal slowdown samples or kernel alerts. The control's lower free VRAM occurred only at the initial sample before the first traffic flush. Do not infer a memory saving.

Recipe `efb22ca`, image `314749b5a268`, packed Flash-1214 TP2 262K × 4, 300 W/card. Controls used `396feb892`. Experimental A used `2384592`; B (`09c33e4`, patch linked above) initialized the staging buffer on whichever arm ran first. That is the only code difference between experimental launches. The launcher and shipped overlay remain unchanged.

## Short sessions need a different test

We [replayed the same E56 routes](cold.py) at C1, using 448 steps per task. Starting fresh every eight tasks raised the tested policy's CPU share from **7.34% to 9.78%**. The static share was 12.01%. Here “fresh” means resetting placement history, not evicting Engram pages. Neither replay measures wall time.

| Steps / minimum route gain | CPU, four fresh starts | CPU, continuous | Pairs moved, fresh starts combined |
|---|---:|---:|---:|
| 1,022 / 16 (live policy) | 9.78% | 7.34% | 1,827 |
| 256 / 4 | 8.18% | 7.74% | 7,912 |
| 128 / 2 | 7.64% | 7.48% | 13,824 |
| 128 / 6 | 7.96% | 7.75% | 6,733 |
| 128 / 8 | 8.37% | 8.13% | 4,307 |

The initial 128/2 policy moved a pair at every eligible step. A follow-up sweep of even margins 4–14 found **128/6** the lowest-movement option below 8% across fresh sessions. It improved all four families in aggregate but missed 8% in one session (8.41%). It still moved 3.7× as many pairs as 1,022/16. [All 13 results](cold.jsonl) reuse the same traces. Reproduce with `PYTHONPATH=.:scripts python3 evidence/e58/cold.py results/e56/a` in the CPU-only recipe image.

## Starting from el8

Both [launch pairs](fresh.jsonl) used the same 448-token requests as before. This time each width started with the original map, empty route counters and no queued moves. We reversed the entire order, including the two independent unmodified launches. The table includes first-token latency and all planning, transfers and fences during the eight timed batches. Rates are total output tokens divided by summed batch seconds.

| Pair A / B | Wall tok/s | CPU routes | p95 gap, ms | Max gap, ms | Pairs moved per launch |
|---|---:|---:|---:|---:|---:|
| C4 el8 | 141.12 / 138.87 | uninstrumented | 33.81 / 34.75 | 87.85 / 87.11 | 0 |
| C4 tracking | 132.83 / 129.17 | 12.82% / 12.77% | 36.07 / 39.04 | 88.47 / 101.82 | 0 |
| C4 1,022/16 | **156.59 / 146.40** | 9.67% / 9.81% | 32.93 / 33.74 | 77.70 / 96.96 | 480 |
| C1 el8 | 61.11 / 61.26 | uninstrumented | 17.73 / 17.65 | 35.81 / 35.64 | 0 |
| C1 tracking | 61.08 / 61.10 | 12.48% / 12.48% | 17.88 / 17.98 | 36.41 / 37.01 | 0 |
| C1 1,022/16 | 61.60 / 60.46 | 10.44% / 10.44% | 17.34 / 17.88 | 35.91 / 35.40 | 471 |
| C1 128/6 | 60.59 / 60.07 | 8.20% / 8.20% | 17.80 / 18.22 | 38.07 / 39.96 | 1,800 |

**Four streams benefited even without earlier requests.** The adaptive arm beat unmodified el8 in 14/16 batches, by 11.0% and 5.4% overall. It beat tracking by 17.9% and 13.3%. Tracking alone lost 5.9% and 7.0% against unmodified el8, the opposite direction from the earlier comparison. Use contemporaneous controls. The final maps passed the loss check (ΔNLL +0.001086 / +0.000744, cluster z −1.20 / −0.59). Neither run cleared the 8% CPU goal. The maximum gap also grew in B.

**One stream rejected both policies.** At 1,022/16, throughput moved +0.8% / −1.3%. Both final maps scored +0.002305 nats/token (z −1.58), above the +0.002 limit. At 128/6, loss passed at +0.000129 (z −0.06), but the extra 1,329 exchanges per run bought no wall improvement. Both were slower than el8. This is why scoring only the final map after a long mixed session can miss an earlier loss.

To reproduce the [fresh protocol](protocol.md#fresh-placement-under-load), apply [fresh.patch](fresh.patch) after `active.patch`. Recipe `fc2b3f2`, experimental overlay `94b2c8f`, production control `396feb892`. Use the marker names `track4`, `adapt4`, `track1`, `adapt1`, `fast1` in the specified order, then reverse. End each with `freeze`, score, and use `restore` and both identity checks after each adaptive arm.

## Count the tokens that reached the router

At full C4, a 1,022-step window collects 4,088 observations per layer before it can act. A 1,024-row window takes 256 full steps. It can change placement during the first batch while retaining the same gain threshold of 16 and four-pair layer limit.

[Aligning four E56 traces](width.py) produced a median 9.01% CPU share on the original clock versus 6.82% with the new one. All 17 orderings fell below 8% on the new clock, at a median 1,445 exchanges. A two-pair layer limit also cleared 8% at a median 7.58% and 970 exchanges. [These are synthetic batches](width.jsonl), not independent live tests. Run `PYTHONPATH=.:scripts python3 evidence/e58/width.py results/e56/a` in the CPU-only image.

We tested the four-pair limit on two new [live C4 launches](rows.jsonl), reversing the order. Both arms now plan every 1,024 decoded rows. The control discards the proposals. These percentages isolate moves against tracking, not against the production launcher.

| Pair A / B | Wall tok/s | CPU routes | p95 gap, ms | Max gap, ms |
|---|---:|---:|---:|---:|
| Tracking | 126.78 / 138.24 | 12.50% / 13.14% | 37.68 / 34.96 | 102.60 / 88.36 |
| Moving | **161.57 / 163.88** | **7.05% / 7.05%** | 30.10 / 30.35 | 77.23 / 76.27 |

**Reject for quality.** Moving won all 16 batches (+27.4% / +18.5% overall) and reduced p95 gaps by 20.1% / 13.2%. Both launches made 1,464 exchanges and gave the same frozen-map result: ΔNLL +0.002138 vs +0.002 allowed, cluster z −2.38 vs an absolute limit of 2. Repeating the same score verifies reproducibility, not generalization. It does not tell us how many coding tasks would fail.

To reproduce, apply [rows.patch](rows.patch) after `active.patch` and `fresh.patch` on `396feb892`. Use `track4` then `rows4`, reversing on the second launch. Recipe `dc9020d`, experimental overlay `838791c`. The patch accepts only these test commands plus `freeze` and `restore`.

Across the six follow-up launches, both ranks agreed throughout. All eight adaptive arms restored all 65,653 corpus scores and 1,280 decode IDs and log probabilities exactly. Peak sampled temperature during timed traffic was 87.50 °C with no thermal slowdown samples or kernel alerts. The JSONL records per-card busy power, temperature and free memory for each timed arm, not full-context stress.

**Initial decision:** no candidate passed the [fresh-session criteria](protocol.md#fresh-placement-under-load). Keep el8 while [E58d–h](protocol.md#does-the-loss-miss-change-finished-work) tests the practical impact before E59.

## What a loss miss means for coding

The four-pair result corresponds to **0.214% higher perplexity** on eight repository texts. It does not predict a percentage of broken programs. Loss increased on seven of eight texts. The token-weighted increase was +0.001849 on six prose files and +0.004063 on two source files. Removing one text at a time gave +0.001545 to +0.002794. Three of eight omissions put the mean below +0.002. That sensitivity check does not change either promotion limit.

The [task comparison](protocol.md#does-the-loss-miss-change-finished-work) preserves the original HumanEval score. A [secondary check](helpers.py) restores the prompt's helper functions on the four affected problems. For example, the test for `decode_shift` calls `encode_shift`, but the scorer replaces the prompt when the model returns a complete function. With the supplied helper back, E57 el8 passes task 50, tying blend at 161 instead of trailing it by one. No other E57 outcome changed. Compare which tasks changed, not just the totals.

### Four pairs improved completed work but changed which problems passed

**E58d and frozen E58f, 2026-12-17.** On packed Flash-1214 TP2, both limits beat el8 in all 16 matched four-stream fixed-length batches. Only four pairs improved correct programs per generation hour in both orders. It also missed both loss limits in the second order. Neither frozen map qualifies a live policy.

[Measurements](frozen.jsonl) from recipe `9e38982`, control `396feb892`, trial `ecb0f44`. Pair A ran el8, two, four. Pair B reversed that order. Each trial started on el8, learned during eight batches of four requests forcing 448 tokens each, then froze for the tests. The wall rate includes learning. The task rate covers generating all 164 solutions, including failures, without moving experts or charging rollback. Slashes separate A and B.

| Pairs per layer | Wall tok/s | CPU routes | Moves | p95 gap, ms | ΔNLL, nats/token | Cluster z |
|---|---:|---:|---:|---:|---:|---:|
| el8 | 138.62 / 126.87 | uninstrumented | 0 | 34.69 / 37.39 | 0 | 0 |
| Two | 159.80 / 166.78 | 7.95% / 7.82% | 956 / 973 | 29.97 / 29.87 | +0.001322 / +0.002344 | −1.23 / −2.14 |
| Four | 160.04 / 157.65 | 7.08% / 7.32% | 1,423 / 1,485 | 30.28 / 31.66 | +0.001291 / +0.002252 | −0.98 / −3.31 |

| Pairs | Raw passes | With helpers | Generation, s | Raw passes/h | With helpers/h | Change vs el8 with helpers |
|---|---:|---:|---:|---:|---:|---:|
| el8 | 160 / 160 | 161 / 161 | 287.15 / 301.81 | 2,006 / 1,909 | 2,018 / 1,920 | reference |
| Two | 161 / 161 | 161 / 161 | 301.35 / 277.96 | 1,923 / 2,085 | 1,923 / 2,085 | −4.7% / +8.6% |
| Four | 160 / 161 | 160 / 161 | 271.58 / 275.78 | 2,121 / 2,102 | 2,121 / 2,102 | +5.1% / +9.4% |

Both el8 runs generated identical programs but differed by 14.66 s. With just two orders the first four-pair gain barely clears 5%. The only helper correction was #50 on both controls. After correction el8 missed #32, #132 and #145. Every standard adaptive run recovered #32 and lost #140. Four pairs also lost #160 in A. These are repeat observations of the same tasks, not independent estimates of coding ability.

**The original near miss was a different state.** The two standard four-pair sessions differed from it on 65,149 and 65,147 scores. Giving one request an 8 ms lead per batch (`led4`) reproduced all 65,653 scores after 1,464 exchanges, including ΔNLL +0.002138 and z −2.38. Exclude this extra run from the speed comparison. It passed 160 with or without helpers, missing #32, #132, #140 and #145. The additional failure vs corrected el8 was real: `fix_spaces` consumed runs of one or two spaces before detecting three. This one example cannot establish a general loss-to-error conversion.

All seven sessions passed tool checks and gave the six correct short final answers. [Independent implementation checks](open_tasks.py) passed all seven subarray answers and six LRU answers. The second el8 run exhausted 16,384 tokens with no LRU answer. This happened on the static control, so don't attribute every missing review to placement.

Both ranks agreed and all five adaptations restored the original 65,653 scores and 1,280 decode IDs and log probabilities exactly. Timed samples peaked at 87.99 / 82.11 °C with no thermal slowdown. Busy median power ranged from 192.6–247.3 / 193.3–248.9 W. Fixed-length batches left at least 1,070 / 1,075 MiB free. This was not a context stress test.

## Automatic placement won at four streams and carried over to one

**E58e–h, 2026-12-17.** The [automatic trial](protocol.md#does-the-loss-miss-change-finished-work) moved experts only under sustained four-stream load. It won 14 of 16 matched four-stream batches, then lost 15 of 16 single-stream batches during and after recovery. The underlying map returned to el8 exactly. The first three answers during recovery still differed from the control in both runs.

Recipe `9e38982`, packed Flash-1214 TP2. A ran automatic (`1dcb7219d`) then el8 (`396feb892`), B reversed the launches. Each phase used eight batches of 448 tokens per request. Wall rate includes time to first token. C4 counts all four streams together. Slashes separate A and B.

| Traffic | el8 wall tok/s | Auto wall tok/s | Change | el8 p95 gap, ms | Auto p95 gap, ms |
|---|---:|---:|---:|---:|---:|
| C1 before | 59.70 / 61.38 | 61.09 / 61.34 | +2.34% / −0.06% | 19.32 / 17.63 | 17.67 / 17.68 |
| C4 | 136.79 / 135.90 | 163.31 / 152.48 | +19.39% / +12.21% | 37.09 / 36.16 | 32.43 / 37.10 |
| C1 after | 62.42 / 61.52 | 60.95 / 59.37 | −2.35% / −3.49% | 17.26 / 17.65 | 17.60 / 18.47 |

**Learning cost matters.** CPU routes fell from 15.22% in the first batch to 7.27% / 7.39% across the remaining seven. Including that first batch gave **8.26% / 8.37%**, above the 8% target. Count each GPU's identical route stream once: subtract the CPU counter at row 3,584 from the one at 17,920 and divide by 14,336 rows × 40 layers × 6 routes.

**Restoration takes several requests.** Before C4 there were no moves and all eight responses matched el8. During C4 the policy exchanged 965 / 967 pairs. Recovery waited 15 single-stream steps and undid one move per step: 433 by the first response, 881 by the second and all by the third. Only the last five response digests matched. All 65,653 scores matched *before* explicit restoration. That test says nothing about answers already generated on a changing map.

### Correct programs per hour rose in both orders

Each [live suite](automatic.jsonl) started from el8. For HumanEval, charge all generation time, including failed attempts and in-stream moves, plus the slower rank's residual restore. Exclude offline scoring and diagnostic probes. These are rates on the same 164 tasks, not independent hours of new work.

| Policy | Raw passes | With helpers | Generation, s | Residual restore, s | Correct/h with helpers |
|---|---:|---:|---:|---:|---:|
| el8 | 160 / 160 | 161 / 161 | 279.17 / 288.42 | 0 / 0 | 2,076 / 2,010 |
| Auto | 161 / 161 | 161 / 161 | 222.65 / 238.29 | 1.141 / 1.147 | 2,590 / 2,421 |

**+24.75% / +20.46% correct programs per hour.** Auto generated slightly more tokens (30,495 vs 30,354). Both runs within each arm produced identical programs. Restoring the missing test helper fixed #50 on the controls. Auto recovered #32 but failed #140 by replacing one or two spaces before checking for three. Both missed #132 and #145. The equal totals give no evidence of a broad decline or of quality equivalence.

Both automatic code runs hit the 1,024-move cap and reversed 16 moves during generation. With 1,008 outstanding, both frozen maps measured **+0.002432 nats/token** against a limit of +0.002, with cluster z −1.94 inside ±2. This measures the state after generation, not the loss of each intermediate answer. The reasoning runs undid all 464 / 404 moves automatically. All four launches passed tools and six short final answers. All subarray implementations passed: `live12` returned two Python blocks, so the extractor flagged ambiguity. Running [the same check](open_tasks.py) on each block separately passed both. Only `live11` returned a working LRU implementation. The other three exhausted 16,384 tokens without an answer.

After disconnecting one stream at 512 tokens, the running count fell to three within 0.2 / 0.3 s on auto and 0.3 / 0.3 s on el8. All peers finished 2,048 tokens. Auto still held 81 / 82 moves after disconnect. Both ranks agreed and every explicit restore reproduced all scores and 1,280 decode IDs and log probabilities. C4 busy median power rose from 211–217 to 233–243 W per card (rounded). Across timed suites the cards peaked at 89.37 / 84.68 °C with no thermal slowdown samples. C4 fixed batches left at least 3,166 / 3,173 MiB free.

**E58h: no promotion.** The C1 drops were under 5% but repeated. The full C4 routing and post-code loss checks failed independently. Skip full-context stress, retrieval and soak for this candidate. Use packed el8 for E59. For [E65](../../plan/EXPERIMENTS.md#one-policy-for-queued-reads-and-expert-swaps), first test whether placement can recover without changing answers for the next single user. A faster fifth prompt cannot fix inherited placement.
