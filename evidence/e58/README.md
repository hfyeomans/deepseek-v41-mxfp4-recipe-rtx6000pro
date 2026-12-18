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

## Earlier learning reduces traffic but cannot make rollback free

**E58i–j selection, not a live speedup.** Start counting when the batch fills. After 256 four-stream rows (64 steps), consider up to eight swaps per layer, take the best 80 overall, and move at most one pair per step. Repeat every 1,024 rows. With a cap of 768 swaps this beat the old policy on CPU routes, CPU-touched layers, swaps and required cross-tier returns in **all 17 orders**. No workload labels or prompt text enter the policy.

| First C4 rows · candidates/layer · cap | First batch CPU | Full C4 CPU | Layers touching CPU per step | Swaps | Pairs crossing back |
|---|---:|---:|---:|---:|---:|
| 1,536 · 2 · 1,024 (old) | 11.79% | 7.80% | 32.63 | 975 | 693 |
| 256 · 8 · 512 | 9.85% | 7.63% | 32.69 | 512 | 440 |
| **256 · 8 · 768** | **9.85%** | **7.30%** | **32.03** | **768** | **616** |
| 256 · 8 · 1,024 | 9.85% | 7.18% | 31.76 | 1,024 | 751 |

Medians from [306 replays](recovery.jsonl): 18 policies × 17 orderings of the same 32 E56 requests, aligned into eight four-stream batches. Each batch contributes 430,080 routes. The [replay](recovery.py) verifies the earlier width control and inverts every swap. The 512 cap lost on CPU-touched layers in most orders. Moving from 768 to 1,024 bought only 0.12 percentage points for 135 extra cross-tier returns. Replaying the old policy gave 7.80% here but **8.26–8.37% live** on different traffic. Do not subtract that difference from a target or declare a pass.

**A tiny reversible map cannot meet both targets on these traces.** At the old solo TTFT, blocking for 5% allows about 10.3 ms. Even with 114 GB/s one way, that covers 62 experts. With at most 62 displaced at any time, one move per step and 1,024 moves per burst, a perfect predictor still leaves **at least 8.34–8.38%** of routes on CPU across these orders. Removing the total cap weakens the bound to 7.91–7.95%, which proves neither success nor failure. See the [optimistic bounds](budget.jsonl) and [assumptions](protocol.md#protect-the-first-request-after-a-burst).

The 768 candidate needs at least 616 × 18,800,640 bytes in each direction at the median, about **102 ms** at that same optimistic rate. Test recovery overlapping useful work. Count the first user's actual wait and verify el8 from the first output, including when the next request arrives without warning.

### What the first solo prompt needs

**Restoring only the experts the prompt uses still costs too much if it blocks prefill.** We replayed 24 other E56 requests against each of the 34 final maps above. For the early policy, even a perfect forecast of the shortest prompts requires **110–177 exchanges** with one copy of each expert and fixed capacity per layer. At 114 GB/s the median 135 would take at least 22 ms, over twice the 10.3 ms blocking allowance. That estimate assumes free local copies and full overlap between transfer directions.

| Solo input | Requests | Minimum pairs at prefill | Whole cycles at prefill | Through decode 32 | Through decode 511 |
|---|---:|---:|---:|---:|---:|
| 31–50 tokens | 15 | 154 → 135 | 261 → 212 | 342 → 281 | 600 → 516 |
| 166 tokens | 1 | 321 → 278 | 477 → 393 | 514 → 440 | 630 → 544 |
| 971–1,854 tokens | 8 | 601.5 → 528 | 672 → 590 | 673.5 → 592 | 681.5 → 600 |

Medians, old → early, over 17 orders crossed with each group's requests. [These projections](demand.jsonl) use fixed el8 routes, not new generations. The minimum counts opposite transfers in the same layer as one exchange where possible. The last three columns return an entire chain of swapped slots as soon as any member is needed. This preserves every assignment without predicting how to fill the remaining slots.

The [layer overlap test](#the-first-solo-request-still-waits) checks this on live maps. A 31–50 token prompt needs only 212 of 616 pairs at prefill under whole-cycle recovery, but those routes become known one layer at a time. Streamed prefill reads the entire CPU arena even if the router uses only part of it.

### Undo the permutation instead of replaying every move

The [return planner](returns.py) reduced projected PCIe traffic by **19.79% (5.72 GB)** for the early policy and **28.98% (10.72 GB)** for the old policy. These are median paired reductions over the same [34 maps](returns.jsonl), counting both directions. The planner restored every expert ID to its exact starting slot and reached the minimum cross-tier exchange count in all 1,360 layer maps.

The early policy still needs a median **766 total exchanges** compared with 768 in reverse order. It replaces some PCIe traffic with CPU and GPU copies. The replay checks IDs. [Live recovery](#fewer-transfers-made-recovery-faster) checks weights and elapsed time.

### Spend the recovery budget where the model can hide it

**Which layer moves matters even with the same total number of swaps.** A solo prompt needs layer 0 almost immediately. It can use layer 39 much later. The [deadline policy](deadline.py) rejects a swap if undoing it would make any subsequent layer late. Both arms use each expert at most once, so every pair can return directly. This differs from the 768-move controller, which can move an expert more than once.

The [204 replays](deadline.jsonl) use **assumed** copy and prefill costs. Each row compares two policies across 17 orders of the same 32 requests. The last column counts orders with both <8% CPU routes and ≤10 ms modeled stall. Times are medians. Neither arm ran on GPUs.

| Undo per pair · time per layer | Pairs | CPU routes, total cap → layer deadlines | Stall, ms | Both targets |
|---|---:|---:|---:|---:|
| 0.25 ms · 2.5 ms | 430 | 7.74% → 7.74% | 12.5 → 10 | 1 → 17 |
| 0.25 ms · 5 ms | 768 | 7.21% → 7.21% | 8.5 → 8.5 | 17 → 17 |
| 0.50 ms · 2.5 ms | 215 | 8.52% → 8.54% | 14.5 → 10 | 0 → 0 |
| 0.50 ms · 5 ms | 410 | 7.76% → 7.77% | 18 → 10 | 0 → 17 |
| 1.00 ms · 2.5 ms | 107 | 9.42% → 9.43% | 15 → 10 | 0 → 0 |
| 1.00 ms · 5 ms | 205 | 8.59% → 8.60% | 21 → 10 | 0 → 0 |

At 0.5 ms per pair and 5 ms per layer, moving a few choices to later layers made the difference in every order. At 1 ms per pair, **neither policy** moved enough experts. The live timing below supersedes these assumptions.

## Earlier placement cut CPU traffic in both live comparisons

[E58j, live14–17](restore.jsonl) compared two adaptive controllers on Flash-1214, packed TP2, 262K × 4. Launch order: early, previous, previous, early. Each ran eight solo requests before learning and eight batches of four 448-token replies. **Neither arm is static el8.** We changed the first window, shortlist and move cap together, so this does not isolate any one rule.

| Metric | Previous → early, pair 1 | Previous → early, pair 2 |
|---|---:|---:|
| Solo wall tok/s before learning | 60.88 → 60.85 | 60.98 → 60.59 |
| First C4 batch CPU routes | 15.22% → 12.42% | 15.22% → 12.42% |
| All C4 CPU routes | 8.28% → 7.69% | 8.18% → 7.62% |
| Moves / cross-tier pairs left | 977 / 696 → 768 / 597 | 956 / 672 → 768 / 623 |
| C4 wall tok/s before restore | 149.08 → 167.95 | 163.67 → 155.62 |
| C4 wall tok/s charging serial restore once | 147.38 → 166.25 | 161.68 → 154.16 |
| C4 median TTFT / p95 gap, ms | 683 / 37.03 → 627 / 29.02 | 619 / 32.44 → 645 / 32.36 |
| Frozen ΔNLL, nats/token | +0.002026 → −0.000328 | +0.000496 → −0.000649 |

The early controller won all eight batches in the first comparison and lost all eight in the second. Both early frozen maps passed the corpus check; the first previous map missed both loss and cluster z limits. This does not measure code correctness or the next solo request. Restored scores and greedy probes matched. No promotion.

### Fewer transfers made recovery faster

[E58i, live13](restore.jsonl) replayed the same 970 moves. Ordering copies on one stream instead of fencing every swap cut drained restoration from 1.090 / 1.093 s to 0.937 / 0.937 s. Both ranks checked 1,583 touched slots each. This run hashed slots on first write, so exclude its generation time.

On the two early maps, [live18–19](restore.jsonl) compared ordered reversal and compact repair twice each in opposite orders. Compact repair won all four comparisons. Median times fell **739 → 579 ms** and **740 → 606 ms**. The two repairs crossed PCIe 597 / 623 times instead of 768, plus 82 / 73 GPU-local and 77 / 64 CPU-local swaps. Both ranks restored exact bytes, routing tables, 65,653 corpus scores and the greedy decode probes.

### The first solo request still waits

[Live20–21](calibrated.jsonl) used both frozen maps in opposite orders. Each of 32 requests began with an empty cache and no recovery head start. The measured request includes invalidation on the changed maps. Both ranks finished each layer before either used it. Outputs matched for each prompt. Medians below are over four observations per cell.

| Client TTFT | Static el8 | Ordered drain | Compact drain | Ordered repair during prefill |
|---|---:|---:|---:|---:|
| 36 tokens | 204 ms | 952 ms | 803 ms | 789 ms |
| 1,097 tokens, streamed | 1,260 ms | 1,998 ms | 1,852 ms | 1,957 ms |

Overlap still added **581 ms** on the short input (median paired difference). It lost to compact drain on the streamed input. These forced tests compare complete strategies; the overlap arm reverses history rather than compacting it. They do not test an automatic transition or cached prefixes.

**Measured deadlines ruled out the current one-use controller.** [Calibration](calibrate.py) allowed 185 pairs by the final layer, none through layer 2, using only the first launch's short controls. Across 17 route orders the simple cap and deadline policy left median CPU shares of 8.73% and 8.85%. Deadlines reduced the worst modeled delay on the reverse launch's short inputs from a median 30.1 to 13.9 ms, still over 10 ms. Neither policy met both targets in any order. These are projections based on observed copy progress, not live runs of a 185-pair map.

**A smarter ranking alone cannot meet these deadlines.** After the first 64 steps, give the controller [perfect knowledge](oracle.py), instant moves and no cost for evicting experts. With 185 one-use promotions and no intermediate deadlines, [all 17 replays](oracle.jsonl) could reach 7.937–7.962% CPU routes. With the same promotions constrained by layer deadlines, even that ideal controller left **8.028–8.052%** on CPU. The limit comes from which layers can return in time. This is a bound on this schedule, not on all adaptive placement.

### Parallel transfers helped, but partial groups spent the savings

We exchanged four independent pairs of real layer 3 experts on TP2. [Measured group times](grouped.jsonl) are medians of 60 exchanges per cell, taking the slower rank each time. Separate CUDA streams cut the time for four swaps by **10.7% / 11.4%** versus one stream. The isolated probe verified the restored bytes, route tables, CPU outputs and graph replay. The container could not bind NUMA memory in either order. No thermal slowdown samples. Exclude an initial probe that shadowed the input tensor before timing.

| Transfer method | Four swaps, ms forward / reverse | Pairs allowed | CPU routes | Extra wait | Both targets |
|---|---:|---:|---:|---:|---:|
| One stream, separate swaps | 3.953 / 3.979 | 196 | 8.674% | 11.64 ms | 0/17 |
| One batch | 3.913 / 3.878 | 198 | 8.668% | 10.12 ms | 0/17 |
| One stream per pair | 3.532 / 3.526 | 220 | 8.534% | 14.72 ms | 0/17 |

Only the four-swap column measures GPU time. [Replay](group-cost.jsonl) fits the forward four-pair rate to live20, then charges each layer in groups of four, two and one at the reverse rates. The last columns summarize the same 17 orders as before. Wait is the median of the worse of two live21 short deadlines per order. Parallel transfers admitted more swaps, but a lone pair cost 1.054 ms, not a quarter of 3.526 ms. The last few pairs in each layer overran the budget.

### Pricing the next swap fixes the timing estimate, not the memory budget

[Selective residency replay](spares.jsonl) keeps the gain ranking. Before each swap, [charge its marginal cost](spares.py) to every affected deadline. For example, a third pair costs a single transfer, but a fourth replaces a two-plus-one group with one four-pair group. If the swap would miss a deadline, keep a backup of the original instead, or reject the swap if the backup pool is full. The simulation grants **free recovery for every backup**. It does not allocate them. Medians and pass counts use the same 17 orders and two reverse clocks, not fresh traffic.

| Backups across 40 layers | Allowed extra wait when choosing | Moves | CPU routes | Modeled wait | Both targets |
|---|---:|---:|---:|---:|---:|
| 0 | 10 ms | 213 | 8.584% | 8.91 ms | 0/17 |
| 9 | 10 ms | 222 | 8.519% | 8.91 ms | 0/17 |
| 165 | 10 ms | 378 | 7.856% | 8.91 ms | 16/17 |
| 165 | 5 ms | 373 | 7.874% | 4.04 ms | 15/17 |
| 174 | 10 ms | 387 | 7.823% | 8.91 ms | 17/17 |
| 174 | 5 ms | 382 | 7.842% | 4.04 ms | 16/17 |

The 174-backup result leaves only **0.045 ms** in the worst order at the 10 ms setting. Those copies would cost **1,560 MiB per GPU**. The [qualified stress run](../e55/repeat/README.md) dipped to 98 / 83 MiB free. Even nine copies would consume 80.7 MiB per card. There is one shared 165-slot staging area, but streamed prefill overwrites it. Borrowing those slots requires a safe handoff before the next prefill, including a queued arrival.

Using copies **instead of all swaps** is a different proposal. Even with perfect knowledge after the first 64 steps, [179–182 one-use promotions](oracle.jsonl) are needed to get below 8% if the originals never move. Neither nine spare copies nor borrowing the staging set alone suffices. This bound does not cover a rotating cache.

### Restoring the host copies dominates the blocking path

The [isolated copy test](backup.jsonl) used synthetic bytes in the four resident tensor sizes, eight CPU threads per rank, two GPUs and no server. Each cell shows **median (p95) ms**, forward / reverse, taking the slower rank in each of 30 repetitions after three warmups. Both processes verified every byte. Neither launch recorded thermal slowdown. The power sampler saw no busy samples on one card in the first launch, so we checked the clock flags on **all** samples.

| Backups | Four large GPU copies | Shuffled GPU slots | Shuffled GPU slots + contiguous host restore |
|---|---:|---:|---:|
| 9 | 0.13 (0.15) / 0.13 (0.13) | 0.16 (0.17) / 0.15 (0.16) | 2.89 (5.57) / 3.08 (5.00) |
| 165 | 2.18 (2.21) / 2.16 (2.19) | 2.26 (2.28) / 2.27 (2.46) | 55.58 (57.27) / 55.59 (58.25) |
| 174 | 2.28 (2.32) / 2.29 (2.31) | 2.40 (2.64) / 2.39 (2.40) | 58.68 (61.39) / 58.76 (61.34) |

Do not block the first request on copying back the host arena. Even allowing CPU and GPU restores to overlap each other, 165 backups took over five times the 10 ms allowance. The GPU-only column excludes restoring host weights. These are **not** measured TTFT penalties.

**The current buffers cannot double as backups.** [KT patch 0003](../../config/kt-kernel-patches/0003-weight-arena.patch) binds each CPU expert's gate, up and down weights to fixed slices of the host arena. An exchange writes the displaced GPU expert into the promoted expert's slice. Keeping the original there would make KT compute the wrong expert. In the overlay, `kt_prefill.py::_stage` reads all 165 host slices by stride and overwrites the shared GPU staging set. It can start before the router reaches that layer. Redirecting only the CPU kernel would leave streamed prefill reading stale weights.

This is a code-path check, not a hardware limit. Reopen for a design that gives **both** readers the same version of each expert, drains pending CPU work before changing it and releases any borrowed storage before the first prefill copy. Budget the displaced weights and the handoff at 262K × 4. No spare staging or free host restore enters the result.

### Idle time hides transfers but cannot recover a lost prefix

[Live26–27](idle.jsonl), recipe `a79fd89`, isolated overlay `c8556ac`, packed Flash-1214 TP2. Each launch ran 20 two-wave trials on one of the frozen live14/17 maps, reversing arm order on the second launch. Four streams generated 48 tokens each, then the returning client requested 64. No harness flush between waves. **No learning or relearning** during these trials. Numbers are client TTFT in ms, forward / reverse, one observation per arm per launch (median across the four returning streams for C4).

| Return after C4 | Static el8 | Static + reset only | Restore at arrival | Restore at idle if possible |
|---|---:|---:|---:|---:|
| 36 tokens, immediate | 214 / 233 | — | 783 / 834 | 814 / 828 |
| 36 tokens, 250 ms | 219 / 193 | — | 798 / 808 | 534 / 585 |
| 36 tokens, 2 s | 200 / 202 | — | 784 / 814 | 202 / 203 |
| Four streams, immediate | 343 / 331 | — | 903 / 933 | 902 / 942 |
| 8,192 + 59 tokens, immediate | 2,220 / 2,208 | 2,207 / 2,224 | 2,812 / 2,809 | 2,771 / 2,810 |
| Repeated 927 tokens, 2 s | 507 / 508 | 2,246 / 2,208 | 2,817 / 2,837 | 2,241 / 2,251 |

Both immediate short returns and C4 restarts reached admission before the scheduler's first idle callback. At 250 ms, recovery still finished 339 / 368 ms after the client sent the prompt. At 2 s it finished over 1.38 s **before** the send. The fresh short request then matched static latency, but static reused 768 prefix tokens on the repeated prompt. Every reset discarded them. Resetting unchanged el8 took under 1 ms inside the scheduler yet added **1.74 / 1.70 s** to that client's TTFT. A global flush is too expensive. Do not reuse KV computed under a changed placement without proving compatibility.

**Both launches failed first-response identity.** Seven of 40 nonstatic return texts differed from their own launch's static control. All six repeated-prompt differences reproduced with a cache reset alone: the three reset paths produced the same text in both launches. The seventh was punctuation on the 8,251-token prompt in live27's on-arrival arm. Both punctuation variants also occurred on static el8 across launches. These fixed-length color-counting probes test identity, not task success: all arms initially reported 500 instead of 2,060 on the long prompt. All short and C4 restart texts matched. The repeated-prompt p95 token gap also rose from 19.18 to 26.79 ms in the second idle trial.

Both ranks verified 1,310 / 1,347 touched slots and the original route tables after each return. All 65,653 final scores and greedy probes matched. Peak sampled temperature was 78.15 °C, peak power 242.31 W and no thermal slowdown or kernel alerts. Exclude two incomplete launches: live22 incorrectly required an idle tick before every admission; live24 stopped at a tail mismatch, prompting the reset-only control. A waiting request or a cancellation leaving a survivor is **not** a drained boundary and remains untested here.

### Keeping clean pages helps repeats but misses queued work

**Keep static `el8`.** With the [insert guard](prefix.patch), 12 of 16 returns matched the fixed control, versus 0 of 16 with a purge. The four misses all followed a queued fifth request. Even when the repeated answer matched, an immediate return waited **89 / 78 ms extra**. That exceeds the 5% limit in both orders.

[Live30–31](prefix.jsonl), recipe `a79fd89`, isolated overlay `47462d0`, packed Flash-1214 TP2. Each [trial](protocol.md#protect-the-first-request-after-a-burst) starts on el8. All three arms rank the same first 64 four-stream steps. Fixed leaves the weights alone. Both moving arms stop inserting cache pages after the first move and restore at full drain. Purge also discards the clean pages. Each cell shows **client TTFT in ms**, forward / reverse, one observation per launch. Hits count reused input tokens on the return.

| Returning prompt | Gap | Fixed | Purge | Keep | Hits fixed / keep |
|---|---:|---:|---:|---:|---:|
| Original, 927 tokens | 0 | 522 / 479 | 2,408 / 2,281 | 611 / 557 | 768 / 768 |
| Original | 250 ms | 510 / 470 | 2,366 / 2,190 | 509 / 512 | 768 / 768 |
| Original | 2 s | 514 / 493 | 2,383 / 2,239 | 495 / 494 | 768 / 768 |
| Code, 870 tokens | 250 ms | 736 / 713 | 2,234 / 2,040 | 780 / 727 | 768 / 768 |
| Code | 2 s | 778 / 760 | 2,221 / 2,082 | 778 / 761 | 768 / 768 |
| Original after three cancellations | 250 ms | 473 / 512 | 2,380 / 2,375 | 509 / 514 | 768 / 768 |
| Fifth, 1,183 tokens, shared start | 250 ms | 507 / 493 | 1,268 / 1,274 | 1,114 / 1,112 | 1,024 / 768 |
| Fifth, 927 tokens, fresh start | 250 ms | 465 / 464 | 2,168 / 2,168 | 2,351 / 2,166 | 768 / 0 |

The fifth prompt arrived with four streams active, 97 full steps and 33 swaps already made. Both ranks waited until the fifth finished. They restored 80 pairs about **164 ms before** the client repeated the prompt. The extra delay wasn't a late weight copy. The shared prompt could reuse the first three pages but couldn't publish its fourth. The unrelated prompt had no reusable pages. With three clients cancelled, the survivor ran 94 solo steps before the controller restored 34 pairs. No bulk reversal ran through a reader.

The return hashes repeated across launches for all 24 combinations. During the initial waves only 15 of 34 streamed texts per moving arm matched fixed in each launch, including partial responses. These forced-length requests measure identity, **not** correctness or throughput. We charged one learning window per trial. No successive relearning or mixed-task qualification followed a failed return test.

Both launches returned status 2 for the expected **identity failure**. Both checked all touched weights and tables, exactly matched 65,653 corpus scores and 1,280 greedy outputs before and after, and logged no kernel alerts, timed swap-outs or thermal slowdowns. Maximum sampled temperature was 77.79 °C and peak power was 223.2 W. The next CPU experiment compiled during the second server's startup, before measurements.

Exclude live28–29. Rejoining words removed a newline, leaving 12 shared tokens. Restoring it gave 372, but even fixed got zero hits: the shared page fell outside the retained sliding window. The final input shares 812 tokens before templating. Server logs confirmed 768 actual hits on the fifth prompt's first admission in every shared trial.

### Placement saves real CPU wait but cannot repay an immediate return

**Both frozen maps cut exposed CPU wait in every matched batch.** The useful prediction is work **due** at a layer. With D4, count immediate CPU selections here and separately count the previous layer's deferred selections. An otherwise empty layer can still owe that previous result. Fit a linear cost with an intercept, clamp each layer to zero and sum at each step. No predictor ran in the server.

On [56 earlier C4 samples](wait-cost.jsonl), training on one contiguous half and testing the other, mean absolute error per step fell from 1.86 / 2.22 ms using only current-layer selections to **1.06 / 1.01 ms**. Counting distinct experts due instead gave 2.92 / 2.29 ms. Fit on all 56 for the following out-of-sample test.

[Live32](wait-live.jsonl), same pins as live30, timeline on. The [client](wait_live.py) ran four batches of four requests per block with 256 outputs each. The order was `el8` → live14 map, then live17 map → `el8` on different prompts. The [analysis](wait_compare.py) matched 256 consecutive graph ticks per batch on both ranks, eight samples per batch, 32 per block. CPU percentages use 30,720 sampled selections per block. Times are means per sampled step on rank 0 unless labeled otherwise.

| Measure | live14 map | live17 map |
|---|---:|---:|
| CPU selections, el8 → frozen | 13.59% → 6.31% | 13.76% → 7.47% |
| Predicted saving on unchanged routes, current layer only | 4.13 ms | 3.81 ms |
| Predicted saving on unchanged routes, work due | 6.54 ms | 6.28 ms |
| Measured exposed wait, el8 → frozen | 10.21 → 3.08 ms | 10.31 → 3.95 ms |
| Measured graph span, el8 → frozen | 28.74 → 21.56 ms | 29.23 → 22.43 ms |
| Compact return, slower rank | 580.32 ms | 605.66 ms |
| Full C4 steps to offset that return alone, estimated | 82 | 96 |

Divide the slower return by the measured wait saved (7.13 / 6.36 ms) and round up. That optimistic estimate excludes learning, moving in, cache misses and changing traffic. A long burst could pay for rollback in aggregate while the next user still waits over half a second. **Do not enter E58k.** Reopen when a design can protect both the first reader and the pages a queued request needs within the 262K × 4 memory budget. Use work due to value a swap, then charge its full lifecycle.

All 32 output hashes differed from `el8`. Same prompts did not produce the same subsequent routes. Projection holds the original selections fixed; measured waits include that divergence. One instrumented launch with two different maps is neither a replicated throughput gain nor a task-quality result. Both maps reproduced their own 65,653 frozen scores exactly. Initial and final `el8` scores and greedy probes matched. No timed swap-outs, OOM kills, kernel alerts or thermal slowdown. Host swap-outs rose by 6,685 pages during startup. Peak sampled power was 244.8 W and maximum temperature 82.35 °C.

### E58l.1: the readers waited for repair

**Removing the barrier alone cannot save ordered recovery.** On the 36-token return, both readers spent a median 467 ms waiting for at least one worker to finish. Only 9.45 ms elapsed with both readers present and both workers finished before the first reader left. This includes waking the readers and crossing the barrier.

| Median ms per return, four observations each | 36 tokens | 1,097 tokens |
|---|---:|---:|
| Both readers present, repair outstanding | 466.98 | 1,641.86 |
| Both readers present, repair finished | 9.45 | 8.04 |
| Slower worker, gaps between jobs removed | 766.07 | 1,905.03 |
| Allowed time to first token, including the prompt | 213.78 | 1,322.53 |
| Paired excess even with free synchronization and prompt processing | 548.89 | 582.06 |

[Reanalysis](reader_wait.py) of the [same eight overlap trials](calibrated.jsonl) from live20–21, [results](reader-wait.jsonl). Align both ranks by host monotonic time at each of 40 layers. Intersect the reader intervals and split the intersection at the later worker completion. Keep entry and exit skew separate. This measures blocked host readers, not GPU idle time. The streamed prefill path can run GPU work during the wait.

For the last three rows, keep each worker's observed job durations but give both workers an immediate start, no gaps and no reader or barrier cost. Take the larger sum, never the sum of both ranks. Compare with static TTFT plus 5%, capped at 10 ms extra on the short prompt. All eight missed. This estimate includes Python, repacking, DMA, contention and stream synchronization **inside** each job. It bounds this recorded schedule, not compact repair, faster workers or a design that keeps the originals. Do not add reader time to worker time.

### E58l.1: 80 moves delayed the next solo reply

**The returning answer matched, but it started 74.15 / 75.47 ms later.** Both unprofiled repeats reused 768 tokens in both arms. The slower rank spent 77.91 ms restoring 80 pairs at arrival in each run. Removing just the final synchronization would need to save over 64 ms to reach the 10 ms allowance. The frozen arm kept its changed map throughout and gave a different answer.

| [Live33](rank-transition.jsonl), one launch | Fixed `el8` | Frozen live14 | Move then restore |
|---|---:|---:|---:|
| Unprofiled return TTFT, ms | 486.52 / 483.15 | 555.83 / 551.06 | 560.67 / 558.61 |
| Profiled C4 GPU 1 waiting for GPU 0, ms/step | 12.77 | 7.31 | 10.25 |
| Of that, GPU 0 idle before CPU result copies, ms/step | 9.41 | 4.09 | 6.86 |
| Custom reductions after both arrive, ms/step | 0.47 | 0.47 | 0.47 |
| Added burst time with profiling, ms | 873 | 892 | 876 |

The middle repeat profiled eight steps at each width. Compare the whole profiled burst with the mean of its two neighboring controls. All six responses repeated within each arm. Two of four burst replies differed between fixed and moving, so the measured reduction in idle time is not a fixed-route gain. The first-write audit also hashes both slots on the moving path. Do not use these runs to rank throughput.

During each sampled move, each rank transferred 9,400,320 bytes in each direction between the two Gloo barriers. The union across directions and GPUs averaged 0.955 ms per step. Across both barriers, entry skew totaled 0.458 ms per step and the time from later entry to later exit totaled 0.059 ms. These are outbound moves during generation, **not** the return. The earlier [reader clocks](#e58l1-the-readers-waited-for-repair) cover ordered repair, not this compact return. Measure the compact return separately and pair outstanding CPU jobs with the GPU waits before attributing the remaining time.

Both home checks reproduced 65,653 scores and 1,280 greedy positions. Frozen scores matched live14. No kernel alerts or sampled thermal slowdowns. Maximum 76.93 °C and 229.2 W. Host swap-outs increased during launch, not during the three blocks. CPU-only repository checks ran during startup. [Protocol](protocol.md#rank-transitions).

### E58l.1: CPU jobs explain most of the four-stream wait

**On `el8`, required CPU jobs overlapped 8.85 of 9.37 ms of exposed idle time per four-stream step.** The previous layer still owed 2.73 ms. At one stream, CPU jobs covered only 0.83 of 1.74 ms. Don't treat every gap as time a faster CPU could recover.

| [Live34](clocks.jsonl), ms per profiled step | Static | Frozen live14 | Move then restore |
|---|---:|---:|---:|
| C4 GPU 0 idle before result copy while GPU 1 waited | 9.374 | 4.010 | 7.179 |
| During current immediate job | 6.123 | 2.432 | 4.427 |
| During previous deferred job | 2.725 | 0.938 | 2.175 |
| Unexplained | 0.526 | 0.640 | 0.577 |
| C1 idle on the same definition | 1.735 | 1.373 | 1.672 |
| C1 unexplained | 0.903 | 0.784 | 0.860 |

The [queue clocks](clocks.py) match 1,920 result copies to immediate and deferred jobs. Count only the intersection with idle time, not the entire job. The C4 sync callback overlapped 8.36 ms on static. Adding that to CPU work would double count. All-gather took 0.035 ms per C4 step after both arrived, and custom reductions took 0.47–0.48 ms. Host calls to wait on events do not measure device stalls.

**Compact repair itself took 77.51 / 77.71 ms.** In the two unprofiled repeats, the full span across ranks took 77.89 / 78.17 ms. Giving both ranks a simultaneous start and deleting outer waits saves just 0.38 / 0.46 ms. The inner span includes host dispatch, reformatting, transfers and any waits inside repair. Even one direction of 80 × 9,400,320 bytes per GPU needs 11.94 ms at the Gen5 ×16 encoding limit, before protocol overhead. A blocking return cannot meet 10 ms by changing fences.

[Client observations](rank-clocks.jsonl): the return reused 768 tokens and matched the answer, but took 74.08 / 80.15 ms extra. Two of four burst replies changed again. The profiler added 802–883 ms per burst. Both home checks matched all 65,653 scores and greedy probes, and the frozen check matched live14. No kernel alerts, timed swap-outs or sampled thermal slowdowns. Peak 230.4 W and 77.91 °C. Startup incurred 9,877 swap-outs. These are diagnostics from one instrumented launch.

### E58l.2: keep the originals on the host

**A rotating cache in spare VRAM is too small.** Nine replicas fit the 83 MiB measured floor. Even replacing all nine perfectly every step after step 64 can save at most 9 × 4 selections per step. That leaves at least 8.325% on CPU. Borrowing all 165 prefill slots until the next prompt and filling up to four per step left 8.66% at the 64-step cadence, or 8.18% if never cleared. Neither passed any of [17 replay orders](rotate.jsonl). A predictor with the next block's routes and instant fills achieved 7.71% with resets. It is a bound for one fixed map per block, not a deployable policy.

Instead, leave the original 165 KT slots untouched. When a CPU expert moves onto a GPU, route the displaced expert to an appended KT slot and keep a pinned copy of each rank's original GPU slice. Once both ranks finish reading, copy only **host → GPU** and restore the home table at its original address. Streamed prefill must see the home version before staging. No persistent extra GPU weight slots.

The [one-layer probe](versioned.py) used layer 3 of Flash-1214, all 219 GPU and 165 CPU experts plus four displaced experts. Both ranks matched the original weights, scales and tables. Captured batches 1–4 matched eager outputs before, during a single move and after recovery, including D4 on rank 0. The real prefill staging path and 1,024-row fused output matched the checkpoint reference on each GPU. The arena hash never changed. The container denied NUMA binding, so these timings do not establish a preferred CPU placement.

| [Slower rank median](versioned.jsonl), 60 samples each | Forward | Reverse |
|---|---:|---:|
| Restore 1 slot | 0.186 ms | 0.186 ms |
| Restore 2 slots | 0.350 ms | 0.350 ms |
| Restore 4 slots | 0.687 ms | 0.687 ms |

| [Replay](shadow-cost.jsonl), slots per layer | Median CPU routes | Orders below 8% | Peak added host GiB | Median full drain |
|---:|---:|---:|---:|---:|
| 4 | 9.15% | 0/17 | 6.10 | 27.5 ms |
| 8 | 8.15% | 0/17 | 12.19 | 55.0 ms |
| 9 | 8.001% | 8/17 | 13.72 | 62.4 ms |
| 10 | 7.88% | 16/17 | 15.24 | 69.0 ms |
| 11 | 7.75% | 17/17 | 16.77 | 76.4 ms |
| 12 | 7.66% | 17/17 | 18.29 | 82.5 ms |
| 16 | 7.40% | 17/17 | 24.39 | 110.0 ms |
| 24 | 7.21% | 17/17 | 33.22 | 132.3 ms |
| 32 | 7.21% | 17/17 | 39.81 | 132.4 ms |

**Eleven is the smallest passing uniform allocation on these orders.** We tested 12 after 8 failed and 16 passed, then checked 9–11 because streamed prefill left little margin at 12. Ten narrowly missed one order (8.003%). At 11 all 440 slots filled and the worst order reached 7.891%. With immediate parallel start and no competing transfers, the model predicts each layer can finish before either recorded live21 short reader needs it.

The table charges the measured 22,118,400-byte KT stride per reserved slot plus two 9,400,320-byte backups per move. It excludes transient incoming buffers, populating the slots, synchronization and memory pressure on Engram. This does not establish live fit, return latency, quality or throughput. [Protocol](protocol.md#immutable-slots).

### E58l.3: one ordered worker per rank beat a two-layer window

**Keep 11 slots per layer for further testing.** A worker on each rank restores GPU slices in layer order while the reader starts independent work. Before a layer can read its weights, both ranks must confirm that layer has returned. With only two layers in flight the reader repeatedly runs out of ready layers on short prompts.

| [Extra time vs no repair](pipeline.jsonl), median of four paired trials per order | Short, forward / reverse | Streamed, forward / reverse |
|---|---:|---:|
| Drain all 11 × 40 slots first | 74.33 / 75.26 ms | 74.83 / 74.79 ms |
| Two-layer event window, 11 | 13.97 / 19.47 ms | 56.15 / 56.23 ms |
| Ordered worker, 11 | **1.67 / 3.70 ms** | **56.34 / 56.49 ms** |
| Ordered worker, 12 | 3.04 / 0.70 ms | 63.01 / 63.12 ms |

The worst short pair at 11 with ordered workers added 5.96 ms. Streamed copies compete with the return for bandwidth. At 11 the median overhead was 4.9% of the 1,154 ms control, with only about 1.2 ms to spare against 5%. At 12 it was 5.5%. Both overlapping designs at 11 held the replacement reader until both ranks finished under a 20 ms rank delay and a cancelled host read. Restored bytes and tables matched.

This [timing screen](pipeline.py) uses real transfers but simulated short reader intervals and a reused synthetic prefill arena. It excludes GEMMs, actual SGLang cancellation, filling the backups and live memory pressure. These times are **not client TTFT**. The 11-slot result earns a test of cache safety, not a default change.

### E58l.4: the pages came back but the fifth caller waited

**Keep static `el8`.** [Live35](pages.jsonl) recovered all four repeat hits and all eight fifth and repeat answers. Three of the four fifth requests exceeded the 5% first-token limit. Both fresh prompts missed. A cache fix can save the repeat while making the original request slower.

All arms proposed the same 80 moves. The new arm stopped writing pages at the first move, drained the four readers, restored both ranks and only then admitted the queued fifth prompt. It could safely extend a clean prefix or create a fresh one. The table compares that arm with fixed placement. Times include waiting in the queue. Slashes separate forward and reverse order **in one launch**.

| Prompt | Fifth TTFT, fixed → restore (ms) | Extra wait | Repeat cached tokens | Repeat TTFT, fixed → restore (ms) |
|---|---|---:|---:|---|
| Shared | 3,241 → 3,790 / 3,247 → 3,363 | +16.9% / +3.6% | 1,024 | 537 → 529 / 534 → 480 |
| Fresh | 4,350 → 4,841 / 3,940 → 4,931 | +11.3% / +25.1% | 768 | 510 → 508 / 466 → 511 |

Keeping only pre-move pages reused 768 / 0 tokens on shared / fresh repeats. It matched none of the eight answers. Resetting the cache without moving weights matched all four fifth answers but none of the repeats. Neither control can substitute for the fixed fifth **and** its repeat.

Compact repair cost 77.8–78.3 ms. Even subtracting that entire span leaves the same three misses. The interval from fifth send to the last of the first four clients finishing grew by 140–715 ms. Two of those four answers changed in every comparison. This is a client-side breakdown, not proof that synchronization caused the difference. The test used the prior compact repair, **not** the new host backups. It does not test a general queue or mixed-version KV reuse.

Both ranks verified all 160 touched slots after each moving trial. The initial and final 65,653 scores and greedy probes matched. No kernel alerts, thermal slowdowns or swap-outs during the trials. Startup recorded 8,439 swap-outs. Peak sampled power and temperature were 208.8 W and 77.05 °C. Recipe `a79fd89`, overlay `ea5425d`, packed 1214, TP2 at 262K × 4. [Protocol](protocol.md#queued-page-publication).

### E58l.5: a clean boundary costs the learned placement

**Do not build a live controller on this policy.** The earlier 7.75% CPU share required carrying the learned map through eight consecutive 448-step waves. If every new prompt needs a clean map, the same placement rule restarts eight times. Even with free transfers, it misses the <8% target in all 17 [replay orders](boundary.jsonl).

| Waves between resets | Median CPU share | Orders under 8% | Median moves over all eight waves |
|---:|---:|---:|---:|
| 1 | 9.80% | 0/17 | 1,266 |
| 2 | 9.00% | 0/17 | 1,209 |
| 4 | 8.19% | 0/17 | 879 |
| 8 | 7.75% | 17/17 | 440 |

At one wave per reset the first decision comes after 64 steps and the second after 320. Grant all 160 moves immediately at step 64, perfect knowledge of the remaining routes, 11 slots per layer and no eviction cost. Even then the CPU share is **8.19–8.25%**. Ranking alone cannot pass. Refreshing every 64 steps instead of 256 brought the actual frequency rule to 8.80%, at 3,030 moves across eight waves.

With one move every step after warmup, no layer cap and perfect foresight, [optimal matching](boundary.py) gives an optimistic 7.76–7.81%. That narrow opening does not pay for moving, recovering or preserving the cache. These are aligned recorded routes, not live requests. Reopen only for a way to reuse learning across clean prefills or change the admission cost and cadence. Require a measured return pass before E58k. Continue to E61.
