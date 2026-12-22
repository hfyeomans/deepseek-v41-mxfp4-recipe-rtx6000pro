# E64: tuning the two qualified recipes

**[Choose adaptive MTP-5](../../docs/CONFIG.md#choose-a-tp3-build) for sampled coding queues.** It fits four 262K requests with 265 MiB to spare on the tightest GPU. The separate build adds the checkpoint's DSpark predictor. Even with drafting disabled, it keeps the predictor in memory and accepts temperatures only from 0.2 to 1. Keep the [E71 target](../e71/README.md) for true greedy decoding.

**Keep packing off and 3,840 tokens per step.** With drafts off, [packing](packed.md) helped four simultaneous 128-token inputs but lost at 129. [Doubling the chunk](prefill.md) saved 366 ms on the average fresh 128K start but delayed every active client when 64K joined. The [96-turn coding comparison](coding.md) gained 2.7–2.9% in correct work/hour. [Aligning graph sizes](alignment.md) helped the first interruption but moved the cost to later callers.

**Keep TP2 on D4 and the 1,024-row cutoff.** [Deferring work](architecture.md) raised four-client throughput 14–16% over immediate execution. The [adaptive replay](verification.md) lost total progress when it prioritized the slowest stream. A [CUDA reproducer](verification.md#a-zero-bonus-counted-padding-in-sglang) isolated a counting error without changing the installed overlay.

## Adaptive finished more programs but started them later

We ran **target → off → adaptive**, then reversed the order on three fresh starts. Target is the installed E71 build. Off and adaptive use the same signed predictor build, so compare those two to isolate drafting. All three used temperature 1, thinking off and fresh prompts. Each pair below gives the two launches in seed order.

| [Four coding clients](matched.jsonl), refill on completion | Target | Predictor off | Adaptive MTP-5 |
|---|---:|---:|---:|
| HumanEval, out of 164 | 157 / 160 | 156 / 160 | 160 / 160 |
| [Strict HumanEval+](strict.jsonl), same programs | 152 / 150 | 151 / 150 | 151 / 152 |
| Correct programs per generation hour | 6,426 / 6,655 | 6,414 / 6,617 | 8,596 / 9,376 |
| Strict passes per generation hour | 6,222 / 6,239 | 6,208 / 6,203 | 8,112 / 8,907 |
| Median first text, ms | 115 / 115 | 115 / 115 | 319 / 208 |
| p95 first text, ms | 202 / 210 | 199 / 207 | 383 / 325 |
| Median completion, s | 1.90 / 1.87 | 1.88 / 1.86 | 1.47 / 1.27 |
| [Mean residual wait](streams.jsonl), ms | 12.5 / 12.7 | 12.5 / 12.6 | 27.1 / 23.4 |

Adaptive finished **124 of 125** byte-identical correct answers sooner than off, but only eight started sooner. For those answers the paired median completion savings were 332 / 520 ms. Across all attempts, including failures, throughput rose 34.0% / 41.7%. Neither predictor mode had a coding gap above 250 ms.

HumanEval gained seven verdicts and lost three. Strict grading gained six and lost four. The paired 95% intervals span zero: −0.30 to +3.05 percentage points on HumanEval and −1.22 to +2.44 on Plus. We resampled 164 tasks 5,000 times, keeping both seeds together. We count the timeout on 163 and the imperfect reference on 32 as nonpasses in [the stricter check](../e71/README.md#repeat-the-same-work-before-comparing-different-histories). These runs support a throughput gain, not an accuracy claim.

## One stream gained 42%. Four fixed streams stayed close.

| [Wall tokens/s](matched.jsonl), 512 tokens per client | Target | Predictor off | Adaptive MTP-5 |
|---|---:|---:|---:|
| C1 | 153.52 / 153.49 | 153.49 / 153.54 | 217.70 / 218.25 |
| C2 | 251.21 / 251.27 | 250.39 / 250.34 | 246.78 / 253.87 |
| C3 diagnostic | 314.21 / 313.38 | 313.23 / 313.41 | 311.56 / 318.58 |
| C4 | 375.30 / 375.71 | 375.72 / 376.08 | 375.05 / 383.66 |

In fixed C4 traffic, adaptive used width one in 1,476/1,509 and 1,437/1,492 verification graphs. In the coding queue it accepted 23,128/25,593 and 22,669/24,981 proposals, committing about five tokens per request round. The same adaptive policy makes different choices on these workloads. Fixed C4 saw two gaps above 250 ms with adaptive in the first order and one with off in reverse. All three coincided with another client waiting for first text.

| Fresh input | Off input tok/s | Adaptive input tok/s | Off TTFT, s | Adaptive TTFT, s |
|---|---:|---:|---:|---:|
| 16K | 24,044 / 24,035 | 24,061 / 24,135 | 0.667 / 0.669 | 0.667 / 0.666 |
| 32K | 25,723 / 25,779 | 25,810 / 25,909 | 1.243 / 1.242 | 1.239 / 1.236 |
| 64K | 26,142 / 26,122 | 26,161 / 26,287 | 2.443 / 2.445 | 2.441 / 2.430 |
| 128K | 26,130 / 26,151 | 26,162 / 26,188 | 4.883 / 4.879 | 4.877 / 4.873 |

Use the [E70 panel](../e70/README.md#adaptive-finished-more-programs-but-delayed-their-first-tokens) after rejection, stop, document score, four-window and cancellation checks. Warm each width once, then measure six solo batches and three per other width. Use three fresh prompts per input size and one output token. Run all 164 coding tasks with a 4,096-token limit, seed 0 then 1. Grade in isolation after timing. Finish each launch with 16 parallel tool pairs.

Across [six launches](health.jsonl), 2,132 requests completed, 12 intentional cancellations freed their slots and none failed. All 96 tool pairs passed. All three score passes over 130,182 positions matched exactly across the three modes. The predictor rejected zero with HTTP 400 before scheduling. We observed host paging during startup, but no container swap, host KV, OOM or thermal slowdown.

## New coding requests waited behind work already on the GPUs

The [interactive scheduler](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/scheduler/policy.rs#L4097-L4130) gives an eligible prompt priority after 50 ms. It cannot interrupt a submitted graph. The guard also yields to graph discovery. It sets neither a deadline for delivery nor a limit on draft depth.

| [Traced medians](scheduler.jsonl), 160 replacements per mode | Off | Adaptive | Adaptive + interactive |
|---|---:|---:|---:|
| Arrival to admission, ms | 0.03 | 0.06 | 0.03 |
| Admission to first prompt submission, ms | 17 | 232 | 79 |
| Of that wait, already submitted at admission, ms | 17 | 53 | 52 |
| First prompt submission to generated token, ms | 70 | 106 | 70 |
| Client TTFT, ms | 88 | 341 | 151 |
| Prompts starting on a 256-row graph | 140 | 0 | 141 |
| C4 first / repeated 128-token wave TTFT, ms | 183 / 140 | 320 / 222 | 261 / 142 |

In interactive mode, 144/160 replacements found two graphs in flight. Subtracting the exposed duration of the **first newly submitted wide round** from each request leaves 125 ms median TTFT. Removing **all** wait after admission except the existing backlog still leaves 122 ms, against 88 ms off. These are optimistic calculations on the recorded schedule, not predictions for a different one. Narrowing one round after admission cannot recover the observed gap on its own.

Apply [this diagnostic patch](server-trace.patch) only to a separate copy of the E71 server. Tag each fresh request with a distinct `cache_salt` of `probe:<integer>`. Run the [E70 short waves](../e70/README.md) twice before refilling four coding slots. Match admission to execution by slot and generation, then submission to completion by fence. Exclude initialization from prompt work. Count the union of overlapping spans once per waiting client. Width six means room for a root and up to five drafts. Medians do not add. Use uninstrumented launches for speed claims.

## Keep balanced scheduling for the throughput option

We repeated the [same test](replay-matched.jsonl) without tracing: predictor off → adaptive → adaptive with `--scheduler-policy interactive`, then the reverse. The predictor, CLI, input IDs, coding queue and tool requests stayed fixed. The scheduler changed how it divided the work.

| Four coding clients, forward / reverse | Predictor off | Balanced adaptive | Interactive adaptive |
|---|---:|---:|---:|
| HumanEval, out of 164 | 156 / 160 | 160 / 161 | 159 / 157 |
| [Strict HumanEval+](replay-strict.jsonl), out of 164 | 151 / 150 | 150 / 152 | 152 / 151 |
| Correct programs/hour | 6,410 / 6,620 | 8,617 / 9,131 | 8,649 / 8,503 |
| Median first text, ms | 115 / 114 | 322 / 211 | 178 / 180 |
| p95 first text, ms | 199 / 210 | 392 / 320 | 257 / 266 |
| Median completion, s | 1.89 / 1.87 | 1.40 / 1.31 | 1.35 / 1.42 |
| [Gaps above 250 ms](replay-streams.jsonl) | 0 / 0 | 0 / 0 | 4 / 7 |
| Longest gap, ms | 202 / 201 | 221 / 171 | 332 / 340 |

Interactive shortened median first text by 143 / 31 ms against balanced. It still missed the [within-5% target](../../plan/EXPERIMENTS.md#draft-selection-on-three-gpus) by a wide margin, introduced pauses in both orders and lost 6.9% of correct work/hour in reverse. Neither scheduler earns the default. Keep balanced for users who choose throughput over latency. The trace gives no reason to patch just the first wide round.

All [six starts](replay-health.jsonl) served four full windows, passed 96/96 tool pairs and returned all slots. They completed 2,124 requests, with 12 intentional cancellations, zero failures and no host KV. These are repeats of the same tasks, not six new test sets.

## Two documents took different prefill paths

The first scheduler comparison stopped on a score mismatch. We replayed the same 16 documents three times per policy with the diagnostic server. No request hit the prompt cache. Each policy exactly reproduced its own untraced scores. Across policies, the first 65,653 scores matched. Of 64,529 held-out scores, [81 changed](geometry.jsonl), all at the ends of two documents.

| After the first 3,840 tokens | Balanced chunks | Interactive chunk | First changed score¹ | Changed |
|---|---|---:|---:|---:|
| E59, 5,390 tokens | 512 + 512 + 512 + 14 | 1,550 | 5,377 | 13 |
| E68, 5,445 tokens | 512 + 512 + 512 + 69 | 1,605 | 5,377 | 68 |

¹ Position zero has no score. Balanced started a new 128-row graph at position 5,376. The first prediction it produced was for position 5,377. Interactive used a single 2,048-row graph for the remainder. The split explains where the scores diverged. The trace does not identify the individual arithmetic operation.

Interactive raised held-out mean loss by 0.00000176 nats/token (document-clustered z = −0.16). The largest individual shift was 0.558 nats. Keep the exact-match failure across policies visible. Require the same input IDs everywhere, exact replay within a policy, and measure loss and task verdicts across different execution paths.

## A single prompt also paused three streams without drafts

On E71, start [tasks 106, 107 and 110](../e61/agents.py) at 0, 150 and 700 ms. At two seconds add task 115 or leave the fourth slot empty. All three earlier answers matched across [12 replays](arrival.jsonl). Without task 115 the longest common pause after two seconds was 9.4–9.7 ms.

| First arrival on each start | Common pause | New caller TTFT | Engram disk wait, whole wave |
|---|---:|---:|---:|
| Fresh scheduler | 133 ms | 844 ms | 523 ms |
| After the 42 requests that preceded [the E71 pause](../e71/arrival.jsonl) | 651 ms | 816 ms | 458 ms |

After the prelude, the scheduler measured an unpriced `terminal_prefill3584` graph on 3,237 of the new prompt's 3,239 tokens. That graph took **634 ms on each GPU**, then the next decode took 17 ms. This accounts for one 651 ms interruption seen by three people. The disk counter covers the whole wave and cannot identify how much I/O blocked that graph.

On two later arrivals the first peer finished before the interruption. The common gap fell below 10 ms, but each remaining peer still waited about 140 ms. Keep each client's longest gap alongside the shared interval.

## Switching back restores greedy decoding

We [launched adaptive, stopped it and restarted the target](launch.jsonl) with the same bearer file, alias and port. Readiness took 97.8 / 94.6 seconds. Both returned 401 without the key and passed arithmetic, parallel tools and streaming. Adaptive refused temperatures 0, 0.19 and 1.01 before admission. The target served zero again. Its original installation receipt stayed byte-identical.

The packet test used the **two launcher choices**. Here `TP3_MTP=off` means target only, unlike the predictor-off control above. After the startup checks each build served 53 requests, generated 6,819 tokens and returned four slots, with zero failures and zero host KV. Adaptive accepted 888 of 1,866 drafts. The target verified none.

| [Target](target-packets.jsonl) / [adaptive](adaptive-packets.jsonl) | First packet, ms | Median first text, ms | Last first text, ms |
|---|---:|---:|---:|
| Short × 1 | 0.50 / 0.51 | 55 / 54 | 55 / 54 |
| Short × 2 | 0.60 / 0.56 | 78 / 79 | 101 / 103 |
| Short × 4 | 0.61 / 0.55 | 177 / 176 | 255 / 255 |
| 16K × 1 | 5.29 / 4.82 | 655 / 654 | 655 / 654 |
| 32K × 1 | 9.05 / 8.78 | 1,214 / 1,210 | 1,214 / 1,210 |
| 64K × 1 | 15.32 / 16.79 | 2,397 / 2,397 | 2,397 / 2,397 |
| 128K × 1 | 35.51 / 32.30 | 4,811 / 4,806 | 4,811 / 4,806 |
| 261,120 × 1 | 74.97 / 75.74 | 10,058 / 10,053 | 10,058 / 10,053 |
| 16K × 4 | 15.29 / 16.42 | 2,414 / 2,414 | 2,512 / 2,511 |
| 261,120 × 4 | 363.23 / 391.73 | 40,084 / 40,186 | 40,549 / 40,630 |

Run `scripts/bench-tp3-stream.py --summarize evidence/e64/adaptive-packets.jsonl` or substitute `target-packets.jsonl`. The Linux timestamp marks the first HTTP response payload on loopback. None of the first SSE events contained text. Each row covers three fresh waves except one full wave. These are simultaneous arrivals on one start per build, not a test of replacement delays or a new speed claim.

## Four full requests made progress together

Each request used 261,120 input tokens and generated 1,024 more. We kept Cage running, the 300 W limit on each GPU, 3,840-token chunks, four slots, 1,114,112 device KV tokens and hybrid Engram with a 112 GiB budget. The cache held at least 1,044,480 tokens during the shared interval. No KV pages moved to host memory.

| Adaptive launch | Shared output | Fewest updates on any stream during sampled overlap | Proposals accepted / verified | Minimum free MiB, GPUs 0 / 1 / 2 |
|---|---:|---:|---:|---:|
| First | 9.48 s | 897 | 271 / 616 | 354 / 265 / 354 |
| Reverse | 8.41 s | 767 | 853 / 1,563 | 354 / 265 / 354 |

These are sampled floors, not a reserve for other applications. The overlap measures time from the last first text to the first final text. It checks concurrency, not speed. A stream finishing earlier can shorten it.

## The exporter hit two different memory problems

| [Build](export.jsonl) | Tuning groups ready | Result |
|---|---:|---|
| E71 arithmetic plus DSpark | 272/1,234 | Rank 1 reported an illegal write (CUDA 700, Xid 31) during `scored_prefill3840.generation.context.main`. |
| Add the three shared fixtures from [#449](https://github.com/local-inference-lab/hyperflare-recipes/pull/449) | 1,234/1,234 | Measured 8,413 candidates without the fault. All three GPUs then ran out of memory allocating the 282 MiB selected workspace. |
| Apply all six production files from #449 | 1,234/1,234 | Signed export `1e55c98a` completed with Cage running. Warmed all 82 forwards and captured 100 graphs per GPU. |

**An address can outlive its storage.** The projection benchmark borrowed non-overlapping input and output buffers under memory pressure. A released scratch pool can retain their addresses without backing them. The shared fixtures check the mappings in the operand's CUDA context first. On each GPU, releasing a real pool forced a private allocation. Restoring the pool allowed reuse with the correct inputs. Both missing-backing controls failed before the change. Afterward, 50 CPU and 11 CUDA tests passed.

**Freeing the desktop couldn't cover the shortfall.** The allocator reported only 102 / 59 / 102 MiB free. Cage was on GPU 1 alone. The full patch releases temporary decoder and vision memory during tuning, keeps the target head mapped and drops unused router buffers. Two router ownership tests failed before the change. All 93 CPU and 14 CUDA checks passed afterward, including three-GPU reductions with fresh inputs after retiring the buffers.

The full build reused 569 kernel selections. It left **965 / 876 / 965 MiB** free during finalization and **379 / 290 / 377 MiB** at the lowest samples over the entire export. Ten-second samples can miss peaks. This proves the cached rebuild fits, not that an empty-cache build fits or how much memory the patch alone saved.

The new core [reserves 88 MiB more per GPU](memory.jsonl) than the [E70 predictor](../e70/README.md). Its shared graph pool grew 94 MiB and unused allocator space fell 6 MiB. The extra allocations contain no weight data. All 100 graph shapes, nine capacity rules and 135 read-only weight and Engram files match E70. The selected kernels differ.

The [checkpoint comparison](weights.jsonl) covered all **93,684 target and 2,401 predictor tensors**, including the two Engram tables across three shards each. The predictor has 105 exported views per rank. Six omitted tensors (3,072 bytes total) contained only zeroes and the export supplies them implicitly.

## Rebuild the predictor separately

Follow the [E71 build](../e71/README.md#build-the-target-only-export) in separate checkouts with private staging, signing configuration and caches. Keep the four **inference** patches. Replace **recipe** patch 0005 with the [positive temperature range](../e68/README.md#the-cached-tp2-weights-passed-preflight). Keep #478, recipe patch 0002, the three E69 arithmetic patches and the FlashInfer changes. Apply the full production diff to the recipe checkout:

```bash
set -euo pipefail
repo=${HYPERFLARE_RECIPES:?}
fix=25e9ed8fb4a7620427c3cf809f5710b07953016a
git -C "$repo" fetch --no-tags --depth=2 https://github.com/local-inference-lab/hyperflare-recipes.git "$fix"
git -C "$repo" diff "$fix^" "$fix" -- hyperflare_recipes/ | git -C "$repo" apply -
```

Rebuild the exporter with those sources. Use [E70's DSpark flags](../e70/README.md#compare-modes-on-the-same-export) with deterministic reductions:

```bash
B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1 ignition export deepseek-v4.1-flash-1214 \
  --config "$CONFIG" --gpus 0,1,2 --max-concurrency 4 --prefill-chunk-size 3840 \
  --prompt-logprobs --speculative-method dspark --mtp-draft-tokens 5 --include-no-mtp
```

The study adds `--reuse-weights` against an isolated copy of the E70 **predictor** cache. The E71 target cache lacks the predictor weights. Verify the signed export and compare the tensors with the pinned checkpoint using [weight_check.py](../e71/weight_check.py) before serving it.
