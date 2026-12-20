# E61: DSpark on Flash-1214 TP2

**TP2 defaults to `qualified`, with drafts off.** [All 16 programs finished sooner](#e61d-every-program-started-later-and-finished-sooner) in one 64K pair, so we initially promoted E61d. At full size the solo coding gain held, but four busy streams and prompt processing slowed in both launch orders. [Choose `PROFILE=adaptive`](../../docs/CONFIG.md#choose-a-tp2-profile) to trade those away for faster solo coding. Neither profile includes E61e or live expert swaps.

## E61f: independent coding agents at 262K × 4

**The faster choice depends on how often four clients really overlap.** We replayed the same 12 growing sessions alone and four at a time. Agents had different tasks, arrival times and simulated file waits. Each agent continued as soon as its own work allowed. All four had outstanding requests for just **38–40%** of elapsed time. We never rewarded simultaneous finishes. These are [scripted sessions](agents.py), not recordings of a live coding harness.

| Packed Engram, two launches each | Drafts off | Adaptive K=5 | Fixed K=5 |
|---|---:|---:|---:|
| Solo correct programs/hour (passed) | 521 (88/96) | 680 (90/96) | 700 (90/96) |
| Four agents, correct programs/hour (passed) | 952 (91/96) | 982 (88/96) | 1,011 (90/96) |
| Four agents, correct/hour A / B | 956 / 948 | 960 / 1,004 | 1,009 / 1,012 |
| Four agents, median first token, s A / B | 1.77 / 1.81 | 2.14 / 1.97 | 2.15 / 2.18 |
| Four agents, visible gaps >500 ms, both runs | 126 | 113 | 117 |
| Fixed-length C4 wall tok/s A / B | 119.59 / 105.16 | 84.62 / 96.43 | 59.27 / 60.01 |
| Mixed wall tok/s A / B | 115.15 / 110.28 | 110.15 / 120.66 | 99.90 / 99.03 |
| Fresh 16K input tok/s A / B | 4,456 / 4,348 | 4,178 / 4,092 | 4,085 / 4,093 |
| Fresh 16K first token, s A / B | 3.596 / 3.685 | 3.836 / 3.916 | 3.913 / 3.910 |
| Fresh 32K input tok/s A / B | 4,577 / 4,546 | 4,286 / 4,238 | 4,235 / 4,239 |
| Fresh 32K first token, s A / B | 6.969 / 7.019 | 7.442 / 7.526 | 7.541 / 7.524 |

**Decision.** On four agents adaptive beat off by 0.47% / 5.98% and lost to fixed by 4.85% / 0.72%. It missed the [predeclared target](../../plan/EXPERIMENTS.md#independent-coding-agents) of ≥5% over both in both orders without losing accuracy. Even ignoring accuracy, sustained C4 lost 29% / 8% versus off, and fresh 32K prompts took 473 / 507 ms longer to start. The mixed result reversed. Fixed won this coding replay but roughly halved sustained C4 in the first order. Keep fixed experimental. These results select a general-purpose default, not a winner for every workload.

**Does the [stock slowdown](../e60/README.md#slow-periods-occur-on-both-images) change the decision?** Even comparing the best adaptive launch median for each metric with the worse drafts-off median, sustained C4 delivered 96.43 vs 105.16 wall tok/s (−8.3%). Fresh 32K inputs reached 4,286 vs 4,546 tok/s (−5.7%) and started 423 ms later (+6.0%). Those are descriptive ranges across two launches per arm, not confidence bounds. The slow periods were identified during a separate coding workload. We cannot correct these timings by subtracting that slowdown. E61f used distinct prompt offset 6 and 256 outputs; the [E60e repeat](../e60/README.md#the-stock-control-also-slowed-down) used offset 3. Do not compare their absolute rates.

**What the agents saw.** Excluding simulated waits, adaptive shortened 9/12 and 11/12 shared sessions versus off. The worst matched session took 1.4% / 4.0% longer. Median shared/solo service time was 2.13× / 2.11× off and 2.57× / 2.75× adaptive. The larger ratio partly reflects faster solo service. Aggregate shared output lengths differed by about 1% (22,235 vs 22,010 tokens). Server logs confirmed prefix reuse in every launch.

**All 356 pauses over 500 ms overlapped another agent waiting for its first token.** Those waits covered 21.9–30.1% of streaming time but over 99% of long-pause time in each launch. We counted overlapping waits once per stream, from its first token to completion. No solo pause crossed 500 ms. The largest TP0 prefill batch in the shared replays had 7,936 new tokens, below one 8,192-token chunk. E60g yields between chunks of a four-chunk prompt, so it cannot fix these pauses. [E64](../../plan/EXPERIMENTS.md#when-to-revisit-tp2-architecture) will isolate single-chunk arrivals before attributing the delay to prefill or CPU experts.

**Quality.** All six full runs scored 160/164 raw. Off missed #32, #50, #132 and #145, both draft modes #130, #132, #140 and #145. Equal totals hide different misses. Each launch passed 16/16 paired-tool requests and 6/6 scored reasoning questions. All three peers completed 2,048 tokens after a disconnect. Both off launches exhausted 16,384 tokens on the separate LRU review without an answer. All four draft launches returned text. Check those implementations under E65 before assigning credit. No sampled thermal slowdown during the replays.

**Reproduce.** December 19, 2026, recipe `a79fd893`, image `314749b5a268`, 1214 `8108c1f4`, GPUs 0/1 at 300 W each. Run off → compact → fixed (A), then fixed → compact → off (B). Off used EL8 219/165, both K=5 arms 204/180. Off and fixed used overlay `396feb89`, compact `6d5e3e29` with the [frozen table](compact.json). All used packed Engram, D4, 16 workers, 8,192-token chunks, 1,024 cutoff and a 1,064,960-token pool. The draft arms used developer overrides on the pinned launcher. The off comparison includes the placement and overlap changes needed for drafts. It cannot isolate the verifier alone.

Run `PYTHONPATH=scripts python3 evidence/e61/agents.py "$out" 4` then repeat with `1`. [Six launch summaries](agents.jsonl) list the source manifest hashes, per-session service times in block/worker order, time at each outstanding count starting at zero, and sampled peak watts and °C by GPU. `gap_s` sums entire gaps over 500 ms across streams; `peer_overlap_s` counts their intersection with the union of peer first-token waits. The two runs repeat the same 48 tasks, not 96 distinct problems. Pool successes over total elapsed hours including simulated waits and failed turns. `wall_tps` lists the separate fixed C1–4 medians, `prefill_tps` and `ttft_s` the fresh 16K/32K medians. This is a profile comparison, not a capacity test or a replacement for the [E54 qualification](../e54/README.md#qualified-tp2-default).

## E61: first K=2 comparison

| Off → K=2, one client | K=2 first | K=2 last |
|---|---:|---:|
| Mixed wall tok/s | 59.43 → 76.60 (+28.90%) | 57.78 → 73.72 (+27.59%) |
| Median first token, ms | 242 → 264 | 265 → 280 |
| p95 between visible updates, ms | 19.17 → 43.63 | 20.74 → 47.66 |
| First 16 HumanEval tasks, generation seconds | 42.00 → 32.59 | 43.06 → 32.96 |
| Correct programs per generation hour | 1,371 → 1,768 | 1,338 → 1,748 |

All eight 448-token prompts finished faster in both orders. The pooled wall gain was **28.23%** (paired 95% bootstrap interval **21.4–34.6%** over the eight prompts, not unseen launches). Each arm emitted 3,584 tokens but the client saw 3,583 content or reasoning updates off and 1,437 with K=2. The gap measures time between visible bursts, not time per token. All four coding runs passed 16/16; 15 programs matched exactly across arms. This small sample does not qualify coding quality.

### More clients reversed the result

One follow-up pair only, off then K=2. Three timed batches of 256 tokens per stream after warmup, on different fixtures from the mixed screen. Both arms passed the C2–4 same-prompt prefix checks. Neither produced identical rows at every width.

| Clients | Wall tok/s, off → K=2 | Change | Median batch p95 gap, ms |
|---:|---:|---:|---:|
| 1 | 56.75 → 61.63 | +8.60% | 18.2 → 40.6 |
| 2 | 76.10 → 71.19 | −6.46% | 30.5 → 62.0 |
| 4 | 108.73 → 79.77 | −26.64% | 41.5 → 111.3 |

Fresh 16K TTFT was 6.16 → 6.24 s (2,602 → 2,567 prompt tok/s); 32K was 12.19 → 12.33 s (2,617 → 2,588). These are **4,096-token chunks** in both arms. Do not attribute the difference from [8,192-token chunks on the qualified shape](../e60/README.md#e60d-cpu-reuse-starts-sooner-but-misses-pacing) to speculation.

The [5% pacing limit](../../plan/EXPERIMENTS.md#dual-profile-experiments) caught a change in delivery cadence. On the mixed solo prompts even the **longest** K=2 gap was only 53 / 58 ms. The fixed-length C4 cost was real time: the median 1,024-token batch took 9.42 s off vs 12.84 s with drafts. See the [original runs and gap summaries](pacing.jsonl). Larger contexts, full coding, NLL, retrieval, stress and soak remain unqualified with drafts. Retain packed `el8`, 219/165, D4, 16 workers, 8,192-token chunks, 262K × 4 and no drafts as the performance control.

## E61a: faster coding despite fewer updates

**The solo gap cost about 7 ms at a random glance. The median program finished 754 ms sooner.** K=2 won all 32 solo comparisons on 16 tasks run twice. Each delivered update carried about 2.92 completion tokens vs 1.01 off. Neither solo mode paused for 100 ms between updates. The longest K=2 gap was 50.2 ms. This measures local client arrivals, not rendering, cancellation or a human tolerance threshold.

| Off → K=2, same 16 tasks | Off first | K=2 first |
|---|---:|---:|
| Solo generation, s | 42.20 → 29.20 | 41.88 → 29.06 |
| Solo correct programs/hour | 1,365 → 1,972 | 1,375 → 1,982 |
| Solo p95 gap, ms | 17.3 → 37.1 | 17.0 → 37.3 |
| Staggered generation, s | 26.38 → 21.99 | 26.08 → 21.59 |
| Staggered correct programs/hour | 2,184 → 2,620 | 2,209 → 2,668 |
| Staggered p95 gap, ms | 36.3 → 97.2 | 35.6 → 88.9 |
| First stream, median longest gap, ms | 693 → 702 | 706 → 705 |
| Joining clients, median first token, ms | 809 → 823 | 802 → 842 |
| Joining clients, median completion, s | 3.97 → 3.43 | 3.78 → 3.47 |

**Three clients joining an active reply:** K=2 finished 29/32 requests sooner, including 21/24 joiners. The other three took 88–201 ms longer in the same wave. The mean wait for the next update at a random instant rose from 29 to 54 ms across all streams. Gaps over 100 ms affected 8/32 streams off and 21/32 with drafts. Both modes had eight gaps over 500 ms, one on each leader while joiners waited for their first tokens. The 95th percentile missed all of them.

**Why the four-client results can coexist:** all four replies streamed together for just 29–31% of wave time, from the latest first update to the earliest last update. K=2 averaged 2.93 tokens/update vs 2.06 in the fixed-length C4 test. The latter also used different prompts, simultaneous arrivals, temperature 0.2 instead of zero and forced lengths. These runs cannot isolate which difference mattered. Keep drafts off for shared use. A stronger test would keep four clients busy by replacing finished tasks immediately and time the first usable tool call as well as the final answer.

All runs passed 16/16. All solo and 31/32 staggered program pairs matched byte-for-byte. In the reverse comparison the off server used `Counter` instead of a dictionary for task 26. Excluding that whole wave still gives +21.1% staggered throughput in reverse. Pooled program rates rose 44.3% solo and 20.4% staggered. Resampling the four paired waves gives descriptive 95% ranges of 41.9–46.5% and 12.6–24.8%. These do not cover new tasks or machines.

### Reproduce the join test

Use the E61 setup below on four fresh servers: off, K=2, K=2, off. Run [HumanEval](../../scripts/bench-humaneval.py) at temperature 0, seed 0, thinking off, 1,024 output limit and natural stops. Flush before each group: `17/16/18/19`, `20/21/22/23`, `25/24/26/27`, `31/28/29/30`. Run groups serially at width one, then repeat at width four. Send the last three requests 600 ±10 ms after the first, after its first content and before it finishes. The [first reverse control](diagnostic.json) failed this condition at 636 ms TTFT. Its solo run passed in 42.49 s. Repeat the entire launch unchanged and use the four complete runs.

The [wave records](joined.jsonl) contain request times in seconds, ordered `gaps_us` in microseconds and other gap statistics in milliseconds. Count only nonempty text updates. Divide correct programs by summed generation wall hours, excluding sandbox time. For a uniform instant across all first-to-last update intervals, mean remaining wait is the sum of squared gaps divided by twice the sum of gaps. For the paired ranges, sum each wave's times across orders, enumerate all 256 ordered resamples of four waves with replacement and take nearest-rank 2.5% and 97.5% of off time divided by K=2 time minus one.

The server processed the three arrivals in one prefill batch in 7/8 waves off and 6/8 with drafts. Other waves split 1 + 2. Power, temperature and free memory cover both widths per launch. K=2 left at least 4,006 / 3,997 MiB free. Some host pages swapped in during testing. No timed swap-outs, sampled thermal slowdowns, OOM kills or kernel alerts.

## E61b: why four streams change the result

**Coding and fixed-length streams favor different depths.** At 65,536 × 4 and 208 GPU experts, K=3 and K=4 tied on solo coding. K=4 led the replenished queue on the first pass. K=5 led in reverse and overall, but lost **43.3%** on four fixed-length streams. Off won fixed C2 and C4 at every depth in both orders. No depth earns the 262K × 4 default.

| Drafts | Fixed wall tok/s C1 / C2 / C4 | Correct programs/h C1 / C4 | Passed of 64 C1 / C4 | C4 replies with >500 ms pause, of 64 | Mean wait for next coding update, ms C1 / C4 |
|---|---:|---:|---:|---:|---:|
| Off | 56.86 / 77.32 / 110.96 | 1,267 / 2,155 | 64 / 62 | 0 | 7.9 / 50.1 |
| K=1 | 63.28 / 71.63 / 95.14 | 1,479 / 2,248 | 64 / 64 | 19 | 12.2 / 68.7 |
| K=2 | 62.68 / 67.20 / 86.75 | 1,622 / 2,371 | 62 / 64 | 28 | 15.6 / 86.3 |
| K=3 | 61.85 / 62.00 / 80.19 | 1,918 / 2,368 | 64 / 62 | 17 | 17.8 / 87.3 |
| K=4 | 56.43 / 57.34 / 66.64 | 1,919 / 2,436 | 64 / 64 | 37 | 21.5 / 108.8 |
| K=5 | 58.07 / 51.66 / 62.88 | 1,900 / 2,582 | 64 / 64 | 31 | 24.9 / 109.8 |

Two fresh launches per setting, the same 32 tasks twice. Average the two launch medians for fixed speed and the two residual waits for coding. Divide total passes by total generation hours, including failures and excluding sandbox time. Task 32 was the only failure: in each order the polynomial solver failed an assertion off at C4 and at K=2 solo. K=3 at C4 timed out in the sandbox.

**No clear solo winner.** K=3 finished every solo program sooner than off, but the gain changed from +61.4% to +42.5% despite identical programs across launches. K=4 gained 56.6% and 46.7%. Pooled paired task intervals overlap (K=3: +48.1–54.5%; K=4: +47.9–55.0%). These intervals describe task variation only. K=3 gained 48.5% even on the 54/64 outputs byte-identical to off. No solo coding gap reached 100 ms. Only K=1 and K=2 averaged ≥10% faster fixed solo, and neither cleared 10% in both orders.

### The slowest stream determined fixed throughput

**Two costs: slower updates while all four are active and an uneven finish.** At K=5, even the first reply finished later than the last reply off (median 10.50 vs 9.30 s, then 12.13 vs 9.16 s). The remaining clients took another 5.40 / 4.46 s on average. Off, all four finished within 1 ms in every batch. No new requests arrived.

To tie off on 1,024 output tokens, K=5 would need to save **6.91 of 16.21 s** and **7.20 of 16.36 s**. At unchanged acceptance and verification cost, even a free drafter cannot do that unless proposal work alone blocks progress for 43–44% of wall time. A more accurate drafter could also save verification rounds. Measure both effects before adding weights.

| Four 256-token replies, means over three batches in the first pass | Off | K=2 |
|---|---:|---:|
| Until all clients had a first update | 0.862 s | 1.065 s |
| All four still streaming | 8.503 s | 8.066 s |
| First finish to last finish | <0.001 s | 2.151 s |

The same Kubernetes prompt ran at all widths. Solo, K=2 delivered **2.15 tokens per update** and the average interval rose from 16.38 to 29.28 ms. It needed roughly 1.79 tokens per update to keep up. At four clients it still delivered **2.17**, but the interval rose from 33.27 to 79.97 ms. It needed 2.40. These are medians over three requests per width, using client updates as a pacing measure, not a count of verification steps. The code review delivered 2.44 tokens per update and finished first each time. The history and fiction prompts delivered 1.90 and 1.87. The slowest reply sets the batch time.

Those K=2 figures are from the first pass. In reverse the same C4 prompt delivered 2.10 tokens/update every 91.98 ms vs 1 every 32.73 ms off. On the coding queue K=5 delivered 5.26 tokens/update in both orders. The four clients streamed together about 50% of wall time vs 62% off. Their median first token took 676 / 672 ms vs 478 / 477 ms off, but median completion fell to 4.52 / 4.51 s from 5.41 / 5.38 s.

**All 948 coding gaps over 250 ms overlapped another client's wait for a first token.** In the first pass alone there were 84/4,877 gaps above 250 ms off and 83/1,630 with K=2. Fewer updates pushed nearly the same count across the p95 boundary. K=5 paused 31 responses over 500 ms across both runs, worst 583 ms, versus zero off, worst 484 ms. Temperature, prompts and stopping rules also changed between the fixed and refilled workloads. Isolate refill in E61c.

At C4 the target checks up to 12 rows at K=2 instead of four ordinary decode rows, plus the cost of proposing drafts. The hybrid server computes CPU experts from RAM and returns activations to GPU 0. In [earlier non-speculative traces](../e58/README.md#e58l1-cpu-jobs-explain-most-of-the-four-stream-wait), required CPU jobs overlapped 8.85 of 9.37 ms of exposed C4 idle time versus 0.83 of 1.74 ms solo. [Copying results](../e60/README.md#e60d-where-the-second-gpu-waits) took 0.075 ms per C4 step. Those runs used 219 GPU experts, not this 208-expert screen. Measure both ranks again before attributing DSpark's loss to any one component.

The launch logs confirm the bundled MTP runner on both GPUs. K=5 captured **24 target rows** at C4. The SM120 [Bug A guard](../../docs/TROUBLESHOOTING.md#dspark-on-illegal-memory-access-in-dspark_verifypy--breakable_cuda_graphpy-replay--segreplay-on-the-first-decode-after-a-long-prompt) also disables multi-stream overlap for speculation. Plain decode retains overlap. The comparison measures the complete serving paths, including this difference.

**No sign of sustained PCIe or NVMe saturation.** Across instrumented C4 windows the highest median per card and direction was 412 MB/s. Disk reads peaked at 14.64 MB/s averaged over a fixed window and 2.16 MB/s during coding. In reverse the faster fixed off run used **more** DDR bandwidth (102.5 GB/s) than K=2 (78.5) or K=5 (87). Both off and K=5 used 98 GB/s while coding. These are whole-host counters and coarse PCIe samples. They cannot exclude short stalls, isolate CPU expert bandwidth or prove saturation. The first off and K=2 launches lacked these counters.

### Keep K=5 scoring separate from speed

All 12 launches passed C2–4 prefix checks. The draft servers reproduced the off server's cold scores on its saved sequences. On K=5's **own** review, five choices lost by more than 0.5 nats on cold rescoring, worst 1.75. The off server reproduced all five discrepancies on the same IDs. Ending the input at each flagged token reduced its margin to 0, 0, 0, 0.375 and 0 nats respectively.

[Off-server replay](suffix.jsonl): flush before each score. `a` is the off output, `b` the K=5 output. Repeating `a` reproduced every score. The answers shared 68 tokens. Replacing **only token 69** of `a` with its counterpart in `b` (`b_to_69`) changed 67 of the preceding 68 log probabilities at equal length. `b_to_N` uses the first N tokens of `b` then the rest of `a`. `through_N` stops `b` after zero-based position N. Margins are top minus chosen log probability at positions 17, 51, 74, 87 and 149. Full-answer scoring depends on later input even without drafts. This neither establishes a rejection bug nor clears rejection state. Check committed prefixes after actual rejections in E61c.

### Reproduce the depth screen

Use the [E61 launch pins](#reproduction) with drafts off or `DSPARK=1 DSPARK_K=1…5`. Check the logged target width is K+1. Run the C2–4 prefix checks, then flush separately before greedy generation and before every forced score on the four consistency prompts. Score the off server's saved output IDs on each candidate too. Run HumanEval 32–63 at temperature 0, seed 0, thinking off, 2,048-token limit with natural stops, solo and then with four clients refilling slots. Flush before each queue. Score outside generation time. Finish with the fixed-length test from pair `c` below, flushing before each width. Its prompts in order are Kubernetes, financial panic, code review and lighthouse story. Fixed-length throughput includes time to first token and the last client's finish.

The first K=5 launch stopped after coding. GPU 0 never exceeded 50% utilization during C4 coding. The old power report therefore omitted its throttle count despite 97 samples. The raw peak was 74.75 °C with zero thermal slowdowns. Keep that launch separate. [Summarize power](../../scripts/summarize-power.py) now checks every sample for peaks and throttling, reserving the utilization filter for busy medians. Reprocess earlier CSVs the same way.

[Complete launches in order](depth.jsonl): off, K=2, 5, 1, 4, 3, then reverse. Each `requests` row gives task, completion tokens, visible updates, TTFT, elapsed, longest gap and time from last text to stream close (times in ms). `fixed.runs` stores seconds to the latest first update and each last update in prompt order, event counts and mean gaps in ms. For each solo interval, sum durations across orders per task, resample 32 paired tasks 10,000 times with `random.Random(6100).choices`, dividing summed off durations by candidate durations. Use nearest-rank 2.5% and 97.5% bounds.

Sample [HSMP](../../scripts/hsmp-clocks.py) and `nvidia-smi dmon -s t` approximately once per second. For each fixed width include warmup. Use the flush to the next flush or end of sampling, and for coding the flush plus generation wall time. Trim the first two seconds and last second. Use median DDR and PCIe readings. Divide whole-device sector and busy-ms deltas by elapsed time for disk rates. Across 12 complete launches: peak 226.8 W and 82.53 °C, at least 3,626 MiB free per GPU sampled. Some pages swapped in. No timed swap-outs, thermal slowdowns, OOM kills or kernel alerts. CPU-only CI ran during K=5 reload, before readiness. Do not compare startup times.

## E61c: coding wins without refill

**K=5 finished more correct programs per hour even when clients waited for the slowest of four.** Refilling slots is not necessary for the coding win. The same 16 new programs passed in every run. The fixed-length loss still matters: these coding replies stopped naturally and all four clients streamed together for only 44–61% of generation time.

| Four clients, off → K=5 | Groups of four | Immediate refill |
|---|---:|---:|
| Correct programs/hour, first order | 1,595 → 1,982 (+24.3%) | 1,470 → 1,679 (+14.2%) |
| Correct programs/hour, reverse | 1,458 → 1,760 (+20.7%) | 1,644 → 1,916 (+16.5%) |
| Pooled correct programs/hour | 1,523 → 1,864 (+22.4%) | 1,552 → 1,789 (+15.3%) |
| Pooled wall tok/s | 89.2 → 106.5 | 90.6 → 104.9 |
| Median first token, ms | 1,609 → 1,440 | 642 → 888 |
| Median completion, ms | 7,834 → 6,778 | 8,383 → 7,175 |
| Replies with a pause over 500 ms, of 32 | 0 → 9 | 22 → 23 |
| Individual pauses over 500 ms | 0 → 9 | 33 → 49 |
| Time above 250 ms per reply, ms | 0 → 137 | 604 → 711 |

**The order changed which schedule won.** The first schedule ran faster on every server. Within a schedule K=5 beat off both times. With refill it emitted slightly *more* tokens (6,754 vs 6,728). In waves it emitted fewer (6,581 vs 6,746). Across modes the submitted programs matched byte-for-byte on 24/32 comparisons in each schedule.

**All 179 pauses over 250 ms overlapped a peer waiting for its first token.** Even simultaneous submissions split into two prefills per wave. On both K=5 launches the last three waves admitted three clients then one. The first three paused 458–472 ms in one order and 507–524 ms in the other. That accounts for all nine wave replies over half a second. The threshold exaggerates the difference between launches. With refill, the 12 clients arriving after the initial four took a median 801 ms to start vs 567 ms off. This measures overlap, not which kernel blocked them.

[Matched launches](matched.jsonl): use the E61b fit, readiness and C2–4 prefix checks. Start off → K=5 with waves first, then K=5 → off with refill first. Flush once per schedule. Use [HumanEval](../../scripts/bench-humaneval.py) 64–79 in order at concurrency four, seed 0, temperature 0, thinking off, 2,048-token limit. Call `generate` on four consecutive groups of four or once on all 16. Sum generation wall times, then score all programs. For pooled rates divide total passes or tokens by total time. Each request records task, tokens, updates, first-token time, elapsed, maximum gap (ms) and the first 16 hex digits of the test program SHA-256. Group times in seconds: wall, latest first token among the initial four, time with four streams, and time left after the last arrival's first token. Prefill rows give new requests, reserved tokens and cached tokens. No prefix cache hits.

All four launches passed the prefix checks. Some host pages swapped in. No timed swap-outs, sampled thermal slowdowns, OOM kills or kernel alerts. Peak 219.7 W, 78.82 °C, minimum sampled free VRAM 5,173 MiB per GPU. This is a scheduling diagnostic at 64K × 4.

## E61c: full coding and responsiveness

**K=5 gained 9.7% in the first pair and 0.6% in reverse.** In reverse it solved one more task in essentially the same wall time (308.3 vs 308.1 s). Across both orders, correct programs per generation hour rose from 1,859 to 1,951, while the share of replies with a pause over half a second rose from 40% to 77%.

| [Launch order](full.jsonl), 64K × 4 | Off A | K=5 A | K=5 B | Off B |
|---|---:|---:|---:|---:|
| HumanEval passed / 164 | 159 | 161 | 160 | 159 |
| Correct programs/hour | 1,861 | 2,041 | 1,868 | 1,858 |
| Median first token, ms | 494 | 740 | 791 | 494 |
| Median completion, s | 6.53 | 6.09 | 6.79 | 6.56 |
| Replies with a pause over 500 ms | 65 | 117 | 134 | 65 |
| Average wait for next update at a random instant, ms | 56 | 125 | 131 | 56 |
| Median usable tool pair at C4, s | 3.16 | 2.98 | 3.05 | 3.18 |
| Eight reasoning answers, wall s | 191 | 211 | 259 | 199 |
| First scheduler report of ≤3 clients after disconnect, s | 0.8 | 3.5 | 4.1 | 0.8 |

All 2,076 coding gaps over 250 ms overlapped another client's wait for its first token. That does not identify the blocking operation. Sum only the part of each gap beyond 250 ms and divide by all replies: 553 ms off vs 814 ms with K=5. The two off runs failed the same five tasks. K=5 recovered tasks 32 and 160 both times and lost 130 once. This small difference does not establish higher accuracy.

Use the E61b fit and C2–4 checks. Flush once before each stage:

1. Stream 16 requests for two parallel weather calls each, four solo then three groups of four. Time to two distinct call IDs and parseable arguments for both requested cities. All 64 passed. Pooled solo medians were 1.41 s off and 1.17 s with K=5.
2. Run all [HumanEval](../../scripts/bench-humaneval.py) tasks in order with immediate refill, four clients, temperature 0, seed 0, thinking off and a 4,096-token cap. Score after generation. The full set includes the screening tasks.
3. Run [reasoning](../../scripts/bench-reasoning.py) at C4 with a 16,384-token output limit. All six math answers matched per launch. The two code answers per launch passed 4,686 brute-force divisibility cases and sequential eviction plus 4,000 concurrent LRU iterations. K=5 generated more tokens (42,746 vs 38,226) and delivered fewer per wall second (90.9 vs 97.9).
4. Run [disconnect](../../scripts/verify-disconnect-abort.py). All three survivors finished 2,048 tokens each. The cut follows visible updates, which can contain more tokens with drafts. The log samples scheduler counts, so this does not measure exact cancellation latency.

Peak 232.3 W and 87.83 °C, minimum sampled free VRAM 3,491 MiB. No timed swap-outs, sampled thermal slowdowns, OOM kills or kernel alerts.

## E61c: the crossover depends on concurrency

**K=5 won solo, split C2 and lost every C3 and C4 wave.** Across all 21,504 tokens, throughput fell 4.1% / 12.2%. Both cards together used 14.4% / 10.7% fewer joules per token with K=5. This excludes CPU, RAM and storage, so it cannot establish whole-system savings.

| [Launch order](mixed.jsonl) | Off A | K=5 A | K=5 B | Off B | Qualified off |
|---|---:|---:|---:|---:|---:|
| C1 wall tok/s | 58.00 | 75.25 | 71.78 | 57.03 | 60.98 |
| C2 wall tok/s | 91.35 | 97.88 | 90.55 | 91.62 | 96.28 |
| C3 wall tok/s | 115.23 | 103.51 | 99.36 | 116.79 | 121.57 |
| C4 wall tok/s | 124.92 | 107.41 | 98.39 | 128.86 | 140.70 |
| All waves, wall tok/s | 105.89 | 101.51 | 94.33 | 107.41 | 114.71 |
| Median first token, ms | 611 | 543 | 595 | 582 | 575 |
| p95 gap between updates, ms | 38 | 146 | 164 | 36 | 32 |
| Longest gap, ms | 91 | 401 | 470 | 102 | 83 |
| GPU J/output token | 3.79 | 3.24 | 3.41 | 3.81 | 3.74 |
| Fresh 16K: median TTFT, s / tok/s | 6.131 / 2,607 | 6.258 / 2,548 | 6.251 / 2,551 | 6.075 / 2,629 | 3.603 / 4,426 |
| Fresh 32K: median TTFT, s / tok/s | 12.192 / 2,616 | 12.379 / 2,579 | 12.377 / 2,578 | 12.153 / 2,628 | 6.990 / 4,567 |

**A simple client-count switch has little room on this mix.** Replace only the C1 wave durations in each off run with the matched K=5 durations. Even with free switching, throughput rises just 2.7% / 2.5%. Replacing C1 and C2 gives 4.8% / 2.1%. These are offline estimates for those two rules, not a limit on per-request adaptation. E61d tests whether the target can skip enough low-confidence rows *inside* the expensive batches.

Use the E61b fit for the first four launches. The last column is a separate reference: packed `el8`, 219 GPU / 165 CPU experts, 8,192-token chunks and a 262,144 × 4 pool. Several settings change together. No K=5 run used this capacity. The fixed candidate lost on the smaller matched fit, so it did not advance to full-size stress, retrieval or soak.

After C2–4 prefix checks, flush and run [prefill](../../scripts/bench-prefill.py) with seed 6114, three fresh prompts each at 16K and 32K (median actual 15,989 and 31,924 tokens). Flush once more. Use [E58 requests](../e58/traffic.py) with two extra tasks, `a monotone queue for rolling maxima` and `a prefix trie with deletion`. Repeat widths 1, 2, 3, 4, 4, 2 three times with no further flush. Assign families cyclically in submission order starting with Rust, then Go, then math at the start of each successive cycle. Advance each family's own index from 0 to 11. Wait for the slowest in each wave. These forced 448-token replies measure delivery, not correctness or continuous slot refill.

Divide output tokens by summed wave seconds. Integrate both cards' 500 ms power samples over the mixed stage by trapezoids. Across all five launches: peak 252.3 W and 85.75 °C, minimum sampled free VRAM 215 MiB on the qualified reference. No timed swap-outs, sampled thermal slowdowns, OOM kills or kernel alerts. Startup included swap-outs. CPU checks ran during loading, outside the measured stages.

## E61c: verification dominates at four clients

**The same 24 verification rows bought twice as many tokens on code.** Each of four clients supplied an anchor and five proposals from [1214's own MTP layers](../../plan/RESEARCH.md#dspark-can-vary-verification-work-independently-of-draft-depth). At full width the target kept all five proposals on 370/524 coding turns but just 94/876 fixed turns. These workloads also differ in sampling and stop rules. This is a reason to test per-request confidence, not to classify every coding request as easy.

| K=5, full-width steps only | Steps | Rows/step | Draft ms | Target check ms | Total ms | Tokens kept per client per step |
|---|---:|---:|---:|---:|---:|---:|
| Fixed C1 | 273 | 6 | 1.97 | 42.52 | 44.90 | 2.89 |
| Fixed C2 | 279 | 12 | 2.16 | 86.54 | 89.16 | 2.55 |
| Fixed C4 | 219 | 24 | 2.51 | 134.85 | 137.87 | 2.65 |
| Refilled coding C4 | 131 | 24 | 2.59 | 138.92 | 141.52 | 5.27 |

[Segment totals](segments.jsonl) use rank 0 CUDA events from `SGLANG_DSPARK_DEBUG_DUMP=all` on a separate launch. Read `/server_info` before and after each batch. Check the static graph key and actual row count, group by request ID and require each next prefix to advance by the committed length. Divide sums by step count. The histogram bins count lengths 1–6 including the target token. These are internal lengths, not client throughput.

Across **all** fixed C4 steps including drain, draft events totaled 0.882 s in 51.02 s of wall time. Even deleting that entire interval at unchanged acceptance saves only 1.73%. The uninstrumented [depth screen](#e61b-why-four-streams-change-the-result) needed 43.3% less time to tie off. A replacement predictor would have to improve acceptance or reduce verification work. A faster proposal alone cannot close this gap.

**Output audit.** On the greedy coding queue, take the opening code fence token from prefill. For each step append only the matching draft prefix and the target token, then stop at the first EOS. Decode with the snapshot tokenizer. All 16 responses matched the streamed text and all 3,377 completion tokens reconciled, including EOS. The server recorded 37 additional tokens beyond EOS, excluded from client rates. At [172 rejections before EOS](commit-audit.jsonl), the target token differed from the rejected proposal and the next prefix advanced correctly. The records count rejections by active width (1–4) and first rejected position (1–5). This checks visible output and prefix lengths. It cannot detect a stale internal cache entry that changes a later prediction.

### GPU 1 waits before the expert results arrive

| One diagnostic launch each, 208 GPU experts | Fixed C1 / C2 / C4 wall tok/s | C4 step span | GPU 0 idle before returns while GPU 1 waited | Return copies | Reductions after both arrived |
|---|---:|---:|---:|---:|---:|
| Ordinary | 56.20 / 75.60 / 110.25 | 36.60 ms | 13.69 ms | 0.071 ms | 0.46 ms |
| Ordinary, overlap disabled | 54.19 / 67.82 / 94.05 | 38.08 ms | 14.22 ms | 0.080 ms | 0.45 ms |
| K=5, SM120 guard intact | 58.68 / 49.71 / 60.37 | 129.72 ms | 82.97 ms | 0.244 ms | 0.99 ms |

Disabling multistream overlap on ordinary decode cost 14.7% at C4 in this order. K=5 still ran slower than that control. This does not estimate what unsafe overlap would save on K=5. The verification step handles 24 rows versus four on ordinary decode. Compare throughput, not raw step spans, to decide which wins.

**Protocol.** Use the [same fit](#reproduction), changing `DSPARK_K` to 5 when drafting. Launch K=5 with debug events, off with `SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=0`, then ordinary off. At each width flush, warm once, then use the [fixed workload](../../scripts/bench-decode.py) with distinct prompts, offset 6, 256 tokens, seeds 6100/6200/6300. Report the median. Repeat the 16-task refill queue separately. All 16 passed on all three launches. No timed swap-outs, OOM kills, kernel alerts or sampled thermal slowdowns. Some pages swapped in. Peak 220.7 W and 80.54 °C, minimum sampled free VRAM 5,231 MiB.

For [paired traces](handoffs.jsonl), flush before each seed-6100 replay. Start an eight-step CPU/GPU profile after 1.25 s at C1 or 2.65 s at C4, after all clients received a first token. Bracket with two unprofiled replays. At C4 profiling added 0.64–1.37 s relative to the mean of the neighbors. Never use profiled requests for throughput.

Match [E60d's reductions](../e60/dense.py) by ordinal and require overlapping execution on the same clock. Each ordinary step has 83 reductions and 40 page splits. K=5 has seven extra reductions and three extra splits before the five draft gathers. Match each of 40 pinned GPU 0 returns (10,240 bytes per row) to its next reduction. Intersect the interval from GPU 1 entering that reduction until copy start with gaps across **all** GPU 0 streams. `span` covers the first through last recorded GPU activity divided by eight. Times are ms per step unless labeled otherwise. `host_copy` covers transfers both ways, `engram_kernels` only named GPU kernels, not host reads. These measurements overlap and must not be summed.

### CPU jobs account for almost all of the four-client wait

Repeat the bracketed profiles on two more launches, K=5 then off. Change only the image to `c52ae2e4ae32`, which adds [KT queue timestamps](../e58/clock-queue.patch) to the base image. Align the jobs to GPU traces using [E58l.1](../e58/clocks.py). Across both widths and modes, all 1,280 returns matched. Count only execution that overlaps the idle interval above. The previous layer's deferred job is due now. The current layer's deferred job is due next. Do not add callback time to job time.

| Clocked launch, ms/step | GPU 0 span | Idle at handoff | Current job | Previous job | Unexplained idle |
|---|---:|---:|---:|---:|---:|
| Ordinary C1 | 18.98 | 2.85 | 1.74 | 0.29 | 0.82 |
| K=5 C1 | 48.95 | 23.40 | 16.73 | 6.17 | 0.51 |
| Ordinary C4 | 33.22 | 10.49 | 5.66 | 4.24 | 0.60 |
| K=5 C4 | 129.14 | 84.50 | 47.08 | 36.97 | 0.46 |

**At four clients CPU jobs overlapped 9.89 ms with drafts off and 84.05 ms with K=5.** This locates the wait, not the split between arithmetic and memory stalls inside KT. The clocked profiles are samples, not the same steps as the acceptance table. In the full-width CUDA event data the target alone took 12.72 ms per internally committed token on fixed C4 vs 6.59 ms on coding C4. E61d should test how much CPU work compact verification actually avoids.

All-GPU expert residency would remove this CPU dependency for both modes. It would still cost GPU time to run the experts and exchange results, and Engram reads may still touch storage. [E69 and E70](../../plan/ROADMAP.md#active-roadmap) must measure the gain over ordinary **TP3** decode before attributing any advantage to speculation. The engine also changes.

### Rejected drafts left no detectable trace in the next prediction

**Clearing rejected pair-state entries changed none of the six continuations or their recorded top-two anchor scores.** [Four passes](state.jsonl) on one isolated K=5 server used normal → clear → clear → normal. Each pass reproduced 1,152 output IDs. The two ranks produced identical logs. This tests two specific state paths on static verification, not every KV entry, sampling mode or the compact planner.

Use the E61b 64K × 4 fit and overlay `396feb89` with instrumentation in `DSparkWorkerV2` around `update_after_verify`. Flush before each group. Replay the E61b review and long prompts solo, then review, code, long and table together as input IDs. Use greedy sampling, ignore EOS and cap each response at 192 tokens. Match streams by group and prompt length, not by slot number.

- Engram: on every row check that the three history IDs equal the tail of the prior history plus the anchor and accepted proposals. Check the next prefix, history and bonus token against the reconstructed sequence. Each pass had 287 request rows in 166 graph steps, 166 rows with a rejection and 164 of those followed by another verification. Six rows ran after the client token budget was covered. Compare only the first 192 IDs per client.
- Pair state: after verification replace **only rejected even positions** in the eight-slot ring with zero keys and negative-infinity scores. Each clear pass changed 263 rows per rank at each of layers 2, 8 and 14. Source 20 uses ratio one and has no pair ring. The next block reads only its predecessor from the ring; later pairs come from its own inputs. Compare proposals, accepted lengths, bonus IDs and the two highest anchor logits and IDs at each step against both controls.

The probe synchronized both ranks to inspect state. Do not use it for speed claims or ship the clearing operation. Peak sampled power was 202.7 W and temperature 77.6 °C, with no sampled thermal slowdown.

## E61d preflight: the stock fit erased the cost of extra rows

**CPU check only.** At four clients and K=5 the target verifies at most 24 rows: four anchors plus 20 drafts. The pinned profiler's off-diagonal fit groups row counts by rounding to the nearest multiple of 64. All our counts map to zero. The table passes its positivity check but charges the same time for four and 24 rows.

To reproduce, give `sglang.benchmark.dspark_sps_profiler.build_additive_table_from_cells` every legal pair of client count `bs` (1–4) and total rows `M` (`bs` through `bs*(K+1)`). Use synthetic seconds `T = 0.010 + 0.002*bs + 0.001*M`. Pass cumulative products of K identical conditional probabilities per client to `compute_verify_token_budget`. For **every K from 1 to 5**, the stock fit chose all drafts at both 0.07 and 0.99 confidence. At K=5, C4, it predicted 32 ms at both ends instead of 22 and 42 ms. Calling the same fitter with `mbin_w=1` recovered the curve and selected zero and 20 extra rows respectively. This shows the planner can respond to cost, not that trimming will help real requests.

### E61d: compact verification needs per-request boundaries

The first compact server failed on both ranks at graph capture, before any user request. With K=5 each request can contribute one anchor and up to five drafts. A four-request graph can therefore have 18 rows instead of 24. Raising the memory budget would not fix either failure.

| Run | What happened at 18 rows | Isolated change |
|---|---|---|
| `sps-compact` | Engram asserted that all four blocks were six tokens long. | Locate each token in the request offsets refreshed on graph replay. Use that request's history and commit only after verification. |
| `sps-compact-r1` | Engram passed. The attention compressor still tried to repeat four request IDs six times. | Reuse the per-token request IDs and positions attention already calculated. Otherwise a pair can read the wrong request's state. |

Use [patches 0065 and 0066](../../patches/sglang/README.md#apply), or reproduce the original test by applying [compact.patch](compact.patch) to `396feb89`. Do not apply both versions. Run both checks inside the pinned image with that checkout mounted at `/sgl-workspace/sglang/python/sglang`. [Engram](check_ragged.py) compared four layouts against dense prefixes on CPU and CUDA graph replay, including a zero-length row and unused tail. All 66 live tokens per device matched exactly. Verification left history unchanged and the subsequent unequal commits matched. [Attention](check_attention.py) reproduced the second failure and checked three layouts at the compressor boundary with stubbed expansion. That check does not exercise the GPU attention kernels.

### E61d: four graph sizes priced 54 budgets

Both ranks captured all four graphs with the two changes together. Across **2,249 steady steps**, all 54 requested combinations of client count and row count matched the scheduler. [44 of 54 points](calibration.jsonl) ran a graph larger than the scheduled rows. At four clients, moving from six to seven rows took 87.35 → 158.21 ms. That seventh row selected the 12-row graph. Staying inside one graph did not reliably make a smaller budget cheaper.

| Captured rows | Static ms/step at full width | Compact budget points | Median of point medians, ms | Range of point medians, ms |
|---:|---:|---:|---:|---:|
| 6 | 54.83 | 18 | 86.15 | 62.25–98.14 |
| 12 | 143.14 | 18 | 145.97 | 115.83–178.74 |
| 18 | 190.89 | 12 | 205.44 | 178.22–251.52 |
| 24 | 237.54 | 6 | 243.04 | 235.68–261.62 |

Static used one point per width. Compact grouped different widths and budgets by graph size. Do not read across as a controlled speed comparison. The [frozen one-row fit](compact.json) had 4.24% median absolute relative error and 27.33% worst error **on its training points**. It can prefer a larger budget within a tier. Measure the choices on held-out requests before attributing any benefit to confidence. Compact profiling peaked at 148.7 W and 73.74 °C across the two cards. No sampled thermal slowdown, swap-outs or OOM kills during profiling.

### Calibration protocol

Use the [developer fit](#reproduction) at K=5. Calibration forces one committed token per step. Its numbers are **not** user decode rates or quality measurements.

1. On disposable loopback servers set `SGLANG_DSPARK_ENABLE_SPS_RECORD=1`, `SGLANG_SIMULATE_ACC_LEN=1`, `SGLANG_DSPARK_DEBUG_DUMP=reqs` and `SGLANG_RAGGED_VERIFY_MODE` to the mode under test. Run [calibrate.py](calibrate.py) inside each container, first with `static`, then with `compact`. Copy `/tmp/sps` out before destroying each container. Mount the first server's `static.json` read-only as the second server's `--speculative-dspark-sps-table-path`. Without an initialized table `schedule_layout` returns the cached uniform layout even if a budget was requested.
2. Run `sglang.benchmark.dspark_sps_profiler run` separately for each `--batch-size` from 1 through 4 with a distinct output stem. For `N = bs*K`, pass `--fracs` values `(j+0.5)/N` for `j=0…N−1`, then `1`. Verify actual scheduled lengths and padded graph sizes. The profiler's `batch_tokens` comes from the requested fraction, so the file alone cannot prove the pin worked.
3. In the pinned image run `python3 evidence/e61/fit_sps.py K c{1,2,3,4}.rounds.jsonl --out compact.json` with the numeric depth. The [offline fit](fit_sps.py) requires the complete grid. Freeze the table, remove simulation, recording and pins, and relaunch with `SGLANG_RAGGED_VERIFY_MODE=compact` and `--speculative-dspark-sps-table-path` pointing at the mounted table. Compare held-out step times, actual budgets and [completed work](../../plan/EXPERIMENTS.md#dspark-depth-and-shared-load) against fixed K and off. Never serve a synthetic table.

After the last compact point the HTTP endpoint rejected a `null` budget reset (400). All four round files were complete. We removed the container, checked the grid and fit the table offline. The [54 fit inputs](compact-rounds.jsonl) in place of the four round files reproduce `compact.json` byte for byte in the pinned image. Never reuse a calibration process for real traffic.

### E61d: the planner varied the work and preserved the tested state

On a fresh server, with simulation and forced budgets absent, repeat the [six-stream state control](#rejected-drafts-left-no-detectable-trace-in-the-next-prediction). Apply [state instrumentation](compact-state.patch) on top of [compact verification](compact.patch) for this test only. Set `/tmp/e61-mode` inside the container to `base1`, `clear1`, `clear2`, then `base2`. Clear only even positions **checked and rejected**, excluding drafts the planner never sent to the target. The bonus can equal an unchecked draft at a budget cutoff. Count a mismatch as a rejection only within the checked prefix.

| Active clients, one pass | Steps | 6 / 12 / 18 / 24-row graphs | Verified rows including anchors | Internal tokens committed |
|---:|---:|---:|---:|---:|
| 1 | 119 | 119 / 0 / 0 / 0 | 714 | 427 |
| 2 | 43 | 41 / 2 / 0 / 0 | 270 | 232 |
| 3 | 5 | 2 / 3 / 0 / 0 | 48 | 43 |
| 4 | 39 | 0 / 36 / 0 / 3 | 504 | 481 |

All [four passes](compact-state.jsonl) matched across both ranks. Per pass the planner checked 1,160 of 1,880 proposals, assigned unequal lengths on 64 of 206 steps and used no padding. All 376 history updates matched. There were 127 rejections, 126 with another internal prediction. Clearing 176 rejected entries per layer per rank changed none of the 1,152 visible IDs, proposals, verified lengths, bonus tokens or top-two anchor scores. Peak sampled power and temperature were 207.8 W and 80.33 °C. The probe synchronizes both ranks. These counts do not establish a speedup or equivalence to drafts off.

### E61d: fewer checks helped four streams, but they finished unevenly

**Compact verification recovered 70% of the fixed K=5 deficit at four clients.** It still trailed drafts off by 13.6%. The adaptive planner proposed five tokens per request in all cases. It changed how many the target checked, including *which requests* got the extra rows. It chose unequal lengths on 419 of 426 full-width steps. No user workload label was supplied.

| One diagnostic launch per mode, 64K × 4 | Off | Fixed K=5 | Compact K=5 |
|---|---:|---:|---:|
| Fixed C1 wall tok/s | 56.20 | 58.68 | 53.74 |
| Fixed C2 wall tok/s | 75.60 | 49.71 | 61.95 |
| Fixed C3 wall tok/s | unmeasured | unmeasured | 85.72 |
| Fixed C4 wall tok/s | 110.25 | 60.37 | 95.27 |
| Refill, correct programs/hour | 1,651 | 1,861 | 1,911 |
| Refill, median first token, ms | 600 | 866 | 793 |
| Refill, mean residual wait, ms | 51 | 111 | 102 |

On fixed C4 the target checked **1,188 of 8,520** proposals. It used six rows, including four anchors, on 382 steps. Those steps kept 2,203 of a possible 2,292 tokens (96.1%). Even perfect allocation within those same six rows could add at most 89 commits on those steps. The 38 twelve-row and six full-size steps kept another 431. No graph padding in this sample. Target time fell from 12.72 to **7.88 ms per internal commit**. But the first client finished 2.10, 2.40 and 2.82 s before the last, versus under 2 ms apart with drafts off. Summing the four clients' individual decode rates gives 120.06 tok/s and hides that tail. Use wall time for the decision.

The refilled code queue behaved differently. The planner checked **2,420 of 2,900** proposals at full width. It used all 24 rows on 105 of 145 steps. Target time fell only from 6.59 to 6.32 ms per commit. All three modes passed 16/16. The 2.7% gain over fixed K=5 is below the 5% target even before requiring both orders. This is a screen, not a full coding qualification.

**The calibration overestimated real step times.** Compare consecutive decode observations at unchanged width and row count, using the profiler's host interval, not the CUDA event duration. On the most common graph at fixed C4, the table predicted 76.09 ms vs 46.54 ms median observed (347 intervals). On refilled C4 code it predicted 236.11 vs 137.05 ms (75 intervals). Absolute error alone does not prove the planner ranked budgets incorrectly. Test the relative cost of adjacent graph sizes and the time to finish the slowest request before trying another confidence threshold.

**Output and cancellation.** All [16 reconstructed replies](compact-audit.jsonl) matched the streamed text and all 3,357 completion tokens including EOS. We excluded 39 internal tokens after EOS. Prefixes advanced correctly after 130 checked rejections before EOS. Count `correct_drafts + 1` as the commit length: the engine has already applied the cutoff. In a separate four-client run, disconnect the first stream after 20 content updates, then submit a 256-token replacement. The new request reused the vacated slot with all three peers still active, received its first token in 778 ms and completed. Each peer finished 512 tokens. This measures replacement latency, not the instant of cancellation.

Reproduce the [diagnostic](compact-diag.jsonl) with `SGLANG_DSPARK_DEBUG_DUMP=all` on the fresh compact setup above, without the state patch. Use the [E61c controls](segments.jsonl), fixture offset 6, one warmup then three 256-token runs at each width 1–4, seeds 6100, 6200 and 6300. Repeat the E61c greedy refill queue (HumanEval 64–79), then the disconnect test. Group steps by request ID before filtering by width. Peak 208.5 W and 79.53 °C, minimum free memory 4,650 MiB, no timed swap-outs, sampled thermal slowdowns, kernel alerts or OOM kills.

### E61d: compact verification halved the exposed CPU wait

At four clients, the [paired traces](compact-handoffs.jsonl) showed **35% less CPU expert work and 49% less GPU idle time at the handoff per committed token**. CPU jobs accounted for 8.82 of 8.87 ms on fixed K=5 and 4.45 of 4.53 ms on compact K=5. The [earlier ordinary C4 sample](#cpu-jobs-account-for-almost-all-of-the-four-client-wait) took 10.49 ms per four tokens, about 2.62 ms each.

| C4, eight steps per trace | Fixed K=5 | Compact K=5 |
|---|---:|---:|
| Target rows → internal commits | 192 → 82 | 48 → 47 |
| Current / inherited CPU job, ms per commit | 4.96 / 7.26 | 2.68 / 5.25 |
| Of that, exposed current / inherited wait, ms per commit | 4.83 / 3.99 | 2.47 / 1.98 |
| GPU 0 idle while GPU 1 waited for the return, ms per commit | 8.87 | 4.53 |
| Result copy, ms per commit | 0.024 | 0.017 |

Use the same clock image and bracketed profiles as E61c. Apply [forward markers](forward.patch) to each experimental checkout. Match the eight consecutive IDs in host and device annotations on both ranks to `forward_ct` in the server records. Each device marker followed its step's 90 reductions. All 1,280 copies across C1 and C4 matched the expected row sizes and CPU jobs. Multiply per-step times by eight and divide by commits in those exact steps. Job duration includes hidden work. Never add job duration and exposed wait. These short samples cover different token positions, not identical routes. At C1 both verified six rows every step, yet kept 21 vs 26 tokens. Do not infer a solo win from the trace.

Before tracing, run `long_prompt(16384)` from the [consistency probe](../../scripts/spec-consistency.py) with a cache flush before generation and again before scoring. On [20,552 prompt tokens](compact-long.jsonl), both modes agreed with the cold top choice at 189/192 positions, with one loss over 0.5 nats each. Compact predicted 73.34 ms per step vs 53.56 ms median over 51 consecutive intervals. No timed swap-outs, thermal slowdowns, OOM kills or kernel alerts on either launch.

### E61d: mixed throughput and pauses

**Compact K=5 delivered 6.3% and 20.5% more mixed tokens/s than drafts off, using 17.8% and 23.9% fewer GPU joules per token.** It won every solo and two-client wave. At four clients it won one of six waves in the first pair and all six in the second. The four-client result depends on the launch. Neither mode was instrumented for these runs.

| Same 48 prompts per launch, in run order | Off B | Compact A | Compact B | Off C |
|---|---:|---:|---:|---:|
| C1 wall tok/s | 57.03 | 72.95 | 74.99 | 56.61 |
| C2 wall tok/s | 91.62 | 107.21 | 112.29 | 87.54 |
| C3 wall tok/s | 116.79 | 125.99 | 130.37 | 115.33 |
| C4 wall tok/s | 128.86 | 122.42 | 138.50 | 119.54 |
| All waves, wall tok/s | 107.41 | 114.14 | 123.33 | 102.37 |
| Median first token, ms | 582 | 587 | 536 | 617 |
| p95 / longest interval between updates, ms | 36 / 102 | 92 / 453 | 77 / 397 | 40 / 88 |
| Gaps over 250 ms | 0 | 12 | 6 | 0 |
| Solo mean residual wait, ms | 8.65 | 22.91 | 22.36 | 8.67 |
| GPU J/output token | 3.81 | 3.14 | 3.00 | 3.94 |
| Fresh 16K TTFT, s / prompt tok/s | 6.075 / 2,629 | 6.285 / 2,542 | 6.266 / 2,553 | 6.155 / 2,598 |
| Fresh 32K TTFT, s / prompt tok/s | 12.153 / 2,628 | 12.378 / 2,580 | 12.350 / 2,583 | 12.217 / 2,613 |

The [E61c control B](mixed.jsonl) preceded [three new launches](compact-mix.jsonl). Use the same mixed protocol with the frozen table and compact patch only on the two candidates. Calibration and profiling ran on separate servers between launches. The pooled gain was 13.1% (10.8–15.3% conditional 95% interval). Sum the two launches per mode for each matched wave, resample wave indices with replacement within each width, and divide total off time by total compact time. Use Python `Random(6114)`, widths 1–4 in order, 50,000 draws. This interval describes prompt mix, **not** launch variance. The last control swapped in 2,506 pages during mixed traffic vs 195 in Compact B. No timed swap-outs, sampled thermal slowdowns, kernel alerts or OOM kills. Peak 238.3 W and 85.02 °C. Minimum sampled free VRAM 3,537 MiB.

**Separate confirmation on the last two servers.** After mixed traffic, flush and run `bench-decode.py` once for widths 1–4 with the diagnostic fixtures and seeds, then flush and repeat the same 16-task refill queue. Fixed C1/C2/C3/C4 wall tok/s, off → compact: 54.50 → 56.17, 68.64 → 67.82, 86.73 → 89.79, 100.53 → 98.99. The fixed C4 loss was much smaller here than in the diagnostic. Both passed 16/16. Correct programs/hour rose 1,557 → 1,912 and median completion fell 8.46 → 6.79 s, but median first token rose 625 → 790 ms and mean residual wait rose 55 → 102 ms.

**Why the first screen stopped:** solo residual wait rose more than 10 ms in both orders and both added excess time above 250 ms. The [pacing rule](../../plan/EXPERIMENTS.md#dual-profile-experiments) caught this cost. The small code screen did not establish a repeated ≥5% advantage over the best fixed policy. E61f tests completed work separately from delivery cadence. In E70 measure adaptive MTP on resident TP3 against its own control. In E64 price graph sizes on real requests and test whether favoring slower streams near completion reduces time to the last answer without costing useful throughput.

### E61d: every program started later and finished sooner

Measured **from each request's own submission**, the first token arrived later but the complete answer arrived sooner for all 16 programs. The median paired saving was 1.56 s (range 0.23–2.92 s). Both settings passed every test, and 13 program files were identical. [Per-task measurements](paired-refill.jsonl) match task ID, prompt hash and seed in `off-depth-mix-c` and `k5-compact-mix-b`. These are the same two launches reported above, not a replication.

The lead appeared before the queue ran out of work. The eighth correct answer arrived at **18.70 instead of 21.57 s**. Even the 13 identical programs (2,679 output tokens each way) saved a median 1.50 s per program. Task 69 shows the tradeoff: its first token took 1.40 s instead of 0.55 s, yet the same 216-token answer finished 0.23 s sooner.

| Four workers, immediate replacement | Drafts off | Adaptive K=5 |
|---|---:|---:|
| Wall time for 16 correct programs | 36.98 s | 30.13 s |
| Median time to first token | 625 ms | 790 ms |
| Median time to complete a program | 8.46 s | 6.79 s |
| Slowest program | 16.28 s | 14.27 s |
| Replies with a pause over 500 ms | 11 | 10 |
| Number of pauses over 500 ms | 12 | 16 |
| Sum of time beyond 500 ms per pause, across replies | 1.73 s | 1.59 s |
| Mean wait for the next update at a random instant in a stream | 55 ms | 102 ms |

**The queue gained 22.7% correct programs/hour.** The longest pause rose 16 ms. Updates carried 4.59 tokens on average versus 1.00. An agent waiting for a finished program benefits differently from someone reading a stream. This comparison used 208 GPU experts and 4,096-token chunks on **both** servers at 64K × 4. [E61f](../../plan/EXPERIMENTS.md#independent-coding-agents) retests against the 219-expert rollback at 262K × 4 with independent multi-turn sessions, in both launch orders.

### E61e: all 18 long gaps came after the first update

In the two compact runs, **all 12 four-client waves started three requests and then one**. The scheduler reported one running request and one queued at the first admission, even though the previous wave had returned to the client. In six waves the first three replies each waited over 250 ms for their second update. All 18 gaps ended before the last peer's first update. The longest later gap was 221 / 201 ms. In the matched controls no gap exceeded 103 ms, even though five of 12 waves also split.

| Four clients, 448 tokens each | Off B | Compact A | Compact B | Off C |
|---|---:|---:|---:|---:|
| Median time until everyone started, ms | 634 | 926 | 821 | 626 |
| Median first-to-last finish spread, ms | <1 | 2,437 | 1,530 | <1 |

To reproduce the [wave audit](admission.jsonl), start after the final 32K prefill in the server log. Consume TP0 prefill counts up to each scheduled width. Each admission records new, running and queued requests and pending tokens. Use the client clock within each wave: add the first gap to send time plus TTFT and compare with the latest send time plus TTFT. No cross-clock subtraction. The timing implicates admission but cannot identify whether the previous row was finished inside the scheduler. [Test one scheduler turn](../../plan/EXPERIMENTS.md#four-client-admission) rather than holding arrivals until all real users finish. This cannot explain solo cadence or interruptions when only one new request arrives.

### Four workers do not need to finish together

The 448-token waves above hold output length fixed to diagnose scheduling. In the coding test each worker takes the next task as soon as it finishes. **Judge the queue by correct programs per hour and individual response times.** Different finish times are expected. Waiting for the slowest worker matters only when a caller actually needs all four answers.

In the first 262K × 4 compact control (`k5-wave-stock-a`, one launch), the first four programs took 128–255 output tokens and finished 4.65, 5.49, 6.59 and 9.97 seconds after submission began. The client sent all 12 replacements within 0.30 ms of a finish. All 16 programs passed. At 4.65 s, task 68 replaced task 66. The three existing streams went quiet together from about 4.74 to 5.49 s. Task 68 delivered its first token at 5.59 s. That interruption is distinct from a long program simply needing more tokens.

The [overlap audit](refill-overlap.jsonl) counts each stream separately. Intersect each gap with the union of other requests' send-to-first-token intervals on the same clock. In the four matched 64K refill runs, those intervals covered 22.2% of streaming time but all 82 pauses over 500 ms. In the 262K compact control they covered 25.7% of streaming time and all 18 such pauses across 11 replies. Several paused streams can reflect one event. This timing identifies where to measure, not the cause. The one-turn test needs **four queued requests** and did not trigger on ordinary one-at-a-time refills in that control. [E60f](../../plan/EXPERIMENTS.md#recheck-earlier-pacing-decisions) tests interruptions independently.

### E61e: faster starts despite a wider finish spread

All four launches used **adaptive K=5** at 262K × 4, packed Engram, 204 GPU experts and 8,192-token chunks. Apply the [one-turn patch](admission.patch) on top of [compact](compact.patch), resulting overlay `bbc6790df`. Compare `E61E_DRAIN=0` with `1` in order 0, 1, 1, 0. The columns show pair A / reverse pair B. Both ranks reported a finished row on every eligible turn.

| [Six four-client waves per launch](e61e-bursts.jsonl) | Stock scheduling | One turn to retire a row |
|---|---:|---:|
| Admitted all four together | 0 of 6 / 0 of 6 | 6 of 6 / 6 of 6 |
| Median time until all four received a token | 893 / 969 ms | 604 / 603 ms |
| Pauses over 250 ms | 8 / 17 | 0 / 0 |
| Median first-to-last finish spread | 1.68 / 2.15 s | 2.43 / 2.44 s |
| Four-client wall tok/s | 127.75 / 119.14 | 135.41 / 135.16 |
| Separate immediate refill, correct programs/hour | 1,857 / 1,654 | 1,851 / 1,852 |

**The scheduler helped simultaneous arrivals.** All four started 32% / 38% sooner by the last first token. Every pause over 250 ms was between the first two updates while another caller waited to start. The wider finish spread did not prevent higher wall throughput. The original patch checked the queue shape but only logged whether the row was finished. The [guarded repeat](#e61e-a-finished-row-guard-helped-starts-but-lost-throughput) enforces that condition.

**No refill benefit established.** The patch never triggered during the [four refill runs](refill-overlap.jsonl). Each passed 16/16 programs. All 88 gaps over 500 ms overlapped a peer waiting for its first token. The second pair's throughput difference cannot be credited to a branch that never ran.

The [capacity test](e61e-stress.json) on `k5-wave-drain-a` finished four 253,314–253,875-token prompts with 256 output tokens each. The scheduler logged four concurrent decodes. Minimum sampled free VRAM was 1,122 / 1,129 MiB. The cards peaked at 90.01 / 86.43 °C with no sampled thermal slowdown. First tokens arrived 64–246 s after submission. This checks fit, not sustained responsiveness or retrieval. Test the unmodified launcher separately.

### E61e: a finished-row guard helped starts but lost throughput

**Leave this change out of both profiles.** On December 19 we added [one condition](finished.patch) to the admission trial above: the remaining row must report `finished()` before the scheduler yields. We repeated the same four launches with the guarded code loaded in both arms. The scheduler admitted all four short requests together in 12/12 candidate bursts vs 0/12 controls. It did not help agents replacing one finished task at a time.

| [Six C4 waves per launch](finished.jsonl) | Pair A, stock → guarded | Pair B, stock → guarded |
|---|---:|---:|
| Median time until all four started | 850 → 611 ms | 838 → 671 ms |
| Gaps over 250 ms | 8 → 0 | 6 → 0 |
| C4 burst wall tok/s | 133.59 → 129.73 | 132.73 → 123.32 |
| Separate refill, correct programs/hour | 1,853 → 1,852 | 1,848 → 1,833 |

Both ranks agreed on every logged decision. Each candidate yielded six times, never for a live peer. Each launch also tested three simultaneous arrivals of four requests behind a live stream, three cancellations and three staggered groups. Every live or staggered peer delivered at least 87 updates while newcomers had outstanding requests. All refills passed 16/16. The guarded capacity run completed four 253,314–253,875-token prompts with 256 outputs each and 1,140 / 1,129 MiB minimum free VRAM. The reason to hold is the **2.9% / 7.1% drop in burst throughput** with no refill gain. Unequal finish times did not count against it.

## The prefix cache changes the consistency check

The first pair stopped before timing. A diagnostic flagged any greedy token that lost by more than 0.5 nats when we fed the answer back through prefill. **Both modes flagged two of 768 tokens.** The [consistency probe](../../scripts/spec-consistency.py) is comparative: the flag alone cannot distinguish a rejection bug from a change of arithmetic. We kept the same margin and repeated both modes on fresh launches.

| 192 output tokens per prompt | Off: agree / over margin | K=2: agree / over margin | K=2 mean tokens per verification |
|---|---:|---:|---:|
| Copy code | 192 / 0 | 192 / 0 | 3.00 |
| Copy table | 192 / 0 | 192 / 0 | 3.00 |
| Code review | 185 / 1 | 182 / 0 | 2.53 |
| Document, 10,141 input tokens | 186 / 1 | 186 / 2 | 2.67 |

On the document, both modes emitted the same first 101 tokens. At positions 7 and 9 (zero-based), K=2 lost by 0.625 nats and off by 0.500. The second request reused 9,984 cached prompt tokens. That changed the final prefill from a large GPU pass to a short tail below the 1,024-row cutoff. The log reported 512 reserved tokens for this tail versus 2,304 after a flush.

Holding the K=2 output IDs fixed and flushing **between** generation and scoring reduced the maximum gap to 0.375. The off server then scored the same K=2 sequence from scratch. All 192 forced log probabilities and top choices matched the K=2 cold scores exactly. The two flags depend on the scoring path. This does not establish that all rejected drafts or other batch widths are correct.

## Reproduction

December 18, 2026. Recipe `a79fd893`, overlay `396feb89`, image `314749b5a268`, checkpoint `8108c1f4`, GPUs 0 and 1 at 300 W each. Use developer mode with packed Engram, D4, 16 CPU workers, 65,536 × 4, 4,096-token chunks, memory fraction 0.935 and `DSPARK_K=2`. Change only `DSPARK`. The launcher limits DSpark to 208 GPU experts. Use 208 GPU / 176 CPU in **both** arms, not the qualified 219 / 165 split. Both reported 278,528 pool tokens.

For the map, take `prior, _, served = calibration()` from [E56](../e56/replay.py), then `select(prior, prior, 208)`. Each layer's selected IDs must be a subset of `served`. Store the sorted IDs per layer using the [el8 map format](../../config/expert-map-el8-mix-219.json). Launch with `KT_NUM_GPU_EXPERTS=208` and `KT_EXPERT_MAP` pointing to this map.

After priming and `verify.py --context 65536 --skip-needle`, run `spec-consistency.py --max-tokens 192 --long-tokens 8192`. For the additional document check, flush, run `greedy` on `long_prompt(8192)`, save the input and output IDs, call `teacher_force` once with prefix reuse and once after a flush. Flush again before scoring the other arm's saved IDs. Verify the prompt IDs match before comparing.

[Launch data](screen.jsonl): pair `a` is diagnostic only. Pairs `b` and `c` ran K=2 → off and off → K=2. Run `PYTHONPATH=scripts python3 evidence/e58/traffic.py "$out/traffic.json" 1` and `scripts/bench-humaneval.py --output-dir "$out/code" --limit 16 --max-tokens 1024` on each server. For the paired interval, sum elapsed times across both orders by prompt, resample eight matched prompt indices with replacement 50,000 times, divide summed off seconds by summed K=2 seconds and take the 2.5th and 97.5th percentiles.

In `c`, add `verify-batch-consistency.py --same-prompt --flush-cache` at widths 2, 3 and 4, `bench-decode.py --runs 3 --warmup 1 --max-tokens 256 --fixture-offset 6 --seed 6100 --concurrency 1,2,4 --distinct-prompts` and `bench-prefill.py --runs 3 --tokens 16384,32768 --seed 6100` against port 8000. Minimum sampled free VRAM with drafts was 3,618 / 3,591 MiB. No timed swap-outs, sampled thermal slowdowns, OOM kills or kernel alerts. Startup did record swap-outs. Dependency resolution ran during `off-c` loading, before readiness. Do not compare startup times.
