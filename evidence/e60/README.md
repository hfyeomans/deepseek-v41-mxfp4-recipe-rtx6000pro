# E60: scheduling, first tokens and CPU callbacks

**E60a: keep the default interval at zero.** One decode round after every prefill cut the longest pause during a 32K arrival by about 64%. With three agents already streaming, it also increased p95 gaps from about 24 ms to 65–67 ms. [One midpoint round](#follow-up-yield-once-inside-a-four-chunk-prompt) avoided that large p95 penalty but increased total time in long pauses.

[E55g](../e55/adaptive/README.md#a-free-slot-exposed-a-multi-second-pause) saw a typical longest pause of 5.27 seconds when a 32K prompt arrived alongside one active stream. The p95 gap was only 16.5 ms. Measure both: one long interruption can disappear from p95.

## December 19: three independent TP2 comparisons

**Keep stock CPU unpacking, the 1,024-row cutoff and the default scheduler.** Ordered unpacking shortened first-token waits in four pairs, but [the fourth pair lost sustained throughput](#the-fourth-pair-started-sooner-and-finished-later). The 896 cutoff changes the arithmetic for a narrow range of prompts. The scheduling test only helps when a prompt spans four chunks and one other client is decoding. We tested each change separately.

Each initial comparison used four fresh servers in control → candidate → candidate → control order. We repeated that order for E60f. All pairs below report control → candidate. All used Flash-1214 on GPUs 0/1 at 300 W, packed Engram, EL8 219/165, D4, 16 workers, 262,144 × 4, chunks of 8,192 and drafts off. The recipe was `a79fd89`, the base overlay `396feb892`. The initial 12 launches and four E60f repeats matched the 65,653 control scores exactly and passed the C2–4 [prefix check](../../scripts/verify-batch-consistency.py). That check does not require identical replies. No sampled thermal slowdowns. The [promotion checks](../../plan/EXPERIMENTS.md#dual-profile-experiments) still apply.

### E60f: faster refills without changing the programs

Use the [standalone extension](#reproduce-the-standalone-comparison) at the original 1,024 cutoff. The [patch](prefill.patch) expands packed MXFP4 weights into BF16 in the order the dot product needs, only when KT receives **more than four rows**. Ordinary C1–4 decode keeps the original path. Do not assume this separates prefill from speculative verification or larger batches.

| [Four launches](e60f.jsonl) | Pair 1 | Pair 2 |
|---|---:|---:|
| Short C4 first token, median of 64 requests | 645 → 523 ms | 650 → 546 ms |
| Short C4 first token, leader / followers | 627 / 647 → 522 / 523 ms | 630 / 651 → 547 / 546 ms |
| Median finish of 16 short batches | 1.143 → 0.986 s | 1.150 → 1.033 s |
| C1 / C2 / C4 wall tok/s, 512 outputs | 60.73 / 94.24 / 111.34 → 60.21 / 95.50 / 115.02 | 59.43 / 83.96 / 100.81 → 61.24 / 94.34 / 116.04 |
| Fresh 16K / 32K first token | 3.588 / 6.972 → 3.441 / 6.825 s | 3.589 / 7.001 → 3.589 / 6.960 s |
| HumanEval C4 generation, including failures | 279.61 → 264.33 s | 306.01 → 267.89 s |
| Correct programs per generation hour | 2,060 → 2,179 | 1,882 → 2,150 |
| Tasks with earlier first token / earlier finish, out of 164 | 164 / 164 | 164 / 163 |
| Median saving per task, first token / finish | 71 / 339 ms | 121 / 873 ms |
| Gaps over 500 ms / replies affected | 61 / 53 → 5 / 5 | 95 / 68 → 5 / 5 |
| Gaps over 250 ms / full seconds across streams | 473 / 186.95 → 464 / 154.60 | 473 / 204.59 → 464 / 153.73 |
| Mean remaining wait for a coding update | 50.0 → 39.3 ms | 55.1 → 39.1 ms |

**The same work finished sooner.** Match `coding/samples.jsonl` by `task_id`. For each task, compare the time from sending the request to its first token and separately to its finish. All 164 replies and scored programs matched byte for byte, including misses 32, 50, 132 and 145. Each launch generated 30,354 tokens and passed 160/164. The only slower completion cost 1.7 ms. These are repeated measurements of the same tasks sharing a queue, not 328 independent trials.

**Refills still interrupt other clients.** All 166 gaps over 500 ms overlapped another client's send-to-first-token interval. None began after all clients had started in the fixed batches with no arrivals. At 250 ms the count fell just 1.9%, but the combined time in those gaps fell 17.3% / 24.9%. The change mostly shortened pauses. Sum full durations across `coding-stream.jsonl` for this measure. Pauses can overlap across streams, so these seconds do not measure elapsed time saved.

**The size of the throughput gain depends on the control.** Stock alone took longer on 150/164 tasks in pair 2 than in pair 1. In the [earlier E60b test](#e60b-qualification-against-the-shipped-image) the same extension delivered the first token sooner on 163 tasks in one order and 164 in the other. Only 58 and 159 tasks respectively finished sooner. The first-token improvement has been more consistent than the completion gain.

All four servers started with 238 GiB available. Startup swap-outs in 4 KiB pages were 1,013 → 3,526 and 45,752 → 6,223. No timed swap-outs. Of the second control's 52,560 timed page-ins, 49,979 fell **inside long prefill**, vs 432 inside coding (first to last one-second sample wholly within each stage). Host counters cannot identify which process read those pages.

Use the same held-out short prompts as E60b, one leader then three followers after 25 ms. The median **of batch medians** was 647 → 523 / 651 → 546 ms. For fixed traffic, flush before each of three batches per width and output limit (256, 512), using offsets 0/4/8 and seeds 6060/6160/6260. Report the median batch rate. Use three fresh prompts per prefill target, seed 6060, then flush before greedy four-worker HumanEval. In the records, `prefill` lists [seconds, prompt tok/s] at 16K then 32K. Memory counters list [startup, timed] deltas from the nearest one-second samples to first short send stage and coding end. Gap thresholds list [count, excess ms].

#### The gain repeated without heavy paging

In the [third pair](e60f-repeat.jsonl), stock read back **458** pages during timing, fewer than the candidate's **820**. During coding alone the counts were 117 and 341. Both started with 238 GiB available and neither swapped out during timing. Stock still needed 303.88 s to generate the same 164 programs vs 268.07 s with ordered unpacking. Heavy paging on the second control cannot explain this repeat.

| Third pair, packed reader | Stock | Ordered |
|---|---:|---:|
| Short C4 first token, median | 650 ms | 542 ms |
| C1 / C2 / C4 wall tok/s, 512 outputs | 58.79 / 90.82 / 100.74 | 60.90 / 93.80 / 115.31 |
| Fresh 16K / 32K first token | 3.656 / 7.017 s | 3.587 / 6.968 s |
| Fresh 16K / 32K prefill tok/s | 4,371 / 4,544 | 4,437 / 4,582 |
| Correct programs/hour, 160/164 on both | 1,895 | 2,149 |
| Gaps over 500 ms / replies affected | 73 / 56 | 11 / 11 |
| Full seconds in gaps over 250 ms across streams | 203.65 | 155.17 |

[Pairing each task](e60f-paired.jsonl) shows all 164 started and finished sooner, saving a median 116 ms to first token and 751 ms to completion. All 84 half-second gaps overlapped a peer waiting for its first token. None occurred in steady fixed batches. The offline Hyperflare cache check overlapped part of `ordered3`'s C4 **256**-output test. The 512-output test and coding ran afterward. Keep the 256 result flagged.

**Where it helps.** Across all eight launches the 112 short and boundary responses matched by hash. At 927 uncached rows, just below the GPU cutoff, solo TTFT fell from 2,321 → 1,467 / 2,413 → 1,487 / 2,375 → 1,451 / 2,258 → 1,443 ms. At 1,097–1,098 rows, already on GPU, each pair differed by less than 6 ms. Measure 896 against this faster CPU path if we adopt it.

#### The fourth pair started sooner and finished later

**Hold E60f.** With [the candidate launched first](e60f-repeat.jsonl), 161 of 164 tasks reached their first token sooner but only 56 finished sooner, measured from each request's own submission. The median task saved 42 ms to first token and lost 382 ms to completion. Both runs generated the same 30,354 tokens, replies and programs, with the same 160 passes. The slowest regression on a single task was 1.40 s.

| Fourth pair, packed reader | Stock | Ordered |
|---|---:|---:|
| Short C4 first token, median | 588 ms | 539 ms |
| Fresh 16K / 32K first token | 3.592 / 6.973 s | 3.462 / 6.861 s |
| Fresh 16K / 32K prefill tok/s | 4,431 / 4,577 | 4,618 / 4,653 |
| C1 / C2 / C4 wall tok/s, 512 outputs | 60.85 / 93.68 / 114.57 | 59.10 / 88.38 / 100.69 |
| Coding gaps over 500 ms / replies affected | 61 / 53 | 26 / 24 |
| Correct programs per generation hour | 2,061 | 1,981 |

**Where the 11.25 s went.** [Count elapsed time once](refill_clock.py), even if several callers are waiting. The first row takes priority. For the gap check, count only complete intervals between text updates when all four streams have started and none has sent its last text. This excludes late usage messages.

| [Generation clock](e60f-clock.jsonl) | Stock | Ordered | Change |
|---|---:|---:|---:|
| At least one request awaiting a first token | 75.88 s | 68.32 s | −7.56 s |
| Four open requests, all started | 200.46 s | 218.90 s | +18.44 s |
| Remaining time, including drain | 3.16 s | 3.53 s | +0.37 s |
| Total generation | 279.50 s | 290.75 s | +11.25 s |

The mean gap entirely inside four visible streams grew from 27.61 to 30.14 ms. Across all eight launches, all 337 coding pauses over 500 ms overlapped a peer waiting to start. None appeared after everyone started in the fixed controls. Fewer long pauses can coexist with slower ordinary updates. Recompute from the repository root with `python3 evidence/e60/refill_clock.py results/e60f/{original,ordered}{1..4}`.

**Why the pooled gain is insufficient.** The [four pairs](e60f-paired.jsonl) together delivered 1,971 → 2,112 correct programs/hour, but the fourth lost 3.9%. C2 and C4 both lost more than 5% at **both** output lengths. All 18 fixed batches matched admissions, prompt hashes and seeds in that pair. All six C4 batches reached the last first token sooner (median saving 120 ms), then needed a median 1.34 s longer to finish. Coding page-ins were 463 → 445 with no timed swap-outs. Both images had fast and slow launches. These tests identify when the loss occurred, not its cause.

Offset 8 wraps to offset 0 in the eight-prompt fixture. The middle batch was slowest in all 16 comparisons per width (eight servers × two lengths). Its median deficit against the mean of the outer rates was 6.2% / 20.7% / 16.3% at C1/C2/C4. Prompt group, seed and position changed together. [E60f.1](../../plan/EXPERIMENTS.md#e60f1-can-scheduler-placement-explain-the-throughput-swings) crosses the inputs and varies scheduler placement within each server. The ordered lookup does not run during ordinary C1–4 decode. Require repeatable performance before running the full safety checks on both readers.

#### Slow periods occur on both images

**The stock server can lose about 8% of its coding throughput against itself.** We matched 27,344 gaps between text updates across the eight E60f launches and both earlier [E61f drafts-off controls](../e61/README.md#e61f-independent-coding-agents-at-262k--4). The earlier controls used the same image, overlay, recipe, boot and resolved settings as E60f stock. All ten launches produced the same 164 answers and passed the same 160 tests.

Four launches alternated between ordinary streaming and **13.3–14.3% longer gaps** (median in slow periods). On `ordered4` the two complete slow stretches lasted 64 seconds each, separated by 32 seconds near the median. On `original4` no two-second window exceeded the median by even 1%. The effect was already present in `agent-off-b`, before this CPU experiment.

| [Observed pattern](e60f-periods.jsonl) | Stock launches | Ordered launches | Correct programs/hour, stock → ordered |
|---|---|---|---:|
| No slow periods | original1, original4, agent-off-a | ordered1, ordered2, ordered3 | 2,060 → 2,159 |
| Recurring slow periods | original2, original3, agent-off-b | ordered4 | 1,890 → 1,981 |

Ordered unpacking looks about **4.8% faster within each group**. We grouped runs by their observed speed *after* measuring them, with just one alternating ordered run. This cannot establish cause, remove the fourth pair, or qualify a default. It does tell us to test for a change in speed within each launch before crediting a scheduler setting. Neither GPU reported thermal slowdown during the eight E60f runs. We lack simultaneous CPU clock and memory-bandwidth data for those runs.

**GPU clocks did not fall during the slow stretches.** In the three alternating E60f runs, mean GPU 0 utilization fell 4.2–7.0 percentage points while GPU 1 stayed above 93% on average. The two cards drew 16–27 W less combined. Mean compute clocks rose 4–10 MHz on both cards and memory clocks held at 13,365 MHz. This fits an upstream wait, but these samples cannot tell whether CPU computation, scheduling, memory or synchronization caused it. High utilization on the peer does not tell us how much useful work it did.

For the [GPU comparison](e60f-period-power.jsonl), align each half-second `coding.csv` sample to `coding.start` in the host time zone. Keep only two-second bins whose preceding and following bins have the same classification. The entire time outside generation between `coding.start` and `coding.end` was ≤1.01 s. Shifting the origin by that much cannot change any retained sample's classification. Report means over all retained samples per GPU, including low utilization, in device order 0, 1. The samples cover the whole interval, including prefills, and are not kernel timings.

**Reproduce:** `python3 evidence/e60/refill_clock.py --periods results/e60f/{original,ordered}{1..4} results/e61/agent-off-{a,b}`. Join a stream to its task by the unique, unrounded first-token time. Require identical text, update count and completion length. Match by task and gap index, retaining only whole gaps within four visible streams in every run. For each launch group gaps by start time in two-second windows with more than 20 observations. Compare their summed duration with the median sum for those **same gaps** across launches. Each bin stores `[start seconds, count, percent above median]`. A 7% marker separates the stretches. Using 5% or 10% selects the same four launches. Compute each group's rate from total passes divided by total generation hours. The windows share work and are not independent trials.

#### E60f.3: large free blocks separated the ten coding runs

**The four runs with slow periods had the four lowest counts of large free blocks.** Their median counts ranged from 478 to 2,179, versus 2,843 to 6,121 in the other six. Total free RAM did not separate them. For example, `original2` had 57.67 GiB free and 478 large blocks, while `original1` had 57.58 GiB free and 2,843. All ten recorded zero new direct compaction stalls during coding. That counter does not measure background work.

The [same host logs](free-blocks.jsonl) cover the four decisions below. Each cell pairs the stage's median free block count with a rate in wall tok/s. Compare **within a row**. Work, output length and placement differ across rows. These are observations from the original launches, not reruns with a fix.

| Decision and workload | Fewer blocks: count / rate | More blocks: count / rate |
|---|---:|---:|
| E60f ordered, fixed C4 512 outputs, pair 4 vs pair 3 | 2,166 / 100.69 | 4,342 / 115.31 |
| E60e 896, two-stream control, first vs second launch | 1,048 / 66.86 | 4,281 / 76.23 |
| E61d adaptive, E61f fixed-length C4, A vs B | 0 / 84.62 | 3,144 / 96.43 |
| E61f drafts off, same C4, B vs A | 635 / 105.16 | 6,126 / 119.59 |
| E58j early placement, C4 before restore, live17 vs live14 | 2,585 / 155.62 | 3,148 / 167.95 |
| E58j previous placement, same C4, live15 vs live16 | 1,778 / 149.08 | 4,085 / 163.67 |

**The controls can benefit too.** In [E58j](../e58/README.md#earlier-placement-cut-cpu-traffic-in-both-live-comparisons), early placement won the first pair and the previous controller won the second. Both times the winner had more large blocks. In [E61f](../e61/README.md#e61f-independent-coding-agents-at-262k--4), drafts off won sustained C4 even in the pair where it had fewer large blocks. Fixed K=5 had 4,817 and 5,115 blocks yet delivered only 59.27 and 60.01 tok/s. Do not use a block threshold to select a recipe. For placement, still measure [the fifth caller's wait and cache reuse](../e58/README.md#e58l4-the-pages-came-back-but-the-fifth-caller-waited).

**What to test next.** Linux can spend CPU time moving pages together to make large free blocks. On [Linux 7.2.6](https://github.com/gregkh/linux/blob/v7.2.6/mm/compaction.c#L3236-L3254), an unsuccessful proactive pass can defer the next attempt for 32 seconds (500 ms × 64). This fits the quiet intervals in `ordered4`. It does not explain a 64-second busy interval or prove that the daemon ran. Historical logs combined the 2 and 4 MiB blocks, so we cannot reconstruct the [exact fragmentation score](https://github.com/gregkh/linux/blob/v7.2.6/mm/vmstat.c#L1130-L1141). [Measure the daemon directly](../../plan/EXPERIMENTS.md#tp2-slowdown-checks-before-freeze) before considering a fix. Do not filter launches or change host settings based on this association.

**Reproduce:** `python3 evidence/e60/fragmentation.py` joins 32 stage windows across 22 launches to one-second `host-memory.csv` samples between the first and last GPU timestamps. `blocks` counts free blocks of order ≥9 in the Normal zone. At 4 KiB per page, each holds at least 2 MiB. `share_floor_pct` is the median of 2 MiB × count divided by system free RAM, as a percentage. The stage includes all widths for fixed tests and prefill for E60e controls. Repeated stages share launches. We identified this pattern after looking at speeds, so the comparison needs new observations.

#### E60f.1–3: compaction tracked slower decode across scheduler placements

**Keep automatic scheduler placement.** Across [four launches](e60f-placements.jsonl) we kept 160 batches with one uncached leader followed by the rest together, and recorded six different admissions separately. We crossed two prompt groups, two seeds, two widths and five scheduler placements per launch. No fixed placement saved 5% on both images in both orders. The best C4 saving on either stock launch was 3.59%. On the ordered image, putting the owner on CPU 27 and its peer on 21 saved 8.56% in one launch and **cost** 1.99% in the next.

**What followed the slow periods:** within each launch, match prompt hashes, seeds, width and admission. Time the interval from the latest first text to the earliest last text. Classify a batch as busy if `kcompactd0` consumed ≥80% of one logical CPU in every overlapping sample interval, quiet if ≤5% throughout. Keep mixed intervals separate. Compare median durations only in groups with both states. Each of eight comparable groups per width took longer when busy. These trials varied scheduler placement and sampled at temperature 0.2. **No busy/quiet pair matched every reply**, so different expert routes remain a confound.

| [Same input, busy vs quiet](e60f-placements.jsonl) | C2 | C4 |
|---|---:|---:|
| Busy / quiet / mixed batches | 22 / 53 / 5 | 21 / 52 / 7 |
| Median change in time streaming together | +10.99% | +15.51% |
| Range across comparable groups | +7.82 to +15.06% | +11.57 to +19.21% |
| Median paired change in DDR GB/s | −1.23% | −15.44% |
| Estimated socket traffic per text update | +8.47% | −0.21% |

**The workers were running.** [Host samples](e60f-host.jsonl) put the 16 KT threads on CPUs 0–15 throughout, with no observed moves. Both schedulers and the sampled helpers used 16–31, the other hardware threads of those same cores. All 217 daemon observations inside busy C4 batches also landed on 16–31. Across comparable groups, summed KT time runnable but waiting rose from 0.043 to 0.055 ms per second at C4. Scheduler wait fell from 0.272 to 0.188 ms/s. Neither approaches the extra elapsed time. A running worker can still spin, wait on memory, or compete with a sibling for execution resources.

Fabric and memory clocks held at 2,100 and 3,200 MHz. C4 worker frequency changed +0.20%, GPU clocks +0.29% / +0.20%. GPU 0 utilization fell from 43.6% to 39.5%, while GPU 1 stayed above 95% in the group medians. No thermal slowdown, new direct compaction stalls or swap-outs during these stages. Swap-ins did occur. For each batch, take deltas between the first and last internal one-second host samples. Divide mean HSMP GB/s by visible updates per second over that interval. Report the median of per-group percentage changes. This is sampled socket traffic, not a byte counter on the model. It does not rule out memory latency or a single busy channel.

**Why proactive compaction fits.** All four stages recorded large daemon scan counts with zero [demand wakes](https://github.com/gregkh/linux/blob/v7.2.6/mm/compaction.c#L3085-L3109). The [proactive path](https://github.com/gregkh/linux/blob/v7.2.6/mm/compaction.c#L2924-L2955) posts scan counts after the zone pass. Use thread runtime to time the work. At the host setting of 20, a [weighted node score above 90](https://github.com/gregkh/linux/blob/v7.2.6/mm/compaction.c#L2230-L2279) can start a pass when reclaim is idle. A pass targets a zone score ≤80 but can stop early. `ordered2` fell from 98 to 91 and stayed there. Three further busy periods lasted about 69 s each, separated by about 32 s. The [backoff](https://github.com/gregkh/linux/blob/v7.2.6/mm/compaction.c#L3236-L3254) explains the pause, not the length of the scan. The stage recorded 113,102,397 failed page migrations and 3,192,047 successful ones system-wide. Failures can count repeat attempts. These counters cannot name the pages.

**Why test cleanup timing?** [Startup cleanup](../../scripts/wait-ready.py) discards cached copies of ordinary weights. During the largest rise in free RAM before measurement, the estimated node score went 74 → 93, 92 → 97, 47 → 98 and 67 → 93 (nearest samples four seconds on either side). One launch was already above 90. [Delaying cleanup](#e60f3-delayed-cleanup-stopped-during-prime) hit pressure during prime. [Keeping the cache indefinitely](../t310/README.md) previously cost Engram space and prefill speed. [Releasing files during iteration](../e55/restart.md) added 21–54 s without freeing much.

**Reproduce:** `python3 evidence/e60/compaction.py <samples.jsonl> results/e60f/locality-{original1,ordered1,ordered2,original2}`. Use the [placement protocol](../../plan/EXPERIMENTS.md#e60f1-can-scheduler-placement-explain-the-throughput-swings). The local sampler records Unix and monotonic seconds (`t`, `boot_s`), Normal-zone buddy counts by order (`normal`), `proactiveness`, `/proc/vmstat` counters (`vm`), and `threads.kcompactd0` as CPU number followed by `/proc/<pid>/schedstat`. Zone weights in the reader are specific to this host. The [readout](compaction.py) flags missing coverage rather than treating it as quiet.

#### E60f.3: identical replies slowed during compaction

**The extra wait survived the text control.** Four [stock launches](e60f-replay.jsonl) reproduced 224/224 replies. In all three launches with both states, updates slowed at all 15 measured positions during heavy compaction. All 253 busy blocks exceeded their own quiet median by at least 5%. None of 580 quiet blocks did. Seven blocks mixed the two states. These observations share four launches and one set of prompts.

| Untraced C4 | Quiet → busy, ms/update | Paired change | Onset | Recovery | Slow/busy | Slow/quiet |
|---|---:|---:|---:|---:|---:|---:|
| Stock 1 | 30.63 → 34.40 | +12.32% | +13.31% | Between batches | 38/38 | 0/171 |
| Stock 2 | 30.46 → 34.44 | +12.99% | +12.67% | +12.37% | 60/60 | 0/148 |
| Stock 3 | 30.62 → 34.69 | +13.01% | +13.51% | +12.17% | 155/155 | 0/51 |
| Stock 4 | 30.53 → no scan | — | — | — | — | 0/210 |

**Read the edges as busy relative to quiet.** In stock 2 and 3, decode slowed when the daemon became busy and sped up when it stopped, within requests. Stock 1's scan ended between batches 4 and 5. Stock 4 stayed quiet. The repeat pair therefore met the [two-launch rule](../../plan/EXPERIMENTS.md#tp2-slowdown-checks-before-freeze) for one intervention. Only stock 3 recorded a demand wake (one), so we cannot label every busy period proactive.

**No evidence of a clock drop or a queue of CPU workers.** In all four launches the 16 workers together waited under 0.13 ms/s to run in the group averages, and their frequency held near 5.08 GHz. Neither scheduler process incurred major page faults in the sampled steady intervals. GPU 0 utilization fell from 51% to 46% while GPU 1 stayed near 97%. Neither card throttled. There were no swap-outs or direct compaction stalls during replay. Full memory pressure totaled 73, 690, 433 and 9,142 µs respectively. The quiet launch actually had the most.

Socket traffic fell from 83.4 to 82.1, 82.6 to 77.0 and 84.4 to 72.4 GB/s. Estimated MB per visible update changed **+10.1%, +5.3% and −3.6%**. HSMP samples the whole socket, including page migration. Divide mean sampled GB/s by mean updates/s in complete one-second intervals within the replay windows. More bytes per update are not necessary for the slowdown. These counters cannot separate shared-core interference from memory latency.

**What the loader pinned.** In the [repeat pair](e60f-pages.jsonl) the two containers each used about 137 GiB of shared memory. We matched the 40 CPU weight regions across both ranks on stock 3: 135.96 GiB of unique pages, registered directly with CUDA. In both runs the system recorded only 12 logical pins and 12 releases during replay. The container used no transparent huge pages in either replay. `kcompactd0` used 213.87 vs 0.003 CPU seconds. `khugepaged` used under 0.01 s in both. See [which controls reach these allocations](../../plan/RESEARCH.md#which-memory-controls-reach-tp2). Page counters use the container's `memory.stat` and host `/proc/vmstat` at one-second intervals. `decode` includes only complete intervals inside the measured blocks. Counts of failed migrations can include retries and cannot identify the pages involved.

**Excluded before timing:** a separate precheck (`replay-repeat-original1-split`) admitted the short four-way greedy fixture as 2 + 2 instead of 1 + 3. Its token IDs differed at 424/512 positions. The other three cases matched. This launch stopped before replay. Do not use the matched results to claim that answers are invariant to batch shape.

**Reproduce:** use the unchanged E60e 895-row prose case 0, greedy, seeds 6050–6053. Flush before each batch, send one 48-token leader then three followers 25 ms later. Require a single uncached 299 + 298 + 298 admission, 512 visible updates per reply and the four reference hashes from `stock5`. Run `python3 evidence/e60/compaction.py <samples.jsonl> results/e60f/replay-original{1,2}` and use `replay-repeat-original{1,2}` with the second sample file. In `blocks`, each row is the zero-based gap offset, Unix start and end in seconds, daemon state and mean ms per update over 32 gaps per stream. First take medians at each position within a launch. Report the median of position-wise ratios separately from the two median times. The [protocol](../../plan/EXPERIMENTS.md#tp2-slowdown-checks-before-freeze) defines excluded edges and transition windows.

#### E60f.4: GPU 0 waited longer for CPU experts

**The exposed CPU wait accounts for 3.57 of the extra 3.82 ms per step (93%).** The [first trace](e60f-ranks.jsonl) caught 960 quiet samples and no heavy scan. The second caught 674 quiet, 279 busy and seven mixed samples. It yielded 265 positions with both states. At every matched position GPU 0 waited longer on average for CPU results during compaction. This locates the delay in the serving path. It cannot separate slower CPU computation from delays in dispatch, memory access or synchronization.

| Second trace, mean ms per matched step | Quiet | Busy | Added |
|---|---:|---:|---:|
| GPU 0 graph span | 30.616 | 34.439 | 3.823 |
| Waiting for CPU expert work | 12.459 | 16.027 | 3.567 |
| Copying CPU results to GPU 0 | 0.262 | 0.263 | 0.001 |
| GPU 0 resident experts | 5.899 | 5.900 | 0.002 |
| GPU 0 gaps at Engram breaks | 1.005 | 1.211 | 0.206 |
| GPU 1 graph span, concurrent with GPU 0 | 30.619 | 34.442 | 3.823 |

The wait increased across all 40 layers. The largest mean increase, layer 17, added 0.202 ms (5.7% of the extra CPU wait). GPU 1's own CPU wait stayed at 0.018 ms. Its `other_gpu` bucket grew by 3.625 ms, consistent with [waiting for GPU 0](#e60d-where-the-second-gpu-waits). That bucket includes attention, dense compute and reductions. It does not isolate communication. Never sum the two ranks' spans.

**Tracing cost:** client gaps in trace 2 were 31.00 → 34.94 ms (+12.50%). Compared at like positions to each untraced launch with coverage, tracing ran 1.41–1.94% slower when quiet and 0.73–1.68% slower when busy. Use the untraced controls for performance. Trace 1's quiet CPU wait was 12.39 ms. Neither trace counts toward the onset and recovery requirement.

**Reproduce:** use the same replay with `PROFILE=developer KT_TIMELINE=1 KT_TIMELINE_SAMPLE=7 KT_TIMELINE_MAX_RECORDS=1280`. Run `python3 evidence/e60/rank_wait.py <samples.jsonl> results/e60f/replay-trace2` with both rank files under `raw/`. Pair the same graph key and replay number across ranks. Keep sampled steps at indices 16–495 while all four clients are decoding. Require a single daemon state from the earlier launch to the later synchronization. Match graph key and step position across batches, average within each state and position, then weight positions equally. For the layer check, apply the same subtraction to each rank 0 `layers[].cpu_wait` before summing. Trace 2 recorded 512 ticks in each of the first 13 batches and 506 in the last. All measured positions were present.

#### E60f.3: delayed cleanup stopped during prime

**Keep releasing the 46 ordinary checkpoint shards before the 9,205-token prime.** The [one local test](e60f-release.jsonl) aimed to release those cached pages after batch one. The pressure guard intervened during prime, before any timed batch. We stopped there. There is no reverse pair and no estimate of the effect on decode.

| From server readiness | Normal cleanup | Planned delay |
|---|---:|---:|
| Time until cleanup started | <1 ms | 1.167 s |
| Ordinary files resident before → after cleanup | 83.77 → 0 GiB | 82.03 → 0 GiB |
| Container pages scanned by background reclaim around cleanup | 0 | 593,565 |
| Host pages swapped out during cleanup | 0 | 174 (696 KiB) |
| Completed four-stream batches | 14/14 | 0/14 |

The control averaged 30.39 ms per update across 210 quiet blocks. The delayed run had already accumulated **56.434 ms of full host memory pressure** before cleanup started, with no swap-outs yet. The host still reported 86 GiB available, including reclaimable cache. Background reclaim and compaction are different operations. Neither host pressure nor swap counters identify the process affected. The two Engram shard residency counts stayed unchanged across each cleanup.

**Audit:** `event` records host snapshots at readiness, cleanup start and end, including `/proc/pressure/memory` full totals in µs. The guard sampled every 100 ms and stopped on swap-out, direct reclaim, <32 GiB available, or ≥20 ms cumulative full pressure after a roughly one-second interval with ≥10 ms. It also enforced a 115 s deadline. `before` and `after` are `fincore` resident bytes surrounding `drop_stale_shard_cache`. For reclaim, subtract the first from the last container `pgscan_kswapd` in `pressure_window` (five one-second samples starting just before readiness). The [protocol](../../plan/EXPERIMENTS.md#tp2-slowdown-checks-before-freeze) allowed no further intervention.

#### The fragmentation score flagged later compaction

**All 15 stages above the kernel's threshold saw heavy compaction within 120 seconds. None of the six below it did.** In five of those 15, the daemon was quiet throughout the preceding ten seconds. Sampling its current activity alone would have missed the risk. This is a retrospective check on one machine. It flags daemon activity, not the size of a slowdown or which recipe wins.

The [21 records](e60f-watermark.jsonl) cover four placement tests, seven replays including both traces and the normal cleanup control, two cutoff confirmations, four overlap checks and four peer transitions. Each had a complete stage and preceding sampler coverage. The earlier `stock5` and `low5` lacked that coverage. Exclude aborted stages, including delayed cleanup. Two stages had demand wakes, so the score cannot establish why every scan started.

**Readout:** take the median [weighted node score](compaction.py) in the ten seconds before the first GPU CSV timestamp, after warmup. At proactiveness 20 the Linux high watermark is 90. Observed medians were 91–99 or 82–89. No sample landed on 90. `first_busy_s` starts the first complete interval using ≥80% of one CPU for `kcompactd0` within the stage (0.001–60.138 s, or null). `busy_s` totals such intervals across the whole stage. All stages lasted at least 136 s. [Check prospectively in E72a](../../plan/EXPERIMENTS.md#startup-through-first-use) without delaying requests or filtering slow launches.

#### E60f.5: keep the qualified control

The 12.3–13.0% longer intervals remain unresolved. Do not subtract that range from earlier comparisons: the original runs lack the same position-matched compaction measurements. Reopen these decisions only if a fix repeats on stock without tracing in both launch orders.

| Candidate | What the evidence still supports |
|---|---|
| [E60f ordered unpacking](#the-fourth-pair-started-sooner-and-finished-later) | Faster first tokens in four pairs, but pair four lost 12.1% sustained C4 throughput. Keep stock. |
| [E60e cutoff](#the-stock-control-also-slowed-down) | Keep 1,024. In one 512-output order the unchanged control improved more than the affected batches. All 540 planned natural answers passed. |
| [E61d adaptive verification](../e61/README.md#e61f-independent-coding-agents-at-262k--4) | Keep K=5 opt-in for solo coding. Even the best adaptive C4 median trailed the slower drafts-off control by 8.3%. Fresh 32K prompts also started later. |
| [E58j expert placement](../e58/README.md#earlier-placement-cut-cpu-traffic-in-both-live-comparisons) | Retain static EL8. A change in which controller wins on speed cannot resolve cache misses after a queued fifth caller. |

### E60e: 896 rows improved first tokens on the affected path

Compare 1,024 → 896 on stock KT. [Both orders](e60e.jsonl) tested code and prose, ten inputs per family, 895/896/960/1,023/1,024 uncached rows, C1 and one leader followed by three requests, 16 and 256 output tokens. That is 400 batches per launch. At C4 the row count is the **sum of the three followers**, excluding the 48-token leader. Match each input and output limit, take the median follower TTFT per batch, then the median paired percentage change. Keep 895 and 1,024 as controls.

| 896–1,023 rows unless marked | Pair 1 | Pair 2 |
|---|---:|---:|
| Solo / follower TTFT | −20.2% / −17.5% | −19.9% / −18.5% |
| Solo / four-client batch duration, 256 outputs | −4.64% / +3.79% | −4.85% / −4.51% |
| Unchanged C4 batch duration, 256 outputs | +5.12% | −0.13% |
| Time for 12 affected coding tasks | 59.77 → 54.38 s | 58.25 → 53.93 s |
| Separate C2 control, wall tok/s | 76.06 → 66.86 | 76.31 → 76.23 |

All four launches passed 19/20 padded HumanEval tasks (80–99), missing 93. The affected answers used 2,468 → 2,435 output tokens. [Scoring 68,748 predictions](e60e-quality.json) across 12 source documents gave ΔNLL −0.00259 nats/token and absolute cluster z 1.74. The change passed the loss check but did change scores. We excluded the partial run that miscounted literal control markers and verified all 520 chat lengths against the checkpoint encoder. Removing batches starting during the first candidate's CPU test window (04:34:33–04:36:53 UTC) moved the affected TTFT gains by less than 0.1 percentage point.

#### The stock control also slowed down

**The slower two-stream result does not require the 896 cutoff.** The original 66.86 tok/s at 896 preceded the CPU test window. In the [first stock repeat](e60e-controls.jsonl), two streams delivered **65.84 / 67.08 wall tok/s** before / after the long batches at 1,024. Both earlier stock launches exceeded 76. The image, overlay, boot, recipe and resolved stock settings matched. All 65,653 reference scores matched. This repeat rules out the cutoff as a necessary cause, but it does not tell us what caused the variation or whether 896 protects longer replies.

**Speed recovered within the same 896 launch.** In `low5`, the three early two-stream batches delivered 65.89–67.68 wall tok/s. After the long batches, the two with the same admission pattern delivered 75.48 and 75.27. The third admitted the requests separately. All 65,653 scores matched again.

The first 512-output comparison (`stock5` → `low5`) also reversed the earlier four-stream slowdown. At 895 rows, both servers used the same CPU path and all 24 replies matched. The median time from the last first token to completion **fell 10.36%** across those six paired batches. At 960 rows, where the cutoff changed the path, it fell 7.65% and none of the 24 replies matched. The unchanged control moved more than the candidate. Do not credit this gain to the cutoff or pool it with the 256-output results.

**Both [512-output orders](e60e-long.jsonl) finished sooner at 960 rows.** With 896 instead of 1,024, time until all four started fell 25.04% / 19.66%, and total batch time fell 8.92% / 3.99%. The unchanged 895-row control finished 10.53% / 0.16% sooner. Each cell has six batches. The second order supports a cutoff benefit. The first cannot isolate it. In the [second stock run](e60e-controls.jsonl), both early joined C2 batches delivered 67–70 tok/s. All three late batches exceeded 75. The other early batch split admission. None of the four stock-KT launches changed any of the 65,653 control scores.

**Count inputs, not page reservations.** `bench-decode.py --fixture-offset 3 --seed 6050 --concurrency 1,2,4 --runs 3 --warmup 1` uses 49, 45, 43 and 50 tokens, verified by matching prompt hashes to request usage in `fixed.json`. The scheduler rounds each uncached request up to a 256-token page for `#new-token`. A joined C2 logs 512 but processes **94** rows. Joined C4 logs 1,024 but processes **187**. Neither crosses 896. The KT wrapper checks the input tensor's row count. Use [dispatch traces](short.py) for path confirmation.

All 12 initial measured C2 batches and all six in `stock5` admitted both requests together. Three of four initial warmups and both repeat warmups split them. In the isolated `stock3` retest, all three attempts split. Exclude that incomplete launch. Record the warmup separately and compare like admissions: two prefills have separate startup costs even if they reserve the same total space.

#### The 896 cutoff saved a third of a second before all four started

**The longer finish in pair 1 also appeared on the unchanged path.** Compare the same inputs at 256 forced output tokens per request. Count from the first send to the last first token, then from there to the final response. Report the median of the paired differences for each interval separately. The medians need not sum.

| 1,024 → 896 cutoff | First order | Reverse order |
|---|---:|---:|
| Solo, affected: time to finish | −266 ms, 55/60 faster | −280 ms, 57/60 faster |
| C4, affected: time until all four started | −328 ms | −332 ms |
| C4, affected: time remaining | +654 ms (+9.46%) | −15 ms (−0.19%) |
| C4, unchanged 1,024 rows: time remaining | +615 ms (+9.41%) | −15 ms (−0.21%) |
| C4, affected: total batch duration | +343 ms, 22/60 faster | −393 ms, 53/60 faster |

All 80 replies in the 1,024-row C4 control matched byte for byte in both orders. The slowdown can occur without changing either the execution path or the text. The groups have different prompts and run at different times, so subtracting the control from the affected batches would not give a measured speedup.

**Changed text is a reason to check answers.** In each order at 256 outputs, 0/300 replies matched across cutoffs in affected batches (60 solo, 60 leaders, 180 followers). Repeating the same cutoff matched 300/300 on both paths. At 16 outputs, 126/300 matched across cutoffs. These requests forced generation even after a natural stop. On the separate coding test, only three of the 12 affected programs changed. #83 used equivalent counting formulas and #96 skipped two entries already marked nonprime. Both versions of #93 shifted vowels without swapping their case, failing the same check.

**All [540 planned answers](e60e-overlap.jsonl) stopped naturally and matched byte for byte across servers.** Each server handled 15 solo lookups and 30 groups of a counting request plus three lookups. Each group tested one of five boundaries, before or after the counter started streaming. The three followers always started before the counter finished. Both ranks streamed weights on 9/45 batches at 1,024 and 36/45 at 896, exactly as expected. All four launches reproduced the 65,653 control scores.

The first attempt (`stock7path`) stopped after three successive split admissions. All 75 answers were correct. Exclude that partial launch. In the four complete launches we retried only missed admissions, moving the active arrival 7 ms later per retry. The 26 extra batches added 104 correct answers. Minimum sampled free VRAM was 270 / 295 MiB. Repository checks ran during part of `low9path`. This test checks request isolation and stops, not timing, open-ended quality or long-context capacity.

**Reproduce:** `PYTHONPATH=scripts python3 evidence/e60/cutoff_pairs.py timing` reads the four raw launches under `results/e60e` and regenerates the [pair summaries](e60e-responses.jsonl). `same_first` counts solo requests or leaders. `last_pct`, `post_pct` and `wall_pct` measure time until everyone starts, time left and total duration. Run `long` separately for the 512-output controls. The [overlap check](overlap_answers.py) tests natural replies and dispatch on both ranks before any promotion. See [the protocol](../../plan/EXPERIMENTS.md#recheck-earlier-pacing-decisions).

### E60g: one peer gets more frequent updates

Apply [single.patch](single.patch) to the base overlay (`fc258ede2` after patching). Compare `--prefill-decode-interval 0` with `1` on that overlay only. The stock option alone does **not** provide this policy. The patch counts uncached rows once and rechecks live peers at each boundary. It allows a single decode between chunks only for four chunks, one live peer and an unmixed full preceding chunk.

Across [120 arrivals](e60g.jsonl), both ranks agreed on all 456 chunk records per rank. At 28K and 32K with one peer, the candidate inserted one decode at each of 36 eligible fixed boundaries across two launches. It inserted none at 16K, 24K or 36K, or in the fixed zero-, two-, three- and four-peer controls. At saturation the arrival had to wait for a slot. Each fixed cell used three trials per launch.

| 32K arrival, one streaming peer | Pair 1 | Pair 2 |
|---|---:|---:|
| Median longest gap | 5.279 → 1.725 s | 5.284 → 1.725 s |
| Whole gaps over 1 s, count / total | 2 / 6.842 → 4 / 6.719 s | 2 / 6.849 → 4 / 6.722 s |
| Mean remaining wait at a random instant, median trial | 1.713 → 0.640 s | 1.711 → 0.640 s |
| Median trial p95 gap | 22.9 → 27.4 ms | 22.3 → 36.5 ms |
| New caller's first token | 6.922 → 6.978 s | 6.927 → 6.979 s |

**The peer gets updates sooner but spends nearly as long waiting overall.** The queued joiner waited behind all four chunks. Both candidate cancellations showed one intervening decode, then none at the next two boundaries. Replacement requests completed. The intended departure test missed its target: even the earliest peer finished 364–420 ms **after** the new first token. A two-peer batch has no intervening decode, so shorter outputs alone cannot reliably force a mid-prefill departure. Exercise a real transition before qualification. Fixed prompt hashes matched, but some greedy outputs differed even between stock runs. Check known answers under overlap. No timed VRAM samples were recorded for E60g. This policy cannot trigger on the [single-chunk coding interruptions](../e61/README.md#e61f-independent-coding-agents-at-262k--4).

**[The departure repeat](e60g-transition.jsonl) separated finishing from disconnecting.** Each of four fresh launches observed one transition from two peers to one by the first boundary. Both ranks agreed. Stock inserted zero turns and the survivor waited up to 5.237 / 5.224 s. The candidate inserted three turns and reduced that to 1.727 / 1.726 s. In all 12 mid-prefill disconnects the abort remained pending at all three boundaries. Both ranks still counted two peers and neither mode yielded. The candidate's median longest gap stayed above 5.2 s in that case.

All 44 trials passed the six-record lookup, the survivor's ordered sequence and four replacement requests. Minimum sampled free VRAM was 286 / 273 MiB. This diagnostic covers a real finish and the limits of cancellation. It does not justify treating a pending abort as a free slot or adopting a new default. The full shared-load checks remain necessary.

## Which pacing decisions deserve another test?

**Why we reopened 896 and prefill-only CPU unpacking.** The numbers below recompute waits from the original streams. The [fresh launches above](#december-19-three-independent-tp2-comparisons) test whether those gains survive longer answers.

| Original control → candidate, ms | Pair 1 | Pair 2 |
|---|---:|---:|
| [896 rows, solo prose](#e60d-natural-prompts-896-starts-faster-but-misses-pacing), longest gap | 25.61 → 25.91 | 25.58 → 25.69 |
| Same prompts, mean wait for the next update | 8.47 → 8.73 | 8.37 → 8.76 |
| 896–1,023 rows, four clients, longest gap | 202.10 → 160.60 | 196.05 → 161.12 |
| Active peer during 8,192 + 1,023 arrival, median total time in gaps over 1 s | 4,395 → 2,977 | 4,391 → 2,978 |
| [CPU unpacking](#e60b-qualification-against-the-shipped-image), short C4 p99 gap | 80.34 → 61.67 | 70.75 → 63.35 |
| Same short C4 prompts, mean wait for the next update | 16.85 → 16.01 | 16.05 → 16.26 |

At 896, the apparent 32–38% solo prose p95 penalty cost **less than 0.4 ms** at a random instant while streaming. Three of 45 gaps exceeded 25 ms in either candidate run, versus two and one on stock. At four clients, 18/1,080 gaps exceeded 100 ms on each launch, none exceeded 250 ms. But the 16-token replies cannot tell us whether a program finishes correctly. With prefill-only unpacking, short C4 gaps over 75 ms fell from 13 and 4 to zero in 960 events per launch. The inconsistent sustained speeds and startup pressure still matter.

For the first three rows, filter `results/e60d/natural/{stock,low}{1,2}/natural.json` by size, family and width, pooling `requests[].gaps_ms` within each launch. For the fourth, sum whole `peer.gaps_ms` values over 1,000 per 9,215-token trial in `tails.json`, then take the median. For the last two, use only `case=short, width=4` in `results/e60b/qualify/{original,ordered}{1,2}/short.json`. Use nearest-rank percentiles and [E61a's time-weighted wait](../e61/README.md#reproduce-the-join-test). Long-decode summaries retained p95 but not the full gap sequences. The retest must collect those sequences.

## A shorter worst pause came with more frequent delays

December 17, 2026. Fresh launches in order: [off 1](off1/prefill.json), [on 1](on1/prefill.json), [on 2](on2/prefill.json), [off 2](off2/prefill.json). Each cell shows off → on. Each row per launch takes the median over three prompt sets × fresh, warm edit and evicted edit. These are **two launch pairs**, not 18 independent launches. For each arrival the client pools the streams' gaps from start to finish, including peer startup. TTFT is for the incoming prompt.

| Target · peers | Longest gap, seconds (pair 1 / 2) | p95 gap, ms (pair 1 / 2) | TTFT, seconds (pair 1 / 2) |
|---|---|---|---|
| 16K · 1 | 1.85 → 1.78 / 1.84 → 1.76 | 16.86 → 16.66 / 16.47 → 16.60 | 3.56 → 3.73 / 3.54 → 3.72 |
| 16K · 3 | 1.85 → 1.75 / 1.86 → 1.75 | 24.16 → 25.75 / 25.72 → 24.56 | 3.57 → 3.70 / 3.57 → 3.70 |
| 32K · 1 | 5.27 → 1.91 / 5.27 → 1.92 | 16.61 → 18.73 / 16.55 → 17.10 | 7.03 → 7.29 / 7.03 → 7.28 |
| 32K · 3 | 5.28 → 1.92 / 5.28 → 1.92 | 23.95 → 67.00 / 24.41 → 65.25 | 7.06 → 7.32 / 7.05 → 7.32 |

Taking the percentage change **within each matched arrival** before the median, 32K with three peers lost 1.72% / 1.86% in peer wall throughput and added 3.33% / 3.57% to TTFT. All 18 p95 comparisons went the wrong way. At 16K with one peer, TTFT increased 4.78% / 5.05%. With no peers, TTFT moved less than 0.2% at either size.

Both ranks confirmed a decode between chunks on **72/72 eligible boundaries** per enabled launch and zero when disabled. Neither mode decoded between chunks with zero or four initial peers. At four peers the typical longest gap still rose from 88–101 ms to 494–511 ms. The first peer got its first token sooner (774–775 ms → 305–309 ms). The upstream setting also applies to short prefills. The original client discarded gap timestamps, so these traces cannot locate the half-second pause relative to the long request.

All four launches matched the E55g prompt hashes, input lengths, one-token answers and 144 replayed peer continuations per launch. Each `rounds.json` lists the intervening decode widths per prompt in client order, verified against both ranks in `cadence.txt`. The CPU expert arenas had all 35,640,000 pages resident at both endpoints. No swap-outs during timed prefill, kernel alerts or sampled thermal slowdowns. Whole-launch swap-outs reached 50,843 pages. Minimum sampled free VRAM was 88/29 MiB across the two cards. This screen does not qualify a new default.

## Compare consecutive chunks with one decode round between them

Use the [E55g procedure](../e55/adaptive/README.md#reproduce-the-comparison) on recipe `8e15569` to preserve all 72 prompt hashes. Apply [cadence.patch](cadence.patch) **after** the E55g diagnostic patch. Leave admission prefetch off in every run. Use the recipe image, packed el8, 16 CPU workers, D4, 262K × 4, chunk 8,192, GPUs 0 and 1 at 300 W. No E59 kernel or callback changes.

Set `PROFILE=developer` and `EXTRA_SERVER_ARGS="--prefill-decode-interval 0"` or `1`. Run 0 → 1 → 1 → 0 in fresh containers. Verify the resolved interval in the server log. Repeat the prompt, peer, storage, thermal and residency checks from E55g. Match prompt hashes, token counts, peer digests and one-token answers across arms.

The probe logs one line per long chunk on each rank: wall-clock nanoseconds, prompt length, forward number, most recent decode forward number and its width. Between consecutive chunks numbered 10 and 12, the last decode must be 11 to count as an intervening decode. Compare both ranks. An idle scheduler iteration does not count. The client still has to receive the token sooner.

Evaluate 16K and 32K separately at one and three active peers. Zero and four peers are controls. Require smaller median longest gaps in both launch orders and no more than 5% loss in peer wall throughput, p95 gaps or time to first token. Keep the common qualification checks separate from this scheduling screen.

## Follow-up: yield once inside a four-chunk prompt

**The longest pause shrank in all 36 matched partial-load arrivals.** But all 72 affected streams went from two gaps over one second to three. The table reports medians for 32K arrivals, control → midpoint. Pause totals sum gaps over one second per stream. Percentage changes are medians of matched arrival changes.

| Peers · pair | Longest gap, s | Total in long pauses, s | p95 gap | Peer wall tok/s | Arrival TTFT |
|---|---:|---:|---:|---:|---:|
| 1 · 1 | 5.26 → 3.61 | 6.97 → 7.19 | −0.18% | −1.22% | +1.95% |
| 1 · 2 | 5.27 → 3.50 | 6.97 → 7.03 | −0.47% | −0.40% | +0.45% |
| 3 · 1 | 5.28 → 3.66 | 6.98 → 7.22 | +13.31% | −5.13% | +3.08% |
| 3 · 2 | 5.28 → 3.53 | 6.98 → 7.09 | +1.37% | −0.53% | +1.13% |

Pair 1 missed the 5% limit for three peers. Its 16K control also showed a p95 increase of 11.38% without an intervening decode, so the size of the p95 penalty is uncertain. The extra long pause and slower arrival repeated in both orders. At four peers the 32K longest gap stayed around 98–103 ms instead of reaching half a second.

Fresh launches: [mid 1](mid1/prefill.json), [base 1](base1/prefill.json), [base 2](base2/prefill.json), [mid 2](mid2/prefill.json). Run `python3 evidence/e60/paired.py` to verify both series. On overlay `8c1652c3` both ranks confirmed the single midpoint decode in all 18 eligible arrivals per enabled launch and nowhere else. Answers and peer digests matched E55g throughout. No timed prefill swap-outs, kernel alerts or sampled thermal slowdowns. Whole-launch swap-outs reached 36,200 pages. Free VRAM sampled as low as 30/31 MiB. Do not infer spare capacity from this screen.

Apply [selective.patch](selective.patch) after the cadence probe on an isolated overlay. Test 1 → 0 → 0 → 1 with both arms on that build. Yield only while peers can decode and the request is unfinished after another 16,384 uncached tokens. Expect exactly one intervening decode at 32K with one or three peers, none for the other inputs. Retain the per-peer gap arrays in the E55g client instead of popping them. Check the 32K benefit against the same limits and protect 16K, idle and full-queue controls, including the longest pause at four peers.

## E60b: separate kernel time from admission order

**Ordered MXFP4 unpacking cut short C4 time to first token by 16.15% and 16.74%.** All 32 matched batches started and finished sooner, with identical output digests. This was a win for 16-token replies. In the separate 256-token test, one order lost 6.33% C4 wall throughput and added 7.24% to p95 gaps. Keep the original kernel for decode.

December 17, packed el8, recipe `a79fd89`, overlay `396feb892`, [four launches](short.jsonl). The orders were original then ordered, and ordered then original. Each cell shows original → ordered. The same prompts repeat across launches. The two orders show the spread, not 32 independent server replications.

| Client metric | Pair 1 | Pair 2 |
|---|---:|---:|
| Short C1 TTFT, ms | 220 → 206 | 212 → 196 |
| Short C4 TTFT, ms | 660 → 553 | 623 → 519 |
| C4 leader / followers, ms | 638 / 662 → 553 / 554 | 604 / 624 → 520 / 519 |
| Short C4 wall tok/s | 53.95 → 65.95 | 56.11 → 69.52 |
| Short C4 p95 gap, ms | 39.69 → 33.15 | 39.38 → 31.92 |
| Solo 927–928 input tokens, ms | 2,304 → 1,428 | 2,245 → 1,372 |
| Solo 1,097–1,098 input tokens, ms | 1,264 → 1,264 | 1,265 → 1,263 |
| Fresh 16K TTFT, s (tok/s) | 3.626 (4,408) → 3.634 (4,399) | 3.632 (4,401) → 3.563 (4,486) |
| Fresh 32K TTFT, s (tok/s) | 6.980 (4,582) → 7.020 (4,556) | 6.983 (4,572) → 6.876 (4,652) |
| 256 outputs, C1 / C2 / C4 wall tok/s | 58.20 / 92.65 / 116.13 → 58.72 / 96.56 / 120.52 | 57.19 / 91.85 / 118.09 → 57.94 / 90.41 / 110.62 |
| 256 outputs, C4 p95 gap, ms | 39.44 → 38.38 | 40.18 → 43.09 |

The 31–58-token requests used CPU experts. Both ranks streamed all 40 layers for the 1,097–1,098-token solo inputs, where the gain disappeared. For three followers, 861–862 and 1,161–1,162 actual tokens both reserved 1,536. Only the larger wave streamed. Its leader still used the CPU, so the followers' shorter wait includes the faster leader. Different prompts on opposite sides of a cutoff cannot tell us where to set it. E60d needs identical inputs on both paths.

All 112 response digests matched within each pair, as did the fixed corpus and greedy probes. Same-prompt C2–4 passed on every launch. No timed swap-outs, OOMs, kernel alerts or sampled thermal slowdowns. Across launches, free VRAM reached 260 / 249 MiB, peak temperature 85.07 / 79.29 °C and busy median power 215–219 / 200–210 W. For 256 outputs the table takes the median of three run-level p95s. The second pair's C2 TTFT also rose 7.28%. These checks rule out promotion, but do not establish that ordered unpacking caused the longer-output loss.

KT calls the same multi-row path for C2–4 decode and short prefill. The [follow-up](#e60b-follow-up-keep-the-original-decode-path) separates those cases.

### Reproduce the short-prompt screen

Use the [E59d builds and launch checks](../e59/README.md#live-throughput-missed-the-repeatability-target) with `E59_MODE=plain` and `KT_GPU_PREFILL_LOG=1`. No scheduling overlay. Compare original → ordered → ordered → original. Run `PYTHONPATH=scripts python3 evidence/e60/short.py results/e60b/<label>/short.json` against the launched container, then three fresh 16K/32K prompts each (`bench-prefill.py --seed 60012`) and the C1/C2/C4 decode screen above. These are fresh prompts after the correctness suite, not an empty OS cache.

The primary measure is median client TTFT across 64 short C4 requests per launch. A leader starts 25 ms before three followers. Flush the prefix cache between batches, force 16 output tokens and check that the server actually admitted one then three. Report the leader, followers and eight separate solo prompts too. Four further batches per width and side of the streaming threshold test the path, not code quality. SGLang rounds each admission up to pages of 256 tokens in `#new-token`. Three 300-token prompts reserve 1,536 tokens, but 900 actual rows still use CPU experts. Check both ranks' streamed-layer logs before attributing any difference to CPU unpacking.

## E60b follow-up: keep the original decode path

**Advance to qualification for faster starts.** Median first-token time fell **18.84% / 17.04%** on four short prompts. All 32 matched batches started sooner by within-batch median. In 31 of 32 the last stream also finished sooner. On 927–928-token solo prompts the client saved about 0.91–0.93 s. The gain disappeared when both ranks streamed all 40 layers for a 1,097–1,098-token solo prompt.

[Four fresh launches](prefill-only.jsonl), December 17. Same packed el8, prompts, recipe and overlay as above. Each cell compares original → prefill only. Pair 2 ran the candidate first. TTFT is the median over requests. Finish time is the median over batches from the first send until all four replies ended.

| Client metric | Pair 1 | Pair 2 |
|---|---:|---:|
| Short C1 TTFT, ms | 225 → 196 | 226 → 210 |
| Short C4 TTFT, ms | 665 → 539 | 672 → 558 |
| C4 leader / followers, ms | 648 / 672 → 538 / 540 | 661 / 683 → 554 / 561 |
| C4 finish, 16 outputs per stream, ms | 1,175 → 994 | 1,199 → 1,060 |
| C4 wall, 16 outputs per stream, tok/s | 54.02 → 62.78 | 52.77 → 60.72 |
| Solo 927–928 input tokens, ms | 2,297 → 1,367 | 2,334 → 1,424 |
| Solo 1,097–1,098 input tokens, ms | 1,264 → 1,264 | 1,266 → 1,266 |
| Fresh 16K TTFT, s (tok/s) | 3.659 (4,369) → 3.463 (4,612) | 3.644 (4,386) → 3.636 (4,396) |
| Fresh 32K TTFT, s (tok/s) | 7.026 (4,552) → 6.852 (4,668) | 7.013 (4,560) → 6.989 (4,576) |
| 256 outputs, C1 / C2 / C4 wall tok/s | 57.74 / 92.50 / 117.52 → 59.31 / 93.67 / 118.48 | 56.55 / 83.99 / 102.93 → 59.00 / 93.25 / 117.72 |
| 256 outputs, C2 TTFT, ms | 540 → 430 | 614 → 430 |
| 256 outputs, C4 p95 gap, ms | 39.21 → 40.09 | 45.92 → 39.19 |

The second control was slower: C4 wall throughput on 256 outputs fell from 117.52 to 102.93 tok/s across control launches. The candidate stayed near 118. **Do not attribute a 14% decode improvement to the patch.** With first tokens excluded, C4 decode changed −1.23% / +12.03%. Neither sustained decode nor 16K/32K showed a repeatable 5% gain.

Both pairs matched 112/112 response hashes. Each launch matched the fixed scores and greedy outputs and passed same-prompt C2–4. No timed swap-outs, OOM kills, kernel alerts or sampled thermal slowdowns. Sampled free VRAM reached 260 / 249 MiB, peak temperatures 83.97 / 78.12 °C and busy median power 210–218 / 191–203 W. The [standalone comparison](#e60b-qualification-against-the-shipped-image) tests the speedup without the diagnostic build.

**Why the width test works here.** With four slots and drafts off, a decode step has at most four rows. The [patch](prefill.patch) uses the [ordered BF16 lookup](../e59/ordered.patch) only above four rows in the **whole KT call**. One expert can see a single row even during a large prefill. This also leaves very short prompt tails on the old path. More slots or speculative verification would invalidate the assumption.

Apply `prefill.patch` instead of `ordered.patch` to the E59a source. Run `bash evidence/e60/check-width.sh <patched-source-root>`, rebuild the AVX512 BF16 extension and repeat the [fixed-route replay](../e59/README.md#reproduce-the-fixed-route-comparisons) with label `prefill`. The gate, up and down projections used the original lookup at widths 1–4 and ordered at 5, 110 and 111, across the matrix kernel boundary. Both lookups matched 8,192 scalar lane checks each. [Graph outputs](prefill-graph.jsonl) matched all 11,468,800 C1 and 45,875,200 C4 elements, including deferred work.

Repeat the short-prompt screen above in the same order. Both images use plain callbacks. The primary outcome is lower short C4 TTFT, not higher decode throughput. Check when the last stream finishes too: a faster first token can hide a slower reply.

## E60b qualification against the shipped image

**Keep the shipped kernel.** Four short requests started 19.15% / 15.33% sooner. The median first token improved in 32/32 matched batches and the last reply finished sooner in 31/32. But correct programs per generation hour changed **−3.11% / +2.77%** and both orders missed at least one p95 limit. Stop before stress, retrieval and soak. This is a repeatable short-prompt gain, not a qualified replacement.

[Four launches](qualification.jsonl), December 17. Stock → prefill only in each cell. The second pair ran the candidate first. Same Flash-1214, packed `el8`, four slots, chunk 8,192 and 300 W/card as the screen. Fresh fixtures, no layer timing or callback probes.

| Client metric | Pair 1 | Pair 2 |
|---|---:|---:|
| Short C1 / C4 TTFT, ms | 210 / 646 → 203 / 522 | 221 / 638 → 203 / 540 |
| Short C4 finish / p95 gap, ms | 1,143 / 41.72 → 1,009 / 42.07 | 1,117 / 37.63 → 1,031 / 41.94 |
| Solo 927 input tokens, ms | 2,307 → 1,432 | 2,310 → 1,445 |
| Solo 1,097–1,098 input tokens, ms | 1,265 → 1,262 | 1,262 → 1,264 |
| Fresh 16K TTFT, s (tok/s) | 3.613 (4,424) → 3.462 (4,618) | 3.437 (4,651) → 3.582 (4,462) |
| Fresh 32K TTFT, s (tok/s) | 6.977 (4,573) → 6.872 (4,650) | 6.843 (4,660) → 6.983 (4,586) |
| 256 outputs, C1 / C2 / C4 wall tok/s | 58.10 / 82.18 / 117.70 → 55.13 / 79.95 / 112.75 | 57.27 / 80.82 / 119.65 → 59.41 / 81.84 / 117.76 |
| 256 outputs, C1 / C2 / C4 p95 gap, ms | 17.62 / 27.08 / 36.20 → 20.32 / 29.51 / 40.90 | 18.00 / 27.85 / 37.44 → 17.56 / 27.24 / 36.68 |
| HumanEval median TTFT, ms | 446 → 406 | 441 → 379 |
| HumanEval generation, seconds | 280.24 → 289.24 | 278.05 → 270.55 |
| Correct programs per generation hour | 2,055 → 1,991 | 2,072 → 2,129 |

Each launch produced the same 164 programs and 30,354 completion tokens. All passed 160/164, missing tasks 32, 50, 132 and 145. [Restoring fixture helpers](../e58/helpers.py) fixed task 50 in all four. Rates use the original 160 passes and total generation time including failed tasks, excluding offline scoring. The 112 short and boundary responses matched exactly, as did 65,653 corpus scores and 1,280 greedy IDs and log probabilities. Same-prompt C2–4, tools and thinking passed.

The slower candidate swapped out 5,900 MiB before timing vs 4.6 MiB on its repeat. Neither the timed benchmarks nor coding had swap-outs. Startup pressure is a possible confound, not a reason to discard that launch. The first pair lost 5.12% in solo wall throughput and added 12.98% to C4 p95 on 256 outputs. The reverse pair added 11.43% to short C4 p95. Neither establishes a fixed decode penalty. Across launches no OOM kills, kernel alerts or sampled thermal slowdown. During short, prefill and decode tests, sampled free VRAM reached 220 / 209 MiB, peak temperature 84.46 / 78.67 °C and busy median power 201–203 / 195–200 W.

### Reproduce the standalone comparison

Use recipe `a79fd89`, overlay `396feb892` and stock image `314749b5a268`. Rebuild just the AVX512 BF16 extension at KT `5632f71` with [0003](../../config/kt-kernel-patches/0003-weight-arena.patch) and [prefill.patch](prefill.patch), using the [ktbuild flags](../../config/Dockerfile.dsv41-kt) including CUDA. Replace only that extension in a separate image. Here the extension SHA256 was `1826795f3bdced3ca116b10f0a0d5122fcd181bbeb2c71d62e4685132b8b33c3`, candidate image `b23c4f24ef13`. Do not use the E59 instrumentation patch.

Run stock → candidate → candidate → stock. Check the fixed probes and same-prompt batches as in E60b. Run `short.py --held-out` with layer logging off, still verifying uncached one-then-three admission. Use seed `60173` for both long prefill and decode, `--fixture-offset 6` for decode, three runs per case. Flush the prefix cache before `bench-humaneval.py --concurrency 4`. Check both the program hashes and the failure IDs before comparing rates.

## E60c: change only the callback

**Keep the two original callbacks.** Submitting both CPU jobs in one CUDA callback improved mixed four-stream wall throughput by **8.03% / 3.47%**. Only one order cleared 5%. Solo throughput fell **0.86% / 2.50%**, with 15 of 16 solo batches taking longer. Stop before the task-rate and soak tests.

December 17, packed el8, same recipe and overlay as E60b. [Four launches](callbacks.jsonl), plain → paired in each cell. Pair 1 ran paired first, pair 2 ran plain first. The primary test includes the wait for the first token in each of eight 448-token batches per width.

| Client metric | Pair 1 | Pair 2 |
|---|---:|---:|
| Mixed C4 wall tok/s | 123.83 → 133.77 | 130.92 → 135.47 |
| Mixed C4 decode tok/s | 129.81 → 146.99 | 134.44 → 146.76 |
| Mixed C4 TTFT / p95 gap, ms | 709 / 39.35 → 671 / 38.09 | 683 / 37.75 → 665 / 37.73 |
| Mixed C1 wall tok/s | 60.77 → 60.25 | 61.87 → 60.32 |
| Mixed C1 TTFT / p95 gap, ms | 231 / 17.89 → 239 / 18.10 | 224 / 17.44 → 239 / 18.03 |
| Fresh 16K TTFT, s (tok/s) | 3.602 (4,438) → 3.594 (4,450) | 3.449 (4,635) → 3.587 (4,451) |
| Fresh 32K TTFT, s (tok/s) | 6.983 (4,572) → 6.997 (4,570) | 6.843 (4,668) → 6.993 (4,573) |
| 256 outputs, C1 / C2 / C4 wall tok/s | 56.15 / 85.61 / 114.68 → 58.18 / 92.58 / 119.17 | 58.09 / 91.45 / 116.48 → 57.93 / 93.27 / 117.61 |

**The first request varied even at the same batch size.** Every C4 batch admitted one request then three. Across the two matched comparisons, the same request had the lowest client TTFT in seven of 16 batches. All four responses matched in those seven and none matched in the other nine. Even the two plain launches matched only 16/32 responses. The logs give admission counts, not request identities. Lowest TTFT is a proxy.

Pairing won all seven same-leader comparisons (+9.61% / +9.07% wall). We found that subset after timing, and the two plain launches themselves differed by 6.42% on their same-leader batches. Keep all 16 in the verdict. The [follow-up](#e60c-follow-up-fix-the-first-request) chose the leader before dispatch on fresh inputs. In `callbacks.jsonl`, `starts_ms` gives client TTFT in request order. Compare the positions of each row's minimum and the corresponding rows of `digests`.

The fixed corpus, greedy probes and all eight solo outputs matched across all four launches. Same-prompt checks passed at C2–4. No timed swap-outs, OOM kills, kernel alerts or sampled thermal slowdowns. Minimum free VRAM was 220 / 249 MiB, peak temperatures 89.89 / 85.05 °C and busy median power 214–221 / 214–223 W.

### Reproduce the callback comparison

[E59a](../e59/README.md#the-client-gain-needs-a-fixed-route-test) compared pairing with the stock image. Here use the **same E59a image with the original unpacker** in all launches. Set `KT_GPU_PREFILL_LOG=0`. Change `EXTRA_DOCKER_ENV=E59_MODE=pair` → `E59_MODE=plain` → `E59_MODE=plain` → `E59_MODE=pair`. Check that only the paired runs capture all 39 paired layers at each width from one to four. Both modes must dispatch both required jobs. No empty-job shortcut.

Run the [mixed client](../e58/traffic.py) with eight solo and eight four-stream batches per launch, 448 forced tokens per request. Divide the 14,336 C4 tokens by total C4 batch time, including first tokens. Compare p95 gaps, solo performance and the separate prefill and decode screens. Require ≥5% C4 wall gain in both orders before measuring correct programs per hour.

For E60b and E60c, check the 65,653 corpus scores, 1,280 greedy IDs and log probabilities, and same-prompt C2–4 on every launch. Run `bench-prefill.py --runs 3 --tokens 16384,32768 --seed 60012`, then `bench-decode.py --runs 3 --warmup 1 --concurrency 1,2,4`. Use distinct prompts and 256 output tokens per stream in that decode screen. Keep these checks separate from the primary comparison.

## E60c follow-up: fix the first request

**Keep plain callbacks.** All 40 responses matched across [four launches](fixed-leader.jsonl), but the speed gain reversed. Pairing won 6/8 four-stream batches in the first comparison and 2/8 in the second. Plain throughput varied more between launches than paired throughput. The data do not establish a stable callback advantage.

| 448 outputs per stream, plain → paired | Pair 1 | Pair 2 |
|---|---:|---:|
| C4 wall tok/s | 119.63 → 131.14 (+9.62%) | 135.92 → 130.15 (−4.25%) |
| C4 TTFT / p95 gap, ms | 724 / 40.37 → 684 / 37.66 | 649 / 35.22 → 715 / 37.70 |
| C1 wall tok/s | 60.57 → 60.94 | 61.86 → 61.27 |
| C1 TTFT / p95 gap, ms | 239 / 17.75 → 242 / 17.59 | 214 / 17.51 → 242 / 17.57 |

Repeat the E60c procedure above with `PYTHONPATH=.:scripts python3 evidence/e60/leader.py results/e60c/leader/<label>/traffic.json` instead of the mixed client. Rotate the first prompt across Python, Rust, Go and math. Send the remaining three 25 ms later. Check the tagged request against the access log before the three-request admission. The first request matched in all 32 C4 batches. The order of the other three was free to vary.

All fixed scores, greedy and batch checks passed. The last launch recorded 36,436 host page-ins during timing vs 391–1,837 elsewhere. No timed swap-outs, OOM kills, kernel alerts or sampled thermal slowdowns. Minimum sampled free VRAM was 260 / 249 MiB, peak temperatures 88.26 / 81.73 °C and busy median power 214–217 / 207–217 W. The reverse pair missed both throughput and p95 targets. Stop before the simultaneous-arrival repeat or qualification. Test prefill alone.

## E60d: GPU prefill won from 640 rows

**The screen selected 640. The [direct test](#e60d-confirmation-keep-1024) kept 1,024.** The first screen forced GPU prefill down to 256 to find the crossover. At 256 it made solo requests about 80% slower. At 576 it helped solo requests but saved less than 4% with three followers. From 640 through 1,023, every matched batch started and finished sooner in both launch orders. This changes when we stream the CPU experts to both GPUs for a prefill, not which experts live there during decode.

December 17–18 UTC, Flash-1214, packed `el8`, 262K × 4, 8,192-token chunks, GPUs 0 and 1 at 300 W each. [Four launches](crossover.jsonl) in order 1,024 → 256 → 256 → 1,024. Each cell shows median client TTFT in ms, **1,024 cutoff → 256 cutoff**. The first and last two rows keep the same execution path. At C4, rows are the total across the three followers, not tokens per agent.

| Actual rows | Solo, pair 1 | Solo, pair 2 | C4 followers, pair 1 | C4 followers, pair 2 |
|---:|---:|---:|---:|---:|
| 255 | 633 → 675 | 663 → 666 | 832 → 854 | 850 → 853 |
| 256 | 666 → 1,201 | 666 → 1,197 | 853 → 1,469 | 844 → 1,445 |
| 384 | 936 → 1,202 | 943 → 1,203 | 1,112 → 1,482 | 1,098 → 1,454 |
| 448 | 1,131 → 1,205 | 1,134 → 1,204 | 1,242 → 1,465 | 1,245 → 1,462 |
| 512 | 1,279 → 1,210 | 1,293 → 1,210 | 1,476 → 1,478 | 1,489 → 1,478 |
| 576 | 1,375 → 1,212 | 1,398 → 1,210 | 1,483 → 1,479 | 1,511 → 1,455 |
| **640** | **1,619 → 1,213** | **1,645 → 1,213** | **1,663 → 1,468** | **1,763 → 1,468** |
| 768 | 1,864 → 1,218 | 1,834 → 1,219 | 1,962 → 1,476 | 1,923 → 1,475 |
| 896 | 2,108 → 1,245 | 2,155 → 1,245 | 2,222 → 1,493 | 2,183 → 1,509 |
| 1,023 | 2,538 → 1,256 | 2,565 → 1,256 | 2,675 → 1,517 | 2,697 → 1,526 |
| 1,024 | 1,260 → 1,254 | 1,254 → 1,253 | 1,505 → 1,521 | 1,505 → 1,507 |
| 1,280 | 1,271 → 1,271 | 1,273 → 1,271 | 1,521 → 1,522 | 1,535 → 1,523 |

Per pair, 24/24 batches from 640 through 1,023 won on both TTFT and last finish. In that band, all 12 leaders matched, but only **33/48** replies on the changed path matched. Across the full sweep the 45 unchanged controls matched and each cutoff repeated its own 180 response hashes exactly. The 255-row solo control varied +6.68% / +0.37%. A 16-token partial answer to a color-counting prompt measures speed, not correctness.

Both ranks streamed the expected 12 / 66 waves per 1,024 / 256 launch. C2–4 same-prompt, tool and thinking checks passed. No kernel alerts, OOM kills, timed swap-outs or sampled thermal slowdowns. During the sweep the two cards reached 75.64 / 69.88 °C and 183 / 190 W peak, with at least 2,752 / 2,737 MiB free. These small batches do not test context capacity.

### Reproduce the crossover and test the selected cutoff

Use the stock E60b qualification image and pins, `PROFILE=developer KT_GPU_PREFILL_LOG=1`, changing only `KT_GPU_PREFILL_MIN_TOKENS` in the order above. Run `PYTHONPATH=scripts python3 evidence/e60/crossover.py results/e60d/<label>/crossover.json`. The client flushes the prefix cache and verifies actual lengths, uncached admission and both ranks. Each launch has three prompt sets per size and width. At C4, send a 48-token leader then three distinct prompts 25 ms later. Take the median follower TTFT within a batch, then the median over batches. Pick the smallest tested size that saves at least 5% there and at every larger changed size at both widths in both pairs.

Confirm with 1,024 → 640 → 640 → 1,024. Use `crossover.py --held-out` and [tails.py](tails.py) with separate output files. The second client starts a 96-token reply, waits 650 ms and checks that a new request arrived during generation. Compare 639, 640, 1,023 and 1,024 rows alone and following an 8,192-row chunk. Check the existing stream's longest pause and p95 as well as arrival TTFT. Repeat E60b's prefill and decode screens with seed 6043 and decode fixture offset 3.

The standard corpus has 13 chunks, all at least 1,355 tokens. Keep it as an identity test. For changed-path quality, run `python3 evidence/e60/windows.py <1214-tokenizer.json> 640 <new-directory>` with `tokenizers` installed. Score that directory with `scripts/nll-score.py --corpus` in each arm. Check all 78 windows were uncached and both ranks took the expected path. Run `python3 evidence/e60/compare_windows.py 640 <stock-score-directory> <candidate-score-directory>`. It compares 65,583 predictions on identical IDs and groups differences by the eight original documents. Each window restarts context, so never compare its absolute loss to that of the intact document.

## E60d confirmation: keep 1,024

**The lower cutoff made short synthetic requests faster, but it missed the score and timing limits.** On December 18 we ran [four fresh TP2 launches](confirmation.jsonl) with the screen's pins and layer logging on. Each cell compares 1,024 → 640 actual rows. Pair 2 ran 640 first. The 8,192-token chunk and the `el8` map stayed fixed.

| Held-out prompt rows | Solo TTFT, pair 1 / 2 (ms) | C4 follower TTFT, pair 1 / 2 (ms) |
|---:|---:|---:|
| 640 | 1,538 → 1,214 / 1,547 → 1,216 | 1,685 → 1,466 / 1,662 → 1,485 |
| 768 | 1,842 → 1,220 / 1,879 → 1,223 | 1,932 → 1,470 / 1,966 → 1,487 |
| 896 | 2,136 → 1,245 / 2,107 → 1,247 | 2,205 → 1,494 / 2,212 → 1,506 |
| 1,023 | 2,571 → 1,254 / 2,515 → 1,258 | 2,555 → 1,504 / 2,561 → 1,514 |

At 640, **24/24** affected batches started and finished faster in each pair. Both ranks streamed 36 waves at 640 vs 12 at 1,024 per sweep. All 120 replies in unaffected batches matched. In affected batches 26/48 replies on the changed path and 11/12 leaders matched. Each cutoff reproduced its own 180 replies across launches. These are partial answers, so a different hash does not establish an error.

**The standard test missed the switch.** All 65,653 intact corpus scores and 1,280 greedy probes matched. On the 78 uncached windows, both ranks streamed all 78 at 640 and none at 1,024. Mean loss **improved** by 0.002637 nats/token. Five of eight documents improved. The document-clustered z was +2.073, just outside the [two-sided limit of ±2](../../plan/EXPERIMENTS.md#dual-profile-experiments). Each arm reproduced its own scores exactly. Those are repeated measurements of the same eight documents, not 16 independent samples.

**The scoring results varied at the same length.** Server time fell in 63/78 and 64/78 cases. At exactly 640 rows only 4/8 won in each pair. Three 640-row windows and one each at 800 and 835 were over 5% slower both times. All eight 1,023-row windows were at least 16% faster both times. These requests return log probabilities, so their elapsed times are not streamed chat TTFT. The `window_pairs` entries give rows, stock seconds and candidate seconds in source order.

| Other measurements, 1,024 → 640 | Pair 1 | Pair 2 |
|---|---:|---:|
| Longest peer pause on a 640-row arrival, s | 1.374 → 1.098 | 1.366 → 1.099 |
| Longest peer pause on an 8,192 + 1,023 arrival, s | 2.831 → 1.562 | 2.825 → 1.565 |
| Fresh 16K TTFT, s (tok/s) | 3.607 (4,441) → 3.599 (4,451) | 3.453 (4,639) → 3.603 (4,446) |
| Fresh 32K TTFT, s (tok/s) | 7.008 (4,579) → 6.980 (4,583) | 6.846 (4,675) → 7.019 (4,570) |
| 256 outputs, C1 / C2 / C4 wall tok/s | 53.37 / 76.99 / 97.58 → 53.27 / 76.38 / 96.58 | 53.59 / 75.70 / 96.98 → 51.11 / 68.20 / 98.53 |
| 256 outputs, C1 / C2 / C4 p95 gap, ms | 21.14 / 30.57 / 49.14 → 22.26 / 30.02 / 50.16 | 22.28 / 30.91 / 49.82 → 22.67 / 35.11 / 49.47 |

The longest pauses shrank, but p95 rose 6.71% on a 1,023-row arrival in pair 1 and 14.05% at 640 in pair 2. Even the unchanged 639-row tail after 8,192 rows saw p95 rise 18.19% in pair 2. The simultaneous peer and arrival hashes varied between stock launches too. Treat these as timing limits we could not clear, not proof of a systematic penalty. No timed swap-outs, OOM kills, kernel alerts or sampled thermal slowdowns. Free VRAM reached 218 / 227 MiB, peak temperature 86.70 / 80.42 °C and peak power 258 / 255 W.

Only nine scoring windows reached 896 rows, eight of them at 1,023. They could not establish a new threshold by themselves, so we tested one narrower cutoff on fresh inputs.

## E60d natural prompts: 896 starts faster but misses pacing

**Keep 1,024 and end the cutoff sweep.** On December 18, 896 improved first-token and finish time in all 36 affected batches in each [launch pair](natural.jsonl). Quality passed. The [timing limits](../../plan/EXPERIMENTS.md#e60d-natural-prompts) did not. These 16-token replies measure latency, not completed coding work. We stopped before coding, soak and full qualification.

| Median first token, 1,024 → 896 cutoff | Pair 1, ms | Pair 2, ms |
|---|---:|---:|
| Solo code | 1,634 → 1,285 (−21.35%) | 1,645 → 1,285 (−21.86%) |
| C4 code followers | 1,841 → 1,519 (−17.49%) | 1,827 → 1,536 (−15.89%) |
| Solo prose | 1,891 → 1,282 (−32.20%) | 1,914 → 1,287 (−32.80%) |
| C4 prose followers | 2,073 → 1,560 (−24.76%) | 2,055 → 1,576 (−23.31%) |

Each cell pools nine batches: three prompt sets at 896, 960 and 1,023 actual uncached rows. At C4 the row count is the sum across three followers arriving 25 ms after a 48-token leader. Take their median first, then the median over batches. The 895 and 1,024 controls use the same execution path across arms. The 895 C4 prose control missed the TTFT limit in pair 2 (+5.47%).

**Pacing is the deciding uncertainty.** At 896 rows, solo code p95 gaps rose 5.71% / 9.88% and solo prose rose 19.22 → 25.32 ms / 18.29 → 25.30 ms (+31.74% / +38.36%). Each solo cell has only 45 gaps. Its nearest-rank p95 is the third longest. In pair 1 just two prose gaps exceeded 25 ms on stock versus three on the candidate. Even unchanged 1,024-row prose rose 43.02% in pair 2. A separate 96-token active peer saw its longest pause fall from 2.83 to 1.56 s in both pairs on an 8,192 + 1,023 arrival. Its p95 missed once, +7.25% on a standalone 1,023 arrival in pair 2. These misses block promotion without proving a general decode penalty.

**Quality and identity.** All 65,653 intact scores, 1,280 greedy output positions and C2–4 consistency checks passed. Across 72 fresh uncached windows, 68,311 of 68,748 log probabilities changed. Mean loss rose 0.000198 nats/token, document-clustered z = −0.116 across 12 sources. Five sources improved. Each arm reproduced its own scores and all 150 streamed response hashes. Between arms, 60/60 controls, 13/18 leaders and 13/72 changed-path replies matched in each pair. A different continuation is not a correctness verdict.

| Other measurements, 1,024 → 896 | Pair 1 | Pair 2 |
|---|---:|---:|
| Fresh 16K TTFT, s (tok/s) | 3.583 (4,451) → 3.583 (4,456) | 3.583 (4,445) → 3.576 (4,460) |
| Fresh 32K TTFT, s (tok/s) | 6.975 (4,587) → 6.971 (4,589) | 6.980 (4,589) → 6.958 (4,584) |
| 256 outputs, C1 / C2 / C4 wall tok/s | 52.69 / 77.44 / 96.45 → 53.40 / 76.39 / 96.45 | 52.92 / 75.96 / 97.12 → 53.97 / 75.97 / 96.63 |
| 256 outputs, C1 / C2 / C4 p95 gap, ms | 21.94 / 29.94 / 49.57 → 21.05 / 30.37 / 49.03 | 21.57 / 31.56 / 50.99 → 21.73 / 30.81 / 50.41 |

**Exclusion before timing.** The first attempt at the last stock launch (`541bdef4a5cc`) admitted the four short greedy requests as 2 + 2 instead of 1 + 3. `short-4` failed. We retained the failed run locally and repeated only that launch with the same checks. The replacement matched the reference but had 5,475 MiB of host swap-outs before timing vs 12–60 MiB on the other launches. No timed swap-outs, OOM kills, kernel alerts or sampled thermal slowdowns. Minimum free VRAM 198 / 207 MiB, peak 87.41 / 81.18 °C and 257.3 / 257.3 W.

**Reproduce.** Use the crossover setup on `a79fd89` with packed `el8`, layer logging on and cutoffs 1,024 → 896 → 896 → 1,024. From that checkout run this revision's [natural.py](natural.py) with `<fixtures> --tokenizer <1214-tokenizer.json>` once. Per launch score `<fixtures>/windows` separately with `nll-score.py`, then run `natural.py <fixtures> --output <run>/natural.json` and `tails.py <run>/tails.json 896` with `PYTHONPATH=scripts`. Repeat the prefill and decode controls with seed 6044 and decode offset 3. Both ranks streamed 12 vs 48 of 60 timed batches and 0 vs 72 scoring windows. Run `compare_windows.py 896 <stock-windows> <candidate-windows> --refs <fixtures>/refs` per pair. The two pairs reuse the same documents.

## TK.3b: keep MXFP8 activations

**Changing activations to MXFP4 increased error in every layer at both widths.** The weights stayed in the checkpoint's MXFP4 format. The [E13 microbenchmark](../../kernels/e13/README.md) made the four-bit activation path look attractive for small groups. This test isolates what that change costs numerically, without timing it or predicting task accuracy.

| Recorded decode | GPU routes | Median layer relative L2 vs BF16, MXFP8 → MXFP4 | Pooled relative L2, MXFP8 → MXFP4 |
|---|---:|---:|---:|
| C1 | 11,690 | 3.22% → 16.51% | 2.21% → 5.51% |
| C4 | 46,651 | 3.26% → 16.86% | 2.70% → 8.52% |

For each of 40 layers, divide the norm of the output difference by the norm of the BF16 reference. The median layer-wise error ratio was 5.17× / 5.16×. Pooling [squared norms](activation.jsonl) before division gives layer 39 alone 97.95% / 92.72% of the denominator. Report both. The route totals plus [E59 CPU counts](../e59/handoffs.json) cover all six selections on every row.

[Replay](activation.py) used 56 captured steps per width from [E59](../e59/README.md#most-apparently-empty-four-stream-handoffs-still-carry-work), mapped physical GPU slots back to checkpoint experts with `el8`, and held inputs, routing and mixture weights fixed. Apply FlashInfer block-32 quantization to the input and post-SwiGLU activations. Compare to BF16 at those same boundaries using identical dequantized weights, FP32 multiplies and sums, clamp 10 and TF32 off. Each layer starts from its own captured input. This excludes CPU routes, TP reduction rounding and error propagation across layers. It does not test the compiled E13 kernel against its own reference or replace served quality checks.

To repeat, mount `results/e59/routes` at `/routes`, the 1214 cache entry at `/model` and shared Hub blobs at `/blobs`, read-only. From the repository root inside `dsv41-kt:recipe` (`314749b5a268`) with GPU 0 visible, run `PYTHONPATH=evidence/e59 python3 evidence/e60/activation.py > results/e60d/activation.jsonl`. Keep tensors local. Only the per-layer counts and squared norms need to travel.

## E60d: faster FP8 kernels lost throughput at four streams

**Keep GEMM.** The [shape-selected GEMV path](../../patches/sglang/README.md) won all ten solo batches but missed the 5% wall throughput target in both orders. It lost all ten four-stream batches and raised four-stream p95 gaps by 15.70% / 14.90%. A solo-only dispatch would need to earn its own win on more than one prompt and protect transitions into and out of batches.

| Stock → GEMV enabled | First pair | Reverse pair |
|---|---:|---:|
| C1 wall tok/s | 58.06 → 60.50 (+4.19%) | 58.00 → 60.66 (+4.59%) |
| C2 wall tok/s | 83.17 → 74.97 (−9.86%) | 74.82 → 75.27 (+0.61%) |
| C4 wall tok/s | 118.74 → 103.82 (−12.56%) | 117.35 → 104.08 (−11.30%) |
| C1 / C4 summed decode tok/s | 60.70 / 125.49 → 63.73 / 109.76 | 60.66 / 124.30 → 63.54 / 110.01 |
| C4 short TTFT, ms | 730 → 837 | 727 → 835 |
| C4 p95 stream gap, ms | 37.47 → 43.35 | 38.31 → 44.02 |
| Fresh 16K TTFT, s (tok/s) | 3.598 (4,438) → 3.610 (4,423) | 3.511 (4,548) → 3.607 (4,433) |
| Fresh 32K TTFT, s (tok/s) | 6.991 (4,585) → 6.977 (4,590) | 6.876 (4,666) → 6.976 (4,571) |

[Four launches](dispatch.jsonl), December 18, 2026: recipe `a79fd89`, overlay `396feb89`, image `314749b5a268`, developer mode, packed `el8`, 219 GPU / 165 CPU experts, D4, 16 CPU workers, host threads 16–31, 262K × 4 and chunk 8,192. Only `SGLANG_DSV41_FP8_GEMV` changed: 0 → 1 → 1 → 0. Run `bench-decode.py --runs 5 --warmup 1 --max-tokens 384 --fixture-offset 6 --seed 6045 --concurrency 1,2,4 --distinct-prompts`, then `bench-prefill.py --runs 3 --tokens 16384,32768 --seed 6045`, both against port 8000. Use medians over batches for rates and per-batch p95 gaps, over individual requests for short TTFT. Each width repeats one fixture set. Generated routes were not fixed. The C2 control varied too much to infer a repeatable effect.

All four launches passed smoke and C2–4 same-prompt checks. No timed swap-outs, OOM kills, kernel alerts or sampled thermal slowdowns. Minimum free VRAM 224 / 271 MiB, peak 88.39 / 81.61 °C and 259.0 / 256.8 W. A separate CPU extension build ran during the first GEMV load and ended before readiness. Do not compare startup times. The screen stopped before quality, coding and soak qualification.

## E60d: where the second GPU waits

**Look upstream of the CPU result copy.** With four streams on static `el8`, GPU 1 spent 9.44 ms per step inside reductions before GPU 0 arrived. Of that, 9.24 ms fell at the 40 reductions following CPU expert returns. Most of the delay had already happened when the copy began. Copying the 40 results took just 0.075 ms in total.

| Mean ms per profiled step | GEMM C1 | GEMV C1 | GEMM C4 | GEMV C4 |
|---|---:|---:|---:|---:|
| Dense FP8, GPU 0 / GPU 1 | 3.67 / 3.65 | 2.49 / 2.50 | 3.66 / 3.62 | 2.96 / 2.94 |
| GPU 1 arrived first, all custom reductions | 5.38 | 5.37 | 9.44 | 9.55 |
| Of that, before GPU 0 started copying CPU results | 4.78 | 4.87 | 8.87 | 9.02 |
| Of that, no recorded GPU 0 kernel or copy running | 2.50 | 2.62 | 6.33 | 6.30 |
| GPU 0 arrived first, all custom reductions | 1.54 | 1.33 | 1.49 | 1.66 |
| Last arrival to last exit, all custom reductions | 0.40 | 0.40 | 0.45 | 0.46 |

The rows overlap. A faster reduction cannot recover time spent waiting for its inputs. The **6.33 ms** is a window to investigate, not a predicted speedup. GPU events alone cannot separate the CPU math, queued callbacks, host scheduling and tracing overhead. [E58l.1](../e58/README.md#e58l1-80-moves-delayed-the-next-solo-reply) added frozen and moving maps with untraced controls. We still need CPU job timestamps. The copies here return activations during ordinary decode, not weights during migration.

[Trace check](dense.py) and [summaries](dense.jsonl): eight full steps per width and arm. Each step ended with an all-gather after 40 page splits, 202 dense multiplies and 83 custom reductions per GPU. Pair by ordinal within each step. All 2,656 pairs overlapped in the common trace clock and their exit times differed by at most 1.70 µs. Identify the 40 pinned host-to-device transfers by size (5,120 BF16 values per stream) and position before the same 40 reductions each step on GPU 0, with none on GPU 1. Subtract the union of GPU 0 activity across all streams from the interval between GPU 1 arrival and copy start.

For dense time, take the union of GEMM, GEMV and split-K reduction intervals on each GPU separately. Stock used 202 GEMMs and 160 reductions per step. With `SGLANG_DSV41_FP8_GEMV=1`, C1 used 202 GEMVs and 80 reductions. C4 used 82 GEMVs, 120 GEMMs and 162 reductions. [The profiler](../../scripts/step-profile.py) now separates these from BF16 and unclassified work.

To repeat after timing the first launch per arm, flush the cache and issue [traffic.py](../e58/traffic.py) `request(family, 5)` concurrently for family 0 at C1 or 0–3 at C4. Two seconds into the 448-token replies, call `/start_profile` with `activities=["GPU"]`, `num_steps=8`, stacks and shapes off. Save both rank files under `<launch>/c1` or `<launch>/c4` and run `python3 evidence/e60/dense.py <launch>/c1 <launch>/c4`. These diagnostic prompts differ from the timed fixtures. Their generated text differed between arms too. Do not subtract trace times from the live measurements.

## E60d: unpack once per CPU expert

**Sharing weights cut C4 replay time by another 5.85% / 5.07% over ordered unpacking.** Each of the 56 matched steps got faster in both orders and all outputs matched the recording. The gain did not repeat on [live requests](#e60d-cpu-reuse-starts-sooner-but-misses-pacing).

| Median ms per captured step | Original | Ordered | Ordered + shared |
|---|---:|---:|---:|
| C1, forward | 6.388 | 6.361 | 6.441 |
| C1, reverse | 6.491 | 6.456 | 6.444 |
| C4, forward | 22.371 | 20.109 | 18.932 |
| C4, reverse | 22.918 | 20.007 | 18.992 |

The [E59 split](../e59/handoffs.py) produced 6,150 expert groups for 7,109 C4 routes. Counting each expert ID within each immediate or deferred job gives 5,516 groups with one row, 326 with two, 291 with three and 17 with four. Stock processes the rows separately. The [experiment patch](reuse.patch) specializes KT's existing four-column tile for two, three or four rows. Load and decode each weight group once, reuse it across those rows, and keep independent accumulators and the original BF16 pairs. All 1,750 solo groups had one row and bypassed this change.

Follow the [E59 graph protocol](../e59/README.md#reproduce-the-fixed-route-comparisons), plain callbacks throughout. Run `graph.py` in six fresh containers: `plain1`, `ordered1`, `tile1`, `tile2`, `ordered2`, `plain2`. Use the E59a image, then that image with [ordered.patch](../e59/ordered.patch), then both patches in that order. Rebuild only the AVX512 BF16 extension. Check [loaded hashes, parity and timings](reuse.jsonl). Take the median over six passes per step after one warmup, then the median over steps. These are two launches per arm on one recording. Host swap-outs across load and replay reached 1,051,852 pages on `ordered1`. The reverse set recorded none. The first set cannot isolate paging during timing.

## E60d: CPU reuse starts sooner but misses pacing

**Keep the shipped CPU kernel.** First tokens arrived sooner at all three widths. C4 wall throughput cleared +5% only once, and C2 p95 gaps grew in both orders. Replay held the routes fixed. The live comparison includes routing and overlap with GPU work, and changes both unpacking and sharing together.

| Stock → ordered + shared | Candidate first | Candidate last |
|---|---:|---:|
| C1 wall tok/s | 60.19 → 61.27 (+1.80%) | 60.52 → 61.23 (+1.18%) |
| C2 wall tok/s | 83.22 → 79.02 (−5.05%) | 82.48 → 78.60 (−4.70%) |
| C4 wall tok/s | 140.03 → 138.72 (−0.94%) | 133.83 → 140.64 (+5.08%) |
| C1 / C2 / C4 median TTFT, ms | 239 / 442 / 626 → 207 / 350 / 573 | 236 / 444 / 648 → 214 / 334 / 572 |
| C2 p95 gap, ms | 26.94 → 29.47 (+9.42%) | 27.05 → 30.13 (+11.37%) |
| C4 p95 gap, ms | 34.29 → 35.44 | 37.67 → 35.54 |
| Fresh 16K TTFT, s (tok/s) | 3.591 (4,463) → 3.594 (4,452) | 3.586 (4,470) → 3.458 (4,635) |
| Fresh 32K TTFT, s (tok/s) | 6.977 (4,586) → 7.002 (4,564) | 6.960 (4,590) → 6.841 (4,674) |

[Four launches](served.jsonl), December 18: packed `el8`, recipe `a79fd89`, overlay `396feb892`, qualified settings. Compare stock `314749b5a268` with the same image rebuilt with ordered and shared unpacking only (`3eda2b1eefa6`, extension `0aeec15f8303`). No E59 callback changes. Run [traffic.py](../e58/traffic.py) with no warmup, eight 448-token batches each at C1/C4. Divide all output tokens by total wall time and pool stream gaps per width. Then use the FP8 dispatch benchmark commands above with seed 6046 for both and `--concurrency 2` only for decode. C2 uses medians over five batches for wall rates and per-batch p95. Short TTFT uses individual requests.

All four runs matched the 1,280 greedy positions and 65,653 corpus scores exactly and passed C2–4 consistency. Mixed responses matched 8/8 at C1 in both pairs but 16/32 and 20/32 at C4. No timed swap-outs, OOM kills, kernel alerts or sampled thermal slowdowns. Minimum free VRAM 204 / 193 MiB, peak 88.69 / 81.80 °C and 260.7 / 257.3 W. Stopped before coding, full-context stress and soak.
