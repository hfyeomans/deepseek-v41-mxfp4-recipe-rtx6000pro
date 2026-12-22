# Wider TP3 chunks saved about three seconds in 96 coding turns

**Keep 3,840 for shared service.** At 7,680, four agents completed 2.95% / 2.73% more correct programs per hour on the confirmation set. Restarting the same build changed wall time by at most 0.13 s, compared with about 3 s between builds. Neither order met the [5% target](../../plan/EXPERIMENTS.md#e69-chunk-size-and-e64-follow-up), and a [fresh 64K arrival](prefill.md) delayed all 18 active clients in the separate long-prompt test.

## The gain repeated on different tasks, at half the size

Each cell shows forward / reverse launch order. The agents kept their own conversation histories. The clock includes scheduled delays between turns and ends when the last agent finishes each block. Grading runs separately.

| [96 turns, four clients](coding-96.jsonl) | 3,840 | 7,680 |
|---|---:|---:|
| HumanEval passes | 92 / 92 | 92 / 92 |
| Strict HumanEval+ passes | 92 / 92 | 92 / 92 |
| Wall time, s | 110.79 / 110.69 | 107.62 / 107.75 |
| Correct programs/hour | 2,989 / 2,992 | 3,077 / 3,074 |
| Sum of individual request durations, s | 168.70 / 168.77 | 159.89 / 160.24 |
| Median time to first text, ms | 136 / 133 | 136 / 133 |
| Longest gap between updates, ms | 649 / 648 | 301 / 306 |
| Gaps over 250 ms | 4 / 3 | 19 / 19 |
| Total time beyond 250 ms, ms | 714 / 695 | 775 / 782 |
| Mean residual wait for the next update, ms | 14.58 / 14.46 | 14.60 / 14.71 |

All six blocks finished sooner in both orders. Summing each session's own waits, 22/24 and 20/24 improved. Of 89 correct replies with identical input histories and output text, 58 finished sooner in each order. Median savings on those replies were 27 ms both times. A count of pauses alone would miss the shorter worst pause. A maximum alone would miss the extra quarter-second gaps.

The server reused about 414K of 626K prompt tokens. The median turn added 1,358.5 tokens and only 16/96 added more than 3,840. The longest added 7,577. The [8.2–9.0% higher input rate](prefill.md) on **fresh** 64K–128K prompts measures a different workload.

## Why the first comparison looked stronger

| [48 turns](coding-48.jsonl), change vs 3,840 | Wide, C4 | Wide, C1 | [Aligned 3,840](alignment.md), C4 |
|---|---:|---:|---:|
| Correct programs/hour | +5.94 / +6.67% | +0.71 / +0.74% | +1.91 / +1.93% |
| Throughput at equal pass count | +3.59 / +4.30% | +0.71 / +0.74% | +1.91 / +1.93% |
| Correct programs/hour without the first 16 turns | +1.54 / +2.12% | +0.63 / +0.64% | −4.39 / −4.43% |

At C4, 7,680 solved task 103 in both orders. The answer passed 939/939 extra cases versus 822/939. That single change raised HumanEval from 44 to 45 and strict HumanEval+ from 43 to 44. Alignment gained 103 but lost 126. The standard build itself returned two different passing solutions to 126 under live arrivals. All solo answers matched. None of this establishes that chunk size improves coding accuracy.

## Check the grades before counting speed

On the 96 turns, each build repeated its own answers exactly. Changing width changed task 65's answer and therefore the histories of 64 and 69. No grade flipped between builds. The two graders agreed on the total but **not** on the four failures:

- The standalone programs failed 32, 38, 50 and 83. Supplying helper functions from the prompt fixed the `NameError` on 38 and 50 on every build. Keep the original grade because the request asked for runnable code.
- The extended grader failed 32, 39, 76 and 83. The reference for 32 failed seven extra checks, so it cannot earn a strict pass. We graded 97 distinct programs twice in opposite order, using the same [sandbox and pinned evaluator](../e71/README.md) for 996 base and 69,587 additional cases across the 96 tasks.

These are live session fixtures with simulated file reads, not leaderboard scores. The [sampled MTP-5 queue](README.md#adaptive-finished-more-programs-but-started-them-later) is a separate experiment.

## Reproduce the decision

Use the [matched draft-free builds](prefill.md#reproduce-the-comparison) with no packing. Run the [42-request lead-in](README.md#a-single-prompt-also-paused-three-streams-without-drafts) on each fresh server. Use [E61f](../e61/agents.py) at temperature 0, seed 0, thinking off and 4,096 output tokens. Preserve the four clients' delays, synthetic files and actual prior answers. Run tasks 100–147 at C4 then C1 in standard, wide, aligned order, then reverse. For the C4 confirmation use 0–95, cycling E61f's three session patterns twice. For each 16-task block shuffle its ascending IDs with Python `Random(6400 + block)` and pop one per turn in slot order. Run standard, wide, wide, standard. Verify the new turn hashes separately from full histories.

All ten starts completed 138 requests each with no service failures, host KV, container swap or thermal slowdown. Host compaction occurred at startup on the first wide 48-turn run, outside the coding measurements. To recompute from the per-block records, use a new output file:

```sh
scripts/compare-agent-sessions.py evidence/e64/coding-48.jsonl evidence/e64/coding-96.jsonl --output effects.jsonl
```

The reducer resamples the same whole blocks on both builds, keeping the four sessions together. Across all 46,656 six-block mixes with replacement, the central 95% of gains was 1.94–4.58% forward and 1.77–4.30% reverse. Omitting the opening block left 2.41% / 2.19%. This measures sensitivity to the observed mix. Two launch pairs cannot establish a population confidence interval or a threshold for what people notice.
