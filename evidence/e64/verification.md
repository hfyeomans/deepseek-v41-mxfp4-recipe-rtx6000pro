# Keep the TP2 verification budget

**Refitting on short requests made long requests harder to predict.** Transferring a check to the lagging client also lost total progress. Neither change met the [condition for a live trial](../../plan/EXPERIMENTS.md#price-verification-and-test-one-fixed-budget-transfer). Keep [adaptive K=5](../e61/README.md#e61f-independent-coding-agents-at-262k--4) optional and drafts off by default.

## Graph cost depends on more than shape

One instrumented SGLang TP2 start, 204 GPU experts per layer, four 262K slots, compact DSpark, greedy, fresh inputs, thinking off. Fit the median time between host steps for each graph on 861 consecutive intervals with unchanged clients, width and row count. Training used C1–4 short inputs from fixture offset 6 and refilled HumanEval 0–11. Score separate requests without refitting.

| [Median absolute error relative to actual time](prices.jsonl) | Intervals | Frozen table | Single scale | Per graph |
|---|---:|---:|---:|---:|
| Short, offset 2 | 758 | 24.36% | 19.10% | 18.77% |
| HumanEval 64–79 | 124 | 64.36% | 8.63% | 10.53% |
| Fresh 15,900–16,050 tokens | 545 | 10.75% | 34.00% | 34.52% |
| All held out | 1,427 | **19.50%** | 24.20% | 23.84% |

The [frozen table](../e61/compact.json) also won pooled mean absolute error: 18.82 vs 19.17 / 19.37 ms. A common scale of 0.652 cannot change the winning budget. The 6 / 12 / 24-row fits used 785 / 21 / 55 intervals. Neither set selected 18 rows. Request type, run order and compaction varied together. These are prediction errors on the observed choices, not counterfactual speeds for other budgets.

## Helping the slowest stream cost the group tokens

Keep the total rows and graph fixed. Among the most advanced clients, donate the least promising last checked draft. Give it to the trailing client with the most promising next draft, only if its survival estimate is at least half the donor's. Count progress since generation began, excluding the prompt. Preserve the mandatory row and cap credit at 256 tokens.

| Four equal-length streams, three waves each | Offers | Recipient gained | Donor lost | Net | Change in minimum progress |
|---|---:|---:|---:|---:|---:|
| Short | 102 | 69 | 85 | −16 | +59 |
| Long | 98 | 40 | 66 | −26 | +36 |

Each offer is a **one-step replay**. A recipient gains one only if its entire checked prefix passed and the target's bonus token matches the next real proposal. A donor loses one only if the removed row was needed. Sum the changes from those isolated decisions. Never feed hypothetical tokens into later decisions or extrapolate to last completion time.

Draft generation consumed 3.00% of measured GPU step time on the held-out TP2 requests. The separate [TP3 coding comparison](../e70/README.md#adaptive-finished-more-programs-but-delayed-their-first-tokens) accepted about 89% of verified drafts. Neither establishes a case for [a larger external drafter](../../plan/RESEARCH.md#drafter-and-sampling-controls).

## A zero bonus counted padding in SGLang

On the [pinned source](https://github.com/sgl-project/sglang/blob/da64c5cbb8cf6bfd39be19da43573fdfd484c43a/python/sglang/srt/speculative/dspark_components/dspark_verify.py#L662-L686), compact greedy verification pads both candidate IDs and logits with zero. When the last real row predicts token 0, the padding matches it. Further padded rows also pick 0. The cap protects committed tokens, but `block_accept_lens` adds the discarded matches back to the statistic.

Across 77 requests, **30 of 8,002 request-steps** reported 139 such positions. Every nonzero `cap_trim` matched the padding width with a zero bonus at the limit. The replay uses the recorded proposal and target directly, never that statistic.

Run [check_padding.py](check_padding.py) on one CUDA device in the pinned recipe image with the SGLang overlay. It tests six graph replays, four rows each. Stock reported 5, 4, 3, 2, 1 and 5 spurious matches. With [only the candidate padding changed to −1](compact-padding.patch), all 24 committed prefixes, bonus tokens and lengths stayed correct, including a valid draft ID 0. All trim counts became zero. This is an isolated upstream reproducer, not a serving patch or a claim about sampled decoding.
