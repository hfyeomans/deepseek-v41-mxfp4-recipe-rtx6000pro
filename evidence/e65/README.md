# Match the prompt before comparing reasoning effort

**Start at effort 50 for these coding tasks.** Each recipe passed all eight attempts at 50. More thinking used the same output allowance as the answer. All seven misses at higher effort exhausted 16,384 tokens. Four distinct prompts cannot establish the best general default. Keep the server defaults and [set effort explicitly in the client](../../docs/TROUBLESHOOTING.md#thinking-mode-surprises).

## Four tasks, two arrival patterns

Each cell counts passing implementations out of four. Time runs from the first send through the last response, including failures. C1 sends one request after another. C4 starts all four together. Both standard recipes ran without drafts, at temperature and seed zero, with unique cache keys and natural stops.

| Effort | Clients | TP2 passed | TP2 seconds | TP2 output tokens | TP3 passed | TP3 seconds | TP3 output tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 1 | 4 | 226.05 | 13,395 | 4 | 86.96 | 13,318 |
| 75 | 1 | 4 | 405.24 | 23,855 | 3 | 156.35 | 23,897 |
| 100 | 1 | 3 | 546.56 | 32,498 | 2 | 232.44 | 35,572 |
| 50 | 4 | 4 | 195.17 | 15,290 | 4 | 49.14 | 12,625 |
| 75 | 4 | 3 | 320.01 | 25,252 | 4 | 102.64 | 22,987 |
| 100 | 4 | 3 | 341.35 | 29,195 | 3 | 119.54 | 25,740 |

The [LRU cache review](../../scripts/bench-reasoning.py) explains six misses. At 75 the four-client TP2 answer started after 303.83 s and the solo TP3 answer after 107.02 s. Both stopped in the explanation before the implementation. At 100 neither engine returned an answer to the review in either pattern. Solo TP3 also exhausted the budget on the subarray problem. The two selected HumanEval tasks passed every time.

**OMP allows 32,768 output tokens in the documented configuration.** A separate solo LRU request at 75 passed on TP2 (13,320 tokens, 226.78 s) and TP3 (17,561 tokens, 114.43 s). Only TP3 exceeded the original allowance. Both TP2 runs passed with different token counts. These retries do not replace the original grades or test the larger limit at C4.

## The same tier name can change the model input

The Flash-1214 reference encoder, each tokenizer endpoint and actual chat input IDs agreed for all 12 task/effort pairs using **top-level names**. Send `high / xhigh / max` on TP2 or `low / high / max` on TP3 for 50 / 75 / 100. Omission selects off on TP2 and 75 on TP3. `none` disables both.

TP2's `/v1/tokenize` returned effort 50 for nested numeric `chat_template_kwargs` values 25, 75 and 100. Chat honored each number. Equal lengths hid different IDs. See the ordered `[tokenize, chat]` pairs in [checks](checks.jsonl). An integer 400 means HTTP rejection.

[OMP 19.8.8](omp.jsonl) sent 32 combinations to an isolated loopback recorder: eight levels with no map, explicit off only and each of the two [documented maps](../../docs/TROUBLESHOOTING.md#using-the-server-from-a-coding-agent-omp-amp-any-openai-compatible-client). Replaying the four mapped requests for `off`, `medium`, `high` and `xhigh` on each server returned the correct answer eight times. Without the off override, `off` sent `minimal`, enabling thinking.

A short TP2 answer can start with the closing reasoning delimiter (ID 128822). In [32 seeded checks](delimiter.jsonl), seeds 12 and 13 did this. Both reported one reasoning token, no visible reasoning and the right answer. All 32 passed. Check the rendered prompt and token accounting before treating an empty reasoning stream as disabled thinking.

## Clients kept streaming through replacement

| [Authenticated controls](checks.jsonl) | TP2 | TP3 |
|---|---:|---:|
| Two distinct, correct tool calls per request at 50, 75, 100 | 3/3 | 3/3 |
| Two streams, median wall tok/s | 73.65 | 255.57 |
| Median trial p95 gap / largest gap, ms | 32.65 / 42.38 | 8.04 / 55.34 |
| Disconnect to completed replacement, ms | 344 | 110 |
| Earliest survivor's final update after disconnect, s | 59.05 | 18.49 |

Pacing used seven overlapping pairs of 512 tokens after one warmup, temperature 0.2, thinking off. TP2 ranged from 69.86 to 82.15 wall tok/s, slower than the [freeze](../e72/README.md#tp2-freeze). This single launch after the coding panel does not isolate a cause or replace the baseline. For cancellation, close one of four streams after 32 updates. All three survivors delivered 2,048 tokens. The replacement finished before any survivor ended. No sampled thermal slowdown on either launch.

## No expert moves to coordinate

The [combined scheduler](../../plan/EXPERIMENTS.md#one-policy-for-queued-reads-and-expert-swaps) requires competing reads and reversible expert swaps. TP2 uses fixed `el8` and `ENGRAM_ADMISSION_PREFETCH=0`. [Live recovery](../e73/README.md#queue-and-recovery-costs-still-count) delayed new requests, and the clean restart bound missed the routing target. TP3 keeps all routed experts on GPU. Stop before a combined trial. Reopen when a placement policy protects the next request and a trace shows contention with queued reads.

## Audit the results

Use the [registered order](../../plan/EXPERIMENTS.md#match-reasoning-budgets-before-scoring-code), standard authenticated launches at `e329f2a`, Flash-1214 `8108c1f4` and [recorded image and source IDs](checks.jsonl). The tree had local documentation changes. The launch checks matched the [switch controls](../e71/README.md#switching-recipes) on image, overlay or signed core, and effective serving settings.

Use the subarray and LRU prompts in `bench-reasoning.py`, then HumanEval 115 and 129 with the [coding harness](../../scripts/bench-humaneval.py). Check [open implementations](../e58/open_tasks.py) in isolation. For repeated definitions require identical syntax trees and pass each copy. Grade the other two functions against [pinned base and extra tests](../e64/strict.jsonl) in both orders. Grade implementations only, not the explanation. This is a targeted panel, not a HumanEval score.

[Coding records](coding.jsonl) give input ID and answer hashes, grades and per-request clocks. `offset` and `done` are relative to the batch start. `first_reasoning` and `first_answer` are relative to the request. Divide passes by wall seconds and multiply by 3,600 for correct implementations/hour. Do not treat the two arrival patterns as independent task samples.
