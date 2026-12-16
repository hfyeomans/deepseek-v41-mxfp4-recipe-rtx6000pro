# E57: faster fixed-length code, slower finished suites

**Keep el8.** Both new maps beat the fixed-length speed target in both launch pairs. Neither cleared the corpus quality check, and neither finished the 164-task HumanEval generation run faster. There is no qualified coding preset.

## Six fresh servers, same GPU budget

Flash-1214, TP2 on GPUs 0/1 at 300 W each, packed Engram, 262K × 4, 219 GPU and 165 CPU experts per layer. Recipe `256e0f4`, overlay `396feb892`, image `314749b5a268`. We verified the served map, packed layers, API and same-prompt batches 1–4. The recorder was off. See the [protocol and excluded pilot](protocol.md) and [per-launch measurements](launches.jsonl). Each cell lists forward / reverse launch medians. Wall rates include the prompt and the slowest stream.

| Placement | C1 wall tok/s | C2 wall tok/s | C4 wall tok/s | C4 summed decode tok/s | C4 p95 gap, ms |
|---|---:|---:|---:|---:|---:|
| el8 | 51.87 / 52.97 | 78.44 / 78.80 | 111.32 / 110.52 | 143.68 / 144.23 | 34.04 / 33.92 |
| Balanced | 56.29 / 56.02 | 89.01 / 88.71 | 138.04 / 137.83 | 183.16 / 181.60 | 25.52 / 25.95 |
| Blend | 55.48 / 56.32 | 85.56 / 88.75 | 131.20 / 136.15 | 174.94 / 177.01 | 26.16 / 26.19 |

Each candidate won all six matched quartets. Balanced gained 16.7–30.2% per quartet and blend 16.3–29.6%. C1 depended on the task: balanced won 20/24 singles, with median paired gains of 1.6% / 1.8% on Python review and 10.7% / 10.8% on implementations. Blend won 24/24, gaining 4.1% / 4.7% and 7.4% / 7.8% respectively. Each launch repeated the same 12 prompts, forcing 384 tokens. These are two repeats, not 24 independent tasks.

| Placement | 16K TTFT, s | 16K prefill tok/s | 32K TTFT, s | 32K prefill tok/s | 32K median longest peer pause, s |
|---|---:|---:|---:|---:|---:|
| el8 | 3.578 / 3.581 | 4,454 / 4,457 | 7.024 / 6.988 | 4,554 / 4,573 | 5.24 / 5.22 |
| Balanced | 3.663 / 3.656 | 4,345 / 4,358 | 7.150 / 7.153 | 4,469 / 4,467 | 5.33 / 5.34 |
| Blend | 3.608 / 3.610 | 4,416 / 4,409 | 7.054 / 7.060 | 4,534 / 4,531 | 5.26 / 5.26 |

Fresh prompts after conditioning, three per size. The pause comes from a separate test with an active Rust stream. Changing the map did little for this scheduling problem (E60). During performance sampling, free VRAM fell as low as 224 / 289 MiB across launches. Busy median power ranged from 214–229 / 215–228 W and peak temperatures reached 89.34 / 83.76 °C, with no sampled thermal slowdown.

## The quality and completion checks changed the decision

| Placement | ΔNLL vs E52, nats/token | Cluster z | HumanEval passed | Output tokens | Generation time |
|---|---:|---:|---:|---:|---:|
| el8 | 0 | 0 | 160/164 | 30,354 | 279.42 s |
| Balanced | +0.002826 | −1.85 | 158/164 | 30,849 | 402.50 s |
| Blend | +0.003536 | −2.59 | 161/164 | 30,602 | 304.18 s |

All three reproduced their own scores exactly across launches on 65,653 tokens. Both candidates exceeded +0.002; blend also exceeded the absolute z limit of 2. Moving an expert changes which arithmetic runs it. This is a failed promotion check, not proof of a particular loss in coding ability.

HumanEval ran once per map at C4 on the reverse launches. Similar output counts rule out token volume alone as the explanation for the wall-time difference. The experiment did not isolate the cause. All maps found 6/6 scored reasoning answers; el8 exhausted 16,384 tokens without a final answer on the unscored LRU review. The candidate NLL failures stopped their forward reasoning runs, so we collected those diagnostics after HumanEval on the reverse launches. Do not compare reasoning timing across orders. Keep the LRU case in E65.
