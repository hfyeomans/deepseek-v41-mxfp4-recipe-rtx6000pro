# E61: DSpark on Flash-1214 TP2

**Keep drafts off for the shared server.** K=2 finished every solo coding task sooner, but sent fewer, larger updates and lost 26.6% of wall throughput with four clients. The solo result merits a separate test on the winning engine. Neither arm used the full-size default recipe.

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

The repeated solo pacing loss already misses the [5% limit](../../plan/EXPERIMENTS.md#dual-profile-experiments). Stop before larger contexts, full coding, NLL, retrieval, stress and soak. Retain the SGLang + KT control: packed `el8`, 219/165, D4, 16 workers, 8,192-token chunks, 262K × 4 and no drafts. Do not change the no-build launcher default.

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
