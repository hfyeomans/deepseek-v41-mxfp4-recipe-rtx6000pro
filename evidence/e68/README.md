# E68: Hyperflare offload on two 300 W cards

**Keep SGLang + KT as the qualified TP2 recipe.** Hyperflare roughly halved first-token latency on long prompts at temperature 1. A separate [range export](#e68a2-positive-temperatures-work-zero-still-samples) restored 0.2 and 0.6. It silently serves a greedy request at 0.2. This test capped KV at 262,144 tokens total, where the qualified recipe allows 262,144 per client.

## E68a.1: four clients replacing finished tasks

**At temperature 1, Hyperflare delivered 15.0% / 34.9% more correct programs per generation hour.** It finished sooner on 144/155 and 145/158 tasks both engines solved. The first token usually took longer, but fewer streams stalled. The quality lead reversed. Two samples per task with seed and launch order changing together cannot establish parity.

| Four clients | KT, seed 0 | Hyperflare, seed 0 | KT, seed 1 | Hyperflare, seed 1 |
|---|---:|---:|---:|---:|
| HumanEval passed of 164 | 161 | 156 | 158 | 160 |
| Generation seconds, failures included | 286.26 | 241.18 | 303.68 | 227.97 |
| Correct programs/hour | 2,025 | 2,329 | 1,873 | 2,527 |
| Output tokens / wall tok/s | 29,752 / 103.93 | 31,010 / 128.58 | 30,205 / 99.46 | 29,497 / 129.39 |
| Mean simultaneous streams | 3.66 | 3.56 | 3.67 | 3.55 |
| Median / p95 first token, ms | 461 / 880 | 500 / 1,051 | 486 / 845 | 491 / 894 |
| Median / p95 completion, s | 6.21 / 12.28 | 4.90 / 10.99 | 6.47 / 14.20 | 5.06 / 10.02 |
| Mean remaining wait between updates, ms | 53.19 | 33.48 | 55.58 | 34.18 |
| Gaps over 500 ms / affected requests | 69 / 55 | 1 / 1 | 91 / 63 | 1 / 1 |
| Longest gap, ms | 773 | 515 | 1,112 | 515 |
| Valid pairs of streamed tool calls | 16/16 | 16/16 | 16/16 | 16/16 |
| Eight reasoning responses, tokens / wall s | 21,059 / 225.96 | 20,468 / 159.64 | 19,541 / 217.64 | 17,494 / 132.98 |

At seed 0 both missed 50 and 145. Only KT missed 130. Only Hyperflare missed 32, 38, 116, 132, 140 and 147. At seed 1 both missed 130, 132, 140 and 145, and only KT missed 32 and 108. [Restoring dataset helpers](../e58/helpers.py) recovered 50 on both and 38 on Hyperflare at seed 0. It changed no verdicts at seed 1. The table retains raw scores.

All four launches answered the six math questions correctly and finished without truncation. In isolated containers each subarray solution matched brute force on 4,686 cases (length 0–4 over −4, −1, 0, 2, 5 and divisors −5, −2, 1, 2, 3, 7). Each cache implementation passed a capacity-two read/update/eviction sequence and four threads doing 1,000 put/get pairs each. These are spot checks, not proof of thread safety.

**Reproduction.** [Stage records](quality.jsonl) follow launch order `native-t1q`, `kt-t1q` (seed 0), `kt-t1qrev`, `native-t1qrev` (seed 1). Use the two setups below without drafts. Run four serial then twelve C4 parallel-weather requests, checking both call IDs, arguments, finish reason and stream termination. Use tool seeds 0–15 then 100–115. Run the full [coding queue](../../scripts/bench-humaneval.py) at C4, 4,096-token cap, then the [reasoning queue](../../scripts/bench-reasoning.py) at C4, 16,384-token cap and effort 50 (KT 0.5). Set `temperature=1, top_p=1, top_k=-1` throughout. Match prompt hashes and lengths. Divide summed first-to-last update times by generation wall time for mean concurrent streams. Including first-token waits, all four launches averaged 3.98 requests in flight.

No temperature clamps, timed swap-outs or sampled thermal slowdowns. Hyperflare reported 121 / 73 cached tokens of 28,385 coding input tokens. KT did not report cache usage in the client response. These traces cannot link individual pauses to replacement prefills. In a separate [greedy KT test](../e60/README.md#e60f-faster-refills-without-changing-the-programs), all 166 pauses over 500 ms overlapped a peer waiting for its first token. That does not establish the cause of the difference between engines.

## E68a.2: positive temperatures work, zero still samples

**The new core honored 0.2, 0.6 and 1.0.** The [original](contract.jsonl) still fixes temperature at 1. Both streaming and ordinary requests returned HTTP 200 at zero, one FP32 step below the lower bound and one step above the upper bound. The server counted all six substitutions. It counted none at either boundary, one step inside each boundary, 0.6 or the omitted default. [Flare clamps to the nearest bound](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/server/request.rs#L933-L952). E68a.3 still needs argmax and E68a.4 still needs a client-visible rejection before generation.

All 18 stopping tests passed. In each mode at each temperature the model returned `ALPHA BETA GAMMA` naturally, cut the answer before `BETA` on request and returned `AL` with a one-token limit. The first two reported `stop`, the third `length`.

| Requested temperature | Highest-scored first token chosen / 384 | Expected / 384 | Log likelihood lead over closest alternative, nats | ΔNLL vs KT, nats/token | Document-clustered z for log probability |
|---|---:|---:|---:|---:|---:|
| 0.2 | 354 | 345.77 | 38.13 | +0.000742 | −0.92 |
| 0.6 | 316 | 305.25 | 14.86 | −0.000645 | +0.31 |
| 1.0 | 289 | 278.45 | 16.25 | −0.000562 | +0.25 |

**Method.** [Sampling records](sampling.jsonl) cover independent cache salts, four concurrent requests, thinking off, 256 trials per temperature on the sky prompt below and 128 on `Choose a name for a new database. Reply with just one invented word.` Interleave temperatures in that order, seeds 680000 through 681151, then shuffle with Python `Random(6814)`. For each response, divide the [raw log probabilities](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/docs/api.md#L94-L102) by each candidate temperature and normalize over the top 20. Sum log probabilities of the actual choices. All choices were in that set. The requested temperature fit best in all three groups. This tests the sampler, not answer quality.

The highest-scored choice occurred more often than expected: 959 vs 929.47 (z +2.46 across temperatures). On 768 new sky trials it occurred 573 vs 558.36 times (z +1.26). Use `Random(721912)` to sample 768 distinct seeds from `range(1000000, 2**31)` and shuffle the interleaved trials. All three requested temperatures again fit better than the alternatives. The excess shrank but kept its sign. Treat this as evidence that the settings differ, not proof of exact calibration.

The last two columns use **given IDs**, not generated text: eight E57 documents, 65,653 positions per temperature. Rotate the first temperature with each document. All three passed the pooled screen. The mean absolute score changes from the 1.0 run were 0.1252 and 0.1238 nats, close to the [variation between earlier runs at the same temperature](#the-bios-score-reversed-on-repeat). Do not attribute small score differences to temperature.

**One fresh-prompt speed screen at 0.2.** Using the [same 256-token and prefill fixtures](#how-to-reproduce-the-temperature-1-comparison), the median was 98.38 wall tok/s solo and 123.20 across four clients. The last client started at 986, 1,064 and 1,038 ms. First token at 16K / 32K took 1.837 / 3.558 s (8,701 / 8,971 prompt tok/s). No cache hits or clamps on these 21 requests. The core ran on a different NVMe from the original export. These are single-launch measurements, not a matched engine comparison or a 262K × 4 result. Test `--packed-prefill` separately for concurrent starts.

### The cached TP2 weights passed preflight

To reproduce the December 19 check, copy the pinned [recipe](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/deepseek41/recipe.py#L927-L930) and add only `"temperature": SamplingRange(.2, 1.)` to `ranges`. Keep the default at 1, top-p at 1, top-k at −1 and the existing repetition penalty range. Use the [same export settings](#what-ran) with `--reuse-weights`, recorded idle memory and the copy as the recipe source root.

The stock declaration failed the range assertion. The candidate changed the source digest but matched the checkpoint revision and all 20 preparation parameters. Ignition's [reuse preflight](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/ignition/cli/serve.py#L992-L1005) accepted TP2 SM120 and rejected both TP3 SM120 and TP2 SM90 against this signed cache. That rules out reusing this deployment for TP3, not running TP3 itself.

Each rank's offload index contains 40 × 384 entries. All 15,360 offsets per rank matched the 9,400,320-byte stride and the 40 segment lengths. The [packer](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/components/tiered_moe/packer.py#L4281-L4304) can rewrite scales and the manifest even when it reuses segments. Export against an independent cache copy with private metadata and read-only external segments. Compare original file metadata before and after. Within the copy, 171 data files totaling 506,975,645,584 bytes shared inodes with the stock core. The new core passed four signature checks and verified all 472.2 GiB of stored data before serving.

## Faster solo, a longer wait for the last client

Each cell gives the median in the first order (Hyperflare then KT) / reverse order (KT then Hyperflare). [Launch and batch records](screen.jsonl) use `native-t1` and `kt-t1`, with `r` for reverse. Each launch ran three fresh batches per row. Decode wall rates include first-token time. Per-stream decode rates exclude it.

| Fresh at temperature 1 | SGLang + KT | Hyperflare |
|---|---:|---:|
| Solo wall tok/s | 56.70 / 57.67 | 100.26 / 92.67 |
| Four clients, total wall tok/s | 112.82 / 111.98 | 121.42 / 121.80 |
| Four clients, median stream tok/s | 31.29 / 31.10 | 32.86 / 33.09 |
| Four clients, median first token, ms | 911 / 934 | 617 / 689 |
| Four clients, last first token per batch, ms | 924 / 945 | 1,079 / 1,060 |
| Four clients, p95 visible gap, ms | 36.85 / 40.01 | 33.39 / 33.92 |
| 16K first token, s | 3.656 / 3.816 | 1.785 / 1.846 |
| 16K prompt tok/s | 4,362 / 4,189 | 8,949 / 8,656 |
| 32K first token, s | 7.029 / 7.164 | 3.431 / 3.591 |
| 32K prompt tok/s | 4,550 / 4,464 | 9,299 / 8,918 |
| GPU J/output token, solo | 6.84 / 6.82 | 5.32 / 5.51 |
| GPU J/output token, four clients | 3.22 / 3.26 | 4.31 / 4.30 |

Hyperflare improved solo throughput by 77% / 61% and four-client throughput by 7.6% / 8.8%. But the last of four clients waited 17% / 12% longer to start and the GPUs used 34% / 32% more energy per token at four clients. In one reverse batch the four streams started at 234, 426, 843 and 1,060 ms. Check packed prefill separately if this persists after sampling parity. Two clients ran only in reverse: 80.90 vs 113.47 wall tok/s (KT vs Hyperflare).

Both engines solved 16/16 programs at both widths in each order. Solo generation took 41.14 / 41.24 s on KT vs 24.50 / 27.81 s on Hyperflare. At four clients it took 22.37 / 22.41 s vs 17.64 / 17.34 s. Hyperflare reused 457 prompt tokens on the reverse four-client coding run. On the separate repeated decode stage it reused 1,067/1,356 prompt tokens including warmup in each order; KT logs showed zero hits. Repeated four-client wall rates (101.91 / 100.37 vs 139.94 / 137.55) include that cache advantage.

The first Hyperflare process had already run API and scoring probes. A trailing shell syntax error occurred after measurement; the stage records, usage and clean server exit were checked separately. Discard the first reverse Hyperflare attempt: one of 32,025 prompt tokens was cached. The replacement used a new salt per prefill and reported no hits on fresh work. The matched stages covered 73 / 79 requests per engine including warmups. No sampling clamp counter increased at temperature 1.

Hyperflare moved 730 / 759 GiB of expert data from host to GPUs during the 15 fresh decode requests. Median host NVMe reads per 32K request were 3,621 / 6,017 MiB vs KT's 2,903 / 2,902 MiB. These are system counters, not Engram-only reads. Minimum free VRAM on GPUs 0/1 was 318/335 MiB vs 1,952/1,937 MiB on KT. Peak temperatures were 89.55/85.78 °C vs 86.12/80.02 °C. No measured batch had a swap-out or OOM kill. Host counters did record swap-ins and some swap-outs outside timed batches. No sampled thermal slowdown. GPU joules exclude CPU and storage.

## How to reproduce the temperature-1 comparison

Use the same streaming client on both servers. Override the request at the wire to `temperature=1, top_p=1, top_k=-1`, omit `min_tokens` and disable thinking (`thinking=false` on KT, `enable_thinking=false` on Flare in `chat_template_kwargs`). Check the actual requests: [the coding harness](../../scripts/bench-humaneval.py) labels its normal runs greedy even when the caller overrides the transport. Match message hashes, seeds and reported prompt lengths across engines. Reject a change in any Flare clamp counter.

1. Run [bench-decode.py](../../scripts/bench-decode.py) `one_run` with 256 tokens per stream, distinct prompts at offset 6, seeds 6800, 6900 and 7000, C1 then C4. Flush KT or use a new Flare cache salt **before each batch**. Check `finish_reason=length` and all token counts. Use total tokens divided by batch wall time, including first-token delay.
2. Repeat without flushing, discarding one warmup at each width. Report this separately: a repeated request need not hit either engine's prefix cache.
3. Use [bench-prefill.py](../../scripts/bench-prefill.py) `make_prompt(n, Random(6810 + 1000*n + i))` for `n` of 16,384 and 32,768 and `i` of 0, 1 and 2. Request one token. Divide actual prompt tokens by first-token latency before taking the median. Fresh means no prefix reuse, not cold storage.
4. Generate and sandbox-score HumanEval tasks 0–15 with a 1,024-token limit and seed 0 at C1, then C4. C4 repeats the questions. Count correct programs and generation time, excluding sandbox time. This is a short screen, not greedy pass@1 on the full suite.

## The stock core changes the request

The [sampling record](contract.jsonl) starts with the signed core ID, tokenizer checks, pooled scoring and the server's sampling contract. The next 80 rows are uncached first-token probes. All use the first sky-color prompt in [verify-batch-consistency.py](../../scripts/verify-batch-consistency.py), seed 0, thinking off, temperature 0, 16 output tokens and four alternatives. Each of eight rounds used two solo requests, four concurrent requests sharing a fresh cache salt and four with independent salts.

| Requested | Observed on the stock core |
|---|---|
| Temperature 0.2, fixed-length decode | Temperature clamp counter rose from 22 to 42 on 20 requests. Discard these timings. |
| Temperature 0, same prompt | Counter rose from 48 to 60 on 12 requests. Minimum common prefix at C4 was zero characters. |
| Temperature 0, first-token probes | The server chose a lower-scored token 2/16 times solo, 9/32 with a shared salt and 9/32 with independent salts. No top-score ties. |

This invalidates the greedy test. It does not establish a batch-row bug. [DeepSeek's own sampler](../../plan/RESEARCH.md#hyperflare-on-two-and-three-cards) takes argmax at zero. This export fixes temperature at 1, top-p at 1 and top-k at −1. An unchanged seed does not turn sampling into argmax.

Five E52 renderings matched the reference IDs: ordinary text, literal special tokens, a tool result, numeric effort and high effort. Parallel weather calls and a red image passed once under the fixed sampling policy. These checks do not qualify reasoning or tool reliability.

## The BIOS score reversed on repeat

Score the **given** token at every position after the first, independent of the sampled continuation. Compare `/v1/completions` with `prompt_logprobs=0` against the exact IDs from [E57](../e57/README.md) `el81/corpus`. The second `el8` reference, E55 repeat qualification and both E60d confirmation controls reproduced all 65,653 reference log probabilities exactly.

Hyperflare's pooled ΔNLL was **+0.000060 / +0.000039 nats/token** (positive is worse), paired log-probability z −0.062 / −0.041 and document-clustered z −0.035 / −0.023. Both pass the pooled screen. The [same eight documents](documents.jsonl) used identical reference hashes. The BIOS guide went from +0.00925 to −0.00912, losing ground in 15 then 5 of 19 consecutive 512-position blocks, including the shorter final block. The apparent regression did not repeat.

Between the two Hyperflare launches, **63,916 of 65,653 log probabilities differed**. Mean absolute change was 0.12584 nats, comparable to each launch's distance from KT (0.12607 / 0.12746). These are scores for fixed IDs, not changed output tokens. [Flare documents](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/docs/logprobs-design.md#L159-L164) how reduction order can amplify rounding through routing. We did not isolate the cause here. Repeat on unseen technical text and compare within-engine spread before interpreting a document-level difference.

## What ran

Both servers used GPUs 0 and 1 at 300 W each, no drafts, thinking off and the [same local checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe). This compares two complete stacks. Storage, cache policy, activation arithmetic and chunk size differ.

- SGLang + KT: clean recipe `a79fd893`, overlay `396feb89`, image `314749b5`, packed Engram, `el8` 219 GPU / 165 CPU experts, D4, 16 workers, 8,192-token chunks, 1,024-token cutoff, static fraction 0.96, 65,536 tokens per client and four slots.
- Hyperflare: [build, pins and host checks](../../plan/RESEARCH.md#hyperflare-on-two-and-three-cards). Export `deepseek-v4.1-flash-1214 --gpus 0,1 --max-concurrency 4 --enable-offload --offload-only --offload-predictor none --offload-extents-dir DIR --prompt-logprobs --no-mtp`. Captured 4,096-token prefill, no packed prefill, BF16 MLA and MXFP4 experts with compressed scales. The 268.95 GiB intermediate extents were not mounted for serving. The 472.2 GiB core contains converted weights, Engram and executable graphs. Neither required another checkpoint download.
- Run native `flare run` offline on loopback with `--verify-weights --gpus 0,1 --max-concurrency 4 --kv-cache-limit 262144 --kv-cache-extend off --pool-ram 144G --embedding-table-storage disk`. Verify the local signer and license independently. With the core mounted read-only, give the cache's `locks` directory write access for leases. This host used `--bypass-performance-check` for the documented driver warnings. Signature and data checks stayed on. The first launch verified four signatures and all stored data in 105.4 s total startup, including 65.9 s reading and verifying data. This is not an E72 first-use comparison.

The reverse launch took 108.5 s with the same signed core and verification. Hyperflare reserved 167.41 GiB across two GPU expert pools and 144 GiB in host memory for 268.95 GiB of expert data. These are pool capacities, not a count of resident experts. Engram used disk plus a 4 GiB row cache. The KV limit is **262,144 total**, unlike 262K per client. Neither allocating that pool nor running four short requests proves four full 64K completions.
