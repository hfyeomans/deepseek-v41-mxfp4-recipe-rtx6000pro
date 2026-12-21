# E71: TP3 capacity and workload checks

**The target-only TP3 build repeated all 164 greedy programs and all 1,319 math answers.** It runs Flash-1214 on three 96 GB SM120 cards at 300 W each. All 15,360 routed experts stay on the GPUs. Hybrid Engram keeps one table in RAM and reads the other from NVMe. [TP2](../e72/README.md#tp2-freeze) remains the two-card default. See [how to switch](../../docs/CONFIG.md).

## What changed on the three-card build

The exported sampler now selects the highest allowed score at explicit zero, breaking ties by lowest token ID. The server rejects unsupported sampling requests before scheduling them. With a **positive** temperature below 2⁻⁶³, [the request guard](../../patches/hyperflare-inference/0004-guard-positive-temperature.patch) reserves enough headroom to avoid the observed FP32 scaling overflow. It keeps older core metadata readable. Omitted temperature stays at 1.

Greedy sampling alone could not fix the changing scores. [E69](../e69/README.md#every-trim-must-use-the-same-tie-order) fixed order-dependent reductions and attention selection, including five intermediate selection sites. The final export passed 6,720 selector comparisons and 36 nonempty live document pairs. These changes affect execution and can change generated answers. They do not train, prune or requantize the model.

The [inverse weight check](weight_check.py) compared [93,684 target tensors](weights.jsonl) with 502,353,148,368 source bytes under the export's packing, padding and sharding transforms. The largest scale was 127, below the cap of 247. The final export reuses all 135 audited weight and Engram files from `3cd6c458`. The audit excludes 2,401 predictor tensors. [Adaptive MTP-5](../e70/README.md#drafting-helped-a-work-queue-more-than-four-fixed-streams) needs a separate build and its own tests.

## Throughput includes the wait for first text

Use [the matched run](qualified-matched.jsonl) to compare with the frozen TP2 benchmark. Both use temperature 0.2 for the short prompts with 512 forced output tokens per client and zero for fresh prefill. The second TP3 column reports a separate start at the engine's default temperature 1. Wall rate counts all outputs from dispatch to last completion. Summed decode adds individual rates after first text. These are medians of six solo and three concurrent batches, not an average across temperatures.

| Clients | Wall tok/s, 0.2 | Wall tok/s, 1 | Summed decode, 0.2 | Per client, 0.2 | Median / last TTFT, ms, 0.2 | Batch p95 gap, ms, 0.2 | GPU J/token, 0.2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 154.83 | 155.50 | 157.07 | 157.07 | 54 / 54 | 6.72 | 5.02 |
| 2 | 256.44 | 256.55 | 260.97 | 130.34 | 76 / 99 | 8.01 | 3.12 |
| 4 | 387.23 | 386.70 | 397.63 | 99.38 | 144 / 218 | 10.32 | 2.16 |

| Fresh prompt | Input tok/s, greedy | First text, s, greedy | Input tok/s, 1 | First text, s, 1 | First HTTP packet / first text, ms, separate probe |
|---|---:|---:|---:|---:|---:|
| 16K | 23,977 | 0.670 | 24,032 | 0.669 | 4.64 / 633 |
| 32K | 25,211 | 1.268 | 25,772 | 1.241 | 9.05 / 1,237 |
| 64K | 26,077 | 2.449 | 26,158 | 2.442 | 17.21 / 2,432 |
| 128K | 26,147 | 4.889 | 26,170 | 4.876 | 33.11 / 4,870 |

Divide actual input tokens by time to first text for each of three new prompts per size, then take medians. Fresh prompts do not imply a cold host. The [separate loopback probe](qualified-packets.jsonl) used temperature 1. HTTP headers arrived well before the first nonempty content. Recompute with `python3 scripts/bench-tp3-stream.py --summarize evidence/e71/qualified-packets.jsonl`.

## Repeat the same work before comparing different histories

| Workload | Result | What repeated |
|---|---|---|
| [HumanEval](qualified-code.jsonl), four active clients | 160/164 twice, 6,430 / 6,490 correct programs per generation hour | Identical text, programs and grades. Four misses: 130, 132, 140 and 145. |
| [HumanEval+](qualified-plus.jsonl) | 151/164 twice | Regrade of the same programs, including 122,683 extra cases. Count the timeout on 163 and the imperfect reference on 32 as nonpasses. |
| GSM8K, fresh starts in opposite orders | 1,277/1,319 twice | Identical output, answer, usage, stop and grade per problem. Three unparseable answers include two truncations. |
| Greedy token selection | 4,096/4,096 maxima | Sampling at 1 picked below the maximum 82/1,024 times. |
| Two sets of eight documents | Three identical score passes each | Mean loss vs TP2 changed by +0.001561 and −0.001949 nats/token. Both passed the paired screens. |

Use [bench-humaneval.py](../../scripts/bench-humaneval.py) with `--concurrency 4`, the default seed, no thinking, and a new output directory per pass. Grade only inside the isolated container. The stricter regrade uses HumanEvalPlus v0.1.10 and [EvalPlus](https://github.com/evalplus/evalplus/tree/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e). Use [bench-gsm8k.py](../../scripts/bench-gsm8k.py) with the [pinned test split](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl), reversing order on restart. These scores describe this prompt, budget, extractor and grader, not a leaderboard submission.

**Reusing history is a different comparison.** On predecessor `3cd6c458`, [task 103](isolate.jsonl) changed even with one client. [Generating the previous answer](endpoint.jsonl) and prefilling the same token IDs could produce different cached values on the next turn. In a [984-request crossover](crossover.jsonl), both fresh arms returned identical programs on all 164 tasks and passed 154. Across all four arms, 20 answers changed. Only task 67 changed grade, from wrong to right with generated history. That does not establish a gain or identify the cause of every live difference. Check inputs, cache isolation, replay under like conditions and repeated quality losses. Do not require two different execution paths to return identical source code.

## Four slots served the full load

Across [six starts of the signed target](qualified-checks.jsonl), the server completed 4,166 requests, counted two intentional cancellations and reported zero failures. All four slots returned on every start. No host KV, container swap, OOM, sampling substitution or thermal slowdown was observed. Peak sampled temperature was 87.62 °C. The least free VRAM sampled on any card was 2,948 MiB. These counters measure service health, not answer quality.

| Check | Result on the final build |
|---|---|
| Admission and recovery | Rejected 44 unsupported inputs without model work. All 36 supported controls ran. Closing a stream freed a slot within 21.83 ms in both trials. The replacement answered within 133 ms while the other three kept streaming. |
| Full windows | All four clients streamed together for 10.25 / 10.34 s at 261,120 input + 1,024 output tokens each. The last client started at 40.45 / 40.35 s. |
| Retrieval | 6/6 at each of 63,563, 255,388, 511,145 and 1,022,456 actual input tokens. With the requested fact **absent**, the model invented an answer on 1/40 at 32K and 3/40 at 262K. |
| Restarts | At temperature 1, HumanEval passed 157/164 and 160/164. All 32 parallel tool requests, eight image controls and both reasoning suites passed. |
| Mixed soak | 48 requests, 21,504 output tokens in 70.04 s. The p95 gap between updates was 10.13 ms, the longest 196 ms. |
| Batch consistency | Four fixed prompts at one through four clients: all 40 responses matched their references. |
| Live coding | Solo: 44/48 correct in 144.09 s. Four agents: 43/48 in 67.25 s. Task 103 changed rounding convention. Median first text was 120 / 183 ms. |
| Long queues | With about 125K input tokens each, all eight and all 16 clients finished in 48.46 / 99.98 s. Four ran at once. The other four or twelve waited. Last first text took 43.36 / 95.58 s. |

**One pause affected three coding agents.** Their streams stopped updating for [the same 649 ms](arrival.jsonl) while a fourth request with 3,239 input tokens waited to start. The predecessor showed 657 ms at the same point. Both had drafting disabled. [E64](../../plan/EXPERIMENTS.md#draft-selection-on-three-gpus) compares that arrival with no arrival before attributing the delay to prefill, scheduling or storage.

## Switching recipes

**Two authenticated [TP2 → TP3 → TP2 round trips](switch.jsonl) passed.** [Stop and restart](../../docs/CONFIG.md#switch-between-two-and-three-gpus) with the same URL, model alias and bearer file. TP2 ran before TP3 was installed. The one-time local install linked 148 files in 0.25 s. Switching needed no download, rebuild or configuration edit. It clears the conversation cache.

| TP2 overlay | TP2 ready | TP3 ready | TP2 ready again | GPU memory owned by the server, MiB |
|---|---:|---:|---:|---|
| 0068 | 130.2 s | 95.8 s | 130.7 s | TP2: 96,678 / 96,336. TP3: 94,222 on each card. |
| 0069 | 190.6 s | 95.7 s | 167.3 s | Same on all three starts. |

All six starts streamed the right answer, returned both tool calls, passed two coding checks and rejected unauthenticated requests with HTTP 401. Five invalid launches per start left the active server answering. Each return restored the exact TP2 configuration, image, overlay and GPU owners. These are readiness observations, not a controlled startup comparison.

**Rotate keys used with older TP2 builds.** The initial test on 0067 exposed its disposable key in startup logs. We discarded that run. Patches 0068–0069 redact credentials and resolve the file before constructing server arguments. Neither repeat exposed its test key in logs, container inspection, manifests or TP2 server info.

## Build the target-only export

Start with the [E69 pins and local build environment](../e69/README.md#check-graph-coverage-before-loading-weights), including separate caches and approved local signing material. Use clean checkouts of NVIDIA Hyperflare `f8be69c0`, Hyperflare Recipes `5baddad9` and the [FlashInfer fork](https://github.com/local-inference-lab/flashinfer/tree/4d616af20c564c4516a2355927221e2f7d1f3091) at `4d616af2`. First apply [recipe #478 plus patch 0002](../e69/README.md#use-upstream-fixes-for-new-tp3-exports) exactly as linked. From this repository root apply the remaining changes in order:

```bash
set -euo pipefail
git -C "${HYPERFLARE:?}" apply "$PWD"/patches/hyperflare-inference/000{1,2,3,4}-*.patch
git -C "${HYPERFLARE_RECIPES:?}" apply "$PWD"/patches/hyperflare-recipes/0005-*.patch \
  "$PWD"/evidence/e69/{sum3,prefill,planner}.patch
for patch in ordered hierarchical dense late partition two-way direct warp \
  ordered-decode ordered-projections decode-topk decode-candidates all-trims; do
  git -C "${FLASHINFER:?}" apply "$PWD/evidence/e69/$patch.patch"
done
cargo build --release --locked --manifest-path "$HYPERFLARE/flare-cli/Cargo.toml" --bin flare
```

Rebuild the exporter with those sources, including the patched Python modules. In the export environment, use the local Flash-1214 snapshot `8108c1f477ea07125394e8be834696f6f9b13cfe` and a private configuration:

```bash
B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1 ignition export deepseek-v4.1-flash-1214 \
  --config "$CONFIG" --gpus 0,1,2 --max-concurrency 4 --prefill-chunk-size 3840 \
  --prompt-logprobs --no-mtp
```

Use `--reuse-weights` only with a matching immutable export. Exclude the diagnostic trace patches. Verify the signed ranges, resident ranks and payload before [installing locally](../../docs/CONFIG.md#install-a-local-tp3-export-once). The measured core starts with `39fec630`, the CLI with `4f6dedca`. Local signing, compiler versions and autotuning can change hashes and kernel choices. Recheck a rebuild rather than inheriting these numbers by configuration alone.

## Historical baseline before greedy support

**All sections below describe the earlier positive-temperature candidate.** It served four full contexts and reused cancelled slots but rejected temperature zero. A [separate patched export](../e69/README.md#one-coding-result-changed-under-the-same-settings) honored zero but changed one coding test outcome on repeat. The [intermediate build](../e69/README.md#short-code-repeated-while-seven-documents-still-diverged) repeated a short code fragment but still changed seven document answers. These results motivated the fixes above.

## Four requests made progress at the full limit

Each client sent 261,120 input tokens and received 1,024 output tokens. All four streamed together for **9.22 s**. Across 46 shared samples the engine held at least 1,044,992 KV tokens on the GPUs. Each client delivered 965 updates between the first and last shared samples. The worst gap across the entire test was 182 ms. The separate 64K and 262K retrieval checks each returned six correct pairs and stopped normally.

The [full-context wave](first.jsonl) delivered **417.14 summed decode tok/s**, but just **85.04 output tok/s** over the whole request. Processing 1,044,480 input tokens took 38.62 s through the last client's first token. Shortening each output to 256 tokens on nearly as much input lowered wall throughput to 25.28 tok/s.

| Input + output per client, four clients | Input tok/s | Median TTFT, s | Last start, s | Summed decode tok/s | Wall tok/s | Batch, s | Worst gap, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 63,203–63,559 + 256 | 25,944 | 9.357 | 9.763 | 395.41 | 85.11 | 12.03 | 168 |
| 253,242–253,924 + 256 | 26,473 | 37.665 | 38.305 | 394.47 | 25.28 | 40.51 | 178 |
| 261,120 + 1,024 | 27,045 | 38.520 | 38.620 | 417.14 | 85.04 | 48.17 | 182 |

Each row is one wave. Input throughput divides actual prompt tokens by the time from first dispatch to the last client's first text. The next table uses **short prompts** and repeated batches.

| [512 output tokens per client](decode.jsonl), temperature 1 | C1 | C2 | C4 |
|---|---:|---:|---:|
| Summed decode tok/s | 167.07 | 274.03 | 412.42 |
| Median individual decode tok/s | 167.07 | 137.04 | 102.95 |
| Wall output tok/s, including first token | 162.83 | 265.61 | 394.84 |
| Median first text / last client to start, ms | 85 / 85 | 125 / 164 | 224 / 356 |
| Median batch p95 update gap, ms | 5.99 | 7.26 | 9.56 |
| Batch duration, s | 3.14 | 3.86 | 5.19 |
| Three GPUs, J/output token | 5.02 | 3.18 | 2.21 |
| Batches | 6 | 3 | 3 |

Use [bench-decode](../../scripts/bench-decode.py)'s definitions. For each client divide output tokens after the first by decode time, then sum rates within a batch. For wall throughput divide all outputs by batch duration. Report medians across batches, except individual rates and first text, which pool clients. The last-start statistic takes the slowest TTFT per batch.

| Prompt target | First sweep TTFT, s | First sweep input tok/s | Fresh TTFT, s | Fresh input tok/s | Fresh GPU J | Fresh Engram reads, MiB |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 0.749 | 21,224 | 0.640 | 25,065 | 571 | 427 |
| 32K | 1.139 | 28,049 | 1.192 | 26,853 | 1,067 | 837 |
| 64K | 2.551 | 24,986 | 2.352 | 27,157 | 2,100 | 1,655 |
| 128K | 4.473 | 28,614 | 4.696 | 27,172 | 4,186 | 3,126 |

The first sweep ran in increasing size order after admission and arithmetic checks. Fresh values are medians over three distinct prompts per size after stress. Energy sums the three GPUs per request. Reads use the engine's Engram disk byte counter, not a device trace. Neither sweep measures a cold host. A separate 16K × 4 wave took 2.43 s from first dispatch to last first token. Use the [paired storage test](../e70/README.md#one-resident-table-hid-nearly-all-the-wait) to estimate the effect of moving one table.

## The first packet carries HTTP headers

**At 32K the client received a packet in 9.59 ms and waited 1.155 s for text.** The [packet run](stream.jsonl) recorded the first response payload on Linux loopback, the first read, the first server-sent event and the first nonempty content separately. The first event contained no text on all 52 measured requests. Content followed a median 0.052 ms later.

| Target × clients | Packet ms | HTTP read ms | First event ms | TTFT ms | Last start ms | Input tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Short × 1 | 0.532 | 0.551 | 51.644 | 51.688 | 51.688 | n/a |
| Short × 2 | 0.566 | 0.575 | 73.945 | 73.980 | 96.232 | n/a |
| Short × 4 | 0.630 | 0.774 | 136.006 | 136.039 | 209.082 | n/a |
| 16K × 1 | 5.336 | 5.347 | 621.663 | 621.733 | 621.733 | 25,846 |
| 32K × 1 | 9.589 | 9.612 | 1,154.997 | 1,155.064 | 1,155.064 | 27,700 |
| 64K × 1 | 17.634 | 17.668 | 2,278.980 | 2,279.056 | 2,279.056 | 28,026 |
| 128K × 1 | 36.281 | 36.304 | 4,577.755 | 4,577.822 | 4,577.822 | 27,875 |
| 261,120 × 1 | 75.645 | 75.688 | 9,593.277 | 9,593.345 | 9,593.345 | 27,219 |
| 16K × 4 | 14.450 | 14.481 | 2,291.151 | 2,291.210 | 2,383.370 | 26,850 |
| 261,120 × 4 | 335.510 | 335.547 | 38,115.349 | 38,115.394 | 38,557.141 | 27,089 |

Run `python3 scripts/bench-tp3-stream.py --summarize evidence/e71/stream.jsonl` offline. To measure again, run the [probe](../../scripts/bench-tp3-stream.py) without arguments on a fresh instance of the selected configuration on port 18690. It timestamps the first response byte with `SO_TIMESTAMPNS_NEW` and `MSG_PEEK`. Times start before connection and upload, after JSON preparation. They exclude external network latency.

Both diagnostic starts completed 53/53 requests including one warmup with no prefix hits. Only the second measured packets. Use the median per request for each response milestone. For each wave, measure last start from first dispatch to last first text. Divide total server-reported input by that interval, then take the median across waves. Three waves per row except one full wave. Short prompts requested 128 output tokens, prefill probes one, and the full wave 1,024. The build matched the 512-token benchmark, but the traffic history differed. Keep both sets of TTFTs.

## A new request finished while the other three kept streaming

Start four distinct requests with a barrier. Wait for all four to stream and confirm there are no free slots. Close one HTTP response after at least 32 content updates. Poll for three active requests and one free slot every 10 ms. Immediately submit `17*19` and require `323` with a normal stop before any peer finishes. Repeat with another client and fresh prompts.

| Client closed | Free slot observed by | Replacement TTFT | Correct answer after close | First peer finished after close |
|---|---:|---:|---:|---:|
| 0 | 22.2 ms | 176 ms | 217 ms | 17.34 s |
| 3 | 22.3 ms | 176 ms | 224 ms | 17.37 s |

All six surviving streams completed 2,048 tokens. Both trials counted one cancellation, no failed requests and all four slots free at the end. These are upper bounds from two local socket closes. They do not measure how quickly an agent harness forwards a user's stop command.

## Passing averages hid different token rankings

All six pooled comparisons passed the [existing score limits](../../plan/EXPERIMENTS.md#dual-profile-experiments) across two eight-document sets. Yet E58 token 5,276 scored −162.08, −26.28 and −8.95 on identical inputs. The 128-token probe gave ten different score vectors in ten attempts. In the 24-token chat probe, `Sun` led 25 times and `During` led five times. The winner flipped at every tested temperature, including 0.2. These are **raw rankings**, separate from the token sampled. The [layer 28 tie](../e69/README.md#the-three-ranks-disagreed-on-a-tied-attention-slot) on a different export cannot explain differences in such short prompts.

Across the three scoring passes, the probability of the supplied next token [varied by a median of 1.10 percentage points](../e69/README.md#most-changes-were-small-some-exceeded-50-percentage-points). At 35 of 130,182 positions the spread exceeded 50 points. The coding comparison below tests whether the measured pass rate also changed.

The first compatibility failure occurred before generation: **this build could not perform true greedy decoding**. All 36 unsupported requests received HTTP 400 with no model work. All 32 supported controls completed. Across the launch, the server admitted 213 requests, completed 211 and counted the two intentional disconnects. No prefix hits, sampling substitutions, host KV, container swap, OOM or sampled thermal slowdown. The hottest sample was 89.58 °C. Each GPU retained at least 3,115 MiB free during full-window stress.

## Two restarts completed 388 requests at temperature 1

**Four coding clients passed 318 of 328 tests across two seeds.** Each client took the next task as soon as it finished. The [two restarts](restart.jsonl) used the same signed core, binary and ordinary expert sums as the capacity run. The [attention experiment](../e69/README.md#the-tie-fix-stopped-working-by-520-input-tokens) used a separate export.

| Selected TP3 candidate | Seed 0 | Seed 1 |
|---|---:|---:|
| Start to HTTP health / first correct streamed answer, s | 95.08 / 95.67 | 95.71 / 96.30 |
| HumanEval passed | 157/164 | 161/164 |
| Generation time including failures, s | 80.69 | 81.05 |
| Correct programs per generation hour | 7,004 | 7,151 |
| Wall output tok/s | 357.45 | 358.89 |
| Median / p95 first token, ms | 84 / 145 | 84 / 144 |
| Median / p95 completion, s | 1.72 / 3.75 | 1.75 / 3.47 |
| Mean requests in flight / streaming | 3.97 / 3.72 | 3.98 / 3.73 |
| Longest coding update gap, ms | 209 | 211 |

Against [E69's original TP3 runs](../e69/README.md#e69a1-four-coding-clients-at-temperature-1), seed 0 lost task 130, which added a term twice. Seed 1 gained 68, 93 and 140. Restoring the fixture helpers recovered only task 50 on seed 0, as before. Keep the original grades. The difference of +0.61 percentage points has a paired 95% bootstrap interval of −0.61 to +1.83 points using E69's task resampling. These two restarts do not establish a quality gain or isolate the effect of storage.

Both runs returned the two lookups and all six math answers correctly. Each generated subarray program passed 4,686 inputs and each LRU implementation passed the eviction checks and 4,000 threaded put/get pairs. All 32 parallel tool requests returned two distinct calls with the right arguments. All eight images gave the correct left and right colors, with eight vision graph launches. The only cache hits were 12 repeated tool prompts per run. No truncations, clamps, host KV, container swap, OOM or sampled thermal slowdown.

## Reproduce the selected configuration

Use the [E72 16-worker build](../e72/tp3.md#how-to-repeat-the-comparison) with HTTP rejection, ordinary expert sums, 3,840-token chunks, no predictor, hybrid Engram at 112 GiB, 8,704 GPU pages and four slots. HTTP health took 95.66 s. Run [admission](../e69/README.md#e69a34-reject-unsupported-values-before-generation) before arithmetic. Then use the [E69 traffic order](../e69/README.md#fixed-order-kept-four-slots-but-used-more-memory), including three score passes and exact stress first. After the benchmark send single and four-client prefill and decode checks, then the disconnect tests. Use `make_prompt(32768, Random(7100 + 10 * victim + client))` from [the disconnect fixture](../../scripts/verify-disconnect-abort.py), fresh cache salts and `ignore_eos` for the four long outputs.

On each restart, run the E72 code and prose lookups, then the E69a.1 tools, coding and reasoning sequence with the corresponding seed. Finally, send four 512 × 256 solid two-color PNGs: red/blue, blue/red, yellow/black and black/yellow. Ask for the left then right color separated by a space. Use seed 0, a 16-token limit, thinking off and fresh cache salts for the images. Match the vision graph counter to the number of responses and check all four slots returned.

This candidate stopped here. The [worker fallback](../e62/README.md) also missed its output check. Use the target-only results at the top of this page for the current recipe.
