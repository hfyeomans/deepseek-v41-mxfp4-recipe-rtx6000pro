# E70: DSpark and Engram on three GPUs

**The [ordinary TP3 export](../e69/README.md#tp3-baseline-without-drafts) has no draft weights.** Enabling DSpark requires a separate export from the same local Flash-1214 checkpoint. The [planner](preflight.jsonl) rejected `--reuse-weights` when adding the predictor. It estimated 2.46 GiB more fixed memory per card at a 3,840-token chunk. That estimate does not prove four contexts fit.

## A missing request check stopped graph warmup

The first export tuned 1,273 groups and compiled 190 forwards. All three ranks stopped on `packed-speculative4x6-drafts5-tokens24` during warmup. The [staged caller](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/deepseek41/staged.py#L2363-L2396) passed an older argument list to the confidence gather. No core was produced. This failure says nothing about draft speed or memory fit.

The [cohort patch](../../patches/hyperflare-recipes/0004-pass-packed-proposal-cohort.patch) passes the same request slots, prefix limits, submission flags and byte offsets as the [ordinary caller](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/components/packed_speculation.py#L580-L622). Each rank must agree which requests the confidence scores describe. Disagreement on a live slot, its limit or which slots are submitted invalidates the whole batch. The gather marks a bad confidence value on just that row. The [next allocation step](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/components/causal_prefix.py#L61-L70) rejects the batch if any submitted row is invalid. The patch changes neither GPU kernel nor the sampler.

The original call failed on one GPU with the same six missing arguments. With the patch, a simulated third peer produced the expected masks in seven cases: agreement, three identity mismatches, one invalid row and two changes to an unused slot. The check used four rows, five drafts, noncontiguous confidence scores and a payload split across five rows of 32 bytes. All nine CPU staged tests passed. These probes exercise the actual GPU pack and unpack code, not communication between physical GPUs.

The CUDA test in patch 4 reproduced the six missing arguments before the caller change and passed afterward. On the three physical cards, the retry warmed **82/82 forwards** and captured **100/100 graphs**. The smallest recorded free memory during export was 393 / 358 / 393 MiB. No thermal slowdown samples. These are preparation measurements, separate from serving.

The [signed export](export.jsonl) retained all 46,080 routed projection slices per rank. Each rank has 36 speculative graphs and ordinary decode for one, two and four clients. `speculative_shapes` gives batch capacity, draft count, token capacity and packed tokens in that order. The signed device allocation grew by **2.53 GiB per card** over the 3,840 no-draft control. The export shares 132 files (450.52 GiB) with the previous cache by inode. The 468.23 GiB total describes logical payloads, not additional disk use.

## Upstream #478 replaces the local DSpark workaround

For new DSpark exports, use the [#478 backport plus 0002](../e69/README.md#use-upstream-fixes-for-new-tp3-exports) and the export command below. **Skip recipe patches 0001, 0003, 0004 and 0005.** We reused the 135 immutable files from the previous **DSpark** export, not the target-only core. The temperature range remains 0.2–1.0.

The [replacement](recipe478.jsonl) matched all seven GPU validation masks, warmed 82 forwards and captured 100 graphs on each GPU. At temperature 1 with adaptive verification, the same 43 benchmark requests exercised 5,372 speculative graphs. Of 4,904 drafts, the target accepted 2,678 and left 2,226 unaccepted. Each of four more requests streamed 1,024 tokens after 261,120 input tokens. All four streamed together for **9.26 seconds**, holding 1,048,576 token slots with no host KV. No failures, cancellations, prefix hits or sampling substitutions in either window.

This was one functional check, not a speed comparison. With the 32 GiB disk row cache it measured **223.74 / 264.75 / 397.52 wall tok/s** at C1/C2/C4 and **0.742 / 1.278 s** to first token at 16K/32K. Solo throughput fell inside the two earlier adaptive starts. C4 was slightly lower and 16K took 45 ms longer. The new run skipped the original pre-benchmark stress sequence and verified only 240 drafts at C2 versus 1,291 on adaptive A. Do not attribute those differences to #478 or change the serving defaults.

## Compare modes on the same export

To reproduce the **original** six starts, use the [E69 pins and patches 1–3](../e69/README.md#graph-capture-needs-both-pcie-channels), [temperature range](../e69/README.md#e69a2-positive-temperatures-work-on-tp3) and ordinary expert sums. Apply patch 4 to the same separate recipe checkout. Isolate its signing configuration, staging and caches from the no-draft control. Retain prompt scores, four clients and ordinary decode graphs.

```bash
# Historical builds only. Omit this line with #478.
git -C "$HYPERFLARE_RECIPES" apply "$PWD"/patches/hyperflare-recipes/0004-*.patch
ignition export deepseek-v4.1-flash-1214 --config "$CONFIG" --gpus 0,1,2 \
  --max-concurrency 4 --prefill-chunk-size 3840 --prompt-logprobs \
  --speculative-method dspark --mtp-draft-tokens 5 --include-no-mtp
```

Use the [same runtime limits](../e69/README.md#tp3-baseline-without-drafts) including 8,704 device pages, no host KV and a 32 GiB shared disk row cache. `--mtp-draft-tokens 0` selects ordinary graphs but keeps the predictor in memory. Set `--mtp-draft-tokens 5` with `--no-mtp-adaptive-verification` or `--mtp-adaptive-verification` for the other arms.

**Fixed means a fixed graph width, not five drafts per request.** [Helios selects width six](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/runtime_core/selection.rs#L258-L277) for the fixed arm. The [GPU allocator](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/components/causal_prefix.py#L34-L58) first gives each request one position for its pending token. It spends the remaining packed positions on the prefixes with the highest cumulative confidence, breaking ties by shorter length and then slot. Both modes use this allocator. [Count actual draft positions](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/server/runtime.rs#L4668-L4684) per progressing request round, including rounds that offer none. Accepted drafts exclude the correction or bonus token.

## Adaptive verification protected four streams by backing off

**Adaptive raised solo throughput 46% and 37% in opposite orders. Fixed verification cost 18% and 17% at four clients.** Adaptive kept C4 within 2.5% of ordinary decode on the same export. The small C4 gain alone does not clear the 5% threshold.

| [Six independent starts](rounds.jsonl), in order | C1 / C2 / C4 wall tok/s | C1 / C4 GPU J per token | Fresh 16K / 32K TTFT, s | Last first token at 16K × 4, s | Exact 262K × 4 overlap, s |
|---|---:|---:|---:|---:|---:|
| Off A | 161.53 / 265.51 / 395.27 | 5.04 / 2.22 | 0.694 / 1.246 | 2.548 | 9.11 |
| Fixed A | 225.18 / 251.02 / 323.25 | 3.54 / 2.28 | 0.689 / 1.238 | 2.555 | 8.61 |
| Adaptive A | 236.18 / 265.66 / 405.02 | 3.31 / 2.15 | 0.697 / 1.243 | 2.544 | 9.01 |
| Adaptive B | 221.55 / 268.63 / 402.68 | 3.56 / 2.15 | 0.696 / 1.246 | 2.574 | 9.16 |
| Fixed B | 220.35 / 253.95 / 327.80 | 3.55 / 2.26 | 0.681 / 1.238 | 2.539 | 9.84 |
| Off B | 161.97 / 265.16 / 395.14 | 5.04 / 2.22 | 0.694 / 1.245 | 2.534 | 9.15 |

Use the [E69 traffic](../e69/README.md#tp3-baseline-without-drafts) at temperature 1. After the prime and sampling probes, run the first 16K–128K sweep, score the original and additional texts, then stress exact, 64K and 262K in order. For decode use fixture offset 6, 512 forced tokens per client, one warmup per width, six runs solo and three each at C2 and C4. Then measure three fresh prompts per size and a separate simultaneous 16K wave. Each cell reports the launch median for repeated measurements. Energy sums all three GPUs and excludes host power.

**Why the mode matters.** The [scheduler](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/docs/scheduling-runtime-design.md#L68-L114) prices the whole graph against its expected output. Width one keeps draft state current without proposing tokens. On the 512-token C4 fixtures, adaptive chose width one for **1,482/1,512** and **1,488/1,514** graph rounds. It verified only 0.042 / 0.054 drafts per request round. Solo it verified 2.51 / 2.28, delivering 2.53 / 2.34 tokens per round after the first token. Fixed C4 verified 1.64 / 1.78 drafts per request round, too little useful work to cover the wider graph. The C4 p95 update gap rose from 9.55–9.56 to 24.27–24.39 ms with fixed width. Adaptive held 9.54–9.55 ms.

**All six starts passed the [exact capacity test](../../plan/EXPERIMENTS.md#four-simultaneous-tp3-contexts).** Each held at least 1,044,992 tokens with zero host KV and at least 689 updates per stream between shared samples. Both retrieval sizes returned 6/6. Drafts left only 438 / 403 / 438 MiB free across the cards, versus 554 / 519 / 554 MiB with the predictor loaded but off. No container swap, OOM or sampled thermal slowdown. Host compaction occurred on the first two starts and the host swapped out 176 pages during fixed A startup. Off A had one 655 ms gap in the separate shorter-output 262K test. That gap did not recur on restart.

**The [score issue](../e69/README.md#score-variation-tracks-position-even-within-one-graph) remains.** Against the frozen TP2 scores, 3/12 off, 2/12 fixed and 2/12 adaptive comparisons flagged. Six were improvements outside the two-sided z limit. Adaptive A also regressed by 0.002303 nats/token on the original set. Those requests scored prompt tokens without draft verification. They cannot identify a draft-induced error. All 108 stop checks passed. The stock binary still substituted every explicit zero, including the 60 separate zero probes. The [experimental rejection patch](../../patches/hyperflare-inference/0001-reject-unsupported-sampling.patch) was not enabled.

## Four coding clients exercised a different policy

Use HumanEval 64–79 with temperature 1, thinking off, at most 2,048 output tokens, seed 0 for A and 1 for B. Run one worker, two in waves, two with immediate replacement, four in waves, then four with immediate replacement. Reverse this order for B. Waves wait for the slowest worker before submitting the next group. Refills submit new work as soon as a slot opens. **Correct programs/hour** divides passed programs by generation wall time including failures. The sandbox scores them afterward.

| Mode A / B | Solo | Two waves | Two refill | Four waves | Four refill |
|---|---:|---:|---:|---:|---:|
| Off | 3,297 / 3,684 | 3,954 / 4,832 | 4,475 / 4,690 | 5,473 / 5,946 | 6,776 / 7,058 |
| Fixed | 5,004 / 6,437 | 8,095 / 6,687 | 7,782 / 7,071 | 8,064 / 9,034 | 8,110 / 8,984 |
| Adaptive | 6,679 / 6,595 | 7,502 / 7,342 | 7,476 / 7,874 | 9,060 / 8,393 | 9,009 / 7,929 |

On four-worker refills, adaptive verified 4.48 / 1.57 drafts per request round and delivered 5.04 / 2.40 tokens per round. **Both runs finished more correct work, but starting a replacement took longer.** Among [tasks both solved](paired.jsonl), 13/16 and 13/15 finished faster from their own submissions. Median paired service time fell 558 / 330 ms while first-token time rose 78 / 25 ms. Mean residual wait for an update rose from 11.8 / 13.1 to 23.3 / 18.1 ms. No adaptive refill gap reached 250 ms. The one failed program, task 68 on adaptive B, stopped normally after 343 tokens with an unfinished loop body. Keep the failure. Two seeds on the same 16 tasks cannot establish quality parity.

## The extra C4 cost was mostly inside GPU work

**The three cards started their visible collectives close together.** The union of start-time differences covered at most 0.77% of decode graph time in any window. At C4, fixed width added 0.84–1.03 ms per output token versus off. Time with only named communication running accounted for about 0.16 ms of that increase. Other kernels accounted for 0.64–0.80 ms. Some of those kernels can wait internally. The evidence does not justify changing rank ownership or attributing the loss to the PCIe link alone.

| [CUPTI](ranks.jsonl), first / second pass | C1 graph ms/token | C4 graph ms/token | C4 communication alone, ms/token | C4 untraced wall, s |
|---|---:|---:|---:|---:|
| Off | 6.15 / 6.21 | 2.43 / 2.42 | 0.16 / 0.16 | 1.56 / 1.47 |
| Fixed | 4.86 / 5.13 | 3.46 / 3.26 | 0.33 / 0.32 | 2.08 / 1.73 |
| Adaptive | 4.75 / 4.64 | 3.26 / 2.45 | 0.27 / 0.14 | 1.88 / 1.48 |

**Adaptive had a slow first short wave.** It verified 415 then 14 drafts across four clients in the trace. Without tracing it verified 327 then 10. The first untraced wave took 321 ms longer than off. On the second pass the difference was 12 ms. The steady 512-token measurements exclude warmup. They cannot describe a new session's first 128 tokens.

Use [E69 rank alignment](../e69/README.md#rank-timing-favors-testing-prefill-first) on a traced and a separate plain start per mode. After a prime, repeat solo 16K prefill, solo 128-token decode, four 16K prefills and four 128-token decodes twice. Both `traced` and `posttrace` label workload passes on **each** server. Match prompt hashes and lengths, not sampled continuations. None of the 30 answer hashes repeated across paired starts, including off. The wall differences do not measure profiler overhead alone.

All 1,163 decode graphs matched server launch counts, overlapped across ranks and agreed on expert kernel counts. Divide the union of graph spans by committed tokens after the first, excluding prefill and time between graphs. Count an interval as communication alone only if no other kernel or copy was active on any rank. W4A8 time is a subset of other activity. Across all 24 decode windows the first tokens, progressing request rounds and accepted drafts accounted exactly for the output lengths. Three separate Helios `speculative_lifecycle_tests` passed for accounting, cancellation and transactional rejection. These checks cannot establish numerical identity of the KV contents after rejection.

## Adaptive finished more programs but delayed their first tokens

**Keep ordinary decode for the storage comparison.** Adaptive finished 26% / 28% more correct programs per hour. Its median first token arrived 215 / 222 ms later and it introduced two gaps over 250 ms per run. Both effects repeated in reverse order. This is a throughput candidate for [E64](../../plan/EXPERIMENTS.md#draft-selection-on-three-gpus), not a general replacement.

| [Four workers, all 164 programs](coding.jsonl) | Passed | Outside screen, /148 | Generation, s | Correct/hour | TTFT median / p95, ms | Completion median / p95, s | Worst gap, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Off, seed 0 | 158 | 142 | 89.45 | 6,359 | 119 / 227 | 1.93 / 4.20 | 228 |
| Adaptive, seed 0 | 156 | 140 | 70.05 | 8,017 | 335 / 482 | 1.46 / 3.16 | 421 |
| Adaptive, seed 1 | 161 | 145 | 69.23 | 8,372 | 341 / 468 | 1.45 / 3.12 | 314 |
| Off, seed 1 | 159 | 143 | 87.50 | 6,542 | 119 / 226 | 1.85 / 4.08 | 224 |

The totals tied at 317/328 each, with different failures. Adaptive alone solved four tasks on seed 0 and three on seed 1. Off alone solved six and one. All four runs solved task 68, which failed once in the screen. No sample hit the 4,096-token limit. The counts neither establish equivalence nor show a repeatable accuracy loss. All 64 parallel tool requests returned two distinct IDs and the expected arguments.

**Most tasks ended sooner even after waiting longer to start.** Of the 152 / 158 tasks that both solved, adaptive finished 140 / 138 faster from submission, but only 7 / 6 received their first token sooner. Median paired completion fell 412 / 371 ms. The median paired change in output length was zero. Task bootstrap intervals for the completion change were −467 to −370 and −433 to −328 ms. These 95% intervals resample matched tasks within each launch (3,000 draws, seed 700). They do not measure restart variation or account for shared queues. The slowest individual regression was 2.69 s.

The median of per-request p95 update gaps grew from 9.7 to 34.5 ms. Mean residual wait went from 14.0 to 28.7 / 29.4 ms. No gap exceeded 500 ms. Adaptive accepted 22,640 of 25,262 and 22,117 of 24,747 verified drafts. It averaged 4.59 / 4.64 committed tokens per progressing request round. Neither that acceptance rate nor the trace isolates a case for replacing the drafter. First measure how long new requests wait for admission, prefill and first delivery during a wide verification round.

Use the [E69a.1 coding and tool protocol](../e69/README.md#e69a1-four-coding-clients-at-temperature-1) at temperature 1 on the two plain starts above, then repeat on two fresh starts in reverse order. Use the same warmup in both pairs. Generate all programs with immediate slot replacement before testing tools. Compare each task by prompt hash, token count and seed. No coding prefix hits, parameter substitutions, container swap or sampled thermal slowdown. These measurements compare modes on one export. The original E69 export has no predictor and more free memory.

## Drafting helped a work queue more than four fixed streams

**Keep adaptive MTP-5 as a candidate for a separate throughput option.** It finished more correct programs and math answers per hour in both orders. It delayed first text on both queues. It did not improve four-stream wall throughput or long-prompt prefill. The [repaired target](../e71/README.md) is a different export. None of these measurements qualifies drafting on that target.

The [matched panel](panel.jsonl) used four fresh starts: off, adaptive, adaptive, off. **Off** kept the predictor loaded and used ordinary graphs. **Adaptive** let the engine decide when to verify up to five proposals. Both used the same signed predictor core, temperature 1, 3,840-token chunks, a 32 GiB disk-backed Engram row cache, four slots and 1,114,112 GPU KV tokens. This export cannot honor zero. Values separated by `/` give the two launch pairs in order.

| 512 tokens per client | Off wall tok/s | Adaptive wall tok/s | Off summed decode | Adaptive summed decode | Verified drafts per request round, adaptive |
|---|---:|---:|---:|---:|---:|
| C1 | 157.77 / 158.02 | 222.33 / 218.87 | 160.03 / 160.25 | 227.12 / 223.38 | 2.58 / 2.45 |
| C2 | 260.65 / 260.82 | 251.87 / 257.81 | 265.17 / 265.23 | 272.79 / 265.87 | 0.85 / 0.22 |
| C3, diagnostic | 323.16 / 323.51 | 319.51 / 319.65 | 330.75 / 331.01 | 329.94 / 329.47 | 0.09 / 0.20 |
| C4 | 393.64 / 394.08 | 391.76 / 389.24 | 404.11 / 404.29 | 402.27 / 402.52 | 0.05 / 0.07 |

At C2 the summed rates suggest a gain, but the batch finished later. **Use wall time for completed work.** C3 checks the transition between widths. Every client delivered at least 483 updates inside the shared interval over all 12 measured C3 batches. The longest gap there was 30.6 ms. C3 is a fixed width, not a measurement of the moment a fourth client leaves.

| Fresh input target | Off input tok/s | Adaptive input tok/s | Off TTFT, s | Adaptive TTFT, s |
|---|---:|---:|---:|---:|
| 16K | 21,643 / 21,520 | 21,594 / 21,540 | 0.742 / 0.746 | 0.744 / 0.746 |
| 32K | 24,962 / 24,999 | 25,140 / 24,989 | 1.283 / 1.281 | 1.274 / 1.282 |
| 64K | 26,424 / 26,434 | 26,482 / 26,507 | 2.417 / 2.416 | 2.412 / 2.410 |
| 128K | 27,090 / 27,002 | 27,078 / 27,037 | 4.710 / 4.726 | 4.712 / 4.719 |

Use the same prompts and seeds as the 512-token test above, widths 1–4 in order. Exclude a warmup at each width. Report the median of six solo batches and three at each other width. Then use three fresh prompts per size from `bench-prefill.py`, seeds `777 + 1000 * target + [0,1,2]`, with one output token. All four launches accounted for 56 requests and 22,030 generated tokens in this panel. No prefix hits or clamps. Input rates differed by at most 0.72%. The least free VRAM was 473 MiB off and 357 MiB adaptive.

| Four clients, refill on finish | Off | Adaptive |
|---|---:|---:|
| HumanEval, out of 164 | 158 / 159 | 156 / 161 |
| [Strict HumanEval+ regrade](../e71/plus.jsonl), out of 164 | 151 / 151 | 149 / 153 |
| HumanEval correct/hour | 6,359 / 6,542 | 8,017 / 8,372 |
| HumanEval median TTFT, ms | 119 / 119 | 335 / 341 |
| GSM8K, out of 1,319 | 1,279 / 1,278 | 1,279 / 1,282 |
| GSM8K correct/hour | 11,139 / 12,722 | 13,224 / 14,394 |
| GSM8K median / p95 TTFT, ms (seed 0) | 77 / 131 | 123 / 200 |
| GSM8K median / p95 TTFT, ms (seed 1) | 77 / 133 | 124 / 203 |

The [coding captures](coding.jsonl) used separate starts. Among [116 byte-identical correct replies](paired-coding.jsonl), adaptive finished 102 sooner and started six sooner. For outputs of 64 tokens or fewer in both modes, only 3 of 14 finished sooner. The short subset is small. Strict Plus reuses the same programs and [grader caveats](../e71/README.md#repeat-the-same-work-before-comparing-different-histories).

After each timing panel, run [GSM8K](../../scripts/bench-gsm8k.py) at temperature 1 with seed 0 forward, then seed 1 reversed in the second pair. Keep each question paired across both seeds. Adaptive gained 21 verdicts and lost 17, a net **+0.15 percentage points** (95% task bootstrap −0.34 to +0.68, 5,000 resamples, seed 7014). That does not show an accuracy gain or prove equivalence. Correct answers/hour rose 18.7% and 13.1%. Only 41 of 2,638 sampled responses matched byte for byte. Free-running queues and fixed-length batches exercise different draft widths, output lengths and admission patterns.

## A larger row cache did not avoid first reads

**With both Engram tables on NVMe, 32, 64 and 112 GiB caches read exactly the same bytes.** Each read 25.27 GB in the first sweep and 55.95 GB on 12 fresh prompts. No rows were evicted during those sweeps. Repeating the 12 prompts read zero bytes even at 32 GiB. A bigger cache cannot help a row that the engine has never fetched.

| Row cache | Startup, s | Fresh TTFT, 16K / 32K / 64K / 128K, s | C1 / C4 wall tok/s | Rows resident / capacity at shutdown, millions |
|---|---:|---:|---:|---:|
| 32 GiB | 100.6 | 0.700 / 1.237 / 2.362 / 4.662 | 159.46 / 392.84 | 41.4 / 122.5 |
| 64 GiB | 100.1 | 0.701 / 1.239 / 2.369 / 4.673 | 159.78 / 393.12 | 41.4 / 245.2 |
| 112 GiB | 100.5 | 0.702 / 1.238 / 2.367 / 4.674 | 159.69 / 392.66 | 41.4 / 429.3 |

One eviction occurred later on the smallest cache. These runs do not measure a long-lived service after its cache fills. On a longer trace, look for repeat reads after eviction **and** GPU waits for those reads before increasing the cache.

**Placement protocol.** On each fresh start use the [same signed export](export.jsonl), `--mtp-draft-tokens 0`, 3,840-token chunks, 8,704 GPU KV pages and temperature 1. Only vary the [two storage arguments](../../plan/EXPERIMENTS.md#engram-placement-on-three-gpus). Verify all stored data. Ask for 17 × 19, require 323, then run first, fresh and repeat sweeps in ascending size order. First means one new prompt per size after the arithmetic check. Only the first 16K request starts with a nearly empty row cache. No global cache flush.

Use `make_prompt` in [bench-prefill.py](../../scripts/bench-prefill.py) with seed `1000 * target + 6809` for first and `1000 * target + 777` through `+ 779` for fresh. Repeat the same texts with new prefix salts. Measure one output token per prompt. Divide the actual prompt count by TTFT for each request before taking medians. Then run the 512-token C1/C4 fixtures, the short simultaneous wave, both score sets and the [exact four-client boundary](../../plan/EXPERIMENTS.md#four-simultaneous-tp3-contexts). Keep the 16K wave separate from the solo median.

## One resident table hid nearly all the wait

**Carry `--embedding-table-storage hybrid --embedding-table-cache-size 112G` into TP3 startup tests.** Hyperflare [places complete tables in layer order](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/helios/src/engram.rs#L501-L535). With this budget the first table fits across all three ranks. The other stays on NVMe with a shared 20,936 MiB row cache. Both sets of scales cost another 5.72 GiB. Only Engram moved. All routed experts stayed on the GPUs.

| [Launch order](storage.jsonl) | Startup, s | [Peak working set](storage-budget.jsonl), GiB | Fresh 16K / 32K TTFT, s | Fresh 16K / 32K input tok/s | Last first token, 16K × 4, s | C1 / C4 wall tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Disk 32 A | 100.6 | 48.05 | 0.700 / 1.237 | 22,902 / 25,887 | 2.620 | 159.46 / 392.84 |
| Hybrid A | 108.5 | 128.14 | 0.623 / 1.156 | 25,793 / 27,685 | 2.445 | 160.35 / 393.99 |
| RAM A | 116.8 | 199.38 | 0.621 / 1.155 | 25,826 / 27,719 | 2.441 | 161.05 / 394.10 |
| RAM B | 117.2 | 199.37 | 0.622 / 1.154 | 25,796 / 27,738 | 2.438 | 161.01 / 394.14 |
| Hybrid B | 108.4 | 128.16 | 0.622 / 1.154 | 25,795 / 27,670 | 2.438 | 159.97 / 393.10 |
| Disk 32 B | 100.3 | 48.02 | 0.700 / 1.233 | 22,853 / 25,908 | 2.618 | 159.39 / 392.94 |

The 64 and 112 GiB disk screens ran between Disk 32 A and Hybrid A. Hybrid cut the first 16K wait by 12.5% / 13.7%, the fresh median by 11.1% both times and the fourth client's wait by 6.7% / 6.9%. Fresh 64K and 128K saved only 3% and 1%. Full RAM added about 71 GiB and eight seconds of startup over hybrid for less than 1% more fresh throughput at every size.

The 12 fresh prompts still read 27.98 GB on hybrid, half the disk control. But the **exposed** embedding readiness wait across those requests fell from 793 / 788 ms to 1.42 / 1.40 ms, matching full RAM. The second table's reads overlapped other work on these prompts. Don't add up concurrent I/O times or extrapolate to a slower drive.

All eight starts completed 122 requests each, including 8.94–9.35 s with all four 262K clients streaming. No host KV, prefix reuse, clamping, sampled thermal slowdown, container swap or OOM. C4 p95 gaps stayed within 9.66–9.72 ms. No measured decode or full-window gap exceeded 250 ms. The working set subtracts inactive file cache from cgroup usage. Verification reached the 218 GiB file-cache limit on every start. During verification on Hybrid B the host recorded 268 compaction stalls and one page swapped out. Neither hybrid run recorded a compaction stall, swap-out or full memory pressure stall during service.

**Experimental only.** Eleven of 48 comparisons against frozen TP2 exceeded the two-sided score limit, including four of twelve on hybrid. All eleven had **lower** negative log likelihood on the additional corpus. No comparison exceeded +0.002 nats/token. That rules out a measured loss above that threshold here, but does not establish repeatable scores. [E69a](../e69/README.md#score-variation-tracks-position-even-within-one-graph) still applies.
