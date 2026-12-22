# Benchmarks

[TP2 default](#flash-1214-on-two-gpus) · [TP2 contexts](#qualified-contexts) · [TP3 comparison](#flash-1214-on-three-gpus) · [Method](#standard-method-unless-noted) · [December trials](#december-trials) · [Earlier measurements](#earlier-measurements)

[Clean-install checks](../evidence/e67/README.md) supplement these frozen measurements. Both Flash-1214 recipes use RTX PRO 6000 Blackwell Max-Q cards at **300 W each**. Earlier runs used caps from 250 to 325 W. Other hosts and 600 W cards are references only.

**C1, C2 and C4** mean one, two and four concurrent clients. **Wall tok/s** counts all output tokens over the whole batch, including queues and time to first token (TTFT). Summed decode rates exclude each client's TTFT. Use wall rates to compare throughput.

## Flash-1214 on three GPUs

The [target-only TP3 build](../evidence/e71/README.md) keeps all 15,360 routed experts on GPU, one Engram table in RAM and one on NVMe. It uses four slots and no drafts. The [matched run](../evidence/e71/qualified-matched.jsonl) and [TP2 freeze](../evidence/e72/README.md#tp2-freeze) used short code prompts, 512 forced output tokens per client at temperature 0.2, and fresh prefill at zero. The ratios compare complete recipes, not the effect of one more GPU alone.

| Metric | TP2 | TP3 | TP3 / TP2 |
|---|---:|---:|---:|
| Wall output tok/s at C1 | 58.59 | 154.83 | 2.64× |
| Wall output tok/s at C2 | 83.34 | 256.44 | 3.08× |
| Wall output tok/s at C4 | 117.17 | 387.23 | 3.30× |
| Fresh 16K input tok/s | 4,489 | 23,977 | 5.34× |
| Fresh 32K input tok/s | 4,602 | 25,211 | 5.48× |
| Fresh 16K TTFT | 3.567 s | 0.670 s | 0.19× |
| Fresh 32K TTFT | 6.956 s | 1.268 s | 0.18× |

In a [separate capacity test](../evidence/e71/README.md#four-slots-served-the-full-load), four clients each sent 261,120 tokens and generated 1,024. All four streamed together for 10.25 / 10.34 s. The last client waited 40.45 / 40.35 s for text.

[At zero temperature](../evidence/e71/README.md#repeat-the-same-work-before-comparing-different-histories) TP3 passed 160/164 HumanEval, 151/164 strict HumanEval+ and 1,277/1,319 GSM8K twice. Replaying the same work tests repeatability. Generating a history and prefilling the same tokens can take different arithmetic paths.

### Reasoning and the answer share the output limit

On [four coding tasks](../evidence/e65/README.md) run once solo and once concurrently, TP2 and TP3 each passed 8/8 at effort 50 and 7/8 at 75. At 100, TP2 passed 6/8 and TP3 passed 5/8. Every miss exhausted 16,384 tokens. A separate solo cache review at 75 passed on both with OMP's 32,768-token limit. Use the [client maps](TROUBLESHOOTING.md#thinking-mode-surprises) to compare the same effort. The panel does not measure general coding accuracy.

### Adaptive TP3 trades first text for completed programs

[E64](../evidence/e64/README.md) ran each mode twice at temperature 1 in opposite orders. Compare the last two columns to isolate drafting. The [launcher](CONFIG.md#choose-a-tp3-build) selects either the target or adaptive, never the disabled predictor control.

| Same inputs, launch 1 / 2 | Target only | Predictor loaded, off | Adaptive MTP-5 |
|---|---:|---:|---:|
| Solo wall tok/s | 153.52 / 153.49 | 153.49 / 153.54 | 217.70 / 218.25 |
| Four equal-length streams, wall tok/s | 375.30 / 375.71 | 375.72 / 376.08 | 375.05 / 383.66 |
| Four coding workers, correct programs/hour | 6,426 / 6,655 | 6,414 / 6,617 | 8,596 / 9,376 |
| Median coding TTFT, ms | 115 / 115 | 115 / 115 | 319 / 208 |
| HumanEval / strict HumanEval+, each out of 328 | 317 / 302 | 316 / 301 | 320 / 303 |

The predictor accepts temperatures 0.2–1. It verified about 2.5 drafts per round solo but only 0.06–0.07 with four fixed streams. When workers immediately replaced completed programs, the model accepted about 90% of proposals. The [paired grades](../evidence/e64/strict.jsonl) show no clear accuracy gain.

<a id="headline--qualified-rungs-of-the-v41-flash-hybrid-generated-2026-10-10"></a>

<a id="flash-1214-on-two-gpus-december-19-2026"></a>

## Flash-1214 on two GPUs

The [December 20, 2026 freeze](../evidence/e72/README.md#tp2-freeze) used the [default profile](CONFIG.md#choose-a-tp2-profile): SGLang + KT, 262K × 4, 219 GPU / 165 CPU experts per layer, drafts off, serial loading and the checkpoint Engram reader. Without overrides it delivered **58.59 / 83.34 / 117.17 wall tok/s** at C1/C2/C4. Fresh 16K / 32K prompts reached **4,489 / 4,602 input tok/s** in **3.57 / 6.96 s** to first token.

Both [Engram readers](../evidence/e72/README.md#t77-qualify-both-engram-readers) passed at 262K × 4. The first checkpoint launch with serial loading explicitly set reached 57.83 / 83.51 / 113.51 wall tok/s. With packed Engram, serial loading saved 59–75 s **at startup** with [no repeatable streaming penalty](../evidence/e72/README.md#did-faster-startup-hurt-streaming) or proven decode gain. The [E61f profile comparison](../evidence/e61/README.md#e61f-independent-coding-agents-at-262k--4) used packed Engram throughout.

The [table](#qualified-contexts) covers that no-override launch and three [context overrides](CONFIG.md#settings-you-can-change) on the same overlay through patch 0067. Decode uses short prompts. Prefill uses fresh prompts **after** stress. Only stress and retrieval test long-context capacity. Default stress left [78 / 143 MiB free](../evidence/e72/README.md#tp2-freeze); keep both cards exclusive.

### Qualified contexts

<!-- generated: python3 scripts/benchmarks_headline.py markdown -->

Generated by `python3 scripts/benchmarks_headline.py write` from the stamped JSON under each evidence directory (rungs listed in `config/benchmarks-headline.json`); `scripts/ci.sh` fails when this block is stale. Decode = median summed stream rates / batch wall tok/s over 6 runs (C1) and 3 runs (C4) of 512 forced tokens after 1 warmup, distinct prompts; prefill = median tok/s of 3 unique prompts per pass with the client TTFT. Cold means fresh prompts, not an empty OS page cache. Needles = `verify.py` exact retrieval at the rung's context; stress = `stress-kv-full.py` filling every slot; NLL = pooled 65,653-token corpus against the checkpoint's own baseline (gate ΔNLL ≤ +0.002 and \|z\| ≤ 2). The launch settings below come from each run's manifest.

| Rung | C1 decode tok/s | C4 decode tok/s | Prefill 16K | Prefill 32K | Needles | Stress | NLL vs baseline | Evidence |
|---|---|---|---|---|---|---|---|---|
| **262K × 4 (launcher default)** | 60.6 / 58.6 | 122.0 / 117.2 | 4,489 cold (TTFT 3.6 s; first run 4,479, TTFT 3.6 s) | 4,602 cold (TTFT 7.0 s; first run 4,593, TTFT 7.0 s) | 6/6 at 255,388 tokens, TTFT 60 s, ceiling 262,144 | C4 × 253,428 tokens, wall 242 s, TTFT max 236 s, all finished | Δ -0.00000 ± 0.00000 (z +0.00, 0 of 65,653 moved) vs `e52/a/nll/baseline` | [`evidence/e72/qual/default`](../evidence/e72/qual/default/) |
| **64K × 4 (per-rung override)** | 60.6 / 58.6 | 124.2 / 118.3 | 4,451 cold (TTFT 3.6 s; first run 4,380, TTFT 3.6 s) | 4,569 cold (TTFT 7.0 s; first run 4,559, TTFT 7.0 s) | 6/6 at 63,563 tokens, TTFT 14 s, ceiling 65,536 | C4 × 61,764 tokens, wall 63 s, TTFT max 56 s, all finished | Δ -0.00000 ± 0.00000 (z +0.00, 0 of 65,653 moved) vs `e52/a/nll/baseline` | [`evidence/e72/qual/64k`](../evidence/e72/qual/64k/) |
| **512K × 1 (per-rung override)** | 59.7 / 57.8 | — | 4,498 cold (TTFT 3.6 s; first run 4,418, TTFT 3.6 s) | 4,580 cold (TTFT 7.0 s; first run 4,583, TTFT 7.0 s) | 6/6 at 511,145 tokens, TTFT 141 s, ceiling 524,288 | C1 × 508,445 tokens, wall 148 s, TTFT max 144 s, all finished | Δ -0.00000 ± 0.00000 (z +0.00, 0 of 65,653 moved) vs `e52/a/nll/baseline` | [`evidence/e72/qual/512k`](../evidence/e72/qual/512k/) |
| **1M × 1 (per-rung override)** | 60.1 / 58.0 | — | 4,606 cold (TTFT 3.5 s; first run 4,538, TTFT 3.5 s) | 4,639 cold (TTFT 6.9 s; first run 4,634, TTFT 6.9 s) | 6/6 at 1,022,456 tokens, TTFT 443 s, ceiling 1,048,576 | C1 × 1,019,251 tokens, wall 447 s, TTFT max 442 s, all finished | Δ -0.00000 ± 0.00000 (z +0.00, 0 of 65,653 moved) vs `e52/a/nll/baseline` | [`evidence/e72/qual/1m`](../evidence/e72/qual/1m/) |

- **262K × 4 (launcher default)**: 2026-12-20, overlay `f4a1410a`, image `314749b5a268`, 219 / 165 experts (expert-map-el8-mix-219.json), chunk 8192, D=4, fraction 0.96, lever on, host threads 16-31, cap 300 W — E72 Flash-1214, serial shard loading, checkpoint Engram, no overrides.
- **64K × 4 (per-rung override)**: 2026-12-20, overlay `f4a1410a`, image `314749b5a268`, 219 / 165 experts (expert-map-el8-mix-219.json), chunk 8192, D=4, fraction 0.96, lever on, host threads 16-31, cap 300 W — E72 standard stress; a separate high-fill check reached at least 96.4% in every slot.
- **512K × 1 (per-rung override)**: 2026-12-20, overlay `f4a1410a`, image `314749b5a268`, 219 / 165 experts (expert-map-el8-mix-219.json), chunk 8192, D=4, fraction 0.962, lever on, host threads 16-31, cap 300 W — E72 Flash-1214, checkpoint Engram, one slot.
- **1M × 1 (per-rung override)**: 2026-12-20, overlay `f4a1410a`, image `314749b5a268`, 219 / 165 experts (expert-map-el8-mix-219.json), chunk 8192, D=4, fraction 0.962, lever on, host threads 16-31, cap 300 W — E72 Flash-1214, checkpoint Engram, one slot.

<!-- /generated: benchmarks_headline -->

## Standard method unless noted

- [Decode](../scripts/bench-decode.py): fixed code reviews, fixed seed, temperature 0.2, thinking off, `min_tokens=max_tokens`, `ignore_eos`. Time each stream from first token to last. Speculative acceptance comes from Prometheus counter deltas. **R28 correction (October 11):** 256 tokens, two warmups and five runs were script defaults, not the headline protocol. The caption now reads `release-smoke.sh` counts from the reports.
- Use `--distinct-prompts` at C2+ (since E26 Part B). Repeating a prompt can overstate MoE batching 2–3× (T3.32, TensorFold #479). `--same-prompt` tests consistency; E23 R3 labels its rate separately.
- [Prefill](../scripts/bench-prefill.py): server `prompt_tokens` ÷ client TTFT, including tokenization and one output token. Three unique seeded prompts per size. For cold/warm pairs, `--warm-pass` adds 500 to the seeds to avoid radix hits and records Engram page residency with `fincore` before each pass. Without that record, T3.19d saw 1,471–1,504 vs 1,820 tok/s at 16K.
- [Verification](../scripts/verify.py): alias, `/v1/models` ceiling (`max_model_len` required since T3.43b), `17*19=323` without thinking, thinking toggle, tool call and exact needles with `finish_reason=stop`. The prompt targets 97.5% of context and must reach 95%. **Before October 11**, filler assumed 1.3 tokens/word instead of 1.10. Use actual prompt counts: 55,206/65,536, 221,756/262,144 and 887,387/1,048,576 (~84.5%).
- [Power](../scripts/summarize-power.py): `nvidia-smi` every 500 ms, median while utilization exceeds 50%. [Cap sweeps](../scripts/bench-power-sweep.sh) repeat C1 and 32K prefill as root.
- Since T3.19f (October 8), `ci.sh` checks launcher reports' `evidence.manifest_hash` against each run's `manifest.json` and scans for identifiers. Direct [Hyperflare runs](../evidence/e71/qualified-checks.jsonl) record the core, executable and settings separately.

## December trials

These tests explain the settings, not additional headline runs. Compare within a row: a pair of deltas gives the two launch orders. Faster first text, steady output and more correct programs per hour can favor different settings.

[TP2 startup](#tp2-startup) · [Engram](#tp2-engram) · [Placement](#tp2-expert-placement) · [Scheduling](#tp2-kernels-and-scheduling) · [Drafts](#tp2-drafts) · [Hyperflare TP2](#hyperflare-tp2) · [TP3 experiments](#earlier-tp3-builds-and-ablations)

### Driver 620 control (1017, TP2)

[E50 launch B, December 15](../evidence/e50/README.md): 262K × 4, GPU 2 excluded. C1/C2/C4 wall 58.61 / 82.93 / 118.05 tok/s; fresh 16K/32K TTFT 3.77 / 7.27 s. Missing facts correctly rejected: 38/40 short, 35/40 long. Stress left 96 / 101 MiB free. Older logs used total minus used, including driver reservations. Compare peak used across versions, not those estimates to `memory.free`.

**Excluded:** [Launch C](../evidence/e50/README.md#launch-c-exclude-from-promotion) passed application checks but failed host health during stress.

### 1214 migration trial (driver 620, TP2)

[Two clean starts per checkpoint](../evidence/e52/README.md): 1017 → 1214 changed 262K × 4 wall decode and fresh TTFT by under 3%. C1/C4 wall rose from 58.78/118.42 to 59.26/119.45 tok/s; HumanEval from 158 to 160 of 164 at both loads. The separate 64K × 4 run had roughly half the Engram residency on 1214 and slower prefill.

### How we chose the settings

#### TP2 startup

| Trial | Measured effect | Decision or limit |
|---|---|---|
| [E72a serial loading](../evidence/e72/README.md#startup-and-early-serving-are-separate-decisions) | Stock → serial, first correct answer: 215.4 → 156.0 s and 226.7 → 151.4 s. Nine C4 batches finished 58.2 / 69.0 s sooner from launch. | Cold ordinary shards, 9.33 GiB packed Engram cached, 32 workers/rank. Replay alone slowed 0.16% / 3.06%; median gap differences <0.4% within a compaction state. |
| [E72b Run:ai](../evidence/e72/README.md#runai-reached-the-first-answer-slightly-sooner-at-a-higher-io-cost) | Streaming 46 shards, mapping two: 2.0 / 4.8 s faster than native serial, 3.2 / 1.2 s ahead after nine batches. | 24% / 21% more local NVMe reads. Keep native serial. |
| [E72c release handles per layer](../evidence/e72/README.md#e72c-release-each-layer-without-scanning-the-python-heap) | Skipping full heap scans cut 147.4 → 137.4 s; all 144 replies and weight digests matched. | Reverse: 194.9 → 137.0 s, but control waited 51.9 s for jobs **before** cleanup. |
| [E72c overlap CPU/GPU loading](../evidence/e72/README.md#e72c-overlapping-cpu-and-gpu-loading-increased-memory-pressure) | First answer 23.7 / 9.7 s sooner; full memory stalls +1.3 / +1.6 s. | Reverse lead after replay: 2.0 s. Keep sequential loading. |
| [E72d combined tuning cache](../evidence/e72/README.md#e72d-every-tactic-hit-but-tuning-saved-less-than-half-a-second) | 18/18 tactics reused on each rank, saving 0.20–0.45 s. | Weight loading varied 35–49 s before tuning. Keep cache checks. |
| [E72e synthetic prime](../evidence/e72/README.md#e72e-priming-halves-the-first-user-wait-but-costs-time-at-startup) | Unseen code/prose TTFT 6.82/6.44 → 3.43/3.21 s. | ~8 s before readiness; launch to first text +4.51 / +4.80 s. Keep for persistent serving. |
| [E72f packed restarts](../evidence/e72/README.md#e72f-one-command-through-readiness) | `qualified` → `adaptive` → `qualified`, one prime each: `serve-hybrid.sh --wait` 137.82 → 176.19 → 135.36 s. | First correct answer at 138.26 → 176.79 → 135.81 s. None met 120 s. |

#### TP2 Engram

| Trial | Measured result and caveat |
|---|---|
| [E54 full-page prefetch](../evidence/e54/README.md#fresh-prompts-benefit-even-with-the-prefix-cache-flushed) | Two cold-start pairs: fresh 32K throughput +29–32% on the fixture, +19–22% on repository text. |
| [E55 scale locking](../evidence/e55/README.md) | First 16K after priming saved 0.51–0.54 s. No consistent 32K repository gain. |
| [8 GiB row cache](../evidence/e55/README.md#the-8-gib-cache-slowed-fresh-prompts) | Slower on 23/24 fresh prompts, ~1% faster on repeats. [After verified eviction](../evidence/e55/eviction.md): edit TTFT −11–13%, original +6%, combined ~3% faster cold but ~3% slower warm. Off. |
| [Admission prefetch](../evidence/e55/admission.md) | Median TTFT −2–4% behind four decodes (includes slot wait), +4–5% idle. Peer outputs varied even in controls. |
| [Early shard release](../evidence/e55/restart.md) | All four launches retained 1,856 of 9,351,637 seeded Engram pages at readiness. Fresh prefill changed <0.3% per pair. |
| [Packed rows, eviction screen](../evidence/e55/storage.md) | Cold repository TTFT −9.2% / −9.5%. 16K: 4,324–4,334 tok/s in 3.60–3.61 s; 32K: 4,441–4,444 in 7.02–7.03 s. Direct reads nearly tied cold but slowed every warm edit. No consistent decode gain. |
| [Packed option, patch 0064](../evidence/e55/repeat/README.md) | Won 48/48 requests; cold TTFT −11.82% / −9.09%. Post-stress 16K/32K: 4,545/4,615 tok/s in 3.54/6.94 s; C1/C2/C4 wall 59.35/82.47/119.13. Separate C2 repeat: throughput −3.63%, p95 gap +3.18%. |
| [Adaptive packed prefetch](../evidence/e55/adaptive/README.md) | Fresh 32K behind four streams: 9.58–9.63 → 9.46–9.47 s (3,204–3,221 → 3,257–3,263 tok/s). Savings 1.34% / 1.30% missed 5%. One or three peers paused ~5.27 s either way. |

#### TP2 expert placement

The static `el8` map kept 219 experts per layer on GPU. Fixed-length gains did not reliably transfer to completed tasks, score checks or the next solo request.

| Trial | Measured result | Limit |
|---|---|---|
| [E56 routing replay](../evidence/e56/README.md) | CPU routes for el8 / balanced / blend: 12.44% / 6.30% / 7.72% on 24 unseen reviews; 10.94% / 21.23% / 11.43% on eight math tasks with thinking. | Only el8 served requests. |
| [E57 online](../evidence/e57/README.md) | Fixed C4 code: balanced +24.0% / +24.7%, blend +17.9% / +23.2%. | HumanEval generation: el8 279 s, balanced 403 s, blend 304 s. Both alternatives failed corpus loss. |
| [E58 live swaps](../evidence/e58/README.md#automatic-placement-under-load) | C4 tok/s: 176.44/169.62 vs packed el8 127.22/127.98 and tracking 134.15/138.33. C1 61.43/60.90 vs 60.15/60.45, 10.44% CPU. Both maps passed loss and rolled back exactly. | C4 inherited 471 C1 swaps. [Resetting to el8](../evidence/e58/README.md#starting-from-el8) left +11.0% / +5.4% at C4, no consistent C1 gain. |
| [1,024-row C4](../evidence/e58/README.md#count-the-tokens-that-reached-the-router) | 161.57/163.88 tok/s vs tracking 126.78/138.24. | Frozen maps failed loss (+0.002138 nats/token, cluster z −2.38). |
| [E58d frozen maps](../evidence/e58/README.md#four-pairs-improved-completed-work-but-changed-which-problems-passed) | HumanEval passes/hour with helpers restored: four pairs/layer +5.1% / +9.4%; two −4.7% / +8.6%. | Excludes learning and rollback. Both failed corpus checks in reverse order. |
| [E58e–h automatic](../evidence/e58/README.md#automatic-placement-won-at-four-streams-and-carried-over-to-one) | Including learning and rollback: correct/hour +24.75% / +20.46%, both 161/164 with helpers. C4 wall +19.39% / +12.21%. | Next solo −2.35% / −3.49%, CPU routes >8%, post-code loss +0.002432 nats/token. |
| [E58j earlier swaps](../evidence/e58/README.md#earlier-placement-cut-cpu-traffic-in-both-live-comparisons) | C4 CPU routes 8.28% → 7.69% and 8.18% → 7.62%. | Throughput +12.66% / −4.92% vs previous controller. |

T7.4f measured recovery after four streams:

- [Frozen maps](../evidence/e58/README.md#idle-time-hides-transfers-but-cannot-recover-a-lost-prefix): immediate TTFT 814/828 vs 214/233 ms on el8. Two idle seconds helped fresh prompts, not repeats (2,241/2,251 vs 507/508 ms). Both launches failed first-response identity despite matching final scores.
- [One learning window](../evidence/e58/README.md#keeping-clean-pages-helps-repeats-but-misses-queued-work): preserving pre-swap pages restored 12/16 matches vs 0/16. Queued repeats after 250 ms: 1,114/1,112 vs 507/493 ms with shared prefix, 2,351/2,166 vs 465/464 ms without.
- [One instrumented launch](../evidence/e58/README.md#placement-saves-real-cpu-wait-but-cannot-repay-an-immediate-return): C4 CPU wait −7.13/6.36 ms per step, rollback 580/606 ms. All 32 texts differed. Timing only.

#### TP2 kernels and scheduling

These candidates did not replace the original callbacks, kernels, 1,024-row GPU prefill cutoff or zero interleave interval. A shorter wait for first text sometimes came at the cost of longer gaps between updates.

| Test | Benefit | Countercheck |
|---|---|---|
| [E59 paired callbacks](../evidence/e59/README.md#skipping-empty-jobs-did-not-beat-pairing-consistently) | Mixed 448-token C4: 133.50/127.41 → 140.32/138.52 tok/s, p95 gaps ~10% shorter. | Skipping empty jobs added no consistent gain; timeline and fixed-route replay showed no shorter steps from pairing alone. |
| [E59 graph replay](../evidence/e59/README.md#ordered-unpacking-cut-four-stream-replay-time-by-11) | One 16-worker pool beat two of eight. Ordered MXFP4 unpacking with original callbacks cut C4 CPU time 10.80% / 11.72%. | C1 +0.16% / +1.20% time. Isolated fixed routes, not server throughput. |
| [E59d live](../evidence/e59/README.md#live-throughput-missed-the-repeatability-target) | Short C4 median TTFT 628 → 571 / 649 → 548 ms (32–57 tokens). | Wall rates: C1 −0.81% / −1.41%, C4 +0.37% / +7.56%. |
| [E60a 32K arrival, three peers](../evidence/e60/README.md) | Decoding after each chunk cut median longest pause 5.28 → 1.92 s twice; midpoint only to 3.66/3.53 s. | Every chunk: p95 gap 24 → 65–67 ms. Midpoint: time in >1 s gaps 6.98 → 7.22/7.09 s. |
| [E60b ordered CPU unpacking](../evidence/e60/README.md#e60b-separate-kernel-time-from-admission-order) | C4 TTFT 660 → 553 / 623 → 519 ms; 32/32 batches of 16-token replies finished faster. | At 256 outputs, wall +3.78% / −6.33%, p95 gap −2.70% / +7.24%. |
| [E60b prefill only](../evidence/e60/README.md#e60b-follow-up-keep-the-original-decode-path) | C4 TTFT 665 → 539 / 672 → 558 ms; [vs shipped](../evidence/e60/README.md#e60b-qualification-against-the-shipped-image) 646 → 522 / 638 → 540 ms fresh. | Same 164 programs on four launches, correct/hour −3.11% / +2.77%, both p95 checks failed. |
| [E60c paired callbacks](../evidence/e60/README.md#e60c-change-only-the-callback) | Same image, C4 wall 123.83 → 133.77 / 130.92 → 135.47 tok/s. Only one pair cleared 5%. | Solo −0.86% / −2.50%. [Same first request](../evidence/e60/README.md#e60c-follow-up-fix-the-first-request): answers matched, C4 +9.62% / −4.25%. |
| [E60d cutoff 1,024 vs 256](../evidence/e60/README.md#e60d-gpu-prefill-won-from-640-rows) | At 640 actual rows, GPU saved 25.06% / 26.29% solo TTFT, 11.75% / 16.74% for C4 followers. | Solo at 1,023 rows saved 1.28–1.31 s; 256 cost ~0.53 s. |
| [E60d cutoff 640](../evidence/e60/README.md#e60d-confirmation-keep-1024) | At 640 synthetic rows, solo saved 21.05% / 21.41%, followers 13.03% / 10.66%. An 8,192 + 1,023 arrival cut longest pause 2.83 → 1.56 s. | Mean loss improved but cluster z +2.073 exceeded ±2. Both p95 checks failed. |
| [E60d cutoff 896](../evidence/e60/README.md#e60d-natural-prompts-896-starts-faster-but-misses-pacing) | At 896–1,023 rows, code/prose TTFT fell 21–22%/32–33% solo, 16–17%/23–25% for three followers. Quality passed. | At 896, solo prose p95 gaps 18–19 → 25 ms twice. Only 16 output tokens. |
| [TK.3b precision replay](../evidence/e60/README.md#tk3b-keep-mxfp8-activations) | MXFP4 weights, MXFP8 → MXFP4 activations: median relative layer error vs BF16 3.22% → 16.51% C1, 3.26% → 16.86% C4. | Not accuracy or speed. Keep MXFP8. |
| [E60d FP8 dispatch](../evidence/e60/README.md#e60d-faster-fp8-kernels-lost-throughput-at-four-streams) | GPU 0 dense work −1.18 ms/solo step; wall +4.19% / +4.59%. | C4 −12.56% / −11.30%, p95 gaps ~15% longer. |
| [E60d CPU reuse](../evidence/e60/README.md#e60d-cpu-reuse-starts-sooner-but-misses-pacing) | C4 fixed-route time −15–17%, live TTFT −8.46% / −11.75%. | Wall −0.94% / +5.08%, C2 p95 gaps +9.42% / +11.37%. |

December 19 follow-ups, each against stock with **packed Engram, 262K × 4**:

| Trial | Result | Limit |
|---|---|---|
| [E60e cutoff 896](../evidence/e60/README.md#the-896-cutoff-saved-a-third-of-a-second-before-all-four-started) | At 896–1,023 rows, TTFT fell 20.2%/19.9% solo, 17.5%/18.5% for followers. All 540 natural answers passed. | At 256 outputs all four started 328/332 ms sooner but finished 343 ms later / 393 ms sooner. Control gained more at 512 in one order. |
| [E60f prefill unpacking](../evidence/e60/README.md#e60f-faster-refills-without-changing-the-programs) | Short C4 TTFT −8.3–18.8%. Identical programs, 160/164 passed; correct/hour +5.8% / +14.2% / +13.4% / −3.9%. | [Pair 4](../evidence/e60/README.md#the-fourth-pair-started-sooner-and-finished-later): >500 ms pauses 61 → 26, sustained C4 wall 114.57 → 100.69 tok/s at 512 outputs. Only 56/164 finished sooner. |
| [E60g interleave, one peer](../evidence/e60/README.md#e60g-one-peer-gets-more-frequent-updates) | Four chunks at 32K: longest gap 5.28 → 1.73 s twice. A departure also helped the survivor. | Two long pauses became four, caller TTFT +50–60 ms. All 12 disconnects waited through prefill. |

[Stock](../evidence/e60/README.md#slow-periods-occur-on-both-images) delivered 2,060 correct/hour steady vs 1,890 alternating. In [224 identical replies](../evidence/e60/README.md#e60f3-identical-replies-slowed-during-compaction), heavy Linux memory compaction coincided with update gaps of 34.5 vs 30.5 ms (+12.3–13.0%). A [two-rank trace](../evidence/e60/README.md#e60f4-gpu-0-waited-longer-for-cpu-experts) attributed 3.57 of 3.82 extra ms to CPU expert wait. [Cleanup](../evidence/e60/README.md#e60f3-delayed-cleanup-stopped-during-prime) stopped before timing. No retroactive adjustment.

#### TP2 drafts

At 64K × 4, correct programs/hour and fixed-length throughput gave different answers. **Refill** means replacing each completed request immediately. Compare adaptive and fixed K=5 separately.

| Trial | Completed work or throughput | Responsiveness and controls |
|---|---|---|
| [E61 DSpark K=2](../evidence/e61/README.md) | 208 GPU experts, chunk 4,096. Mixed solo wall 59.43 → 76.60 / 57.78 → 73.72 tok/s. Same 16 programs passed sooner twice. | p95 gaps more than doubled. One C4 follow-up: 108.73 → 79.77 wall tok/s. |
| [E61a natural stops](../evidence/e61/README.md#e61a-faster-coding-despite-fewer-updates) | K=2, 16 more passes: correct/hour +44.3% solo, +20.4% staggered. Every solo program finished sooner. | ~3 tokens/update; solo p95 17 → 37 ms. Both modes paused >500 ms on all eight leaders. Four active together only 29–31% of wave time. |
| [E61b five depths](../evidence/e61/README.md#e61b-why-four-streams-change-the-result) | Solo correct/hour 1,267 → 1,918/1,919 at K=3/4. Refill 2,155 → 2,582 at K=5. | At K=5, 31/64 paused >500 ms vs none off. Fixed C4 wall 110.96 → 62.88. Off won fixed C2 and C4 at every depth in both orders. |
| [E61c 16 new programs](../evidence/e61/README.md#e61c-coding-wins-without-refill) | K=5 correct/hour +22.4% in groups of four, +15.3% with refill. All passed in both orders. | Refill median completion 8.38 → 7.18 s, TTFT 642 → 888 ms, >500 ms pauses 33 → 49. |
| [E61c HumanEval](../evidence/e61/README.md#e61c-full-coding-and-responsiveness) | K=5 correct/hour +9.7% / +0.6%, 318 → 321 of 328. All tool pairs passed. | Median TTFT 494 → 770 ms; replies with >500 ms pauses 130 → 251. Eight reasoning replies: 191 → 211 / 199 → 259 s. |
| [E61c 48 mixed requests](../evidence/e61/README.md#e61c-the-crossover-depends-on-concurrency) | K=5 vs matched 64K controls: solo +29.8% / +25.8%, C4 −14.0% / −23.6%. | Separate packed **262K × 4**, off: 114.71 wall across waves, 140.70 C4; fresh 16K/32K 4,426/4,567 tok/s in 3.603/6.990 s. |
| [E61c C4 trace](../evidence/e61/README.md#e61c-verification-dominates-at-four-clients) | K=5 kept 2.65 tokens/client/step fixed vs 5.27 on code. Propose 2.51/2.59 ms, verify 134.85/138.92 ms. | Separate fixed C4 trace: CPU jobs overlapped 84.05 of 84.50 ms GPU idle at handoff; copies 0.24 ms. |
| [E61d adaptive](../evidence/e61/README.md#e61d-mixed-throughput-and-pauses) | C4 handoff idle 8.87 → 4.53 ms/committed token vs K=5. Against off: mixed throughput +6.3% / +20.5%, GPU energy/token −17.8% / −23.9%. | C4 −5.0% / +15.9%; 12/6 gaps >250 ms vs zero in both controls. |
| [E61d four refilling workers](../evidence/e61/README.md#e61d-every-program-started-later-and-finished-sooner) | All 16 correct programs started later but finished sooner. Median 8.46 → 6.79 s, queue 36.98 → 30.13 s (+22.7% correct/hour). | One pair, 208 GPU experts each. |

At **262K × 4**, [E61f staggered agents](../evidence/e61/README.md#e61f-independent-coding-agents-at-262k--4) with adaptive verification delivered 680 vs 521 correct/hour solo, 982 vs 952 with four agents (+0.47% / +5.98% vs off, −4.85% / −0.72% vs fixed K=5). Sustained C4 fell 119.59/105.16 → 84.62/96.43 wall tok/s. Fresh 32K TTFT rose 473/507 ms. `adaptive` remains opt-in.

Two E61e scheduler changes stayed out. [One extra turn](../evidence/e61/README.md#e61e-faster-starts-despite-a-wider-finish-spread) on adaptive K=5 cut last TTFT at simultaneous C4 starts 893 → 604 / 969 → 603 ms and >250 ms pauses 25 → 0 over 12 bursts. It never triggered on individual refills. [Finished rows only](../evidence/e61/README.md#e61e-a-finished-row-guard-helped-starts-but-lost-throughput) cut last TTFT 850 → 611 / 838 → 671 ms but lost 2.9% / 7.1% burst throughput without helping refills.

#### Hyperflare TP2

**Not qualified for greedy decoding.** [E68](../evidence/e68/README.md) changed all 32 requests for 0 or 0.2 to temperature 1. At 1, fresh 32K TTFT fell 7.03 → 3.43 / 7.16 → 3.59 s. Solo wall rose 77% / 61%, C4 7.6% / 8.8%, but last C4 start took 17% / 12% longer.

- [E68a.1, four refilling clients](../evidence/e68/README.md#e68a1-four-clients-replacing-finished-tasks): at 1, correct/hour +15.0% / +34.9%; one reply per run paused >500 ms vs KT's 55/63. Passes out of 164: Hyperflare 156/160, KT 161/158. The ranking reversed with seed and order.
- [E68a.2, separate export](../evidence/e68/README.md#e68a2-positive-temperatures-work-zero-still-samples): 0.2 worked but zero became 0.2. One launch, three fresh batches per test, 262K KV **total**. C1/C4 wall 98.38/123.20 tok/s, median last C4 start 1.038 s; 16K/32K 8,701/8,971 input tok/s in 1.837/3.558 s.

### Earlier TP3 builds and ablations

#### TP3 chunk size and packing

| Test | Why shared service kept 3,840 and packing off |
|---|---|
| [E64 7,680](../evidence/e64/prefill.md) | Solo 64K–128K prefill +8.2–9.0%. Joining three streams with 64K finished the group 168 ms sooner on average but delayed all 18 active requests, even with both graph sizes available. |
| [E64 four coding agents](../evidence/e64/coding.md) | At 7,680, +5.94% / +6.67% correct/hour depended on one program. On 96 other targets both passed the same 92: +2.95% / +2.73%. [Aligned 3,840](../evidence/e64/alignment.md) shortened the first interruption 470 ms but raised the median early gap at four 16K streams. |
| [E64 packing, drafts off](../evidence/e64/packed.md) | Warm simultaneous 128-token prompts: all four saw text in 143/143 vs 250/255 ms. Packing lost all 14 pairs at 129 tokens and delayed the first burst after startup 26–27%. |
| [E69 7,680](../evidence/e69/README.md#larger-chunks-help-long-prompts-but-delay-four-16k-clients) | 64K–128K prefill ~8% faster twice. Last of four 16K clients started in 2.77 vs 2.54 s. Worst full-window gap 185 → 315 ms. All four starts passed capacity. |

#### TP3 candidates at temperature 1

**Not the qualified comparison.** [E69, December 20](../evidence/e69/README.md#tp3-baseline-without-drafts) substituted 1 for 0 and 0.2 and [missed the score threshold once](../evidence/e69/README.md#sampling-and-scores-still-need-work). Both starts used 15,360 GPU experts, no drafts, NVMe Engram with a shared 32 GiB RAM cache. Four full 262,144-token windows without host KV required [extra GPU snapshot space](../evidence/e69/README.md#four-full-contexts-need-more-than-four-windows-of-cache). Short code decode (512 outputs/client) and fresh post-stress prefill were separate tests.

| E69 | First start | Restart |
|---|---:|---:|
| C1 / C2 / C4 wall tok/s | 161.97 / 265.01 / 394.19 | 162.28 / 264.91 / 394.40 |
| 16K input tok/s · TTFT | 23,131 · 0.694 s | 23,146 · 0.694 s |
| 32K input tok/s · TTFT | 25,617 · 1.250 s | 25,650 · 1.249 s |
| 64K input tok/s · TTFT | 26,548 · 2.406 s | 26,670 · 2.395 s |
| 128K input tok/s · TTFT | 26,876 · 4.748 s | 26,927 · 4.739 s |

[E69a.1, four coding clients](../evidence/e69/README.md#e69a1-four-coding-clients-at-temperature-1): both recipes passed 158/164 HumanEval twice, with different failures and [varying TP3 scores](../evidence/e69/README.md#fixed-input-scores-still-vary). TP3 vs TP2: 82.32/80.22 vs 292.48/302.78 s total, median TTFT 85/85 vs 478/494 ms, requests with >500 ms pauses 0/0 vs 55/65.

| Build and test | Measurement | Caveat |
|---|---|---|
| [E70 MTP-5, 3,840](../evidence/e70/README.md#adaptive-verification-protected-four-streams-by-backing-off) | Off → adaptive: solo 162 → 222–236 tok/s, C4 395 → 403–405; fixed verification 323–328 C4. All six starts passed exact 262K × 4. | Fresh 16K/32K held at 23.1K/25.7K input tok/s, TTFT 0.70/1.24–1.25 s. |
| [E70 four refilling workers](../evidence/e70/README.md#adaptive-finished-more-programs-but-delayed-their-first-tokens) | Adaptive raised correct/hour 6,359/6,542 → 8,017/8,372. Both 317/328 over two seeds. | Median TTFT 119 → 335/341 ms, worst gap 421/314 ms. |
| [E70 hybrid Engram](../evidence/e70/README.md#one-resident-table-hid-nearly-all-the-wait) | Same predictor export, drafts off. One table in RAM: 16K/32K TTFT 0.700/1.233–1.237 → 0.622–0.623/1.154–1.156 s (25.8K/27.7K tok/s). All four 16K starts 2.62 → 2.44 s; C4 wall 393–394. | +8 s startup, +80 GiB working set. All eight passed 262K × 4, scores still varied. |
| [E72 startup](../evidence/e72/tp3.md) | Hybrid without predictor, 16 workers verified all 460.5 GiB. First correct answer 107.69 → 96.46 s code, 107.63 → 96.40 s prose. | Long warmup cost 400–498 ms to save 34 ms on code, zero on prose. Skip on TP3 only. |
| [E71 first combined run](../evidence/e71/README.md) | Hybrid, 16 workers, no drafts. C1/C2/C4 wall 162.83/265.61/394.84 tok/s. Fresh 16K/32K 25,065/26,853 tok/s in 0.640/1.192 s. Full windows overlapped 9.22 s; slot freed within 22.3 ms twice. | No zero temperature; same short prompt changed winner before sampling. |
| [E71 decode vs wall](../evidence/e71/decode.jsonl) | Same 512-token batches: summed 167.07/274.03/412.42 tok/s, 5.02/3.18/2.21 GPU J/output token. | Four full windows: 417.14 summed vs 85.04 wall. Ingesting 1,044,480 tokens took 38.62 s to last start in a 48.17 s batch. |
| [E71 loopback](../evidence/e71/README.md#the-first-packet-carries-http-headers) | Separate start: 16K/32K headers at 5.336/9.589 ms, text at 0.622/1.155 s (25,846/27,700 tok/s). | [Probe](../scripts/bench-tp3-stream.py) separates kernel receive, client read, first event and text. All 52 first events were empty. |
| [E71 two restarts](../evidence/e71/README.md#two-restarts-completed-388-requests-at-temperature-1) | 388/388 requests. C4 HumanEval 157/164 and 161/164, 7,004/7,151 correct/hour including failures. Median TTFT 84 ms twice; longest gaps 209/211 ms. | vs original TP3: +0.61 percentage points (paired 95% interval −0.61 to +1.83), no clear change. |

#### TP3 repeatability tests

These experiments isolated changing scores. A repeated first token does not guarantee the same program, and a score change does not establish worse answers. Do not transfer E71 timings or capacity between builds.

| Test | What repeated and what still changed |
|---|---|
| [E69a fixed-order sums](../evidence/e69/README.md#fixed-order-expert-sums-stabilize-short-prompts-only) | Separate export honored 0.2–1.0; [HTTP build](../evidence/e69/admission.jsonl) rejected unsupported values early. Neither supported greedy. Fixed sums repeated 128 tokens but diverged past 512. Both streamed four full windows; one pair cost +1,174 MiB/card and 393.85 vs 405.86 C4 wall tok/s. |
| [E69a position ties](../evidence/e69/README.md#the-tie-fix-stopped-working-by-520-input-tokens) | With fixed sums, 515-token rank disagreements 8/10 → 0/10, exact matching-graph prefix pairs 76/212 → 97/212. At 520 tokens only 1/20 matched, full documents 0/48. |
| [E69a.3 greedy export](../evidence/e69/README.md#one-coding-result-changed-under-the-same-settings) | One launch, temperature/seed 0: C4 160/164 and 159/164, 355.79/356.56 wall tok/s, 85 ms median TTFT. Picked 8,192/8,192 maxima but 29 programs changed, one pass became a failure. |
| [Separate kernels](../evidence/e69/README.md#short-decode-stabilized-without-changing-tp3) | Changes 29 → 7. Both 319/328 with one verdict flip. Wall 356.17 → 304.01, correct/hour 6,926 → 5,859 (−15.4%). Fusing only feed-forward also stabilized short code (untimed). All three changed the first token at 12,288 inputs. |
| [Ordered attention](../evidence/e69/README.md#a-stable-first-token-does-not-guarantee-stable-code) | Same schedule: scores matched on 216/216 prefix and 48/48 document pairs. Greedy: 25/25 nonempty pairs matched first token and score, 15/25 full answer. Different schedules flipped 2/17 first tokens. Requests reused. [Two regrades of 2,296 programs](../evidence/e69/README.md#random-test-inputs-did-not-explain-the-coding-failure): zero flips. |
| [Engram rounding](../evidence/e69/README.md#rounding-once-did-not-stabilize-the-first-token) | [512-row sum](../evidence/e69/README.md#one-pass-preserves-precision-without-an-fp32-buffer) 15.06–15.15 µs vs two BF16 adds 25.97–29.47. In 48 one-token requests without decode, same-schedule top four matched 15/15; different schedules flipped 4/21 winners on two prompts. No end-to-end timing. |
| [Offline prefill](../evidence/e69/README.md#a-few-changed-cache-entries-reached-hundreds-of-queries) | Matching arithmetic across two graphs cut layer-one expert disagreements 267 → 0 on 19,342 rows. Fixed cache projections cut attention differences 861 → 0 on 3,054 queries. Layer-two value projection 95.38 vs 68.51 µs at 3,072 rows, not TTFT. |
| [Offline first token](../evidence/e69/README.md#fixed-arithmetic-repeated-the-first-token-offline) | Same incoming cache: disagreements 2/7 → 0/7 on a document and six variants. [Seven more inputs, three graphs](../evidence/e69/README.md#three-graph-sizes-agreed-on-seven-more-inputs): 1/7 → 0/7; both predicted 4/7 source tokens. [Chunk split](../evidence/e69/split.jsonl): all 904,960 scores matched. |
| [Live prefill](../evidence/e69/README.md#live-prefill-repeated-the-first-token) | 150 requests, no decode: all ten schedules matched first tokens, top four scores matched 287/287 nonempty pairs. Splitting 520 tokens moved 7/519 probabilities by up to 1.62 points. |
| [Ordered decode](../evidence/e69/README.md#ordered-decode-still-changed-the-function-signature) | 123/123 completed. Temperature/seed zero, 1,620/1,620 maxima after warmup. Ten identical solo requests produced seven 64-token continuations, two signatures after the same 13 tokens. Stopped before timing or grading. |
| [Synchronized projections](../evidence/e69/README.md#short-code-repeated-while-seven-documents-still-diverged) | Next 123 requests: 1,640/1,640 maxima, all ten code attempts matched. Still 7/16 document answers changed, including 12 vs 32 tokens on matching schedules. No throughput, grading or full-window test. |
| [Long documents](../evidence/e69/README.md#decode-chose-different-positions-from-the-same-cache) | Twelve identical incoming caches; layer two chose 25 of 27 tied positions differently. Logical order cut mismatches 26,613 → 0 in 36,288 offline checks (widths 1/2/4), +4.51–4.76 µs/single-row selector. [Ordered intermediate trims](../evidence/e69/README.md#every-trim-must-use-the-same-tie-order) passed 6,720 more checks and 36/36 nonempty live pairs. |

## Earlier measurements

September–October 2026, **not current defaults**. Use the [qualified contexts](#qualified-contexts) for Flash-1214. The tables below retain older hardware, engine and memory limits so the experiments can be compared on their own terms.

[TP2 layout](#deployment-snapshot-t330-2026-10-10) · [V4-Flash baseline](#e8-baseline-deepseek-v4-flash-0731-nvfp4-tp2-2--rtx-pro-6000-max-q) · [Bug C erratum](#bug-c) · [Context tests](#context-tests) · [Quality checks](#quality-checks)

## Deployment snapshot (T3.30, 2026-10-10)

The 475 GiB checkpoint used two 96 GiB cards. At the time, 64K × 4 was standard; 262K × 4 became the default October 11. [Shard sizes](FEASIBILITY.md), [hardware](HARDWARE.md), [host memory and Engram residency](../evidence/t329/262k-4slot-682fc6a0/manifest.json) and [SGLang's allocation log](../evidence/t329/262k-4slot-682fc6a0/launch-container.txt) distinguish model bytes from runtime allocations.

| Tier | Contents | Footprint |
|---|---|---|
| TP2 GPU weights | CSA2 and lightning indexer, shared expert, dense FP8 e4m3 stack, Engram projections, router and norms (~0.6 GiB routing overhead) | 86.30 GB/rank at load **including** routed GPU experts |
| GPU experts | 219/384 per layer × 40 = 8,760, `expert-map-el8-mix-219.json`; native SM120 `cutlass_fused_moe`, MXFP4 e2m1 + UE8M0 | 17.9 MiB/expert, 3.83 of 6.72 GiB/layer, ~153 GiB total (~76.6/rank) |
| CPU experts | 165/layer = 6,600, kt-kernel AVX2/AVX-512 MXFP4, 16 threads, D=4; patch 0003 shares one copy between ranks | 2.89 GiB/layer, ~115 GiB weights in 136 GiB memfd arenas. Host 246.8 GiB DDR5-6400, FCLK 2100 |
| NVMe Engram | Layers 1 and 14, shards 47–48 (~94.6 GiB each), Samsung 9100 PRO, `mmap`, 16 readers, `ENGRAM_FILE_PREFETCH=ahead`, `ENGRAM_CHUNK_AHEAD=1` | 188.83 GiB (183.1 FP8 + 5.7 UE8M0 scales), 0.1% resident before launch |
| GPU KV | FP8 MLA, 1,630 B/full token/rank; `MAX_TOTAL_TOKENS = slots × context + 16,384`. SWA layers 21–39 keep 128 tokens. | 64K × 4: 278,528 tokens, 0.45 GB/rank. 262K × 4 or 1M × 1: 1,064,960, 1.74 GB/rank plus 0.41–0.56 GB SWA |
| GPU prefill | 1.50 GiB streamed staging and ~1 GiB FlashInfer workspace per rank | At 262K × 4: 5.38/5.30 GB free **after pool allocation**, 3.29/3.22 GB at decode capture end. Prefill transients set the limit. |

**[T3.10/E40 correction, October 11](../evidence/t310/README.md):** Triton compilation on the first large prefill, not Engram, explained most of the extra ~19 s. Unused shards occupied ~73 GiB, leaving ~10 GiB for Engram, not 94 GB (32K evicted 91,241 pages). `wait-ready.py` dropped them with unprivileged `posix_fadvise(DONTNEED)`. Residency reached 27 GiB after two warm runs and 80 GiB after 4 × 260K stress without eviction. 16K rose 3,311 → 4,248 tok/s, stress fell 320 → 257 s. Cold first-chunk reads still added 1.7–3.1 s (24–66% of warm TTFT at 16K–32K).

### Headline progression over the project

Selected TP2 runs, not a controlled comparison. Rates in tok/s. E19/E21 used 256 outputs; the later qualification runs used 512. FCLK/MCLK rose from 2000/3200 to 2100/3200 at [BIOS slot 3](../evidence/bios-trials/2026-09-23-boot12-slot3-2nd-cold-boot/).

| Run | GPU/CPU, chunk | Context × slots | C1 summed / wall | C4 wall | Prefill 16K / 32K |
|---|---|---|---|---|---|
| [E19](../evidence/e19-dsv41-first-serve/), Sep 22 | 208/176, 4096 | 32K × 4, pool 15× oversized | 14.0 / — | [invalid](#bug-c) | 216 / — |
| [E21](../evidence/e21-kt-fixed-floor/) D=4 | 208/176, 4096 | 32K × 4 | 38.5 / — | invalid | 837 (E22) / — |
| [E28](../evidence/t36g-placement/) + slot 3, Sep 23 | 226/158, 4096 | 32K × 4 | 42.0–42.6 / 37.2–40.1 | 56–57 | 860 (E27 soak) / 845 (E28) |
| [E34b tiling](../evidence/e34-indexer-memory/b/), Oct 8 | 226/158, 4096 | 64K × 4 | 42.14 / 40.20 | — | 1,048 / 1,042 |
| [E34d-ii](../evidence/e34-indexer-memory/d-ii/), Oct 8 | 219/165, 8192 | 64K × 4 | 41.39 / 39.45 | 54.16 | 1,438 / 1,526 |
| [1eeb48cd](../evidence/e34-indexer-memory/d-v-ii/), Oct 9 | 219/165, 8192 | 64K × 4 | 41.61 / 39.69 | 54.03 | 1,887 / 1,901 |
| [el8 map](../evidence/t38b/qual-el8-mix/), Oct 10 | 219/165, 8192 | 64K × 4 | 57.97 / 56.2 | 118.8 | 2,013 / 2,270 |
| [9d481b0b](../evidence/t320-engram-prefetch/chunk-ahead/on/), Oct 10 | el8, 8192 | 64K × 4 | 57.89 / 56.08 | 117.57 | 2,195 / 2,499 |
| [124ca1de](../evidence/t339/window2/qual/), Oct 10 | el8, 8192 | 64K × 4 | 57.61 / 55.79 | 116.18 | 2,934 / 3,532 |
| [682fc6a0](../evidence/t329/262k-4slot-682fc6a0/), Oct 10 | el8, 8192 | 262K × 4 | 57.86 / 56.07 | 118.05 | 3,191 / 3,115 |

[T3.35 power trace](../evidence/t335/smoke-262k/power-summary.json), separate 262K × 4 launch at 325 W: busy medians C1 205/218 W (max 83 °C), C4 185/198 W (79 °C), 2,280–2,325 MHz. Prefill 16K 180/188 W, 32K 188/196 W (80 °C), 2,160–2,200 MHz. No thermal throttling, 2–5 cap samples/card in prefill. `124ca1de` had the same cap but no power samples.

## Scoreboard — GLM-5.3-Flash vs DSV4-Flash on this box (as of 2026-09-21)

Older two-card recipes, 300 W unless noted. Medians and best runs differ. Speculative acceptance depends on the prompt. Retrieval alone does not measure answer quality.

| Metric | GLM-5.3-Flash (EXL3 4-bit, DFlash K5) | DSV4-Flash (NVFP4, DSpark K5) | Winner |
|---|---|---|---|
| Single-stream decode, C1 | 132–135 tok/s (40 % accept) | **207–239 tok/s** (51–63 % accept) | DSV4 1.6–1.8× |
| Decode without speculation, C1 | not measurable (recipe always loads the draft) | 89 tok/s | — |
| C16 batched decode, wall, median | 589 (300 W) / **642 (325 W)** | **1,213** (1M profile) / 1,258 (262K profile) | DSV4 ~2× |
| C16 batched decode, best single run | 642 wall | **1,338 wall** | DSV4 |
| C16 sustained, 15 runs at 325 W | 607 | not run | — |
| Prefill 32K | 4,462 (E14) / 4,429 (325 W) | 8,582 best in first T2.9 sweep; rerun medians 8,256 / 8,360 | DSV4 1.9× |
| Prefill 1M | **3.8K tok/s, 261 s** (flat curve) | 1.9K tok/s, 504 s | GLM 2× |
| Needles (actual tokens, E14) | 6/6 at 251,490 | 6/6 at ~222K | tie |
| Usable concurrent sequences | ≈ 20 (Mamba state ≈ 4.9 % of KV pool each) | 16 slots sharing 1.18M KV tokens | shape-dependent |
| Weights per card / free for KV | **64.7 GiB / 16.2 GiB** | 83.2 GiB / 5.7 GiB | GLM |
| Effect of 325 W cap | **+9 % C16, +5 % prefill** | 0 % / +1 % | — |
| tok/s per W, C16 decode | 0.98 | **2.02** | DSV4 2× |
| Modalities | text + images (16 per prompt) | text | GLM |

## Checkpoint budget (measured from shard headers, P0)

Source: [`evidence/budget-*.json`](../evidence/) via [`scripts/checkpoint-budget.py`](../scripts/checkpoint-budget.py).

| Checkpoint | Total | Engram tables | Resident excl. Engram | Text-only excl. DSpark/vision |
|---|---:|---:|---:|---:|
| `deepseek-ai/DeepSeek-V4.1-Flash@dba1be0a…` | 475.24 GiB | 188.83 GiB | 286.41 GiB | 278.12 GiB |
| `nvidia/DeepSeek-V4.1-Flash-NVFP4@3431dde3…` | 491.06 GiB | 188.83 GiB | 302.23 GiB | 293.94 GiB |
| `LibertAIDAI/DeepSeek-V4.1-Flash-NVFP4@dfce15b9…` | 399.90 GiB | 97.28 GiB | 302.62 GiB | 293.94 GiB |

## Placement verdict (derived, P0)

With only Engram in host DRAM, the original [calculator](../scripts/feasibility-calc.py) put the two-card VRAM shortfall at **112.1 GiB**. See [sizing assumptions](FEASIBILITY.md).

## E1–E4 host microbenchmarks

[E1](../evidence/e1-dram-bandwidth.json) and E3 ([DRAM](../evidence/e3-engram-gather-dram.json), [9100 PRO](../evidence/e3-engram-gather-nvme0.json), [T705](../evidence/e3-engram-gather-nvme1.json)) ran alongside GLM with a mostly idle CPU. [E2/E4](../evidence/e2-e4-gpu-pcie-bandwidth.json) used both GPUs.

| Experiment | Metric | Hypothesis | Measured |
|---|---|---:|---:|
| E1 DRAM copy bandwidth, 1 process | GB/s (read+write) | 20–30 | **60.0** |
| E1 DRAM copy bandwidth, 16 processes | GB/s (read+write) | 250–320 | **139.9** (max 148.4) |
| E1 DRAM copy bandwidth, 32 processes | GB/s (read+write) | — | **146.2** (max 153.1) |
| E1b DRAM read-only, torch f32 sum, 16 threads (quiet host) | GB/s (read) | ≥ 200 | **124.7** (8 thr 67; 32 thr 118) |
| E2 GDDR7 D2D per card | GB/s (read+write counted) | 1,450–1,650 | **≈1,470** (1,370 GiB/s) |
| E3 Engram gather DRAM, 16 threads, 20 M-row table (4.9 GiB) | rows/s; 48-row p50 / p99 | ≥ 5 M; < 0.1 ms | **3.15 M** whole rows (0.83 GB/s, re-measured 2026-10-11); 0.015 / 0.020 ms. The 4.15 M quoted before touched 2 bytes per row |
| E3 Engram gather Samsung 9100 PRO (O_DIRECT 4 KiB, 16 threads) | rows/s; 48-row p50 / p99 | ≥ 600K; < 1 ms | **403K**; 1.90 / 2.11 ms |
| E3 Engram gather Crucial T705 (O_DIRECT 4 KiB, 16 threads) | rows/s; 48-row p50 / p99 | lower than 9100 | **347K**; 2.20 / 2.38 ms |
| E4 PCIe H2D pinned, per card | GiB/s | 48–55 | **53.1 / 52.9** (D2H 53.3 / 52.4) |
| E4 PCIe H2D pinned, both cards concurrently | GiB/s aggregate | ≥ 90 | **106.1** (114 GB/s) |
| E4b CPU read + both-GPU H2D at once | GB/s combined; additivity | additive (≥ 0.9) | **233.9** (120.1 + 113.8); **0.984** |
| E25 DRAM read, C/OpenMP, 16 threads split across both CCDs (quiet host) | GB/s (read) | ≈ 125 (E1b) or higher if E1b was torch-limited | **125.0** (min 123.7 / max 125.4); 4 threads split already 125.2 |
| E25 DRAM read, one CCD (8 physical cores) / (2 cores) | GB/s (read) | ≈ 62 if fabric-bound | **63.1** / **62.1** — per-CCD link limit, direct |
| E25 write / write-nt / copy / copy-nt / triad, 16 threads split | GB/s (bytes moved) | — | 77.8 / 96.8 / 115.1 / 136.4 / 121.7 (each exactly 2× the one-CCD figure) |
| E25 kt-shaped expert reads (random 21.8 MiB chunks, barrier per 1 / 3 / 100 chunks), 16 threads | GB/s | ≈ E17's 127 | 121.0 / 120.2 / 124.8 (2 MiB pages); 4 KiB pages within 1 %; 32 SMT threads **91.8** |
| E25 CPU read + GPU0 / GPU1 / both H2D at once | GB/s | additive (E4b) | 122.0 + 57.0; 124.8 + 56.9; **121.2 + 57.0 + 57.0 = 235** (CPU −3 %) |
| E6 stage 0 CPU expert GEMV, 101 experts/token, bf16, 16 threads | ms/token; GB/s | ≤ 13 ms | **76.1 ms** (7.15 GiB bf16), **93.9 GB/s** |
| E13 s1 MXFP4 grouped GEMM decode, gate/up 6×[1×4608×5120] | µs; weight GB/s | ≥ 1.3× Marlin | **53.8 µs; 1,397 GB/s** (93 % of E2), no Marlin control here |
| E13 s1 decode, down 6×[1×5120×2304] | µs; weight GB/s | — | **39.6 µs; 949 GB/s** |
| E13 s1 prefill, gate/up 384×[64×4608×5120] | ms; TFLOPS | — | **3.46 ms; 335 TFLOPS** |
| E13 s1 dense proxy, gate/up 6×[4096×4608×5120] | TFLOPS | ~2,000 dense spec (600 W card) | **1,060** at 300 W |

**Harness limits.** E1 used `memoryview` copies in separate processes on 4 KiB pages, without non-temporal stores. The initial threaded result (flat 61 GB/s) measured the GIL. E3's Python DRAM rate is a lower bound. At 48 rows/token, a 64K prompt implies ~0.98 s of lookups (not the earlier 0.75 s) vs ~7.7 s on the 9100 PRO, or 66K vs 8.4K token-equivalents/s. Both drives missed 1 ms: each worker read 48 rows **serially** (~40–46 µs each, QD 16 overall). A parallel 40–60 µs/token was conjecture. The 9100 PRO's 2.2M IOPS spec assumes QD ≥ 256.

**Projections, not served rates.** Scaling [E6](../evidence/e6-stage0-cpu-expert-gemv.json) to MXFP4 bytes gave ~20 ms. The original TP2 model charged 5 ms plus a 1.75 GiB transfer per step. CPU ceilings at 94 / 125 / 146 / 300 GB/s were 40 / 50 / 56 / 89 tok/s. PCIe alone gave ~42 at 100 GiB/s or 46 at 114 GB/s. Adding CPU reads at 94 or 125 GB/s to PCIe gave 71 or 78 tok/s (B2, later rejected in E30).

### E25: CPU and memory bandwidth

The Python client uses threads for HTTP streams. The expert engine uses native workers. [Torch reads](../evidence/e1b-dram-read-bandwidth.json), copies and GEMV measured different limits.

| Threads on the 9955WX (16 cores / 32 SMT, 2 CCDs) | DRAM read (torch f32 sum) | memcpy-style copy (N processes) | bf16 expert GEMV effective |
|---:|---:|---:|---:|
| 1 | — | 60 GB/s | — |
| 8 | 67 GB/s | 117 GB/s | — |
| 16 | **125 GB/s** | 140 GB/s | **94 GB/s** (76 ms/token) |
| 32 (SMT) | 118 GB/s | 146 GB/s | 78 GB/s (91 ms/token, p90 146) |

[September 22 C/OpenMP suite](../plan/EXPERIMENTS.md): 8 GiB buffers, pinned workers, 2.8–5.2 GHz, 87–144 W socket, Tctl ≤57 °C. [One CCD](../evidence/e25-dram-revalidation/suite-cpu.json) read 39.9/62.1/62.8/63.1 GB/s at 1/2/4/8 threads. Split across both, 2/4/8/16/32 threads reached 105.9/125.2/124.5/125.0/118.6. E17 cold experts reached 127 (T=1, 1.08 ms/layer). [Concurrent DMA](../evidence/e25-dram-revalidation/suite-gpu-dma.json) raised total reads to ≥235 GB/s, consistent with [E4b](../evidence/e4b-dram-contention-cpu-vs-dma.json). Theoretical DDR5-6400: 409.6 GB/s, not a measured ceiling.

[BIOS trials](BIOS-OPTIMIZATION-GUIDE.md): FCLK 2100 was unstable on Auto (boots 4–5). DDR5-6600 at FCLK 2000 gained nothing (6). At 2100 with VDDG 1050 mV / VSOC 1.20 V (7), per-CCD read reached 66.4, socket read 132.0, non-temporal write/copy 102.5/140.4 GB/s, C1 37.19 wall (+3.1%), zero MCE. VDDG 950 mV / VSOC 1.05 V (8–9) kept the speed at ~7 W extra idle. At 2200 neither voltage booted past GRUB.

## E8 baseline: DeepSeek-V4-Flash-0731 NVFP4, TP2, 2 × RTX PRO 6000 Max-Q

[September 21](../evidence/baseline-v4-flash/), host otherwise idle: vLLM `nvidia/DeepSeek-V4-Flash-0731-NVFP4`, utilization 0.96, **two slots**, DSpark K5, CUDA graphs. The middle column reports the sibling recipe's own numbers.

| Metric | Sibling recipe | This harness |
|---|---:|---:|
| Single-stream decode, no DSpark | 93.66 tok/s | **89.2 / 89.4 tok/s** (512 / 256 tok, 5 runs each, spread 89.1–89.5); C2 161 tok/s summed. Relaunched with `DSPARK=0`; 216 / 225 W per card |
| Single-stream decode, DSpark K5, 256 tok | 200.64 tok/s | **171–188 tok/s median** across two 5-run sets (min 160, max 238); acceptance 40–45 % |
| Single-stream decode, DSpark K5, 512 tok | — | **207–239 tok/s** (two 3-run sets; acceptance 51–63 %); 228 tok/s at 57 % after the DSpark relaunch (5 runs) |
| Aggregate decode C2 (summed per-seq rates) | 226 tok/s | **354 tok/s** (wall-clock 300 tok/s) |
| Aggregate decode C4 / C8 | — | wall-clock **301 / 277 tok/s**; the summed figure (659 / 1,239) is invalid because `max_num_seqs=2` queues the rest (TTFT 0.77 s / 2.5 s) |
| Prefill 8K / 32K / 128K | — | **6,123 / 7,810 / 6,157 tok/s** (TTFT 1.3 / 4.1 / 20.7 s, 3 runs each) |
| Prefill 512K (1 run) | — | **3,237 tok/s** (158 s) |
| ~1M-token prompt prefill | 513.8 s (≈ 1,944 tok/s, 998,869 tok) | **512.2 s (1,898 tok/s, 972,187 tok)**, 1 run; both cards at 300 W for 489 s, SM sagged to 1,867 / 1,815 MHz, peak 88 / 87 °C |
| 6-needle retrieval at ~222K tokens | 1M needle OK | **6/6**, TTFT 42.4 s (5.2K tok/s), `finish_reason=stop` |
| Context ceiling | 1,048,576 | 1,000,000 (`max_model_len` in the sibling `.env`) |
| GPU power, C1 decode | — | **242 / 249 W** busy-median per card, SM 2,272 / 2,310 MHz — below the 300 W cap |
| GPU power, 32K prefill | — | **300 / 300 W** (cap), SM 1,950 / 1,942 MHz — power-throttled |

The 256-token DSpark run missed the ±5% reproduction target by running 6–15% slower. Hold prompt **and output length** fixed: acceptance ranged from 40 to 63%. Without drafts, C1 took 11.2 ms/step (±0.2%, 4.8% below the sibling's rate). At 512 outputs DSpark gave ~2.3–2.7× the solo rate. Verification took 15.3 ms for 2.5–3 accepted tokens (E12). Only the 1M prefill sustained the cap for eight minutes, with clocks ~6% below short prefill.

### E8b power sweep: tok/s per watt at 325 / 300 / 275 / 250 W

[Three runs per cap](../evidence/e8b-power-sweep/), E8 C1 with 512 outputs and 32K prefill. Caps ran in descending order from cold cards (44 °C) to warm (74 °C). The driver minimum was 250 W, not 225 W.

| Cap | Decode tok/s (acceptance) | Decode busy W, both cards | SM MHz | tok/s/W | Prefill 32K tok/s | Prefill busy W | SM MHz | tok/s/W |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 325 W | 229.0 (55.7 %) | 458 (228 / 231) | 2,265 / 2,310 | 0.500 | **8,770** | 646 (323 / 323) | 2,085 / 2,100 | 13.58 |
| 300 W | 216.1 (51.2 %) | 472 (233 / 239) | 2,265 / 2,302 | 0.457 | 8,428 | 600 (300 / 300) | 1,987 / 1,976 | 14.04 |
| 275 W | 226.3 (54.5 %) | 489 (241 / 248) | 2,265 / 2,302 | 0.463 | 7,991 | 550 (275 / 275) | 1,867 / 1,845 | 14.52 |
| 250 W | 226.3 (54.1 %) | 496 (246 / 251) | 2,257 / 2,265 | 0.456 | 7,482 | 500 (250 / 250) | 1,740 / 1,702 | **14.96** |

Against 300 W, 250 W cost 11% prefill for 17% less power. C1 showed no clear cap effect as decode temperatures rose from 44 to 70 °C. The apparent 4% prefill gain at 325 W shrank to 1.3% in the T2.9 rerun. **Power estimates only:** two cards at 325 W plus CPU ~1,100 W; four at 250 W on a 1,500 W PSU were not tested.

**Invalid first pass:** reusing the prompt at 275/250 W hit the prefix cache (32K in 0.14 s, “223K tok/s”). The fix varied seeds by cap (`777 + cap`) and flagged TTFT < 1 s. A failed launch also left a sampler writing into the next CSV for 1.7 hours. The EXIT trap now stops it and the summarizer drops non-sample lines.

## E14 — same box, three models: GLM-5.3-Flash (reference) vs V4-Flash vs V4.1-Flash

On September 21 [GLM](../evidence/e14-glm53/) and [V4-Flash](../evidence/baseline-v4-flash/) used the same text, 512 output tokens, fresh seeds and 300 W unless noted. Both used CUDA graphs, but **16 vs 2 slots** (capture 96 vs 16). E15 repeats V4 at 16 slots. GLM used tpurtell v0.6, TP2 + EP2 + DCP2, EXL3 K3 (~3.5 bpw), DFlash2 K5 bf16, B12X sparse MLA and FP8 KV.

| Metric | GLM-5.3-Flash | V4-Flash NVFP4 + DSpark |
|---|---|---|
| Disk / VRAM per card | 128 GiB target + 2.2 GiB draft / 92.4 GiB (0.95) | ~164 GB / ~94 GiB estimated (0.96) |
| KV pool / context | 2,963,974 / 1,048,576 | ~1M / 1,000,000 |
| Tokens for “32K” | 38,169 | 32,004 |
| C1 tok/s (acceptance) | 132.5 (40%); 135 at 256 tokens (42%) | 207–239 (51–63%); 228 on relaunch, 89 without DSpark |
| C2/C4/C8/C16 wall tok/s | 193 / 288 / 424 / 569 (summed 203 / 306 / 462 / 629) | 300 / 301 / 277 / — |
| C1 draw and SM MHz | 256/259 W, 2,197/2,242 | 233–250 W, 2,265–2,310 |
| Batched decode | 300 W/card, 1.89–1.91 GHz (580 samples) | ~250 W at C2 |
| C1 at 300 → 250 W | 119.0 → 126.9 tok/s, acceptance 34 → 40%, clocks −5%, 0.23 → 0.25 tok/s/W | 216 → 226 tok/s, ~0.46 tok/s/W (0.20 without DSpark) |
| 32K at 300 → 250 W | 4,462 → 3,943 tok/s (−11.6%), 1.98 → 1.76 GHz, 7.5 → 7.9 tok/s/W | 8,428 → 7,482 (−11.2%), 14.0 → 15.0 tok/s/W |
| Prefill 32K/128K/512K tok/s | 4,213 / 4,184 / 4,005 (38K/153K/610K actual) | 7,810 / 6,157 / 3,237 |
| ~1M prefill | 1,001,032 in 261.4 s (3,829 tok/s) | 972,187 in 512.2 s (1,898 tok/s) |
| Prefill draw, clocks, peak | 300 W, 1.85–1.90 GHz, 89 °C | 300 W, 1.82–1.98 GHz, 88 °C |
| Six needles | 6/6 at 251,490, TTFT 59.7 s | 6/6 at ~222K, TTFT 42.4 s |
| Licence | DFlash2 draft **CC BY-NC-ND 4.0** | MIT model, Apache-2 engine |

**Power correction:** 297 W covered GLM C1–C16, not C1. The [isolated sweep](../evidence/e14-glm53/power-sweep/summary.json) found 256–259 W. GLM required `DFLASH_TOKENS=1..5`; its separate 179.5 tok/s at 65% acceptance used another prompt. Both passed tool, arithmetic and ceiling probes. GLM's thinking check failed because its template expects `enable_thinking`, not V4's argument.

**V4.1-Flash (475 GiB, MIT) came later**, at 325 W. E23's 32K hybrid measured 36.0 C1 wall tok/s without drafts, 36.1 with K2 and 30.1 with K5. These are not part of the 300 W comparison.

## E15 + T2.4 slice — V4-Flash at 16 slots, and what eager mode costs (2026-09-21)

[E15](../evidence/e15-t24-v4-flash/) used 300 W, 512 tokens, five runs after two warmups (eager without DSpark: three after one). At 0.96 utilization, 16 slots failed to start at 1M: 83.22 GiB of weights per card left 5.7 GiB for KV, short of 5.73. At 262,144, the 690,615-token pool held 2.63 full requests.

| V4-Flash NVFP4 TP2, 262K, 16 slots | C1 | C2 | C4 | C8 | C16 | Power (C1→C16 run) |
|---|---:|---:|---:|---:|---:|---|
| CUDA graphs (capture 96) + DSpark, wall tok/s | **217** | 348 | 558 | 659 | **1,258** | 292–296 W median, pinned at the cap from ~C8; 2.24–2.27 GHz; 83 °C |
| — summed per-sequence tok/s | 217 | 385 | 629 | 891 | 1,506 | |
| — DSpark acceptance | 55 % | 59 % | 61 % | 58 % | 60 % | |
| Eager (`EAGER=1`: no torch.compile, no graphs) + DSpark, wall | **49.5** | 95.8 | 182 | 324 | 618 | **155 / 205 W** — GPU starved by the CPU |
| Eager, no DSpark, wall | **15.9** | — | — | 125 | 249 | 142 / 152 W |
| Reference: graphs, 2 slots, 1M (E8) | 207–239 | 300 | 301 | 277 | — | 233–250 W at C1 |
| Reference: graphs, no DSpark, 2 slots (E8) | 89 | 161 | — | — | — | 216–225 W |

With DSpark, eager lost 4.4× at C1 and 2× at C16 despite 51–60% acceptance. Without drafts C1 took 63 vs 11.2 ms/step, including the loss of compilation. At C16 the graphed K5 run accepted 990 of 1,610 drafted tok/s (~4 tokens/step including the target). Acceptance by position: 0.85 / 0.71 / 0.58 / 0.48 / 0.40.

**E10 projection, not a V4.1 measurement:** a 15–20 ms hybrid step and ~4 accepted tokens per verification suggested >50 C1 tok/s. The [September DSpark trial](#e23-dspark-missed-the-solo-target-september-2223) fell short.

### T2.4: 1M shared across 16 slots

| V4-Flash profile (all TP2, DSpark K5, fp8 KV, graphs) | KV pool | 1M fits? | C1 wall | C4 wall | C16 wall | 1M prefill |
|---|---:|---|---:|---:|---:|---:|
| Shipped: 1M, 2 slots, util 0.96, capture 16 | ≈1M tokens (5.7 GiB) | 1 request | 207–239 | 301 | — | 972,187 tok / 512 s = 1,898 tok/s |
| 262K, 16 slots, util 0.96, capture 96 | 690,615 | no (262K ceiling) | 217 | 558 | **1,258** | n/a |
| **1M, 16 slots, util 0.9651, capture 96** | **1,184,027** | **yes, 1.18×** | 209 | 535 | **1,086** (summed 1,444; run spread 947–1,452) | **972,187 tok / 504 s = 1,927 tok/s**, 300 W, 1.84–1.88 GHz, 88 °C |
| 1M, 16 slots + DSpark draft forward CUDA graph | 1,184,027 | yes | 224 (60 % acc.) | 492 | 1,216 | — |

Raising utilization to 0.9651 covered the 0.38 GiB graph pool. The alternatives (983,040 ceiling or 8 slots) went untested. Sixteen 60K contexts fit; sixteen 200K requests queue or preempt. Batched tokens stayed at 2,048, long-prefill threshold at 1,792. The draft graph captured only `(5,)`: C1 normalized step time was 18.0 vs 17.8 ms (60 vs 54% acceptance). C4/C16 fell back to eager drafts.

## E16 — GLM-5.3-Flash at 32 slots (2026-09-21)

[E16](../evidence/e16-glm-32slots/) doubled slots to 32 (capture 192). Five runs after two warmups, 512 output tokens.

| Concurrency | Summed tok/s | **Wall tok/s** | TTFT (s) | DFlash accept | Engine log |
|---|---|---|---|---|---|
| 1 | 133.3 | 130.1 | 0.100 | 41.6 % | 1 running, KV 4.6–5.3 % |
| 16 | 622.2 | **571.9** | 0.610 | 37.0 % | 16 running, KV 74–83 % |
| 32 | 1,161.5 (summed rates, not throughput) | **578.9** | 0.875 | 37.3 % | **19–21 running, 9–13 waiting, KV 95–100 %** |

The reported 16.19 GiB (2,833,485 tokens) counted only attention. With `--mamba-cache-mode align`, each sequence also pinned ~0.8 GiB (4.9%), limiting active slots to ~20. C32 raised TTFT 44% with little wall gain. GLM kept 16 slots; its validator capped utilization at 0.950 and slots at 32. Both cards held 300–304 W, 1.82–1.85 GHz and 86–87 °C at C16/C32.

### T2.9 — 325 W vs 300 W under load, GLM (2026-09-21, owner ran with sudo)

[GLM sweep](../evidence/t29-glm-325w/), 325 W first on cool cards. The temperatures reflect run order, not just the cap.

| Row | 325 W | 300 W | Δ | Busy W (both cards) | SM clock | Max temp | Fan max | Cap-flag samples | Thermal-flag samples |
|---|---|---|---|---|---|---|---|---|---|
| C16 decode, wall tok/s | **642.4** | 588.7 | **+9.1 %** | 647 / 600 | 2,062–2,070 / 1,860–1,875 MHz | 76 / 86 °C † | 44 / 58 % | ~100 % / ~100 % | 0 / 0 |
| 32K prefill, tok/s | **4,428.5** | 4,214.9 | **+5.1 %** | 644 / 600 | 2,002–2,010 / 1,867–1,905 MHz | 83 / 88 °C † | 53 / 67 % | ~100 % / ~100 % | 0 / 0 |
| tok/s per W, decode | 0.993 | 0.981 | +1 % | | | | | | |
| tok/s per W, prefill | 6.88 | 7.02 | −2 % | | | | | | |

† [Sustained GLM at 325 W](../evidence/t29-glm-325w-sustained/) over 15 C16 runs (~3.5 min): 607 wall tok/s, 1,957–1,972 MHz (−5% vs cold), fans 73/64%, max 89 °C (~3 °C below T.Limit), zero thermal flags. This informed the historical [power service](../systemd/gpu-power-limit.service), not today's 300 W setting.

### T2.9: V4-Flash, 16 slots

**[First sweep](../evidence/t29-dsv4-325w/), unreliable medians:** three runs per cap on an eight-minute-old server. One run stalled in each 325 W phase.

| Cap | Prefill 32K per run (tok/s) | median | C16 decode wall per run | median | Busy W | SM MHz | Thermal flags |
|---|---|---|---|---|---|---|---|
| 325 W | 7,544 / **3,623** / 8,582 | 7,544 | 1,242 / 1,279 / **647** | 1,242 | 621–650 | 2,242–2,280 (decode), 2,051–2,055 (prefill) | 0 |
| 300 W | 7,817 / 7,905 / 8,068 | 7,905 | 1,188 / 1,188 / 1,165 | 1,188 | 600 | 2,062–2,096 / 1,905–1,920 | 0 |

**[Reverse-order rerun](../evidence/t29-dsv4-325w-rerun/):** five runs per cap. Prefill excludes prefix hits (TTFT < 1 s) from reused seeds. Seeds now vary by invocation. The summarizer records `tps_per_run` and flags runs below 70% of best.

| | 300 W | 325 W | Δ |
|---|---|---|---|
| C16 decode wall tok/s, 5 runs | 1,213 (1,088–1,338) | 1,206 (1,092–1,302) | **0 %** |
| 32K prefill tok/s, clean runs | 8,256 (n=3: 8,244–8,281) | 8,360 (n=2: 8,343–8,376) | +1.3 % (noise) |
| SM clock, decode | 2,182–2,190 MHz | 2,175–2,205 MHz | same |
| Busy W / max °C / max fan | 600 / 71 / 38 % | 650 / 86 / 57 % | +50 W, +15 °C |
| Thermal-throttle samples | 0 | 0 | |

V4-Flash C16 efficiency fell from 2.02 to 1.85 tok/s/W (−8%) without a throughput gain. This supersedes the first sweep's apparent +8% decode and +6% prefill based on best runs.

## E26 Part B: concurrency after the bug C patch (September 23)

[E26](../evidence/e26-concurrency/) added batch 3 to captures 1/2/4, avoiding padding. At 325 W, three runs followed one warmup: 256 tokens, distinct prompts, seed 4242. The C4 consistency check passed five times (gibberish 0.02). D counts deferred experts. B2/B3 measured busy DRAM samples above 30 GB/s.

| Cell | `KT_CPUINFER` | D | C | summed tok/s | **wall tok/s** | per stream | TTFT s | DRAM GB/s busy median (p10–p90) | vs default |
|---|---|---|---|---|---|---|---|---|---|
| B1 | 16 | 4 | 1 | 39.07 | **33.94** | 39.1 | 1.03 | — | = R3b 39.2 |
| B1 | 16 | 4 | 2 | 45.60 | **40.82** | 22.8 | 1.26 | — | = R3b 44.9 |
| B1 | 16 | 4 | **3** | **49.00** | **44.97** | 16.3 | 1.47 | — | **+28 % vs 38.3** (bs=3 captured, no padding) |
| B1 | 16 | 4 | 4 | 51.34 | **47.53** | 12.8 | 1.68 | — | = R3b 50.8 |
| B5 | 16 | 4 | 4 (1,024 tok, 2 runs) | 51.43 | **50.31** | 12.9 | 1.80 | — | per-row cost flat with output length |
| B2 | 14 | 4 | 1 | 38.64 | **33.20** | 38.6 | 1.12 | 98 (77–108) | −2 % (plateau) |
| B2 | 14 | 4 | 4 | 49.43 | **45.31** | 12.4 | 1.89 | 106 (95–110) | −5 % |
| B2 | 12 | 4 | 1 | 38.31 | **32.14** | 38.3 | 1.30 | 93.5 (47–102) | −5 % |
| B2 | 12 | 4 | 4 | 45.91 | **41.92** | 11.5 | 2.17 | 99 (78–107) | −12 % |
| B3 | 16 | **0** | 1 | 31.52 | **27.97** | 31.5 | 1.07 | **64.5** (58–88) | −18 % (deferral is worth +21 % wall at C1) |
| B3 | 16 | **0** | 4 | 45.67 | **42.55** | 11.4 | 1.74 | 96 (59–120) | −10 % (deferral is worth +12 % wall at C4) |

B4 (200 tokens) took 30.0/50.5/71.0/85.5 ms per step for 1–4 rows and 0.46/0.79/1.12/1.36 CPU-seconds. **Busy threads were misleading:** all 15.6–15.8 included workers spinning up to 50 ms between jobs.

**Inference from B4′:** the socket-wide counter includes DMA and Engram page cache. Each second averaged 12–33 steps. Estimated traffic (±15%) was 2.5–2.9 GB/step at C1 vs ~9 GB at C4, consistent with little reuse (~2.75/176 CPU experts per layer). D4 overlapped reads with GPU work. At 98/125 GB/s the implied duty was ≥78%. The model estimated 8 ms + 17.7 ms/row and a best case of ~50 C1 tok/s at 2.5 GB/step.

Same-prompt C2/C3/C4 minimum prefixes: 603/310/155 characters (C4 below R3's 225, no [bug C](#bug-c) signature). D0 NLL 1.48644 vs E21's 1.48741 (Δ −0.00097, z +0.27, mean absolute Δlogp 0.123) includes E22 streamed prefill. The batch-1 graph did not change.

## E28: GPU experts vs KV capacity (September 23)

[E28](../evidence/t36g-placement/) kept E26 B1's protocol but shrank KV from 1,933,056 to 147,456 tokens (3.33 → 0.60 GB/rank for 4 × 32K), raised the static fraction to 0.96 and placed IDs 0…N−1 on GPU. Both new placements passed C4 consistency (310-character minimum). Decode cells show summed / wall tok/s.

| GPU/CPU | C1 (TTFT) | C3 | C4 | Per stream C1/C3/C4 | DRAM C1/C4 GB/s | 32K tok/s (TTFT) |
|---|---|---|---|---|---|---|
| 208/176 | 39.07 / 33.94 (1.03 s) | 49.00 / 44.97 | 51.34 / 47.53 | 39.1/16.3/12.8 | 98/106 (B2, 14 threads) | 870 (36.7 s) |
| 222/162 | 40.53 / 35.39 (0.95 s) | — | 54.08 / 50.12 | 40.5/—/13.5 | 93.5/108 | 873 (36.7 s) |
| 226/158 | 41.23 / 36.08 (0.91 s) | 53.04 / 48.72 | 56.18 / 51.91 | 41.2/17.7/14.0 | 90/108 | 845 (38.1 s) |

| GPU | Weights GB/rank | Free before capture, GB | Free after 32K, GB | Min free 4 × 30K, MiB (wall) | ΔNLL vs E22 (z; >0.5 nat worse/better) |
|---|---|---|---|---|---|
| 208 | 82.97 | 6.2 | 3.3/3.2 | — | [baseline 1.48613](../evidence/e22-layerwise-prefill/nll-stream.json) |
| 222 | 87.73 | 5.28 | 2.8/2.5 | 2,937/2,878 (170 s) | [+0.0055](../evidence/t36g-placement/nll-g1-222-d4.json) (−1.47; 160/140) |
| 226 | 89.01 | 4.00 | 1.6/1.5 | 779/1,226 (146 s) | +0.0018 (−0.48; 143/148) |

- **Speed:** 222 gained 4.3% C1 wall (+4% projected) and 5.4% C4. Moving 18 experts (−10.2% CPU bytes) gained 6.3/8.3/9.2% at C1/C3/C4. The 4K probe saw 869 vs 862 tok/s. The 32K drop was one two-run cell. Four 30K TTFTs: 39/70/100/128 s.
- **Fit:** moving from 208 to 226 added 6.04 GB/rank (~0.34 GB for one extra GPU expert in all 40 layers). GPU0 rose from [93,668 MiB after capture](../evidence/t36g-placement/vram-g2-226-after-capture.txt) to [97,108 MiB at peak](../evidence/t36g-placement/stress-g2-226-c4-30k.json). TP1 warned at 0.97 GiB free. Four experts beyond 222 added 1.28 GB of weights but 2,158 MiB peak on GPU0. The 228 estimate (~0.1 GB left) and 8192-chunk shortfall (~2.2 GB extra at 208) were projections for this layout.
- **Quality:** only 226 met the 0.002 gate. Both swaps shifted log probabilities both ways (~0.128 mean absolute change, 4,795 tokens). Recomputing 222 against E22 gives z **−1.47**, not +1.5. The file's +0.0103 (z −2.59) uses E21, conflating placement with streamed prefill.

The [E27 boot 12 soak](../evidence/bios-trials/2026-09-23-boot12-slot3-2nd-cold-boot/soak/) qualified 226/158 and captures 1/2/3/4 at D4, slot 3 BIOS, 300 W. Over 141,312 tokens: C1/C2/C3/C4 summed 42.02 / 50–52 / 55.6–56.0 / 58.1–59.0, unchanged NLL, zero NaNs. It did not test D5.

## E29: 230 GPU experts with 2048 chunks, rejected (September 24)

[E29](../evidence/t36g2-placement-r2/) used the E27/E28 D4 controls, slot 3 BIOS, no drafts, 300 W, 12 runs, 512 output tokens, distinct prompts, seed 4242. A 340 GB download to another drive ran throughout (~0.6% C1 cost).

| Chunk / GPU / fraction | Used after capture, MiB | Free 4 × 30K, MiB | C1 summed / wall / TTFT | C3 | C4 | 16K tok/s / TTFT | 32K | ΔNLL vs E22 (z; worse/better) |
|---|---|---|---|---|---|---|---|---|
| 4096 / 226 / 0.96 (control) | 93,646 / 93,703 | 1,349 / 1,290 (~0.5 GB variation vs E28) | 41.76 / 39.83 / 0.617 s | 56.00 / 54.38 | 58.09 / 55.79 | 860 / 18.6 s | 845 / 38.1 s | +0.00182 (−0.48; 143/148), identical to E28 |
| 2048 / 226 / 0.96 (A) | 93,646 / 93,703 | 2,923 / 2,462 | 42.10 / **40.16** / 0.609 | — | — | **513.9 / 31.2 s (−40 %)** | 518.3 / 61.8 s (−39 %) | +0.00033 (z −0.09; 121/149); repeat on same server bit-identical |
| 2048 / 230 / **0.975** (B; 0.96 refused, "minimum viable 0.9633") | 95,106 / 95,165 | 1,253 / 1,068 | **42.84 / 40.81 / 0.599 (+2.5 % wall vs control, +1.6 % vs A)** | 57.56 / 55.94 (+2.9 %) | 60.00 / 57.64 (+3.3 %) | — | — | **server killed: CUDA OOM** on the logprob request (1.06 GB fp32 logits transient), fresh or after stress |
| 2048 / 230 / 0.975 + `SGLANG_LOGPROB_CHUNK_SIZE=512` (D) | 95,106 / 95,165 | 1,025 / 838 | (as B) | | | 530.9 / 30.2 s | — | **+0.00877 (z −2.23; 141/125) — FAILS the 0.002 gate** |
| 4096 / 226 / 0.96 + `SGLANG_LOGPROB_CHUNK_SIZE=512` (G) | 93,646 / 93,703 | — | — | | | — | — | +0.00182 — **Δ 0.0 vs the default on every token** |

The smaller chunk freed 1.6/1.2 GB at 226 but cost 39–40% prefill. **Estimated break-even:** saving ~0.4 ms/output would repay 12.6 s extra TTFT at 16K after ~31K outputs, or 1.5 s at 2K after ~3.8K. Peak GPU: 167/179 W, 74/71 °C vs 141–146 W, 69 °C. No other faults, EDAC 0/0.

**OOM correction:** `return_logprob` killed the server, not just the request (2048 × 129,280 FP32 logits plus a bf16 copy). Only the 512 logprob chunk was adopted: ~0.8 GB saved, 25.3 vs 28.9 s fresh NLL, 1.48795 unchanged at 226/4096. The [230 run](../evidence/t36g2-placement-r2/nll-d-2048-230-lp512-after-stress.json) still failed quality. Counts above are worse/better, not better/worse.

## T3.19a — where the decode step goes: per-layer timeline inside the graph (2026-09-24)

[Timeline](../evidence/t319/a/README.md) on `e66d44fb`, 226/158, D4, no drafts, BIOS slot 3. `KT_TIMELINE=1` recorded six external CUDA events per MoE layer against the unsampled replay period. Off was byte-identical.

| rank 0 bucket (median) | bs 1 ms | share | bs 4 ms | share |
|---|---:|---:|---:|---:|
| export (D2H + kt submit) | 2.482 | 10.5 % | 2.890 | 4.2 % |
| gpu_experts (resident GEMM) | 2.517 | 10.7 % | 5.111 | 7.4 % |
| cpu_wait (exposed kt wait) | 7.879 | 33.4 % | 48.588 | 70.8 % |
| h2d + combine | 0.459 | 2.0 % | 0.494 | 0.7 % |
| engram_break (2 gaps) | 1.822 | 7.7 % | 2.915 | 4.2 % |
| other_gpu (attention, dense, all-reduce, lm head) | 8.073 | 34.2 % | 8.336 | 12.1 % |
| between_replays | 0.269 | 1.1 % | 0.209 | 0.3 % |
| **step (replay period)** | **23.589** | | **68.659** | |
| buckets / period | | 98.9 % | | 99.7 % |
| bench-decode wall tok/s, same serve | 39.15 (TTFT 0.622) | | 55.56 = 13.9/stream | |

Gate with timeline on: C1 41.37 median / 39.15 wall vs pin 41.92 / 39.86 (≥ 39.0 pass), C4 13.9/stream (≥ 13.6 pass), NLL 0/4795 tokens moved, consistency PASS 519/519, 0 NaN/Xid, EDAC 0/0. Instrumentation cost ≈ 1.8 % C1 wall. Rank 1: `other_gpu` 18.9 of 23.3 ms at bs 1 = all-reduce wait for rank 0. Python launch is not exposed (host 10.1 ms ahead of the GPU at bs 1, 41 ms at bs 4).

## E30 / T3.18: GPU reads from pinned RAM, rejected (September 24)

[B2](../evidence/t318-b2-prototype/README.md) pinned the last S CPU experts per layer for SM120 CUTLASS MXFP4 over UVA. A side stream ran alongside KT. The one-token gate returned larger batches to KT. Same 226/158, D4, chunk 4096, 300 W, no drafts. Six 512-token runs, distinct prompts, seed 4242, offsets 6/0 at C1/C4.

| Config | C1 summed / **wall** / TTFT | C4 summed / wall / TTFT | union GPU busy per step (GPU-only trace) | B2 GEMM time per step | pinned RAM per rank / avail after load | verify-batch-consistency |
|---|---|---|---|---|---|---|
| [B2 off, T3.16 control](../evidence/t316-review-intake/c1-off6-t316c.json) | 41.92 / **39.86** / 0.609 s | E27/E28/E29 reference 56.2–59.0 summed (E29 control 58.09 / 55.79) | 15.4 ms (E26 A3) | — | — / — | PASS |
| S = 40, main stream, no token gate | 33.12 / **28.54** / **2.525 s** | — | — | — | 14.8 GiB / 62 GiB | PASS |
| S = 40, side stream + gate | **42.71 / 40.71 / 0.617 (+2.1 % wall)** | 57.22 / 55.02 / 1.50 (within the reference band; B2 off at bs=4 by the gate) | 17.3 ms | 4.9 ms | 14.8 GiB / 62 GiB | PASS |
| S = 60, side stream + gate | 40.65 / **38.73** / 0.639 (**−2.8 %**) | — | 19.8 ms | 7.3 ms | 21.0 GiB / 31 GiB | PASS |

**The projected 71–78 tok/s did not materialize.** The graph matched VRAM bitwise even under 130 GB/s host reads. PCIe managed 39–41 GiB/s per x16 link (memcpy 51–53), costing 0.09 ms + 0.21 ms/hit vs KT's 0.146 ms/hit. D4 already hid much of the CPU work. Without the gate, even 13 prompt tokens touched most of S=40. All servers ran without NaN, Xid or traceback, EDAC 0/0, peak 148–171 W. B2 stayed off in `7e41317e`.

<a id="context-tests"></a>

## October context tests

[E33](../evidence/e33-context-ladder/README.md) started October 7 at 226/158, chunk 4096, D4, no drafts, fraction 0.96, pool = slots × context + 16K, BIOS slot 3, 325 W. Each launch stopped on first failure: graph capture, near-full stress, needles, NLL vs T3.16c, health, then prefill and C1 (6 × 512). The needle prompts were shorter than the stress prompts. These are **historical limits**, not [today's](#qualified-contexts).

### E33–E34b: bounding indexer memory

Successful runs through October 8 at 226/158: 6/6 needles, no changes in 4,795 scored tokens, no health faults. TTFT in seconds, C1 summed / wall tok/s. 32K reuses E28/E29 and T3.19b.

| Stage, context × slots | Stress tokens and TTFT | Needles: tokens and TTFT | Min free MiB | C1 (TTFT) | 16K/32K tok/s |
|---|---|---|---|---|---|
| 32K × 4 | 4 × 30K | T3.19b | 779–1,349 / 1,226–1,290 | 42.04 / 40.15 (0.594) | 860 / 845 |
| E33 64K × 1 | 61,927 in 84.33 | 55,206 in 57.05 | 807/732 | 42.25 / 40.35 (0.592) | — |
| [E34a](../evidence/e34-indexer-memory/a/README.md) 64K × 4 | 4 × 62K in 90.7/153/215/276 | 55.2K in 54.5 | 641/582 | 42.20 / 40.26 (0.592) | — |
| E34a soak | 4 × 62K in 76/144/212/278 | 55,206 in 57.5 | 737/650 | 41.89 / 39.94 | 841.8 (18.98 s) / — |
| [E34b](../evidence/e34-indexer-memory/b/README.md) 64K × 4 | 4 × 62K | 6/6 | 1,537/1,478 | 42.14 / 40.20 | 1,048 / 1,042 (30.7 s) |
| E34b 128K × 1 | 125,773 in 154 | 110,666 in 110 | 1,335/1,260 | 42.00 / 40.07 | — |
| [E34b-ii](../evidence/e34-indexer-memory/b-ii/README.md) 64K × 4 | 4 × 62K | 6/6 | 1,541/1,484 | 42.17 / 40.23 | 1,040 / 1,040 idle |
| E34b-ii 262K × 1 | 253,490 in 285.9 | 221,756 in 218 | 1,807/1,734 | 42.27 / 40.34 | 974 / 946 |
| [512K × 1](../evidence/e34-indexer-memory/b-ii/512k/README.md) **capped** at 0.96 | 502,649 in 561 | 425.6K | 783/708 | — / 39.99 | — |
| 512K × 1 at 0.962 | 522,237 in 596 | 443,617 | 713/638 | 42.05 / 40.10 | 943 / 943 |

| Stage | Failure or limit | What changed |
|---|---|---|
| E33 | 128K × 1 OOM near 65K: 1,024 MiB requested, GPU1 had 1,004. 64K × 4 near 60K: 960 requested, 903/842 free. No Xid. | `F.pad` copied dense FP32 scores, 4096 × prefix × 4 bytes (1/2/4/16 GiB at 64K/128K/262K/1M). No larger E33 run. E34c's alternative of moving ~12 experts for 262K (−4% C1, −7% C4) was a projection. |
| E34a `1953a92e` | 128K × 1 OOM near 110K: 448 MiB mask, 196 free, 1.75 GiB logits. | Reduced score budget from 1 GiB to 256 MiB. |
| E34b `c639cbee` | 262K × 1 OOM near 184K: `torch.cat` duplicated a 720 MiB candidate mask, 643/248 free. | Tiled query rows at ≤256 MiB, bit-exact (GPU 5/5, faulty mask slicing failed 3/5). Prefill rose 24% despite a predicted ≤5% cost. Fewer allocator retries were suspected, not traced. |
| E34b-ii `d6811728` | 512K × 1 at 0.96 had 1 GB for KV (1,630 B/token plus 0.23 GB SWA). Pool 505,856, HTTP 400 above 505,850 input. | One boolean per 8-token block, expanded per tile (GPU 6/6, shifted block failed 2/6). Fraction 0.962 allowed 540,672 pooled tokens. |

**Memory:** at pools 81,920/147,456/278,528, E33 had 4.58/4.48/4.15 GB free on pool allocation. After capture: 32K × 4 4.24/4.18 GB, 64K × 1 4.19/4.11, 128K × 1 4.05/3.97, 64K × 4 3.48/3.42. E33 64K peaked at 97,080/97,155 MiB. E34a used the same capture budgets, peaking at 97,246/97,305 and 97,150/97,237 in soak.

[E33 allocation retries](../evidence/e33-context-ladder/128k/launch-container.txt) requested 576, 704, 768, 832, 896, 960 and 1,024 MiB. The earlier 604 to 1,074 figures were decimal MB, not MiB.

Between E33's 128K and 64K × 4 launches GPU0 showed a phantom 100% / P0 with no model loaded. It cleared without intervention (0%, 15.8 W after teardown, no Xid).

**E34a soak:** 8 blocks × 12 runs × 512, distinct prompts. C2/C3/C4 summed and wall: 50.47–52.10 / 47.92–49.72, 55.80–56.06 / 54.30–54.48, 57.84–58.96 / 55.53–57.40. C4 consistency 310/519, stress 295 s, NaN probe clean, EDAC 0/0.

**Timing correction:** E33's 734–968 tok/s came from end-to-end TTFT, not per-chunk timing. E34b measured 929–963 at 40–184K prefix. E34b-ii saw 953–962 at 30–253K and 42.4 decode tok/s at 253K. Only longer runs showed a slope: 988 at 150–200K, 935 at 400–450K, 896 past 500K (876 overall). At 64K × 4, 965/946 just after stress recovered to 1,040/1,040 after two idle minutes.

### E34d: larger prefill chunks

[8192 at 226/158](../evidence/e34-indexer-memory/d/README.md) captured with 3.25/3.19 GB free but failed its first 16K prefill. FlashInfer's fused MoE needed 980 MiB with 535/476 free and 913 fragmented. Enabling `expandable_segments` **before** capture broke custom all-reduce IPC.

| October 8, 64K × 4 | Free after capture, GB | 16K / 32K tok/s | C1 summed / wall | Result |
|---|---|---|---|---|
| [8192, 219/165](../evidence/e34-indexer-memory/d-ii/README.md) `d6811728` | 5.56/5.51 | 1,438 / 1,526 (11.2/21.0 s, +38/+47%) | 41.39 / 39.45 (−1.9%) | C4 56.32/54.16. Stress 4 × 62K in 175.5 s, 2,339/1,302 MiB free, 6/6 needles, health clean. |
| [16384](../evidence/e34-indexer-memory/d-iv/README.md), 219/165 or 212/172 | — | OOM at 16K | — | 1.86 GiB workspace plus ~6 GB temporary allocations vs ~3.2 GB total at 8192. |
| 16384, 205/179 | 9.95/9.89 | 1,838 / 1,701 (16K 8.7 s, +22/+11%) | 39.56 / 37.66 (−4.4%) | Not adopted. 12288 at 212 was only projected (<1 GB margin). |

**Why 8192 passed later:** on one short text, 219/165 at 8192 failed (ΔNLL +0.00674, z −1.89) vs +0.00134 (−0.35) at 4096. Even the first 4,096 tokens differed (+0.0080, reported z +2.22). E22e had scored only 4096. [E34d-iii](../evidence/e34-indexer-memory/d-iii/README.md) found a repeatable change at 4,736 rows: +0.0067/−0.0029/+0.0053 across three texts, pooled +0.003 ± 0.0017. The [larger T3.28 test](#quality-checks) supported 8192.

### T3.29 and E34: one slot through 1M

October 8–9, 219/165, chunk 8192, fraction 0.96 (0.962 at 512K/1M). These passes each retrieved 6/6 needles, changed none of 65,653 scored tokens and had no hardware faults. TTFT in seconds, C1 summed / wall. T3.29 did not repeat 128K. At 262K, capture headroom rose from 3.76 to 5.87 GB despite the larger chunk.

| Build | Stress tokens, TTFT | Needles, TTFT | Min free MiB | 16K / 32K tok/s | C1 tok/s |
|---|---|---|---|---|---|
| [T3.29](../evidence/t329/README.md) `bc73ef8d`, 262K | 253,242 in 193 | 221,756 in 133 | 1,669/1,596 | 1,400 / 1,493 | 41.48 / 39.53 |
| Same, 512K | 508,445 in 369.5 | 443,617 in 267 | 1,091/1,016 | 1,650 / 1,669 | 41.63 / 39.66 |
| [E34e-i](../evidence/e34-indexer-memory/e-i/README.md) `b6dc5173`, 512K | 508,445 in 332.5 | 443,617 in 238 | 1,091/1,018 | 1,627 / 1,660 | 41.48 / 39.57 (0.618 s) |
| [E34d-v-ii](../evidence/e34-indexer-memory/d-v-ii/README.md) `1eeb48cd`, 1M | 1,019,251 in 803 (1,269 tok/s) | 887,387 in 550 | 547/574 | 1,659 / 1,657 | 41.31 / 39.41 |

**The early 1M estimate was too pessimistic.** At 226/158, extrapolating 3.5–4 KB/token suggested a 2.3 GB deficit. At 219/165, 512K had 5.32 GB free after capture and a plateau at 251–440K. [E34e-ii snapshots](../evidence/e34-indexer-memory/e-ii/README.md) showed most growth was cached at first prefill, not live bytes per token.

| Rank 0, MiB | Idle | 127,822 (95 s) | 255,456 (165 s) | 382,855 (241 s) | 494,910 (317 s) |
|---|---:|---:|---:|---:|---:|
| Reserved | 92,746 | 95,342 | 95,496 | 95,516 | 95,516 |
| Allocated | 90,558 | 90,575 | 90,607 | 90,838 | 90,764 |
| Last-chunk mask | — | 16.8 | 45.8 | 274.9 | 200.0 |

Inactive blocks grew from 2.1 to 4.7–4.9 GiB (largest 980 MiB). `nvidia-smi` rose 93,916 → 96,684 MiB, 1.17 GiB above reserved. Only the mask grew by >4 MiB with prefix. The revised 1M deficit estimate was 0.5–1.0 GB.

E34e-i replaced the mask with ≤2,048 int32 block IDs per row (8 KiB, −1 padding). For 6,606/3,090 last-chunk rows, the mask fell to 51.6/24.1 MiB and allocated memory to 88.51/88.48 GiB (−205/−166 MiB). Reserved stayed similar (93.39 vs 93.28 GiB, different prompt histories). GPU tests 7/7; a clamp race failed 3/7. The 512K peak barely changed. Avoiding a projected 1 GiB mask plus a 1 GiB copy still left ~0.1 GB short at 1M.

**1M failures before the pass**, pool 1,064,960. The [first](../evidence/t329/1m-1slot/manifest.json), [workspace](../evidence/e34-indexer-memory/d-v-i/1m/manifest.json) and [final](../evidence/e34-indexer-memory/d-v-ii/1m/manifest.json) manifests show 325 W, not the 300 W in their summaries.

| Attempt | Where it ran out of memory | Change tested next |
|---|---|---|
| [Packed IDs](../evidence/t329/1m-1slot/README.md) | Target 1,046,528; 4.19/4.11 GB free after capture, 383/306 MiB at 257K. At chunk 37 (~306K, 1,600–1,694 tok/s), no contiguous 980 MiB workspace. 499 MiB free, 91.56 GiB allocated, 1.87 GiB reserved unused, 48 MiB graphs. | Allocate one 979.6 MiB workspace per rank before capture (8192 rows, top 6, FlashInfer 0.6.18). GPU 4/4 bit-exact. |
| [E34d-v-i](../evidence/e34-indexer-memory/d-v-i/README.md) `2323052b` | At ~680K (1,500 → 1,150 tok/s), 332 MiB int64 indices for key gather (512 B/token for 64 B of keys), 301 MiB free, 1.20 GiB reserved unused. | Page view plus one index per slot, 544 → 16 B/slot. GPU 3/3. |
| E34d-v-ii, gather fixed | ~298K: 640 MiB FP32 `pre_hc_head.float()` | Cast bf16 on load in `hc_combine`. GPU 1/1. |
| Plus cast fix | Stress passed (TTFT 961 s), needles failed at ~860K. | In-place E8M0 shift and narrowing copy removed 2 × 234 MiB/layer. CPU matched all 65,536 patterns. |

**64K × 4 controls:** workspace → final on 4 × 62K stress, min free 1,119/1,062 → 1,791/1,746 MiB despite ~4.61/4.55 GB at capture on both. C1 41.50/39.59 → 41.61/39.69, final C4 56.20/54.03. Prefill 1,512/1,580 → 1,887/1,901 tok/s (8.5/16.8 s, 16K range 1,878–1,888). Both passed needles and exact NLL. The speedup was not profiled.

### How 262K × 4 became the October default

At 219/165, fraction 0.96, pool 1,064,960, three builds **failed stress on the first request** at chunk 8192:

- T3.29: 3.88 GB free after capture vs ~4.2 GB transient. At ~190K the 980 MiB workspace failed with three requests queued.
- E34d-v-i: the resident workspace left 2.92/2.86 GB. Chunk one retried 320/400/640 MiB then failed on 234 MiB in `kt_prefill.load` (818 MiB reserved unused).
- [E34d-v-a](../evidence/e34-indexer-memory/d-v-a/README.md): chunk three failed on 320 MiB in `mhc_post`, despite 1.05 GiB reserved unused. `empty_cache()` freed nothing. Chunk 4096 passed; T3.31 restored 8192 with `SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE=1`.

Each pass below finished 4 × ~253K and retrieved 6/6 at 221,756 tokens. Times in seconds. Decode summed / wall, prefill 16K / 32K tok/s.

| Build, chunk | Free after capture, GB | Stress wall (TTFT) | Sampled min free MiB | Needle TTFT | C1, C4 | Prefill |
|---|---|---|---|---|---|---|
| E34d-v-b `1eeb48cd`, 4096 | 3.65/3.59 | 1,082 (289/810/1,064/550) | 877/738 | 216 | 41.44/39.55, 56.23/54.07 | 975 / 975 |
| [T3.31](../evidence/e34-indexer-memory/d-v-a/262k-4slot-idea8/) `30e8c412`, 8192 | 2.92/2.86 | 678 (346/506/184/660) | 553/552 | 123 | 41.31/39.42, 56.25/54.07 | 1,532 / 1,541 |
| [T3.29 repeat](../evidence/t329/262k-4slot-682fc6a0/README.md) `682fc6a0`, 8192 | 3.29/3.22 | 349.9 (342/180/264/100) | 731/662 | 54.1 | 57.86/56.07, 123.06/118.05 | 3,191 / 3,115 (TTFT 5.01/10.27) |

- **Actual headroom was smaller.** T3.31 had 114 mapping retries at 16–20 MiB free. The repeat had none but 130 late Triton loads (vs 82), 116 reporting 0.11/0.18 GiB free. The 5.01/4.93 → 5.38/5.30 GB readings were **pool end**, before capture. The repeat used 94,118/94,187 MiB at capture.
- **Quality:** pooled ΔNLL −0.00114 ± 0.00097 at 4096, 0/65,653 moved with T3.31. The repeat matched the T3.8b placement delta against pre-map T3.28 (−0.00033 ± 0.00101, z +0.33, 1,921 worse/1,944 better). C4 prefix 224, two benign sealed-buffer messages, no Xid/EDAC errors.
- **Prefill was not matched:** T3.31 had 12% Engram residency vs 26% for 1,887/1,901 at 64K. The repeat and its 64K control (2,934/3,532) were single cold passes.

[T3.31 64K control](../evidence/t331/64k4-lever-soak/README.md), October 9: after capture 4.61 GB. Stress 188.5 s, min free 2,179/2,122 MiB. Needles 6/6 at 55,206, exact NLL. C1 41.57/39.66, C4 56.43/54.27. Eight clean blocks, summed C1–C4 41.61, 49.0–51.0, 53.9–54.3, 56.2–57.6. Seed 777 gave 1,947–1,987 tok/s per chunk (off: 1,939–2,020); 1277 gave 1,620–1,713. No retries.

**[T3.37 / T3.46 correction](../evidence/t337/README.md), October 11:** the earlier 17% gap (262K × 4: 1,519–1,638) did not persist after workspace reuse. Fresh 32K runs on `05f9e88b` gave 3,481/3,293 vs 3,496/3,290 tok/s for 278,528 vs 1,064,960 pooled tokens. Rank-0 traces agreed within 0.2%. After [filling the pool in 268 s](../evidence/t337/262k4-filled/stress-kv.json) the same prompt reached 4,507/4,147 (4,055 after flush).

The separate [262K × 4 smoke](../evidence/t337/262k4-smoke/stress-kv.json) passed 12 gates, stress 241 s with 665/596 MiB free, no mapping retries. Over 141,312 tokens in eight clean blocks the summed medians were C1 56.8, C2 70.4/95.7, C3 88.7/94.4, C4 110.1/109.8/95.8. Spread depended on prompt mix with the hot-expert map (positional spread <3%).

## October prefill and routing experiments

### T3.20 / E36: fetch Engram rows before use

[October 9](../evidence/t320-engram-prefetch/README.md), 64K × 4, KT timeline on. Pool, sync and round 1 ran once each on `ff516964`. Cold Engram residency ~1.5% except sync (~5%); its lower prefill is unexplained. Rates below: decode summed / wall, prefill cold / warm (cold TTFT in seconds).

| Fetch | Engram break ms, batch 1 / 4 | Step ms, batch 1 | C1 | C4 | 16K | 32K |
|---|---|---|---|---|---|---|
| E18 pool | 2.200 / 3.191 | 24.16 | 40.72 / 38.87 | 55.66 / 53.55 | 1,592 / 1,485 (10.1) | 1,596 / 1,566 (20.0) |
| Sync | 1.800 / 2.911 | 23.81 | 41.15 / 39.27 | 55.87 / 53.74 | 1,323 / 1,453 (12.1) | 1,514 / 1,501 (21.1) |
| Ahead 1 | 1.663 / 2.149 | 23.74 | 41.47 / 39.55 | 55.90 / 53.77 | 1,844 / 1,875 (8.7) | 1,915 / 1,942 (16.7) |
| [Ahead 2](../evidence/t320-engram-prefetch/ahead-r2b/) `ad973440` | 1.249 / 1.521 | 23.46 | 41.94 / 39.96 | 56.66 / 54.46 | 1,811 / 1,870 (8.9) | 1,910 / 1,929 (16.8) |

Round 1 hid the layer 14 read under layers 2–13. Layer 1 + 14 gaps in ms: pool 1.28 + 0.94, sync 1.13 + 0.66, ahead 1.24 + 0.45. Round 2 queued both after hashing on one worker (0.37 + joins 0.47 + 0.41). It missed the decode targets: break −43% vs −50%, wall +2.8% vs +3%. Two workers (`88b2f081`) gave similar decode but 1,770/1,773 cold prefill.

Round 1 → 2: first 16K of launch 614 → 1,250, steady chunks 1,947–2,026 → 1,969–2,144 tok/s. Exact NLL, 6/6 at 55,206 in 27.4 s, same-prompt prefix 290 → 310. Separate 4 × 62K [stress](../evidence/t320-engram-prefetch/ahead-r2-stress/): 167 → 165.2 s, min free 2,203/2,144 → 2,161/2,122 MiB, prefix 225, clean. Round 2 used 92,778/92,835 MiB after capture, 8,192 hits/table, no misses or drops.

### October 10: 64K × 4 comparisons

Each row passed 4 × 62K stress, retrieval (6/6), consistency and health. All scored 65,653 tokens. The runner and 14-worker tests matched T3.28 exactly. Remapping changed kernel rounding (ΔNLL −0.00033 ± 0.00101, z +0.33). Later rows matched the map. Rates follow the previous table.

| Test | 16K | 32K | C1 | C4 | Stress seconds | Min free MiB |
|---|---|---|---|---|---|---|
| [T3.39 runner per count](../evidence/t339/qual-99128a7e/) `99128a7e`, 16 workers | 2,040/2,171 (7.87) | 2,272/2,353 (14.09) | 42.41/40.43 | 55.75/53.63 | 124.0 | 2,149/2,022 |
| [14 workers, withdrawn](../evidence/t339/cpuinfer14-soak/) | 1,523/1,934 | 1,960/2,047 | 42.87/40.68 | 56.14/53.78 | 148.4 | 2,173/2,046 |
| [T3.8b el8 map](../evidence/t38b/README.md) `c777da2d` | 2,013/2,173 | 2,270/2,330 | 57.97/56.2 | 123.91/118.8 | 109 | 2,189/2,062 |
| [T3.20c](../evidence/t320-engram-prefetch/chunk-ahead/README.md) `9d481b0b` off | 2,040/2,180 (7.87) | 2,259/2,347 (14.16) | 56.84/55.12 | 123.04/118.04 | 117.6 | 2,171/2,044 |
| Next chunk on | 2,195/2,345 (7.32) | 2,499/2,612 (12.81) | 57.89/56.08 | 122.46/117.57 | 103.6 | 2,171/2,042 |
| [T3.39 shared arenas](../evidence/t339/window2/qual/) `124ca1de` | 2,934/3,264 (5.48) | 3,532/3,508 (9.06) | 57.61/55.79 | 121.03/116.18 | 80.5 | 2,533/2,468 |

With shared arenas, warm 16K/32K TTFT was 4.90/9.14 s.

**T3.20c:** both launches started at 0.01% residency. One worker fetched the next 8192 tokens' rows for both tables. All 4,096 lookups and all 24 non-first chunks hit per table/rank. Layer 1 + 14 waits (ms): rank 0 2.46 + 0.02 → 1.76 + 1.27, rank 1 4.72 + 3.17 → 1.82 + 1.14. Warm TTFT 16K/32K: 7.34/13.66 → 6.82/12.31 s. At 55,206 tokens, TTFT fell 20.8 → 19.1 s, then to 13.0 with arenas.

### T3.39: removing the prefill stall

[T3.39](../evidence/t339/README.md) traced 16K launches on `ad973440`. The original [E22](../evidence/e22-layerwise-prefill/) export used 16 threads at 51.8 GB/s, 6.5 GiB pinned staging and a double buffer. At 208/176, chunk 8192 took 135–145 ms/layer (5.4–5.8 s/chunk, 16K TTFT 11.6 s). By `ad973440` the export used 5.8 GB pinned at 219/165.

| First profile, 16 / 14 workers | 16 | 14 |
|---|---|---|
| First 16K, cold pages | 642 | 600 |
| Unprofiled tok/s (median) | 1,577 + 1,741 (1,659) | 1,787 + 1,842 (1,815, +9.4%) |
| Profiled tok/s (TTFT) | 1,637 (9.78 s) | 1,866 (8.58 s) |
| Rank 0 busy / gaps ≥1 ms | 5,043 / 4,618 ms | 5,073 / 3,394 ms |
| Layer median (77 samples) / gap time without launch-thread `cpu_op` | 90.2 / 2,137 ms total | 90.3 / 1,782 ms total |
| Engram chunk starts | 400 + 1,459 ms | 342 + 319 ms |

**Correction:** the ~35 ms in-loop gap was FlashInfer, not KT export. Alternating 165 and 219 experts forced workspace sizing on every call. [One runner per count](../evidence/t339/window1b/) cut its scheduler samples from 88% to zero with identical outputs. With 16 workers: first 16K 675 tok/s, then 2,024/2,093 (seed 1277, median 2,059, TTFT 7.89/7.64 vs 10.13/9.18 s); 32K 2,192 (seed 2277, 14.59 s). C1 42.67/40.68, C4 56.97/54.77, 6/6 at 50,543 (`--context 60000`). This diagnostic skipped stress, NLL and consistency. The separate qualification above reversed the 14-worker gain at equal 0.01% residency.

The [repeat trace](../evidence/t339/reprofile-99128a7e/) then found **KT export** limited layers to 65 ms: 29.2 ms H2D (1.64 GB at 57 GB/s), 26.8 kernels, ~9 waiting. First run 649 at 3% residency (seed 777), then 2,062/2,093 (1277, 7.74/7.64 s), profiled 2,131 (1777, 7.51 s). Of 7,482 ms: 2,309 H2D, 2,235 kernels, 1,549 NCCL waiting for rank 1 and 1,321 gaps (654 Engram, 552 in-loop, 106 first export). Engram accounted for ~2.2 s including rank skew (~300 ms, layer 14 443–474 ms). Projected gains: +10% without exports, +40% with side-stream copies, +55% with another 1.5–1.6 GiB/rank that would not fit 262K × 4.

**Measured with arenas:** patch 0003 (`314749b5`) shared rank 0's memfd (3.40 GiB/layer, 136 GiB). Both ranks registered it once and copied their own slices on a side stream, removing exports and rank barriers. [Attempt 3](../evidence/t339/window2/qual/attempt3-a8537fe7/README.md) lost speed (2,136 tok/s, 80–95 ms/layer): 165 copies of 36-byte scale rows at 0.7 GB/s took 44 of 71 ms. Copying whole blocks and slicing on GPU took 1.1 ms. Final: one 1.50 GiB staging set, 1.55 GB copied/layer, 39–46 ms/layer (1.55–1.86 s/chunk), 16K +34/+39%, 32K +41/+34% cold/warm. VRAM after capture in MiB: per-count runner 92,778/92,837, remap and both chunk-ahead runs 92,778/92,909, arenas 92,396/92,463.

### T3.8: which experts to keep on GPU

[Routing counts](../evidence/t38/README.md) used `99128a7e` with recorder fix `755fe3f0` (first dumps all zero). Not a speed test: C1 40.55/35.37, C4 55.24/51.14, random 16K 1,977 cold. CPU share varied from 21 to 59% by layer vs 43% uniform. Typically 20–32 experts took half the routes (range 10–68), 112–149 took 90%, busiest 17–30× mean. An in-sample top 219 left 1–4% on CPU; fitting 6K decode tokens left 37.5% on held-out decode and 41% on text prefill.

| CPU route share | Positional IDs 0–218 | [el8 prediction](../evidence/t38/round2/analysis/counts-and-maps.json) | Measured el8 |
|---|---|---|---|
| HumanEval / distinct decode | 42.4 / 42.8% | 15.3 / 14.5% | 15.1 / 14.7% |
| Their prompts / NLL corpus | 43.8 / 43.4 / 43.6% | 12.2 / 14.3 / 15.1% | 12.0 / 14.2 / 15.0% |
| Random words | 46.4% | 23.4% | 23.2% |

T3.8b permuted experts at load without changing routing. CPU reads fell from ~2.5 to 0.9 experts/layer. C1/C2/C4 KT CPU-seconds per step fell 0.428/0.725/1.246 → 0.313/0.429/0.697. Same-session positional C1/C4 summed 42.15/56.72 vs mapped 57.97/123.91. On 40 HumanEval tasks at C4, median per stream rose 11.3 → 24.2 tok/s, wall fell 159 → 83 s.

**[E32 reference](../evidence/e32-humaneval/README.md):** greedy HumanEval 161/164 at C1 (0.9817), missing 132/140/145. The [manifest](../evidence/e32-humaneval/manifest.json) places it on 262K × 4, chunk 4096, not the Engram round 2 server. Median 42.23 tok/s, 166 tokens, TTFT 1.049 s (max 2.01), all 164 stopped, wall 962 s. The external mlx-stream 3.0 bpw result was 158/164 (0.9634); E32 passed three of those six misses and the other 158.

**[T3.8b soak](../evidence/t38b/soak-default/README.md)** (`c777da2d`, two launches, ~35 min). [Recorded routes](../evidence/t38b/analysis/routes-soak.txt) covered ~73K decode tokens plus 13K earlier, below the 100K per phase needed to refit.

| Workload | Passes | Median tok/s per stream | CPU routes, decode / prefill |
|---|---|---|---|
| HumanEval C4, thinking off | 159/164; same three misses as E32 plus near ties 50/103 (103 shared 546/590 characters) | 25.9, wall 334 s | 15.0 / 11.8% |
| HumanEval C4 / C1, thinking on | 32/32 and 6/6 | 32.6 / 55.8 | — |
| Reasoning C4, 8 hard prompts, up to 7,297 tokens / 22,820 reasoning characters | 6/6 known answers | 39.2, aggregate 96.6 | 10.7 / 13.0% |
| Reasoning C1, 13 experts took half the routes; best 219 in sample covered 98.9% | 4/4 | 56.7 | 9.6 / 12.5% |

Distinct C1/C4 summed 56.09/123.05, 16K 2,053/2,067. Start → end: C1 55.83 → 53.45, C4 123.05 → 116.99. NLL matched qualification (z +0.33), same-prompt and verify passed, needles 6/6. Stress 4 × 62K took 122.3 s, min free 2,003/1,918 MiB. VRAM 92,888/92,975 MiB, health 0, EDAC unchanged.

### T3.21 and T3.27: where dense FP8 matters

**[Prefill](../evidence/t321/README.md), `ad973440`:** L2-cold on GPU 1, seven shapes at M=8192. E20 Triton took 14.32 ms total (230–291 TFLOPS), exact cuTile `(1,32,32)` 37.82 (97–111). Different arithmetic: CUTLASS SM120 / cuTile `(1,128,128)` 7.75/10.98 ms, per-tensor `torch._scaled_mm` 7.07. Same order at M=4096/16384.

At 16K (1,822 tok/s, TTFT 8.785 s), rank 0 spent 3,485 ms idle, 2,341 on H2D (131.6 GB at 57 GB/s), 1,120 on all-reduce, 515 on MoE, **351 on dense FP8 (4%)**, 339 on elementwise (240 swapping w13), 262 on attention/indexer. Both ranks took 90.3 ms/layer (p10–90 86.9–97.0, ~52 GPU), 7,122 ms overall. Doubling dense speed would add only ~2% to prefill.

**[Decode](../evidence/t327/window1/README.md), `124ca1de`:** rank 0 with `KT_TIMELINE=1` after remapping, October 10. Compared with T3.19a, batch 1/4 CPU wait fell from 7.88/48.6 ms and step time from 23.59/68.7 ms.

| Batch | Step ms | Export | GPU experts | CPU wait | H2D + combine | Engram breaks | Other GPU | Between replays | Rank 1 waiting on rank 0 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 17.26 | 2.51 | 2.83 | 2.19 | 0.47 | 0.77 | 8.13 | 0.08 | 13.4/17.2 ms |
| 4 | 33.3 | 2.86 | 6.38 | 13.1 | 0.50 | 1.48 | 8.41 | 0.43 | 25.0/32.9 ms |

At batch 1 the buckets covered 99.5%. Other GPU included **3.4–3.6 ms dense FP8 (20%)** (161 Hopper calls × 13.0 µs + 42 × 36.2 µs), attention/indexer 1.34, all-reduce 0.69, elementwise 1.62. Instrumented C1 55.65/53.96, C4 115.63/111.07 (~3% slower). VRAM 92,396/92,467 MiB, health 0; two `/stop_profile` HTTP 500s after automatic stops.

Both targets exceeded 10% of step time. E20 had already tried 480 configs × 14 sizes × 7 shapes (0 numeric rejects, winners 428–748 of 1,470 GB/s). FlashInfer tuned 3 tactics each for GEMM1/2 and 6 for sparse MLA at launch. No repeat sweep for a 2% plus spread threshold. **T3.41 projection:** M ≤ 4 GEMV at 2 instead of 3.5 ms could add at most ~9% C1.

<a id="quality-checks"></a>

## October quality checks

### T3.28: why 219/165 and chunk 8192 passed

[Six launches on `d6811728`, October 8](../evidence/t328/README.md). The 4,795-token fixture matched `nll-t316c.json` exactly at 226/4096, but its standard error (~0.0035) exceeded the +0.002 limit. [Eight texts](../scripts/fixtures/nll-corpus/) from the README, docs, BIOS guide and two scripts gave 65,653 tokens, baseline mean NLL 1.57616. [Scorer](../scripts/nll-score.py): `--corpus … --compare-dir <baseline>`. ΔNLL is new minus baseline in nats/token; z uses log probability, hence the opposite sign.

| New vs baseline | Pooled ΔNLL ± iid SE (z) | SE by text (z) | Changed | Per-text range | Worse / better by >0.5 |
|---|---|---|---|---|---|
| 219/8192 vs 226/4096 | **+0.00075 ± 0.00098 (−0.77)** | 0.00165 (−0.45) | 65,226 | −0.0069 … +0.0067 | 1,891 / 1,846 |
| CPU D=4 vs streamed D=4 | −0.00025 ± 0.00104 (+0.24) | 0.00132 (+0.19) | 65,228 | −0.0114 … +0.0104 | 2,051 / 2,015 |
| [CPU D=0 vs CPU D=4](../evidence/t328/cpu-prefill-d0-219-8192/pooled.json) | −0.00066 ± 0.00103 (+0.64) | 0.00225 (+0.29) | 65,217 | −0.0116 … +0.0074 | 1,947 / 1,971 |

**The point estimate passed, not the entire confidence interval.** Texts varied more than iid noise predicted (Σz² ≈ 19 on 8). Clustering by text gave a 95% upper bound of +0.004 for the new configuration (~4× the corpus needed to tighten it) and +0.005 for D=4 over D=0. Repeating the baseline, launching the candidate without overrides and switching streamed D=4 to D=0 each moved 0/65,653 tokens. Streamed chunks bypass deferral; only `KT_GPU_PREFILL_MIN_TOKENS=0` tested it here.

The [plain launch](../evidence/t328/default-219-8192/) reached 1,504 tok/s at 16K (10.7 s, previously 1,040), C1 41.34/39.39 (previous wall 39.8–40.2), needles 6/6 at 55,206 (34.7 s), health 0, EDAC 0/0. C4 and stress came from E34d-ii.

### What a passing NLL test left out

- **Quality vs identity (T3.43b):** placement, chunk, prefill cutoff or tiles can change rounding. October quality used [T3.28 before remapping](../evidence/t328/default-219-8192/corpus/) with ΔNLL ≤ +0.002 and |z| ≤ 2. Same-shape release tests required `tokens_changed == 0` unless `NLL_REQUIRE_IDENTICAL=0`. The el8 map moved 65,226 tokens at Δ −0.00033 vs T3.28. With fused finalize, T3.29, T3.35 and [T3.43b](../evidence/t343b/64k4/corpus/) matched across 64K × 4 and 262K × 4. With it off, [both T3.15c launches](../evidence/t315c/README.md) and the [October 11 default](../evidence/t315c/default-flip/README.md) matched each other. Use the generated table's baseline for December.
- **Greedy drift (T3.15b–d/E38):** [near ties](../evidence/t315b/README.md) changed with fused MoE reduction order and indexer top-k order past 512 tokens. Patches 0053/0054 set `SGLANG_FLASHINFER_MOE_FUSED_FINALIZE=0` and `SGLANG_DSV41_SORT_DECODE_TOPK=1` without moving C1, C4 or prefill. [Repeat tests](../scripts/greedy-drift.py) matched tokens at temperature zero. Past ~14K tokens top-k ties could still change logprobs in one run of three.
- **Rejected drafts (T3.9h-b/E43):** teacher forcing never rejects one. For DSpark and NGRAM, `spec-consistency.py --flush-cache` compared greedy decode to its own teacher-forced scores. Speculation off showed ≤1 flip above 0.5 nats per prompt. [NGRAM failed](../evidence/t39hb/README.md) with a token at −20.5 nats.

### E35: decoder SWA bounded replay, rejected (October 9)

[Four launches](../evidence/e35-bounded-replay/README.md), `bc73ef8d`, 219/165, chunk 8192, 64K × 4. A set `--cuda-graph-backend-prefill=disabled` (already off). B added `--enable-decoder-swa-bounded-replay` and needed a temporary E22 patch after the first crash. Exclude B's cached 8,785 tok/s at 16K; the median uses two fresh runs.

| | A (= default) | B (decoder replay) | Δ |
|---|---|---|---|
| prefill 16K cold / warm, tok/s (TTFT) | 1,514.5 / 1,650.3 (10.6 s) | **2,106.3 / 1,990.6 (7.6 s)** | +39 % / +21 % |
| prefill 32K cold / warm, tok/s (TTFT) | 1,620.3 / 1,665.6 (19.8 s) | **2,175.4 / 2,155.6 (14.7 s)** | +34 % / +29 % |
| C1 median / wall tok/s | 41.35 / 39.46 | 41.46 / 39.55 | 0 |
| C4 median / wall tok/s | 56.13 / 53.94 | 56.15 / 54.04 | 0 |
| needles 64K (55,206 tok), TTFT | 6/6, 30.8 s | 6/6, 22.6 s | −27 % |
| 4 × 62K stress min free GPU0 / GPU1 | Not run. E34a's 641/582 MiB used 226/4096. | 941 / 880 MiB, 129.7 s | — |
| corpus NLL (prompt logprobs) | 0 moved vs T3.28 | `ValueError` stopped the server | — |
| teacher-forced Δ NLL vs A, fresh prompts (158 positions, 8 texts) | — | **+1.1286 (se 0.356); greedy differs 34 / 158; code texts +2.3…+2.8** | STOP |
| teacher-forced Δ NLL vs A, extends (2,400 positions) | — | **+0.0553 (se 0.008)**; 1–8-token extends +0.289, 9–32 +0.087, 33–128 +0.049, 129–256 +0.020 | STOP |

`/generate` scored the next token at matched positions. Fresh: flush cache before each 256–4,096-token prefix. Extends: prefill 1,024 then score 300 consecutive positions, cycling 1–256 tokens per extend. Use the observed SEs above, not the ±0.005 design estimate for 2,558 positions.

The fresh means repeated exactly but layers 21–39 saw only the last 128 rows, truncating attention. **E35-ii projection:** a 2,560-row tail could preserve the receptive field and half the first-turn gain, none for shorter extends.

### T3.41: FP8 GEMV and thread placement (October 12)

[Two launches](../evidence/t341/README.md), `d00e8e30` (0060), 219/165 el8, chunk 8192, 262K × 4. `SGLANG_DSV41_FP8_GEMV=1` replaced E20 tiles with FMA row dots for seven block-32 W8A8 shapes at M ≤ 4. In-graph, L2-cold on GPU 1, 23/28 cells saved 3–51% per call (1.1–1.45 TB/s vs ~780 GB/s). At M=1, 16384×1280 / 25600×6144 / 4096×1280 took 26.9 → 14.5 / 201.5 → 99.5 / 6.7 → 4.8 µs. **Served:** C1 +1–2%, C4 flat. GEMV stayed off.

| Median tok/s | GEMV on | Off | Off, other threads pinned to CPUs 16–31 |
|---|---|---|---|
| C1 summed | 60.70, 58.54 | 59.48 | 60.38 (60.19–60.54) |
| C2 / C3 summed | 86.79 / 100.56, 99.06 | — | — |
| C4 summed | 108.24, 107.77 (one run 123.6) | 106.04, 123.55, 123.63, 122.54 | 125.05, 125.29 |
| C4 wall | 103.74, 103.34 | 101.67, 118.46, 118.52, 117.55 | 119.87, 120.09 |
| Fresh 16K | — | 3,789 / 3,859 | 3,711 / 3,812 (within drift) |

[Thread collisions](../evidence/t341/serve-stock/NOTES.md) explained the two C4 speeds. Putting TP0/TP1 on CPUs 5/2 among KT's 0–15 forced 33.80 summed, 33.22 wall. T3.52 separated the workers. The first 16K A/B reused seeds (4,620 tok/s cache hit, invalid).

Prefill NLL moved 0/65,653 but never ran GEMV. Decode agreement with GEMV: 1/1/0.964/0.974, flips >0.5 nats 0/0/1/2. Spec-off reference: 1/1/0.953/0.974 and 0/0/1/1.

<a id="bug-c"></a>

## Erratum (2026-09-23): every V4.1-hybrid C3 and C4 decode figure from E19 to E23 R0 is an artifact of kt-kernel bug C

**Discard the old C3/C4 rates and outputs.** The [batch-4 graph](TROUBLESHOOTING.md#c4-decode-drops-from--148-to--50-toks-after-the-bug-c-patch--and-four-identical-greedy-prompts-in-one-batch-return-four-different-answers-on-the-old-build) reused a pinned buffer freed by prefill. Only one row got correct CPU results. Rows 1–3 got stale bytes, so four identical greedy prompts produced four answers, one unrelated. C3 padded to four rows. C1/C2, prefill, TTFT, single-stream NLL and needles stand.

**[Corrected measurements](../evidence/e23-spec-decode/r3/decode-patched-c1234.json):** patched `dsv41-kt:recipe`, D=4, no drafts, 325 W, 256 tokens, distinct prompts, 3 runs after 1 warmup.

| C | Median summed tok/s | Wall | Per stream | TTFT s | Previous summed | Note |
|---|---|---|---|---|---|---|
| 1 | **39.2** | 34.0 | 39.2 | 1.03 | 38.5–38.7 | unchanged |
| 2 | **44.9** | 40.6 | 22.5 | 1.27 | 45.4–47.8 | unaffected |
| 3 | **38.3** | 35.8 | 12.8 | 1.49 | invalid: ~112 | four rows for three tokens |
| 4 | **50.8** | 47.0 | 12.7 | 1.69 | invalid: 145–148 | [same prompt](../evidence/e23-spec-decode/r3/decode-patched-c4-sameprompt.json) 56.2/49.6 (+11% summed) |

Step time fit ~8 + 17.7 ms × rows, with little CPU weight reuse. C4 gained ~30% summed at one third the per-stream speed. This invalidates E19's inference about memory bandwidth, the four-agent router advice and the third-GPU estimate based on C4 ≈ 4 × C1. Releases added a [same-prompt check](../scripts/verify-batch-consistency.py).

## E19–E21 — DeepSeek-V4.1-Flash on 2 GPUs: the sglang-kt hybrid (32K context, 2026-09-22)

The [first launches](../evidence/t36d-first-serve/) used `serve-hybrid.sh`, 208 GPU / 176 CPU MXFP4 experts per layer, 16 CPU cores on rank 0, NVMe Engram and 300 W. Distinct prompts, 3 × 256 tokens unless noted. All passed `verify.py` at 16K and retrieved 3/3 needles at 13,463 tokens.

| Median summed tok/s | [E19 attempt 6](../evidence/e19-dsv41-first-serve/) | [E20 tuned FP8](../evidence/e20-dense-fp8-gemm/) | [E21 D=4](../evidence/e21-kt-fixed-floor/) |
|---|---|---|---|
| C1 (step) | 13.98 (~71 ms) | 31.60 (~32 ms) | 38.53 (~26 ms) |
| C2 (per stream) | 28.0 (14) | ~38 (19) | 45.44 (22.7) |
| C3 **invalid** | 64.0 (64 tokens) | — | 111.71 (soak, 37.2/stream) |
| C4 **invalid** | 86.7 | ~120 | 146.96 (soak 146.86) |
| Needle TTFT | 57 s | 74 s | 57.9 s |
| Teacher-forced NLL | — | 1.48741 (D=0) | Δ −0.0061, z +1.44 |

- E19 16K prefill: 215.6 tok/s, TTFT 75 s (~2.5 min projected at 32K). C1 and the invalid C4 run drew 144/159 and 172/189 W at 69/67 and 73/72 °C. E21 also stayed below cap.
- The H100 Triton `fp8_gemm` settings cost 57% of a step. Tuning for SM120 raised C1 2.3×. Deferring up to four low-ranked CPU expert results by one layer added 22%. Unpatched D=5/6 hit sampler NaNs at batch 4; D=6 also cost +0.23 nats/token. See T3.15 for patched D=5 and [October checks](#quality-checks) for scoring limits.
- E14 targets: 130 C1 and 3,800 prefill tok/s. The 50–78 C1 estimate assumed bandwidth alone. Measurements also showed 40 CPU waits, 2.4–3 ms/step in Engram graph breaks and 1,880% vs 120% CPU use across ranks.

### E22: streamed prefill (September 22)

[E22](../evidence/e22-layerwise-prefill/) sent each layer's CPU weights through shared pinned memory to 2.27 GiB staging per GPU. At `KT_GPU_PREFILL_MIN_TOKENS=1024` and above, FlashInfer fused MoE ran with MXFP8 activations. Streaming took 4.7–5.1 s per 4096 tokens or 5.4–5.8 s per 8192.

| Warm prefill tok/s | CPU path | Chunk 4096 | Chunk 8192 |
|---|---|---|---|
| 16K prompt | 216 | 837 (TTFT 19.1 s) | **1,375** (TTFT 11.6 s; first post-launch run 547) |
| 32K prompt | ≈ 210 | 811 (TTFT 38.4 s) | **1,404** (TTFT 22.8 s) |
| verify 16K (needles 3/3) | pass | pass, TTFT 35.5 s | pass, TTFT 9.8 s |
| [ΔNLL vs D=0](../evidence/e22-layerwise-prefill/nll-stream.json) | — | −0.0013, z +0.35, mean absolute logprob change 0.125 | same kernel; not re-scored |
| free VRAM after a 32K prefill | — | ≈ 3.7 GiB | ≈ 1.2 GiB |

`MEM_FRACTION_STATIC` could not free ~6 GB for a 16,384-token chunk from a ~3.4 GB KV pool. The E22c assertion stopped one decode check. Its four sequences contained 664 actual tokens despite padding to 256 each, so they used CPU D=4. E24's finite probe found no NaN in 20 repeats. A [separate same-prompt run](../evidence/e22-layerwise-prefill/decode-streamer-on.json) (3 × 256) measured C1 38.41, C2 47.81, **C4 invalid: 144.97** summed.

### E23: DSpark missed the solo target (September 22–23)

[T3.9](../evidence/e23-spec-decode/), 325 W, E22 chunk 8192, D=4, distinct prompts, 512 outputs, 3 runs after 1 warmup. **Neither draft depth reached 39.6 C1 wall tok/s (+10%).** K=2 matched the control; K=5 lost 16%. No draft quality test or per-token CPU wait measurement followed.

| Wall tok/s (per stream) | C1 | C3 | C4 | Acceptance C1/C3/C4; length |
|---|---|---|---|---|
| [R0 off](../evidence/e23-spec-decode/r0-baseline-d4-specoff.json) | 36.0 (38.7) | **invalid** 98.2 (37.2) | **invalid** 131.9 (37.0) | 1 token/step |
| [R1 K=2](../evidence/e23-spec-decode/r1/k2-d4.json) | 36.1 (38.9) | 41.9 (15.7) | **unverified** 48.3 (17.4) | 0.67/0.58/0.36; 1.8–2.15 of 3 |
| [K=5 patched rerun](../evidence/e23-spec-decode/r3/k5-d4-fix.json) | 30.1 (32.1) | 30.9 (12.9) | 30.0 (9.3) | 0.38/0.38/0.35; 2.5–2.9 of 6 |

- **No matched C3/C4 comparison:** R0 TTFT 1.02/1.45/1.63 s, all hit length, C4 summed 148.3 invalid. [Corrected C3/C4 wall 35.8/47.0](#bug-c) used **256** outputs. K=2 used permanent buffers at C1/C3 (3/9 rows) but temporary storage at C4 (12 rows, 59–70 summed). Treat 48.3 as an upper bound.
- **Crashes:** [K=5 C4](../evidence/e23-spec-decode/r1/k5-d4.txt) also [failed at D=0](../evidence/e23-spec-decode/r3/k5-d0-nofix-c4-segfault.txt) (CE4 write fault). R2 debug-sync probes, 96–128 tokens, summed 26.8/26.9/32.3 at C1–3. No other D=0 tests. [Graph fixes](../evidence/e23-spec-decode/crash/) covered stream overlap, freed page-split scratch and [KT buffer lifetime](../config/kt-kernel-patches/0001-experts-base-temp-buffer-lifetime.patch). K=2 and patched K=5 had zero faults over 3 × 3 runs each, K=5 zero Xid.
- **[Fit](../evidence/e23-spec-decode/fit/):** E22c had 7.1–7.4 GB free after capture but only 0.98 GiB on TP1 during prefill. The three MTP stages (~7.4 GiB estimated) fit at 3.85 GB/rank with 208 GPU experts. Static fraction 0.935 left 258–280K KV tokens and ~5.6 GB after capture.
- **Cost:** KT verified `batch × (K+1)` rows per layer. K=2 peaked at 129/148 W. K=5 median 101/123 W, max 112/131 W, GPU0 12% busy at 67 °C. E8's 51–63% acceptance used a different model on **two** cards.

## E26 Part A — single-user levers on the patched image (2026-09-23)

[E26](../evidence/e26-single-user/), patched 208/176, 32K, drafts off, 325 W. Each launch changed one setting. Distinct C1 prompts, seed 4242, 3 × 256 after 1 warmup. Then four warm 4,015-token prefills, seed 777.

| Cell | `KT_CPUINFER` | `KT_MAX_DEFERRED` | C1 summed tok/s | **C1 wall tok/s** | C1 TTFT s | 4K prefill tok/s | 4K TTFT s | vs default |
|---|---|---|---|---|---|---|---|---|
| A1 | 14 | 4 | 38.99 | **33.34** | 1.14 | 797 | 5.04 | −1 % (plateau) |
| A1 (default) | 16 | 4 | 38.97 | **33.79** | 1.03 | 862 | 4.65 | — |
| A1 | 24 | 4 | 33.62 | **29.85** | 0.99 | 785 | 5.12 | −12 % |
| A1 | 30 | 4 | 5.04 | **4.86** | 2.07 | 471 | 8.55 | **−86 %** (collapse) |
| A2 | 16 | 0 | 31.51 | **27.96** | 1.07 | 822 | 4.89 | −17 % (D=4 is worth +21 % wall) |

At 16 workers, D=4, the first two 4K prompts took 9.0 and 18.2 s. Warm 16K/32K reached 845/870 tok/s (18.9/36.7 s). VRAM per card: 91,354 MiB after capture, 94,468/94,596 of 97,887 after 32K. The pool held 1.93M tokens for 131K needed.

The eight-step GPU trace showed 15.4 busy ms/step: experts 3.95, dense FP8 3.49, NCCL 2.01, BF16 1.50, elementwise 1.48, indexer 1.29, Engram 0.014. The ten longest gaps (8.9–10.1 ms) preceded CPU result copies. Profiling inflated elapsed time 1.8× (6× with CPU). The unprofiled 29.6 ms suggests ~14–15 ms waiting. No run reached 37 C1 wall (+10%). Placement, D=5 and FCLK each projected +2–4%.

### T3.15/E24: D=5 stopped crashing but failed quality checks (September 23)

[One launch per D](../evidence/e24-nan/t315-d5/), 226/158, captures 1–4, no drafts, FCLK 2100 slot 3, 300 W, `KT_NAN_PROBE_MIN_TOKENS=1`. C1: 12 × 512 distinct, seed 4242, offset 6. A concurrent 340 GB download to the other NVMe coincided with a 0.6% C1 drop at D=4. C2–4 compare against E27 Boot 12 without the download, same offsets.

| D | C1 summed / wall (TTFT s) | C2 | C3 | C4 | ΔNLL vs E22 | Greedy C1 common characters; repeats |
|---|---|---|---|---|---|---|
| 0 | 33.58/32.04 (0.74) | — | — | — | — | 388; 363/323/323 |
| 4 | 41.76/39.83 (0.62) | 52.12/49.80 | 56.00/54.38 | 58.09/55.79 | +0.0018 (z −0.48) | 310–364; 362/225/225 |
| 5 | 43.76/41.69 (0.60) | 52.94/50.54 | 56.23/54.61 | 57.77/55.52 | **+0.00287** (z −0.74) | **9–39**; 9/33/9 |

D=5 gained 4.7% C1 wall (target +3–5%), then +1.5/+0.4/−0.5% at C2–4. [NLL](../evidence/e24-nan/t315-d5/nll.json) exceeded +0.002 (150 worse, 156 better by >0.5 nats), not statistically conclusive alone. Greedy repeats varied at every D, but D=5 also missed 40 common characters and C4 shared just 9. Flushing cache did not help; KT used one FIFO and ordered reductions. D=4 stayed. No NaNs or Xids, including 63K tokens at D=5 with the E21 trigger. Peaks 167/178 W, 71/69 °C.

## E12 kernel census: what the V4-Flash NVFP4 TP2 baseline actually runs

[Census script](../scripts/kernel-census.py) and [results](../evidence/e12-kernel-census-v4-flash-tp2.json): 20 DSpark verify steps per case, rank 0, sibling recipe's torch-profiler traces. Sums include stream overlap; union counts it once. No prefill or V4.1 traces here.

| Case | Summed ms/step | Union ms/step | MoE FP4 (CUTLASS SM120) | Dense FP8 | bf16 GEMM | Attention + indexer | Draft (DSpark) | Collective | Hyper-conn | Marlin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Short code C1 | 19.76 | 15.34 | 4.85 (24.5 %) | 5.34 (27.0 %) | 2.32 (11.8 %) | 2.17 (11.0 %) | 1.94 (9.8 %) | 0.62 | 0.80 | 0.24 |
| 48K-context code C1 | 21.27 | 16.84 | 5.01 (23.6 %) | 5.62 (26.4 %) | 2.32 | 3.22 (15.2 %) | 1.96 | 0.62 | 0.81 | 0.25 |
| Prose+code C2 | 28.34 | 24.02 | 8.88 (31.4 %) | 5.50 (19.4 %) | 1.87 | 2.23 | 2.60 | 4.50 (15.9 %) | 0.96 | 0.25 |

**Short C1:** vLLM used CUTLASS SM120 cooperative PtrArray grouped GEMM (128×64, NVFP4/UE4M3), not Marlin W4A16, for experts. Gate/up took 3.15 ms (43 × 73 µs), down 1.70 (43 × 40 µs). Dense FP8 took more time than experts. Marlin served one small projection.

Other kernels in ms/step: `_w8a8_triton_block_scaled_mm` 3.16 (236 launches), FP8 einsum 1.21, BF16 WMMA 0.77, sparse MLA 0.69 (1.52 at 48K), 8-bit group quantization 0.66, one-stage reduction 0.58 (4.4 at C2). At 40–63% acceptance, five drafts plus one yielded ~3–4 tokens per 15.3 ms: **3.8–5.1 ms/token** (calculator estimate 5). `nsys` could not attach; vLLM supported `--profiler-config` and `/start_profile`.

**E13 W4A4 microbenchmarks**, MXFP4/UE8M0, same kernel family:

- [TP2, 36 groups](../evidence/e13-stage1-decode-tp2-g36.json): gate/up 2304×5120 (225.6 MB/rank) 1,314–1,343 GB/s across both schedules; down 5120×1152 (112.8 MB/rank) 1,301–1,435 GB/s with ping-pong scheduling. Only gate/up exceeded the 128 MB L2.
- [TP1, 36 groups](../evidence/e13-stage1-decode-tp1-g36.json): gate/up 451 MB, 1,421–1,451 GB/s with ping-pong (97–99% of E2 copy ceiling).
- [TP2, 15 groups](../evidence/e13-stage1-decode-tp2-g15.json): gate/up 72.5 µs at M=1 vs vLLM's 73 µs (~98 MB or 15 distinct experts estimated). At M=4, 94 MB fit L2. **1,611 GB/s includes cache hits**, not just GDDR7 traffic.

## E9: DeepSeek-V4.1-Flash on 4 × RTX PRO 6000 (blocked on hardware)

**External reference only.** 0xSero reported C1 ~200–230, C8 ~700–750 and prefill ~7,000 tok/s, acceptance 79–88%. Four cards at 275 W, 128 GB DDR5, NVMe Engram + 64 GiB cache, SGLang `dev-dsv41`, TP4/EP4, DSpark 5. No local four-card DRAM vs NVMe test ran.
