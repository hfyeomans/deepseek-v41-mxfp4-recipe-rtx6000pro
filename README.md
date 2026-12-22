# DeepSeek-V4.1-Flash MXFP4 on RTX PRO 6000 Blackwell: feasibility, plan, and recipe

Repository: `github.com/hfyeomans/deepseek-v41-mxfp4-recipe-rtx6000pro` (private, created 2026-10-10). The checkpoint's routed experts are MXFP4 (UE8M0 block-32 scales, the upstream checkpoint as shipped; [PROVENANCE](PROVENANCE.md)), not NVIDIA's NVFP4 re-quantization, which is why the remote carries `mxfp4` while the original local checkout directory still says `fp4`.

A measured answer to "can two RTX PRO 6000 Blackwell 96 GB serve DeepSeek-V4.1-Flash at 262K context, and if not, what would?" — plus a phased plan to benchmark what does run, and the scripts to do it. Modeled on the [GLM-5.3 Flash dual-RTX-PRO-6000 recipe](https://github.com/samuelcardillo/glm-5.3-flash-2x-rtx-pro-6000-blackwell): pinned revisions, fail-closed preflight, reproducible tables, no host identifiers in public evidence.

**[Frozen TP2 recipe](evidence/e72/README.md#tp2-freeze):** `deepseek-ai/DeepSeek-V4.1-Flash-1214@8108c1f4…` with native MXFP4 experts. The default serves four 262K slots on GPUs 0 and 1. See the [qualified context settings](docs/BENCHMARKS.md#qualified-contexts), [checkpoint comparison](evidence/e52/README.md) and [1017 rollback](docs/CONFIG.md#using-a-cached-checkpoint).

**Use `qualified` (default) for shared work.** `bash scripts/serve-hybrid.sh --wait` opens shards in sequence, copies tensors in parallel and primes the server once. In [six packed Engram runs](evidence/e61/README.md#e61f-independent-coding-agents-at-262k--4), ordinary decode without drafts delivered the best sustained four-stream throughput and fastest 16K and 32K first tokens in both orders.

**For solo coding, try `PROFILE=adaptive`.** Adaptive DSpark completed 680 vs 521 correct programs/hour solo in that replay, but lost 8–29% of sustained four-stream throughput. See [which profile to use](docs/CONFIG.md#choose-a-tp2-profile), [how to switch](docs/CONFIG.md#preview-switch-and-verify) and [which settings to change](docs/CONFIG.md#settings-you-can-change).

**With three cards, use `scripts/serve-hybrid.sh tp3 --wait`** after the [one-time Hyperflare install](docs/CONFIG.md#install-a-local-tp3-export-once). All routed experts stay on the GPUs. The default TP3 build supports true greedy decoding. For sampled coding queues, [optional `TP3_MTP=adaptive`](docs/CONFIG.md#choose-a-tp3-build) finishes more programs per hour but delays first text. [Switch back to TP2](docs/CONFIG.md#switch-between-two-and-three-gpus) without changing the endpoint or model alias.

| Flash-1214 recipe | Wall tok/s, 1 / 2 / 4 clients | Fresh 16K / 32K input tok/s | First text, 16K / 32K |
|---|---:|---:|---:|
| [TP2, default](evidence/e72/README.md#tp2-freeze) | 58.59 / 83.34 / 117.17 | 4,489 / 4,602 | 3.57 / 6.96 s |
| [TP3](evidence/e71/README.md#throughput-includes-the-wait-for-first-text) | 154.83 / 256.44 / 387.23 | 23,977 / 25,211 | 0.67 / 1.27 s |

Both recipes served four concurrent requests with a 262K context limit. These are separate runs on this host at 300 W per GPU. The engine, expert placement and GPU count all change together.

**Why SGLang reports `quant=fp8`:** DeepSeek ships mixed precision. The routed experts use MXFP4 weights. Attention projections, shared experts and Engram tables use FP8. Token embeddings and router weights use BF16. The GPU expert kernel uses 4-bit weights and 8-bit activations (W4A8). The launcher uses the original weights without requantizing them.

## Verdict

**Two RTX PRO 6000 cannot hold DeepSeek-V4.1-Flash in VRAM — the shortfall is 112 GiB, not a flag. They can serve it as a three-tier model: VRAM + host DRAM/CPU + NVMe. The cost is decode speed, and building the engine is the work.**

| | GiB |
|---|---:|
| V4.1-Flash weights that must be GPU-resident in a stock engine (everything except the Engram tables; experts already 4-bit) | **286.4** |
| Usable VRAM on 2 × 95.6 GiB at 0.95 utilisation minus 4 GiB/GPU reserve | **173.6** |
| Margin with Engram tables in host DRAM (the best stock 2-GPU layout) | **−112.1** |
| KV cache for one 262,144-token sequence (CSA2, 890 B/token) | 0.22 |

The bytes are read from the shard headers of `deepseek-ai/DeepSeek-V4.1-Flash@dba1be0a…` ([`evidence/budget-upstream-bf16fp8.json`](evidence/budget-upstream-bf16fp8.json)); the placement math is [`scripts/feasibility-calc.py`](scripts/feasibility-calc.py). The routed experts are **already MXFP4** in the upstream checkpoint (268.9 GiB); NVIDIA's NVFP4 re-quantization is 15.8 GiB *larger*. The 262K context itself is trivial — the source document was right about that and wrong about the model size (its "~151 GB backbone" is DeepSeek-**V4**-Flash).

### Faster cold prompts on TP2

[Packed Engram](docs/CONFIG.md#packed-engram-on-flash-1214) puts each weight row and its scale on the same NVMe page. In [two repeat comparisons](evidence/e55/repeat/README.md), cold 32K code prompts reached the first token in **7.03 s instead of 7.64–7.96 s**. It costs 195.32 GiB of extra disk space and gave no consistent decode gain. The default reads the original checkpoint with no extra build.

### Adaptive workload-aware prefetch

**Tested and left out of the launcher.** When four agents were generating, [E55g](evidence/e55/adaptive/README.md) read the fifth prompt’s first chunk of Engram rows while it waited for a slot. With packed rows, this saved about 0.13 seconds to first token (1.34% and 1.30% in two comparisons). Both missed the 5% target.

Both the original reader and packed Engram still [fetch the next chunk](evidence/e54/README.md) while the model processes the current one. You don’t need to enable that separately.

### Adaptive expert placement

Both launch profiles keep expert placement fixed. The default uses 219 GPU and 165 CPU experts per layer. Adaptive DSpark uses 204 and 180 to fit the draft stages. [E58](evidence/e58/README.md#automatic-placement-won-at-four-streams-and-carried-over-to-one) separately exchanged frequently selected CPU experts for less-used GPU residents during sustained four-stream generation. The router still picked six experts per token per layer. Changing where they ran changed some answers.

**Experimental only.** Four streams produced 20–25% more correct HumanEval programs per hour, including rollback. Returning to one stream took three requests to restore the map. The CPU routing and post-code quality checks missed their targets.

Prefetch decides **when to read** a prompt's rows. Placement decides **where to compute** each expert. [E65](plan/EXPERIMENTS.md#one-policy-for-queued-reads-and-expert-swaps) will test whether coordinating those decisions helps when a fifth prompt arrives. See [how prefetch, placement and recovery deadlines interact](docs/ADAPTIVE.md) from one stream to four and back.

### The 2-GPU plan: three tiers

`scripts/feasibility-calc.py evidence/budget-upstream-bf16fp8.json --gpus 2,3,4 --layout hybrid-cpu`:

| Tier | What lives there | 2 GPUs | 3 GPUs (hybrid estimate) | 4 GPUs (future) |
|---|---|---:|---:|---:|
| **VRAM** | attention, shared expert, DSpark, embeddings (16.6 GiB) + as many routed experts as fit | 58% of experts (8,958) | 91% (13,916) | 100% |
| **DRAM (246.8 GiB), CPU compute** | routed experts that do not fit VRAM, computed on the 16 Zen 5 cores (KTransformers `MXFP4` method, AVX-512, no AMX needed) | 42% = **112.1 GiB** | 25.3 GiB | 0 |
| **NVMe** (Samsung 9100 PRO) + Linux page cache | Engram tables, 188.8 GiB FP8, 48 random 264 B lookups per token | 64 GiB budget | 64 GiB budget | or all in DRAM |
| Host needed / margin | | 200 / **+47 GiB** | 113 / +134 | 88 / +159 |
| DRAM read per decoded token | | 1.75 GiB | 0.40 GiB | 0 |
| **Decode ceiling**, CPU compute at 125 GB/s measured DRAM read / **B2 split** with PCIe streaming (E4b) | | **~50 / ~78 tok/s** | ~119 / ~155 | ~200 (GPU-bound) |
| Same at the 131 GB/s the BIOS slot-3 profile reaches (E27, FCLK 2100; calculator default since 2026-09-23) | | ~52 / ~79 tok/s | ~121 / ~156 | ~200 |
| Parallelism | | TP2 | TP2 + expert worker (SGLang) | TP4 |
| Power on the 1,500 W PSU | | fine | CPU PPT cap | **needs 2,000 W or 225 W/card** |

The two-card estimate budgets 64 GiB for cached Engram pages. Linux manages the actual size dynamically. The [separate application row cache](evidence/e55/README.md#the-8-gib-cache-slowed-fresh-prompts) is off. Full FP8 tables in DRAM would exceed the budget by 78 GiB. See [the placement math](docs/FEASIBILITY.md) for alternatives.

Measured so far on this host ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)): CPU DRAM read 125 GB/s (E1b; a two-CCD fabric limit, 30 % of the 409.6 theoretical — E25 measured it directly: 62–63 GB/s per CCD, 235 GB/s with both GPUs' DMA on top); GPU DMA reads of the same DRAM 114 GB/s over both x16 links and **additive** with the CPU's (E4/E4b, 234 GB/s together); GDDR7 ≈1,470 GB/s per card (E2); Engram-style random row gather 3.15 M whole rows/s from DRAM (Python-bound lower bound; re-measured 2026-10-11), 403K reads/s from the Samsung 9100 PRO, 347K from the Crucial T705 (E3); a native MXFP4×MXFP4 grouped GEMM for SM120 (`kernels/e13/`) that verifies and streams expert weights at 1,397 GB/s at decode shapes and reaches 1,060 TFLOPS dense at 300 W (E13).

### Paths, ranked

The two-card development history below predates 1214. On the [frozen 1214 default](evidence/e72/README.md#tp2-freeze), one request delivered **58.59 tok/s** and four together delivered **117.17 tok/s** including first-token latency. After stress, fresh 16K / 32K prompts reached **4,489 / 4,602 input tok/s** with **3.57 / 6.96 s** to first token.

| Path | Status | Expected result |
|---|---|---|
| **B. Three-tier hybrid on 2 GPUs** — port `deepseek_v41` into KTransformers' sglang-kt (validated for V4-Flash only), or run llama.cpp's `deepseek41` branch when CSA2 lands, or our own PCIe expert-streaming prototype | **serving** (E19–E34, `scripts/serve-hybrid.sh`: SGLang overlay + kt-kernel, ~~226 GPU / 158 CPU experts~~ 219 GPU / 165 CPU experts + prefill chunk 8192 since 2026-10-08 (T3.28), per-layer hot-expert map `config/expert-map-el8-mix-219.json` since 2026-10-10 (T3.8b), D=4 deferral, streamed prefill, spec off, ~~64K context × 4 slots since 2026-10-07~~ **262K context × 4 slots** since 2026-10-11 (T3.37 / T3.46), server host threads pinned to kt-kernel's SMT siblings (`HOST_THREAD_CPUS=auto`) since 2026-10-12 (T3.52 / E46: ends the C4 106 / 123 bimodality), FCLK 2100 BIOS profile) | measured: **C1 58.0 tok/s median / 56.2 wall, C4 123.9 aggregate / 118.8 wall (30 per stream) since 2026-10-10 (T3.8b: each layer's hot experts take the GPU slots via `KT_EXPERT_MAP`, the el8 mix map; CPU-tier route share 42 → 15 %)** — ~~C1 41.5 tok/s summed / 39.5 wall (226 / 158 read 42 / 40), C4 56 / 54 wall (13.5 per stream)~~ on checkpoint-order placement, prefill **2,195 / 2,499 tok/s at 16K / 32K cold since T3.20 (c), 2026-10-10** (16K TTFT 7.3 s; ~~1,887 / 1,901 since E34d-v (ii), 2026-10-09~~, 2,040 / 2,272 after T3.39 window 1b; 1,400–1,820 on the same default before the three transient removals; ≈ 1,040 at chunk 4096, ≈ 850 before the E34b indexer tiling), 6/6 needles at 222K, NLL bit-identical across configs ([BENCHMARKS](docs/BENCHMARKS.md) E33/E34); **512K × 1 slot passes every gate since the 2026-10-08 ladder rung and again on the 219 / 8192 default (T3.29)** (508K prompt, TTFT 369 s — 596 s at 226 / 4096; needles 6/6 at 444K, decode 41.6 tok/s; needs `MEM_FRACTION_STATIC=0.962`; ~~above 64K the launcher allows one slot only without `ALLOW_UNTESTED_FIT=1`~~ above 64K the launcher allows up to 4 slots through 262K only at 219 experts / chunk 8192 with the streamed-prefill lever (default on; chunk 4096 is refused — the E34d-v (b) datapoint below is historical), one slot above that — ~~262K × 4 OOMs~~ ~~**262K × 4 passes every gate at chunk 4096 since 2026-10-09 (E34d-v (b): 4 × 253K prompts, needles 6/6 at 222K, prefill 975 tok/s; OOMs at chunk 8192)**~~ **262K × 4 passes every gate at chunk 8192 since 2026-10-10 (T3.29 re-qualification on the current overlay, `evidence/t329/`; see BENCHMARKS)**; ~~ladder closed at 512K~~ **1M × 1 slot passes every gate since 2026-10-09 (E34d-v (ii): 1,019K-token prompt TTFT 803 s, needles 6/6 at 887K, decode 39.4 wall; `MEM_FRACTION_STATIC=0.962`)**) — ~~262K × 1 slot passes every gate since E34b-ii (253K prompt, TTFT 286 s, decode 42 tok/s at 253K context)~~ — the question in the first line is answered yes, single-slot; ~~128K × 1 slot passes every gate since E34b, 262K OOMs on the indexer's candidate mask (E34b-ii next)~~. Every C3/C4 figure before 2026-09-23 is an artifact (BENCHMARKS "Erratum"). Pre-build projection was 56–89 tok/s at batch 1 |
| **E. Three GPUs** | [Hyperflare TP3](evidence/e71/README.md), 300 W/card. All routed experts on GPU, one Engram table in RAM and one on NVMe. Four full 262K requests streamed together for over 10 s on both starts. | [155 / 387 wall tok/s at C1 / C4](docs/BENCHMARKS.md#flash-1214-on-three-gpus) without drafts, temperature 0.2. [Greedy HumanEval](evidence/e71/qualified-code.jsonl) passed 160/164 twice. |
| **A. Four RTX PRO 6000** + Engram tables in DRAM (SGLang `dev-dsv41` host-table path) | proven pattern on 4× SM120 by 0xSero; profile written, unqualified; **1,500 W PSU cannot carry four cards at 300 W** ([power](docs/HARDWARE.md#power-and-cooling-planning-inputs-for-option-a)) | ~200 tok/s C1, ~700 tok/s C8, ~7K tok/s prefill (0xSero, 275 W) |
| **C/D. Sub-3-bit experts or 42% expert pruning** | no kernels / no evaluated artifact | research only; D gated on E7 routing skew |
| **Baseline: DeepSeek-V4-Flash-0731 NVFP4, TP2** | qualified on this host; **re-measured with this harness (E8)** | 171–239 tok/s C1 with DSpark K5 (acceptance 40–63 % drives the spread), ~300 tok/s wall-clock aggregate at `max_num_seqs=2`, prefill 7.8K tok/s at 32K → 1.9K at 1M, 6/6 needles at 222K — the number to beat per parameter ([BENCHMARKS](docs/BENCHMARKS.md#e8-baseline-deepseek-v4-flash-0731-nvfp4-tp2-2--rtx-pro-6000-max-q)) |

## What is in this repository

- [docs/FEASIBILITY.md](docs/FEASIBILITY.md) — the memory math, placement table, five options with ceilings, and an audit of the source document's claims.
- [docs/HARDWARE.md](docs/HARDWARE.md) — ASUS WRX90E-SAGE SE, Threadripper PRO 9955WX, 246.8 GiB DDR5 (8 × Kingston FURY Renegade Pro KF564R32-32, configured 6400 MT/s), 2 × RTX PRO 6000 Max-Q, Samsung 9100 PRO / Crucial T705, with the derived bandwidths that feed the verdict and which ones are still vendor specs. [docs/BIOS-OPTIMIZATION-GUIDE.md](docs/BIOS-OPTIMIZATION-GUIDE.md) — firmware settings map for this exact board/CPU/8-DIMM build, inventory, staged trial protocol (nothing changed yet; every tier is owner-approved).
- [plan/README.md](plan/README.md) — five phases (research → host microbenchmarks → baseline → 2-GPU hybrid build → 3/4-GPU comparison), innovation candidates ranked by measurability, non-goals.
- [plan/ROADMAP.md](plan/ROADMAP.md) — running readout: every experiment's status, result so far and the decision it fed; kernel experiment menu; options register. [plan/EXPERIMENTS.md](plan/EXPERIMENTS.md) — E1–E13 with numeric hypotheses and pass criteria. [plan/TASKS.md](plan/TASKS.md) — status per task. [plan/RESEARCH.md](plan/RESEARCH.md) — sources and open questions.
- [docs/LEARNING.md](docs/LEARNING.md) — reading map per puzzle piece (model architecture, FP4 formats, SM120, PTX, CUTLASS/CuTe, profiling, engines, memory hierarchy, host hardware, benchmarking) and what each experiment teaches.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — method and tables (checkpoint budget filled; throughput tables await GPU windows). [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) — SM120 pitfalls, hugepages, thinking mode.
- [docs/research/](docs/research/README.md) — durable design notes with measured/projected labels: Mac (exo/MLX) and third-GPU feasibility, the interactive-vs-local router, the E19→E23 benchmark evolution and E20 FP8 tuning in detail, the current hybrid architecture and Engram decision, the open-source/upstreaming plan for the SGLang overlay, and the [Python-to-native hybrid migration roadmap](docs/research/MIGRATION-ROADMAP-PYTHON-TO-NATIVE-HYBRID.md).
- `scripts/` — see below. `evidence/` — committed JSON. `config/example.env`, `systemd/`, `examples/`.
- [PROVENANCE.md](PROVENANCE.md), [ATTRIBUTIONS.md](ATTRIBUTIONS.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [CONTRIBUTING.md](CONTRIBUTING.md); Apache-2.0 for this repository, MIT text retained for the model.

## Scripts

Runnable now, no model download, no GPU contention:

| Script | Purpose |
|---|---|
| `checkpoint-budget.py <repo\|dir>` | exact per-component bytes from safetensors headers (HTTP range or local), stdlib only |
| `feasibility-calc.py <budget.json> --gpus 2,3,4 [--layout hybrid-cpu --engram nvme\|dram-fp4\|dram-q3k\|dram --dram-gbps N]` | fits / does-not-fit per layout and GPU count with margins; hybrid rows report GPU/CPU expert split, DRAM GiB/token and decode ceilings; exit 3 when it does not fit |
| `hardware-inventory.sh [--json]` | identifier-free hardware sheet |
| `bench-engram-gather.py --backend dram\|nvme` | E3: 48-row random gathers per token, DRAM vs NVMe |
| `bench-dram.py` | E1: host copy bandwidth |
| `evidence_manifest.py write\|show\|verify\|check-evidence` | T3.19f: the per-serve provenance manifest (recipe/overlay SHA, image + container id, resolved knobs, BIOS slot + HSMP clocks, GPU caps, pre-serve memory and Engram page-cache state, content hash). The launcher writes one; the evidence scripts stamp their JSON with its hash and copy it beside the output as `manifest.json`; `ci.sh` checks `evidence/` |
| `hsmp-clocks.py [--watch 1 --n 30]` | live FCLK / MCLK / DDR-controller GB/s / socket W from the kernel `hsmp_acpi` driver, unprivileged — the BIOS Tier 3 clock check (E27) |
| `spec-consistency.py [--flush-cache] [--compare <json>]` | T3.9h-b: decode-vs-teacher-forced agreement of a serve's own greedy output (argmax flips > 0.5 nats, max \|Δlogp\|, accept length); the gate for any speculative path, since NLL cannot reject a draft |
| `export-sglang-series.sh` | T3.24c: exports the [SGLang overlay](patches/sglang/README.md) and its tree hash. `ci.sh` reapplies the series and checks the result. |

Need a GPU window (stop the GLM container first):

| Script | Purpose |
|---|---|
| `benchmarks_headline.py markdown` / `check` / `write` | T3.24e: the headline table at the top of [docs/BENCHMARKS.md](docs/BENCHMARKS.md) is generated from the manifest-stamped JSON of the rungs listed in `config/benchmarks-headline.json` (a file whose stamp does not match its sibling `manifest.json` is refused); `ci.sh` fails when the block is stale. |
| `release-smoke.sh units` / `release-smoke.sh serve --output-dir evidence/<dir> [--context N --slots N --full]` | T3.24d: the pre-release GPU smoke — the three GPU unit suites with the cards free, then the qualification gate set (same-prompt C4, NLL corpus vs the T3.28 baseline, needles, log health; `--full` adds stress + decode / prefill benches) against a running `serve-hybrid.sh` server; see CONTRIBUTING |
| `bench-pcie-h2d.py` (inside a torch container) | E2/E4: GDDR7 and PCIe bandwidth; prints the Option B decode ceiling |
| `bench-dram-read.py` (inside a torch container, GPU-free) | E1b: read-only host DRAM bandwidth (fp32/int64 sum) at 8/16/32 threads |
| `bench-dram-contention.py` (inside a torch container, `--gpus all`) | E4b: CPU DRAM reads and both-GPU H2D DMA alone and together; additivity |
| `kernels/e13/build.sh`, `kernels/e13/run.py` | E13: build the SM120 MXFP4×MXFP4 grouped GEMM (GPU-free, `dsv4-sm120:cuda-devel-https`) and run it at V4.1 expert shapes |
| `kernels/t341/fp8_gemv_block32.py` (inside the recipe container, overlay mounted, GPU 1) | T3.41: L2-cold sweep of the decode-shape block-32 FP8 GEMV against the E20 Triton winner at M = 1–4; writes the per-(N, K, M) table the overlay reads under `SGLANG_DSV41_FP8_GEMV=1` (opt-in: +1–2 % C1 served, E44) |
| `download-model.sh` → `preflight.sh` → `serve.sh` → `wait-ready.py` → `verify.py` | the legacy all-GPU chain; `preflight.sh` **fails closed** on 2 GPUs. `stop.sh` removes whichever serve is up (hybrid `dsv41-kt` or legacy); `systemd/dsv41-flash.service.in` runs the TP2 hybrid |
| `bench-decode.py`, `bench-prefill.py` | the shared benchmark harness (also for the V4-Flash baseline) |
| `bench-tp3-stream.py`, `bench-gsm8k.py` | TP3: [time the first HTTP packet separately from visible text](evidence/e71/README.md#throughput-includes-the-wait-for-first-text) with `--summarize evidence/e71/qualified-packets.jsonl`, or [evaluate math answers](evidence/e71/README.md#repeat-the-same-work-before-comparing-different-histories) on the pinned GSM8K split. |
| `bench-humaneval.py`, `bench-reasoning.py` | E32 / T3.8b soak: HumanEval pass@1 greedy (`--thinking` optional; programs run in a no-network container) and long-reasoning traffic (hard prompts, thinking on, up to 16K tokens, known answers spot-checked) — real coding / reasoning decode for the recorder and the map |
| `stress-kv-full.py` | E28 fit gate for any VRAM spend: fills every running slot with a ≈ 30K prompt, decodes them together and reports the peak `nvidia-smi` memory per GPU — a single 32K prefill at C1 is not the worst case a config admits |
| `serve-hybrid.sh`, `serve_config.py`, `tp3.py` | [Preview or launch](docs/CONFIG.md) `tp2` (default) or `tp3`. Use `--print` to check the resolved settings and command. TP2 uses `config/profiles/*.env`; TP3 uses a separately installed, signed export. The legacy `.env` does not apply. |
| `step-profile.py`, `gap-context.py` | E20/E21: per-step kernel timeline from a torch-profiler trace (`/start_profile`), and what surrounds each GPU idle gap |
| `kt-cpu-per-step.sh`, `sched-wait-per-step.py` | E21: kt CPU-seconds per decode step, and per-thread run-queue wait / context switches (`/proc/<tid>/schedstat`) around one bench run |
| `nll-score.py` | quality metric for approximations (expert deferral, kernels): teacher-forced mean NLL of `scripts/fixtures/nll-corpus.txt`, `--compare` a baseline JSON |
| `verify-batch-consistency.py` | E23 R3b / E26 gate for any concurrency number: `--same-prompt` sends N identical greedy prompts in one batch and requires every row to agree (min pairwise prefix, per-slot prefix vs a bs=1 reference, gibberish ratio); the check that exposed the bug-C bs=4 graph behind the E19–E23 C4 figures |
| `verify-disconnect-abort.py` | T3.44 client contract: four 32K+ streaming requests, one client closes its socket mid-decode; passes when `#running-req` drops within 10 s (stock SGLang frees the slot on the next decode batch) |
| `greedy-logprobs.py` | gross sanity only — greedy picks flip at near-ties run-to-run on the hybrid (E21 r7); use `nll-score.py` for numbers |
| `kt-export-bench.py` | E22a: exports one layer's CPU experts from kt-kernel into pinned host buffers (`gpu_tp_count=2`), byte-compares the slices against the safetensors shards, times export / H2D / pipelined streaming, and checks the staged FlashInfer SM120 MoE output against the resident layout and an fp32 reference (`--check-tokens`, `--skip-timing`, `--json`); runs inside `dsv41-kt:recipe` without a server |

`scripts/ci.sh` runs unit tests, checks that the README verdict still agrees with the calculator, and scans tracked files for identifiers.

## Quick start (what you can do today)

For **three cards**, follow [the Hyperflare setup](docs/CONFIG.md#install-a-local-tp3-export-once). The remaining steps here apply to **two cards**.

Install the recipe image, [overlay through patch 0069](patches/sglang/README.md#apply) and pinned 1214 snapshot first. **Rotate bearer keys used on older TP2 builds.** The old server could include them in startup logs. The two-card server can read the checkpoint directly. Skip to the launch commands if you don't want an extra cache.

**Recommended for frequent cold code prompts at 262K × 4:** [build the packed Engram cache once](docs/CONFIG.md#packed-engram-on-flash-1214) if you have 195.32 GiB of spare NVMe space. Then set this environment variable in the shell you use to launch and benchmark:

```bash
export ENGRAM_PACKED_DIR="$HOME/.cache/dsv41-recipe/engram-1214-v1"
```

Both paths use the same launch commands. To switch back to the original checkpoint files, stop the server and run `unset ENGRAM_PACKED_DIR` before relaunching.

```bash
bash scripts/serve-hybrid.sh --wait
```

`--wait` starts one container, checks a real answer, releases the ordinary shard cache and primes a full prefill chunk plus a tail. When it succeeds, use `http://127.0.0.1:8000/v1` and model `dsv41-flash-hybrid`. Don't run `wait-ready.py` again. See [configuration](docs/CONFIG.md) for the two-step launch, faster loading and other context sizes.

### Offline feasibility checks

```bash
git clone <this repo> && cd deepseek-v41-fp4-recipe-rtx6000pro
scripts/ci.sh                                   # tests + consistency + identifier scan
scripts/hardware-inventory.sh
scripts/feasibility-calc.py evidence/budget-upstream-bf16fp8.json --gpus 2,3,4            # resident layouts: only 4 GPUs fit
scripts/feasibility-calc.py evidence/budget-upstream-bf16fp8.json --gpus 2,3,4 --layout hybrid-cpu --engram nvme --dram-gbps 125
scripts/bench-engram-gather.py --backend dram --rows 20000000
scripts/bench-engram-gather.py --backend nvme --path results/engram-nvme0.bin --rows 20000000   # results/ lives on nvme0; the file is created and deleted by the run (--keep-file keeps it; an existing foreign file is refused unless --force)
```

### Legacy four-card experiment

This separate experiment is not part of the TP2 setup. The host table needs about 189 GiB of RAM. It requests [transparent huge pages](docs/TROUBLESHOOTING.md#huge-pages-and-background-compaction), so leave that memory available instead of reserving a static pool.

```bash
cp config/example.env .env && $EDITOR .env      # MODEL_DIR on nvme0, GPU_DEVICES=0,1,2,3
docker pull lmsysorg/sglang:dev-dsv41           # then pin the digest in .env and PROVENANCE.md
scripts/download-model.sh                       # 475.24 GiB
scripts/serve.sh                                # runs preflight.sh first
scripts/wait-ready.py --url http://127.0.0.1:8010 --container dsv41-flash-rtxpro6000   # legacy port / name; the defaults are the hybrid's
scripts/verify.py --url http://127.0.0.1:8010 --context 262144 --output results/verify.json
scripts/bench-decode.py --output results/decode.json
scripts/bench-prefill.py --output results/prefill.json
```

## Requirements

For the 2-GPU three-tier hybrid:

- Two RTX PRO 6000 Blackwell 96 GB, PCIe 5.0 x16 each, P2P OK
- Plan for ≥ 200 GiB host RAM: 112 GiB CPU-resident experts + 64 GiB page cache budget + 24 GiB reserve (this host: 246.8 GiB, 8-channel DDR5-6400)
- A CPU with AVX-512 or at least AVX2 and enough DRAM bandwidth to matter: decode tok/s ≈ 1000 / (5 ms + 1.75 GiB ÷ DRAM GB/s)
- NVMe with ≥ 500 GiB free for the checkpoint and ~190 GiB of Engram tables served by random 264 B reads (Samsung 9100 PRO measured 403K reads/s)

For the 4-GPU resident profile:

- Linux, Docker with NVIDIA Container Toolkit, `hf` CLI, Python ≥ 3.10 (stdlib only on the host)
- Four RTX PRO 6000 Blackwell 96 GB with P2P read OK between all pairs, and a PSU that carries them (2,000 W-class, or 225 W per card on 1,500 W)
- ≥ 213 GiB host RAM for Engram-in-DRAM (189 GiB tables + reserve), or ≥ 88 GiB with Engram on NVMe
- ~500 GiB free NVMe for the checkpoint

Evidence in this repository was gathered on Ubuntu 26.04.1, kernel 7.0.0-31, driver 615.71.09, Docker 29.8.1. Those are the tested conditions, not minimums.

## Status

**Historical drafts-off layout** (T3.30, 2026-10-10). These sizes describe the 219/165 split. See the [deployment snapshot](docs/BENCHMARKS.md#deployment-snapshot-t330-2026-10-10).

| Tier | Contents | Size |
|---|---|---|
| 2 × RTX PRO 6000 (TP2) | FP8 dense stack + **219 of 384 routed experts per layer, MXFP4**, chosen per layer by the hot-expert map | 86.3 GB per rank at load (≈ 153 GiB of experts across both cards); KV pool 1.74 GB per rank at the 262K × 4 default (and 1M × 1), 0.45 GB at 64K × 4 (FP8, 1,630 B per token per rank) |
| Host DRAM (246.8 GiB) | **165 of 384 routed experts per layer, MXFP4**, computed by kt-kernel (16 threads, D=4) | ≈ 115 GiB, one shared copy for both ranks |
| NVMe (page cache) | **Engram tables** (layers 1 and 14), FP8, read in place with ahead-prefetch | 188.83 GiB; the first 16K prefill after a serve runs at ~600 tok/s while rows are faulted in |

Progression: C1 **14 → 58 tok/s**, C4 **— → 118 wall**, 16K prefill **216 → 2,934–3,264 tok/s**, qualified context **32K × 4 → 64K × 4 → 262K × 4 default (2026-10-11) + 512K × 1 / 1M × 1** over 2026-09-22 → 2026-10-11 (same hardware; FCLK 2000 → 2100).

**2026-10-10: the recipe is out of experimental-overlay form** — the six-point completion definition of the migration roadmap's gate ledger (G6, T3.24) holds: typed profiles, no unsafe flag in a release profile, the overlay as a patch series on upstream `da64c5cb` (50 at the gate; 52 as of T3.43c; 55 as of T3.15d) re-applied and tree-hashed by `ci.sh`, every CPU suite in `ci.sh` plus the GPU smoke in `release-smoke.sh`, provenance for every artefact, and a generated headline table whose every number is read from manifest-stamped evidence ([docs/BENCHMARKS.md](docs/BENCHMARKS.md#headline--qualified-rungs-of-the-v41-flash-hybrid-generated-2026-10-10)). Qualified rungs: 262K × 4 (launcher default since 2026-10-11, T3.37 / T3.46; 64K × 4 was the default before and stays a per-rung override), 512K × 1 / 1M × 1 as per-rung overrides. The overlay is tagged `recipe-2026-10` at `682fc6a0`. What remains is throughput work and strengthening (T3.30 onwards in [plan/TASKS.md](plan/TASKS.md)); the earlier phase history is in [plan/README.md](plan/README.md).
