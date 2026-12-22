# Learning guide

Start with the byte budget and follow one token through each engine. If you're reading a trace,
jump to [three GPU gaps](#three-gpu-gaps). For launch settings use [CONFIG](CONFIG.md); for measured
results use [BENCHMARKS](BENCHMARKS.md). Experiment numbers identify tests, not recipe versions.

## 0. The one-paragraph map

The Flash-1214 checkpoint occupies **475 GiB**, more than three 96 GB cards can hold. Its mixture
of experts (MoE) routes each token to just six of 384 experts per layer. Both recipes leave two
huge read-only tables called Engram outside VRAM: a token needs only a few rows. Tensor parallelism
splits each layer across two GPUs (TP2) or three (TP3). TP2 keeps the busiest experts on the cards
and sends small inputs to the CPU for the rest during decode. TP3 keeps **every expert** on the
cards, eliminating that transfer.

| Standard Flash-1214 recipes, 300 W/card | [TP2 · default](../evidence/e72/README.md#tp2-freeze) | [TP3 · target only](../evidence/e71/README.md#throughput-includes-the-wait-for-first-text) |
|---|---|---|
| Engine | SGLang + KTransformers (KT), `qualified` | Patched Hyperflare, signed export |
| Routed experts per layer | Fixed EL8 placement: 219 GPU, 165 CPU | 384 on GPU, each split three ways |
| Large prompt chunks | 8,192 rows, stream host weights to GPUs from 1,024 uncached rows | 3,840 rows, no prompt packing |
| Engram | Original files on NVMe, Linux page cache | One table in RAM, one on NVMe |
| Context | 262,144 tokens × 4; separate 1M × 1 setting | 262,144 × 4 or 1M solo from one shared pool |
| Wall output tok/s, C1 / C2 / C4 | 58.59 / 83.34 / 117.17 | 154.83 / 256.44 / 387.23 |
| Fresh input tok/s, 16K / 32K | 4,489 / 4,602 | 23,977 / 25,211 |
| Time to first text, 16K / 32K | 3.567 / 6.956 s | 0.670 / 1.268 s |

**C4 means four clients**, not four times the single-client rate. The output rows are batch medians
from dispatch through last completion, 512 tokens per client at temperature 0.2. The prompt rows use
greedy generation and three fresh inputs per size, not a cold machine. Neither standard recipe drafts.
Changing engines also changes kernels, scheduling and communication. The difference isn't a price
for CPU offload alone. [E64](../evidence/e64/README.md) isolates changes *within* each engine.

## 1. The model: DeepSeek-V4.1-Flash

### Count stored weights, then count uses

The [1214 audit](../evidence/e51/README.md) counted 510,286,023,000 payload bytes across 48 shards.
A safetensors file starts with an eight-byte length and a JSON header. Sum the `data_offsets` spans
as [checkpoint-budget.py](../scripts/checkpoint-budget.py) does. The index's `total_size` can survive
a repack unchanged. Matching shapes and lengths also don't prove that the values or tokenizer match.

| [Checkpoint budget](FEASIBILITY.md) | What one token needs |
|---|---|
| 268.95 GiB routed experts | 40 layers × 6 selections = 240 uses out of 15,360 possible experts. Different tokens can share experts. |
| 188.83 GiB Engram, including scales | Layers 1 and 14 [hash token IDs](../scripts/engram-working-set.py) for 2-, 3- and 4-grams × 8 heads: 24 lookups per table, 48 per token. No hidden states needed. |
| 7.39 GiB DSpark predictor | Optional. Three prediction layers can propose five positions. The target verifies the drafts. |
| Remaining weights | Attention, indexer, shared experts, embeddings, output head and other tensors. Budget runtime buffers separately. |

**Check the arithmetic.** Gate, up and down projections each have 5,120 × 2,304 entries per expert.
Two FP4 values share a byte; 32 values share a one-byte scale. So one expert costs
`3 × 5,120 × 2,304 × (1/2 + 1/32)` bytes, about 17.9 MiB. Multiply by `40 × 384` to recover
the first row. KT's CPU layout costs more per expert in memory (§10, E17).

**Attention remembers the request.** Multi-head Latent Attention (MLA) compresses the keys and
values (KV). The sparse indexer scores earlier positions and selects a subset for attention.
The early [calculator](../scripts/feasibility-calc.py) estimated 890 B/token. That estimate can't
tell you the peak memory for scoring a long prompt or how many live slots the scheduler can admit.
Unlike KV, Engram is shared, read-only model data. Ending a request frees neither those weights
nor necessarily the Linux pages that held them.

**Reading path:** Switch Transformers §2 (2101.03961) → DeepSeekMoE (2401.06066) for routing and
shared experts; DeepSeek-V2 §2.1 (2405.04434) → DeepSeek-V3.2's sparse attention → the
[1214 config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/config.json)
for CSA2 and `engram_*`. See DeepSeek's *Conditional Memory via Scalable Lookup* for Engram,
Zhu et al. (2409.19606) for hyper-connections, DeepSeek-V3 §2.2 (2412.19437) and Leviathan et al.
(2211.17192) for multi-token prediction (MTP) and speculative decoding. [RESEARCH](../plan/RESEARCH.md)
connects these papers to the checkpoint and engine source.

## 2. Number formats: FP4, block scaling, MXFP4 vs NVFP4

The two FP4 formats use the same signed E2M1 grid (magnitudes 0, ½, 1, 1½, 2, 3, 4, 6).
They disagree on what each value multiplies. An `INT8` container can hold two FP4 nibbles;
it doesn't imply integer arithmetic.

| Expert weights | Scale | Stored cost including scales |
|---|---|---:|
| MXFP4, shipped | UE8M0 power of two per 32 values | 268.95 GiB |
| NVFP4, alternate checkpoint | UE4M3 per 16 plus a tensor FP32 scale | 284.77 GiB |

Repacking changes addresses. **Requantizing changes numbers.** Try scaling a block of 32 floats,
rounding to the grid, then reconstructing it. Replace only the largest input and see which other
entries move. Compare OCP's *Microscaling Formats (MX) Specification v1.0* §§4–6 with NVIDIA's
*Introducing NVFP4* and CUTLASS `float_subbyte.h`.

`W4A16`, `W4A8` and `W4A4` specify activation precision too. Marlin dequantizes weights for
higher-precision math (MARLIN, 2408.11743 §§1–3). TP2's FlashInfer expert path uses MXFP8
activations with MXFP4 weights. In [TK.3b](../evidence/e60/README.md#tk3b-keep-mxfp8-activations),
four-bit activation error looked like 5.51% pooled but reached 16.51% at the median layer.
The last layer supplied 98% of the reference squared norm. Keep MXFP8 and inspect errors per layer.

## 3. The GPU: RTX PRO 6000 Blackwell, SM120

**Blackwell isn't one kernel target.** SM120 supports warp-level block-scaled `mma.sync` (look up
`kind::mxf4nvf4`, 16×8×64 in the PTX ISA). It lacks B200/SM100's TMEM and `tcgen05`, and allows
99 KiB of shared memory per block, not 228. A datacenter kernel can fail here even though the
hardware supports the number format. The [E13 build](../kernels/e13/build.sh) uses `sm_120a`.
NVCC's GPU Compilation guide distinguishes generic, architecture-specific `a` and family `f` targets.

A **roofline** bounds throughput. For each operation estimate time to move the bytes and time to
issue the arithmetic. Even perfect overlap takes at least the larger time. Start with measured
rates, keeping GB (10⁹ bytes) and GiB (2³⁰) separate:

| Path on this host | Measurement | What crosses it |
|---|---|---|
| [E2 GDDR7](../evidence/e2-e4-gpu-pcie-bandwidth.json) | ~1,470 GB/s copy vs 1,792 nominal | Local weights. A copy counts a read **and** a write. |
| [E4 PCIe 5 x16](../evidence/e2-e4-gpu-pcie-bandwidth.json) | 53 GiB/s pinned host → device per card, 106 together | TP2 streamed weights. Peer access also uses PCIe, not NVLink. |
| [E1b CPU reads](../evidence/e1b-dram-read-bandwidth.json) | ~125 GB/s at stock fabric clock | KT's CPU weights. The DIMM rating alone predicts 410. |
| [E4b CPU + GPU DMA](../evidence/e4b-dram-contention-cpu-vs-dma.json) | 120 + 114 = 234 GB/s, 98% additive | Two routes into the same memory. E30 tested whether decode can exploit both. |

Read Williams, Waterman & Patterson, *Roofline* (CACM 2009), NVIDIA's *GPU Performance Background*
and CUDA Best Practices, “Data Transfer Between Host and Device.” Compare the datacenter and RTX
Blackwell whitepapers with Colfax's *NVFP4 blockscaled GEMM on SM12x* and `scripts/bench-pcie-h2d.py`.

## 4. CUTLASS and CuTe

For one projection, a token needs six small matrix multiplies (GEMMs), one per selected expert.
A **grouped GEMM** launches many such problems together. Compare CUTLASS v4.7.1
`examples/79_blackwell_geforce_gemm/79d_*.cu`
with [our E13 kernel](../kernels/e13/mxf4_grouped_gemm.cu). A small type and output change compiled
in 34 s and [passed the host reference](../evidence/e13-stage1-mxf4-grouped-gemm.json).
Native MXFP4 works. No NVFP4 conversion was necessary.

For kernel work, read the example in this order:

1. **Layout.** CuTe maps coordinates to addresses by shape and stride. Follow `local_tile`,
   `partition` and `Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA` into the scale tensor.
   CUTLASS `media/docs/cpp/cute/`: `00_quickstart`, `01_layout`, `02_layout_algebra`, `03_tensor`,
   `0t_mma_atom`, `0x_gemm_tutorial`.
2. **Main loop.** `CollectiveBuilder` chooses how warps stage data and perform multiply-accumulates.
   Trace `OpClassBlockScaledTensorOp`, `mx_float4_t` vs `nv_float4_t`, scale vector length and
   `select_instr` in `sm1xx_common.inl` and `sm120_blockscaled_mma_builder.inl`. Compare the unit
   `sm120_bs_gemm_mxf4_mxf4_f32_f32.cu`. The builder's `static_assert`s expose illegal combinations.
3. **Epilogue and schedule.** Follow `LinearCombination` vs `LinCombBlockScaleFactor` in
   `epilogue/fusion/operations.hpp` for BF16 vs rescaled output. `GemmUniversal` takes
   `GroupProblemShape` and pointer arrays. `run()` shows how the Tensor Memory Accelerator (TMA)
   descriptors change between problems. Decode and prefill supply very different group lists.

Start with Simon Boehm's *How to Optimize a CUDA Matmul Kernel* and NVIDIA's *CUTLASS: Fast Linear
Algebra in CUDA C++*. Then see the CUTLASS 3.x design, GEMM API, pipeline, grouped scheduler and
Blackwell functionality docs, the 4.3 MoE release notes and Colfax's TMA tutorial. For the example
build, compare `-DCUTLASS_NVCC_ARCHS=120a` in CMake with E13's standalone `nvcc` flags.

## 5. Writing and profiling CUDA kernels

**Find the expensive operation before replacing it.** In the [E12 census](../evidence/e12-kernel-census-v4-flash-tp2.json)
of the older V4-Flash NVFP4 model, vLLM already used a native SM120 grouped expert GEMM.
`PtrArray` in the demangled name indicates grouping, `e2m1/ue4m3` the formats. Experts used
24.5% of GPU time, dense FP8 27%, attention 11% and drafts 10%. Halving expert time could save
only ~12% of that total (Amdahl's law).

| Question | Instrument | What to inspect |
|---|---|---|
| Who is waiting? | Nsight Systems `--trace=cuda,nvtx`, PyTorch `torch.profiler`, Perfetto | Both ranks, stream dependencies, copies, launch gaps. `scripts/kernel-census.py` groups Chrome trace events. |
| Is a kernel moving enough bytes? | Nsight Compute, *Kernel Profiling Guide* | Achieved occupancy, grid, memory throughput, L2 hit rate and **issued** instructions. |
| Which kernel ran? | CUDA Binary Utilities `cuobjdump -sass`, `c++filt` | MMA variant vs dequantization. Compare *Inline PTX Assembly in CUDA* and `cute/arch/mma_sm120.hpp`. |

**Defeat the cache.** Six or 15 E13 groups can fit in 128 MB L2. The [36-group test](../evidence/e13-stage1-decode-tp2-g36.json)
used 226–451 MB and still reached 1,421–1,451 GB/s, within 1 µs of the deployed shapes. At M=1,
a 128-row tile still issues work for 128 rows. Smaller N tiles added blocks and slowed it down;
the FP8-rate W4A8 variant took roughly twice as long. Useful FLOPs alone missed that cost.

**Check the observer.** E26 took 1.4 s for 48 tokens untraced, 2.5 s tracing GPU activity and
11.1 s tracing CPU too. The host tracer intercepted graph callbacks. Use traces to locate a wait,
then time without them. For background see CUDA C++ Programming Guide chapters 1–3, NVIDIA's *An
Even Easier Introduction to CUDA* and GPU MODE lectures 1, 8 and CUTLASS.

### 5.1 Why a correct GEMM can run 20× below the roofline: tiles, occupancy, split-K (E20)

The [early V4.1 trace](../evidence/t36d3-step-profile/) put 57% of decode in dense projections and
the shared expert, not the routed experts. A single FP8 weight matrix with N=5,120 outputs and
K=4,096 inputs occupies 21 MB. Reading it at 1.6 TB/s takes ~13 µs. At one to four input rows
(M), `_w8a8_block_fp8_matmul` often managed only 60–80 GB/s. Why?

1. **Too little parallel work.** Each thread block (CTA) computes an output tile. With M=1 and
   `BLOCK_N=32`, there are only 160 CTAs for 188 SMs. Measured occupancy was 2–3%.
2. **Too few outstanding loads.** Each CTA stages 32 × 32 bytes of weights at a time. Three stages
   across 160 CTAs hold ~0.5 MB. At 600 ns latency, Little's law gives `1.6 TB/s × 600 ns ≈ 1 MB`
   in flight just to sustain the target rate.
3. **A long serial loop.** K takes 128 slices. This kernel applies one FP8 scale per K tile, so
   `BLOCK_K` must divide 32. The stock tuner tried 64 and 128. Neither works. N can be wider
   because `offs_bn // group_n` looks up the scale per column.

**Split-K** gives one output tile to several CTAs, each reading part of K. Eight splits buy 8×
the grid for `8 × M × N × 4` bytes of FP32 partials and one reduction. The “Hopper” Triton kernel
was portable despite its `is_sm90` gate. **SWAP_AB** computes `Cᵀ = Bᵀ Aᵀ` so the wide weight axis
fills the instruction's minimum 16-row dimension. Fewer warps per CTA and more stages can help too.

The [E20 tuner](../kernels/e20/tune_w8a8_block32.py) times SGLang's own kernels with L2 flushed,
then checks the winner against a dequantized FP32 reference. Seven configs and the dispatch fix
reached 650–750 GB/s at M=1 and moved early C1 from 14.0 to 31.6 tok/s. Config keys include the
exact GPU name (Max-Q matters), shape and scale block. Missing files trigger one rank-0 warning.
The nearest M wins, so tune **both** decode and prefill or a 4,096-row prompt can get a decode tile.

See Triton's *03 Matrix Multiplication* (`tl.dot`, grouped ordering), Osama et al. *Stream-K*
(2301.03598 §2), CUTLASS example 47 and DeepGEMM's M-grouped GEMM. Follow `get_w8a8_block_fp8_configs`,
`_w8a8_block_fp8_matmul_hopper` and `_reduce_block_fp8_split_k` in SGLang `fp8_kernel.py`.

## 6. Serving engines and how they schedule MoE

**Prefill** processes the uncached prompt. **Decode** generates successive tokens using its KV.
Continuous batching lets requests join and leave between steps. Tensor parallelism (TP) means
several GPUs compute parts of the same layer. A *rank* owns one part. See vLLM (2309.06180 §§3–4)
on paged KV, SGLang (2312.07104) on RadixAttention, Megatron-LM (1909.08053 §3) on TP and GShard
(2006.16668) on assigning whole experts to workers.

### Follow a TP2 layer

1. The router picks six experts and their weights per token. Both ranks run their slices of the
   resident experts. For decode, rank 0 alone submits host routes to 16 KT workers. The CPU reads
   those weights locally. Only inputs, route information and results cross the host boundary.
2. **D4** lets up to four lower-weight contributions arrive one layer late. This changes arithmetic,
   not just scheduling. Protection applies to an expert across the batch: another token may need it
   now. KT alternates two output slots, writing deferred results before the next layer adds its own.
   Layer 39 must use D0. Otherwise the next token overwrites work that no layer consumed.
3. The GPU joins the CPU work it needs and the ranks combine their outputs. In [E64](../evidence/e64/architecture.md),
   the C4 join took ~12 of 31 ms with D4, ~19 of 37 ms with D0. In reverse-order runs without probes,
   D4 delivered 14–16% more wall tok/s (128 outputs each). Don't add time spent doing GPU work
   between submission and join to the exposed wait.
4. At **1,024 actual uncached prefill rows**, TP2 changes strategy. Both GPUs stream host experts
   layer by layer. A chunk reuses one transfer across many tokens. One extra input row, 1,023 →
   1,024, shortened an existing client's worst pause from 2.11–2.30 s to 1.14 s. See §10 for why
   a lower cutoff still lost.

Trace SGLang `FusedMoE` → `Fp8MoEMethod` → `mxfp4.py` (`flashinfer_mxfp4` → `cutlass_sm120`)
beside `srt/layers/moe/kt_ep_wrapper.py` and KT `cpu_backend/cpuinfer.h`. See KTransformers'
`doc/en/DeepSeek-V4-Flash.md`, sglang-kt and [E6-DESIGN](../plan/E6-DESIGN.md) for the original split.

### Follow the same layer on TP3

[Hyperflare](../evidence/e69/README.md#resident-experts-still-leave-work-for-the-host) splits **each**
2,304-channel expert into 768 channels per rank. All three work on the same selection. For attention,
64 heads don't divide evenly by three. The engine assigns eight output groups as 3 / 3 / 2 and pads
the ninth slot with zeros. No host expert transfer or deferred contribution remains. Engram still
uses the host. [E62](../evidence/e62/README.md) instead gave a third GPU whole experts. Median C4
time fell 34% in a **one-layer replay**, but every affected output row changed. This wasn't a
server throughput test or the TP3 recipe.

Graph coverage also constrains the chunk. [E69](../evidence/e69/README.md#check-graph-coverage-before-loading-weights)
found a missing 3,584-row graph at 4,096. At 3,840 all required sizes existed. Scoring 2,048 rows
in 768-row blocks left a 512-row tail that couldn't take the full reduction. Eight 256-row blocks
fixed it without dropping prompt scores. [E64](../evidence/e64/prefill.md) later tested 7,680:
366 ms faster to first text at 128K solo, but all 18 peers waited longer when a 64K prompt joined.
The [96-turn test](../evidence/e64/coding.md) gained under 3% against a 5% target. [Packing](../evidence/e64/packed.md)
helped four 128-token prompts but lost at 129. [Graph alignment](../evidence/e64/alignment.md)
moved delay to later callers. Keep 3,840 and packing off.

### 6.1 Eager vs CUDA graphs — why it matters on this box, and why eager is not a fallback

Eager execution asks Python, PyTorch and the driver to issue each operation. A 5–10 µs launch
can outlast a small decode kernel. Capture records kernels, arguments and dependencies once;
`cudaGraphLaunch` replays them in one submission. The catch: **shapes and addresses must remain valid**.

On the [older V4-Flash sibling, E15](../evidence/e15-t24-v4-flash/), eager decode took 63 ms/step
vs 11.2 captured (15.9 vs 89 tok/s), at only 142–155 W per GPU. vLLM's eager switch also disabled
`torch.compile` fusion. Drafting raised eager to 49.5 tok/s by amortizing dispatch, but graphing just
the draft forward barely moved a captured step (18.0 vs 17.8 ms). Graphs don't accelerate the math.

- **Cover the actual shapes.** A verifier checking K drafts plus the target can need `sequences × (K+1)`
  rows: 16 × 6 = 96, not 16. SGLang's historical `[1, 2, 4]` ladder padded C3 to four, charging KT
  for another row. Check the captured sizes, not just the maximum.
- **Preserve dependencies.** vLLM's `FULL_DECODE_ONLY` captures a whole decode; `PIECEWISE` splits
  around unsupported operations. A stream-ordered `cudaLaunchHostFunc` or KT's submit-and-sync
  pattern lets the graph wait on CPU results. A pinned allocation on a fetch thread invalidated
  global capture; allocate staging on the launch thread, then let workers handle CPU data only.
- **Preserve storage.** A replay uses addresses, not Python variables. A cache that replaces a tensor
  after capture can produce plausible wrong answers before it crashes. [Bug C](#bug-c-when-scaling-looks-too-good)
  invalidated a whole series of concurrency comparisons.

See NVIDIA *Getting Started with CUDA Graphs*, CUDA Programming Guide “Stream ordered host functions,”
PyTorch `torch.cuda.CUDAGraph`, vLLM `design/cuda_graphs`, `compilation/cuda_graph.py` and
`v1/worker/gpu_model_runner.py`, and KTransformers `util/cuda_graph_runner.py`.

## 7. Memory hierarchy and offloading (the "innovation" half)

### Price a lookup in pages, not just bytes

The **expert** path needs a whole matrix when a route fires. Under the early uniform-placement
estimate, 42% × 240 uses × 17.9 MiB ≈ 1.76 GiB of checkpoint data per token. The **Engram** path
needs just 256 bytes of weights and 8 of scales per lookup. Both arrays are contiguous, so the
addresses are `weight_base + 256 × id` and `scale_base + 8 × id`. Getting them from storage
can cost two or more 4 KiB page reads.

In [E3](../evidence/e3-engram-gather-dram.json), touching two bytes per row yielded 4.15M rows/s;
copying all 264 yielded 3.15M, just 0.83 GB/s. That's a Python implementation rate, not DRAM
bandwidth. The two NVMe drives managed ~403K / 347K random rows/s. Sequential GB/s won't tell you
whether random lookups meet a decode deadline.

| TP2 experiment | What changed | What the timing taught us |
|---|---|---|
| [E18](../evidence/e18-engram-file/) | Demand faults → `MADV_WILLNEED` before gather | 48 cold rows took 6.1 → 1.02 ms. Submit reads together so the drive can work in parallel. |
| [E36](../evidence/t320-engram-prefetch/io/README.md) | 16 advising threads → one | 0.65 → 0.02 ms warm; ~1.1 → 0.36–0.47 ms cold. CPython's `mmap.madvise` holds the GIL. Batching the syscall didn't remove per-page work. |
| [Layer ahead](../evidence/t320-engram-prefetch/README.md) | Fetch layer 14 during earlier layers | Cold 16K / 32K prefill +16 / +20%, C1 decode +1.7%. Two workers competed for the drive and cost 4–8% of prefill; use one in layer order. |
| [Chunk ahead](../evidence/t320-engram-prefetch/chunk-ahead/README.md) | Hash the next chunk's known IDs while this chunk runs | Another +7.6 / +11%. The first chunk has no predecessor. During decode the next token isn't known yet. |
| [E54](../evidence/e54/README.md) | Advise the **last** page too | The 1214 arrays start at offsets 664 and 672. Every sixteenth 256-byte weight row straddles pages. Demand faults hid the omission on warm repeats. |

Real text in [E40](../evidence/t310/README.md) touched 1.02 rows per weight page even though 16
could fit. First touches cost ~190 KiB/token and the long smoke test touched 75.6 GiB. Halving the
weight precision (E11) wouldn't halve the pages. Cold files added 1.7–3.1 s to first text on both
16K and 32K prompts: most of the exposed wait came from chunk zero.

**TP3 buys overlap differently.** With both tables on NVMe, a 32, 64 or 112 GiB cache still read
55.95 GB for 12 new prompts. None evicted a row. [E70](../evidence/e70/README.md#one-resident-table-hid-nearly-all-the-wait)
instead used a 112 GiB budget to keep the first table resident and cache rows from the second.
Reads fell to 27.98 GB, but exposed wait fell from ~790 to **1.4 ms** across all 12 prompts.
Other work hid the second table's reads. Putting both in RAM cost ~71 GiB and eight more seconds
of startup for under 1% more fresh throughput. This was a storage comparison with drafts off,
not a new benchmark of the target-only export.

### Which cache was warm?

Linux caches file pages, the application can cache rows, the engine caches prefix KV and the
compiler caches kernels. Flushing one doesn't reset the others. `mincore` or `fincore` can tell
you which backing files are resident. Check the files the gather actually reads, not just the
ones the loader opens.

- **Capacity.** [E55](../evidence/e55/README.md#the-8-gib-cache-slowed-fresh-prompts) found 17 GiB of
  tensors behind an 8 GiB request. Each rank got the budget, rounding went up and tags were extra.
  Sum both ranks, distinguish allocation from residency and force slot collisions to test that tags,
  weights and scales agree. Over 99% hits on repeats saved only ~1%: Linux had the pages already.
- **Lifetime.** A discard request left 33.78 GiB resident. After [verified eviction](../evidence/e55/eviction.md),
  the row cache saved 11–13% on an edit but ~3% including the original. With warm files the pair
  got slower. Across a [restart](../evidence/e55/restart.md), just 0.020% of 35.67 GiB of seeded pages
  matched at readiness, 4.164% after priming and 99.989% after the workload. The last snapshot
  alone would make the restart look warm.
- **Arrival time.** [E55c](../evidence/e55/admission.md) finished 48/48 reads before demand behind
  four decodes and 0/48 on a free server. A queue gave the worker a head start. Include queue time.
- **Layout.** [E55f](../evidence/e55/storage.md) fit 15 complete rows per page, cutting reads from
  89.6 to 48.7 GiB. Direct I/O read only 20.9 GiB but lost every warm edit by bypassing reuse.
  Double buffering didn't help. [Packed Engram](../evidence/e55/repeat/README.md) saves 9–12% on
  cold code prompts, ~1% on warm edits and costs 195.32 GiB of extra NVMe. It's optional on TP2.
  This file format is unrelated to batching short prompts together on TP3.

For the mechanics see `madvise(2)`, `mincore(2)`, `io_uring(7)`, Linux `admin-guide/mm/`, `fio`
`randread`, NVIDIA GPUDirect Storage and CUDA “Mapped Memory.” Compare LRU/LFU predictions with
`scripts/engram-working-set.py` and `scripts/bench-engram-warmth.py`. Other hybrid designs:
KTransformers, MoE-Lightning (2411.11217) and Fiddler (2402.07033).

## 8. Host hardware in this box

| [Hardware](HARDWARE.md) | What matters for the two recipes |
|---|---|
| Threadripper PRO 9955WX | 16 Zen 5 cores on two chiplets (CCDs), 32 hardware threads, 64 MiB L3, AVX-512, no AMX. KT's workers share the CPU with GPU launch threads. |
| ASUS Pro WS WRX90E-SAGE SE | 128 PCIe 5.0 lanes from the CPU. Check the board's slot map, link widths and peer access before assuming independent x16 links. |
| 8 × 32 GB Kingston KF564R32-32 | One ECC RDIMM per channel. SPD 4800, configured 6400 MT/s. `8 × 8 bytes × 6.4 GT/s = 409.6 GB/s` at the DIMMs. |
| RTX PRO 6000 Blackwell Max-Q | Two or three 96 GB GDDR7 cards at 300 W each. The original 1,500 W PSU budget ruled out four at full power. |
| Samsung 9100 PRO, Crucial T705 | PCIe 5 x4, ~14 GB/s sequential. Random-read concurrency and page residency matter more to Engram. |

**Follow the bytes to the cores.** Each CCD reads memory through a link to the I/O die (GMI).
At 2,000 MHz fabric clock (FCLK), two threads per CCD already approached 62–63 GB/s. That's
consistent with 32 bytes/clock, an inference, not a published link width. Both CCDs together
reach ~125 GB/s. GPU DMA reaches the controllers without crossing either link. See E25 in §10
for the firmware controls, including the failed trials.

- **NUMA.** NPS1 interleaves all eight channels. NPS2/4 and L3-as-NUMA change the topology the OS
  sees. Inspect `numactl -H` and `lscpu -e` before interpreting a memory binding test.
- **Latency vs bandwidth.** APBDIS, data-fabric P/C states and the power profile govern how quickly
  the fabric returns from idle. A first read after a GPU sync can improve while long reads don't.
- **Page size.** [T3.36](../evidence/t336/README.md) covered 2.79 of 3.5 GiB with transparent huge
  pages. One layer improved 2.63% at four rows, 0.52% at one. The served malloc change reached only
  scratch (~0.5% C1). KT's `memfd` weights are shared across ranks; `shmem_enabled=never` excluded
  them. Check mappings, not just allocator flags. KT's build flag is `CPUINFER_CPU_INSTRUCT=NATIVE`.
- **Reliability.** ECC can correct errors silently. Check EDAC counts, `rasdaemon` and kernel
  machine checks, including interconnect errors. Treat new MCEs as a stop, not a successful boot.

Sources: [hardware inventory](../evidence/hardware-inventory.json), vendor product briefs and board
diagram, McCalpin's STREAM, AMD Zen 5 ISA and EPYC 9005 tuning guides, Chips and Cheese's Zen 5
articles, Intel Intrinsics Guide, Linux `hugetlbpage.rst` and `ras.rst`, and the
[BIOS trial guide](BIOS-OPTIMIZATION-GUIDE.md).

## 9. Benchmarking method and statistics

### Keep separate clocks

| Question | Measure | Trap |
|---|---|---|
| How fast can a client start? | Send → first **nonempty text** (TTFT) | In E71's 32K probe, HTTP arrived in 9.05 ms; text took 1,237 ms. |
| How fast is prefill? | Actual input tokens ÷ TTFT, median by prompt size | A repeated 32K prompt took 0.14 s from prefix KV. Change seeds beyond the run range. Record file residency separately. |
| How fast does text arrive? | Each stream's decode rate after first text, p95 and longest gap | A 16.5 ms p95 hid a [5.27 s pause](../evidence/e55/adaptive/README.md#a-free-slot-exposed-a-multi-second-pause) when 32K joined. |
| How much work finishes? | All output tokens ÷ batch wall seconds; passing programs ÷ generation hours | Summed stream rates ignore queues. Charge failed, truncated and late answers too. |
| Can another user get in? | Last TTFT, number active, slot reuse after cancellation | Four configured slots don't imply four simultaneous decodes. Include arrivals at partial load. |

Use `scripts/bench-decode.py`, `bench-prefill.py` and `verify.py`. Fix inputs, output limits,
sampling, order and concurrency. Compare fresh and warm requests deliberately. Repeat in opposite
orders, keep the individual runs and check for contention. An idle first launch measured 15–26%
above the next three in E37; elsewhere fresh prefill was ~20% **below** post-stress. A median of
7,544 / 3,623 / 8,582 tok/s hides a bad run. Align power and temperature samples with the exact
phase, not a combined C1–C16 run.

**Who paid for a faster start?** In [E60a](../evidence/e60/README.md), decoding between every pair
of prompt chunks shortened the worst pause but pushed p95 from ~24 past 65 ms. One midpoint decode
split two long waits into three on 72 streams. The maximum fell by a third; total time paused grew.
[Four shorter pauses](../evidence/e60/README.md#e60g-one-peer-gets-more-frequent-updates) cut the
expected wait from a random instant to the next update from 1.71 to 0.64 s but saved only ~0.13 s
of total long waits. With three 16-token replies, p95 is just the third-longest of 45 gaps.

**Check the scheduler.** In [E60g](../evidence/e60/README.md#e60g-one-peer-gets-more-frequent-updates),
a real departure reduced the survivor's worst pause from 5.2 to 1.7 s. All 12 socket aborts were
still pending at chunk boundaries. That's compatible with a quick release during ordinary decode.
In [E65](../evidence/e65/README.md), the replacement request finished 344 ms after disconnect on
TP2 and 110 ms on TP3, while all three peers kept streaming.

### Match the prompt before judging reasoning

Effort changes the input token IDs, not a GPU setting. Use the top-level `reasoning_effort` names
from [E65's wire checks](../evidence/e65/README.md#the-same-tier-name-can-change-the-model-input).

| Desired effort | Off | 50 | 75 | 100 | Field omitted |
|---|---|---|---|---|---|
| TP2 | `none` | `high` | `xhigh` | `max` | Off |
| TP3 | `none` | `low` | `high` | `max` | 75 |

TP2 also has `low` = 25. Its tokenizer endpoint reported 50 for several nested numeric overrides
that chat honored. Equal lengths hid different IDs. An unmapped OMP “off” sent `minimal`, turning
thinking on. Conversely an immediate closing delimiter can consume one reasoning token with no
visible reasoning. Inspect the [client mapping](TROUBLESHOOTING.md#thinking-mode-surprises).

On four coding tasks, solo and together, **each engine passed 8/8 at 50**. All seven higher-effort
misses used all 16,384 output tokens. At 100 neither returned the cache-review implementation in
either pattern. A separate 32,768-token solo retry at 75 passed on both; TP3 used 17,561. Keep
the initial failures. Four tasks are a reason to try 50 here, not to change server defaults.

### Distinguish repeatability, loss and correctness

1. **Repeat the control.** Greedy decoding picks the highest score; near-ties can change winners
   before sampling. In E21, D0 diverged from itself. For row corruption use
   `scripts/verify-batch-consistency.py --same-prompt` at each width (minimum common prefix 40
   characters). Distinct prompts changed `Mercury -` to `Mercury –` on all three controls. Passing
   the prefix test doesn't promise identical entire continuations.
2. **Score fixed tokens.** Teacher forcing feeds the same prefix for each comparison. Average the
   paired changes in negative log likelihood, `−log p(actual token)`. Positive ΔNLL means worse.
   Inspect the per-token distribution, standard error and per-document changes with
   `scripts/nll-score.py --compare`, not just the first flip from `scripts/greedy-logprobs.py`.
   Group windows from the same document together. One text cannot estimate between-text variance.
3. **Run the affected path.** [T3.28](../evidence/t328/README.md) saw zero of 65,653 scores move
   between D0 and D4 on streamed prefill: it bypasses KT. Forcing the CPU path moved 65,217 scores
   but changed mean loss by only +0.00066 nats/token (document-clustered SE 0.00225). The earlier
   4,795-token test touched deferral only in its 699-token tail. A zero on the wrong path proves little.
4. **Change one dimension.** E34d found a score discontinuity around `37 × 128` input rows, even on
   the first 3,000 fixed tokens. The same chunk change gave +0.0067, −0.0029 and +0.0053 on three texts.
   One fixture's SE (~0.0035) exceeded the 0.002 policy threshold. Eight texts put the 219 / 8,192
   trade at +0.00075 (clustered SE 0.00165). Compare exact scores within one map and shape;
   compare loss across different arithmetic. A stale 226 / 4,096 comparator repeated the false alarm.
5. **Test the answer.** [E58](../evidence/e58/README.md#what-a-loss-miss-means-for-coding) and its
   control both passed 160/164. One broke `fix_spaces` by replacing short runs first; the other's
   `decode_shift` test lacked a helper from the prompt. Keep failure IDs, original grades and
   corrected fixtures. For retrieval, vary position (*Lost in the Middle*, 2307.03172) and try
   omitting the requested fact.

### Why temperature zero didn't fix TP3

The [early sampler](../evidence/e69/README.md#the-sampler-picked-the-winner-but-the-winner-changed)
chose the maximum 8,192/8,192 times. The maximum changed. [Replaying the prefix](../evidence/e69/README.md#the-first-decode-step-already-varied-with-one-client)
showed variation even with one client. Of 29 changed programs, one changed grade. Work backward:

- Compare scores by **logical position** before sorting the selected IDs. At [layer 28](../evidence/e69/README.md#the-three-ranks-disagreed-on-a-tied-attention-slot)
  two positions tied for the final slot. Sorting survivors cannot recover the one thrown away.
  [Repeat the same graph](../evidence/e69/README.md#the-tie-fix-stopped-working-by-520-input-tokens)
  at longer lengths. Five intermediate selection sites also needed the same tie order.
- Freeze positions, then vary KV writer and reader separately. [Seven changed cache entries](../evidence/e69/README.md#a-few-changed-cache-entries-reached-hundreds-of-queries)
  were read 917 times and changed 848 attention rows. Check the last query before blaming the answer.
- [Batch invariance](../plan/RESEARCH.md#why-keep-testing-hyperflare-on-three-cards) asks whether
  regrouping work changes scores. [Two paths agreed offline](../evidence/e69/README.md#fixed-arithmetic-repeated-the-first-token-offline)
  after arithmetic changes, yet three winners changed from the old consensus. Replay full continuations.

The [E71 target](../evidence/e71/README.md#repeat-the-same-work-before-comparing-different-histories)
uses ordered reductions, stable cutoffs and lowest token ID on a tied allowed maximum at explicit
zero. It reproduced HumanEval 160/164, stricter HumanEval+ 151/164 and GSM8K 1,277/1,319 twice.
Generating history and prefilling identical IDs can still build different caches. The inverse audit
checked 93,684 target tensors against the source after packing, padding and sharding. It excluded
the predictor. Weight fidelity, reproducibility and correctness are three separate claims.

## 10. What each experiment teaches you

These are **comparisons within experiments**, not a progression of current speeds. Early trials
used other models, checkpoints, clocks, context sizes and kernels. Use §0 for the two standard
recipes. [EXPERIMENTS](../plan/EXPERIMENTS.md) has the protocols and [ROADMAP](../plan/ROADMAP.md)
the decision history. E1–4 measure the paths in §§3 and 7; E12–13 and E20 explain the kernels in §§4–5.

### E8, E14–16: what transferred from other models?

| Earlier two-card model | Result | Why it matters |
|---|---|---|
| [E8 V4-Flash NVFP4](../evidence/baseline-v4-flash/) | 89 tok/s without drafts, 171–239 with DSpark at 40–63% acceptance | Output content changed acceptance. At C8 summing client rates gave 1,239 tok/s when wall rate was 277. |
| E8b power sweep | 250 W cost ~11% of prefill but little decode. Eight minutes at 300 W reached 88 °C and ~6% lower clocks than bursts. | Decode drew 228–251 W. More allowable watts only help when clocks or work per second change. |
| [E14 GLM-5.3 EXL3](../evidence/e14-glm53/) | C1 drew 256–259 W. At C16, 325 vs 300 W added 9% decode; on V4-Flash it added none. | EXL3 decodes trellis weights on the SMs. Native NVFP4 uses tensor cores directly. Same storage width, different compute cost. |
| E15, T2.4 | V4-Flash left 5.7 GiB/card for KV after 83.2 GiB of weights. Recovering a 0.49 GiB graph allowance gave 1.18M pooled tokens. | A 1M maximum and 16 admitted slots don't mean sixteen 1M requests. |
| E16 | GLM's 2.83M-token pool ran ~20 of 32 clients. Each short request used 4.9%; C32 gained ~1% over C16. | Attention blocks omit ~0.8 GiB of fixed recurrent state per sequence. Check running vs waiting under load. |

Their prefill curves crossed: V4-Flash vs GLM measured 7.8K vs 4.2K input tok/s at 32K but 1.9K
vs 3.8K at 1M. Token counts differed by 16% on identical text. Compare elapsed time on the same
fixture and report actual token counts. See vLLM `kv_cache_utils.py`, `design/cuda_graphs`, the
Mamba-2 state dimensions and the automatic prefix caching and speculative decoding metrics docs.

### E5–7, E17–22: fitting weights was only the start

**Read the installed image.** E5's stock offload flags weren't a working hybrid. E6 found SGLang
already had both V4.1 and `KTEPWrapperMethod`. The image label pointed to `da64c5cb`; two forks'
`kt_ep_wrapper.py` files had 393 vs 6,212 lines. Reuse the existing wrapper rather than port the
model. Compare the [overlay](../patches/sglang/README.md) with vLLM's quantization dispatch
(`VLLM_MOE_FORCE_MARLIN`, issue #30135) and llama.cpp's `-ot` tensor overrides and GGUF spec.
An accepted flag doesn't establish which code actually ran.

**Measure the right CPU operation.** [E6 stage 0](../evidence/e6-stage0-cpu-expert-gemv.json)
measured 10 GB/s for a BF16 sum with conversions. An INT8 dequantization with tensor temporaries
ran 8× slower than the BF16 matrix-vector multiply (GEMV) it was meant to represent. The GEMV
reached 94 GB/s. In [E17](../evidence/t36b-kt-one-layer/), repeating the same six experts yielded
160 GB/s because part fit in L3. Fresh IDs gave 127 GB/s, consistent with E1b. Compare against
`scripts/test-kt-one-layer.py`: a forwarded class attribute doubled the 1.5 routing scale, and
`float8_e8m0fnu` needs a `uint8` view for bit operations. Neither error had to crash.

**A mask isn't a memory saving.** KT allocated ~8 GiB per layer for all experts regardless of
`gpu_experts_mask`. Renumbering the CPU subset cut that to ~3.4 GiB/layer (~21.8 MiB/expert in
that layout). Even then, keeping both Engram tables in RAM alongside the CPU experts wouldn't fit
in 256 GB. Hence E18's file-backed tables (§7) and E7's question: *which* experts belong on GPU?

**The first working V4.1 server (E19)** took ~71 ms per decode step and ~75 s to first text for
16K. The obstacles included `libnvrtc`, SM120 defaults that skipped DeepGEMM's FP4 index metadata,
dataclass outputs at graph boundaries and page sizes. A compressed pool uses `page_size // ratio`:
256 / 128 / 64 / 2 rows for ratios 1 / 2 / 4 / 128. FlashInfer's path compiled only 64 and 2.
E20 fixed dense FP8 (§5.1), leaving two different CPU costs:

- **E21, decode.** The launch threads waited ~0.2 ms to run against 17–34 ms of GPU idle. Fewer
  workers didn't remove it. Read field 2 of `/proc/<tid>/schedstat` and involuntary switches, not
  just the run queue. D4 hid work (early C1 31.6 → 38.5 tok/s) once the compact loader's `−1`
  marker stopped reaching `scatter_`. E26 later measured the bandwidth cost directly.
- **E22, prefill.** CPU execution gave 216 input tok/s. Streaming each layer's weights to both
  GPUs gave 837 at 4K chunks and 1,375–1,404 at 8K. The original **export** copied and converted
  scales at 28.7 / 51.8 GB/s with 8 / 16 threads, below the memory ceiling and scaling with cores.
  At ~4.6 s fixed per chunk, doubling rows didn't double speed. [T3.39](#three-gpu-gaps) later
  removed this export. A reported 1,024-token crash was actually 664 rows on the CPU path.

### E23, E24: drafts exposed faults in ordinary decode

In the early 208 / 176 split, the three predictor stages fit (~3.85 GB/rank), but verification
billed the CPU for each row whether the target accepted it or not. K=2 tied C1 off (36.1 vs 36.0
wall tok/s); K=5 lost at C1 (30.1) and C4 (30.0 vs corrected 47.0). This isn't the later compact
verifier. **Discard pre-patch C3/C4 from E19 through E23 R0**, including comparisons against them;
the K=2 C4 result is unverified. See [Bug C](#bug-c-when-scaling-looks-too-good) for the proof.

E24 taught us to separate the failing kernel from the next synchronization. A device assert can
surface at an innocent Engram lookup and kill the CUDA context, not just one request. A GPU read
100% / P0 / 94 W after Xid 43 with no process and still ran at full speed. Check driver errors,
not utilization alone. `CUDA_LAUNCH_BLOCKING=1` is a diagnostic, not a timing configuration.
Unwritten FP8 E4M3 scratch can contain `0x7F` or `0xFF`, both NaN.

The [isolation test](../evidence/e24-nan/c10/README.md) injected a NaN at layer 20 during C4 replay.
The sampler outside the graph flagged the bad row, sanitized the values and sent the flag with
the existing token copy. One `500 NonFiniteLogits`, three complete answers and a healthy next
batch. A host sync inside capture had broken the probe itself. Isolation limits damage; it doesn't
identify the producer. Compare surviving answers to their own references: word ratios penalize code.

### E25: what limited the eight memory channels?

[Source-level bandwidth tests](../evidence/e25-dram-revalidation/) covered streaming, random
21.8 MiB expert reads, page sizes and concurrent DMA. Two threads and eight on one CCD both read
~62 GB/s. With both CCDs, KT-shaped reads reached 120–125. Changing 4 KiB pages to 2 MiB moved
~1%. The following are **historical trials on one CPU**, not settings to copy.

| BIOS trial | Observation | Inference |
|---|---|---|
| [Boot 1](../evidence/bios-trials/2026-09-22-boot1-t1bd/) | Fabric latency settings raised single-thread reads 39.9 → 55.0 GB/s. Socket stayed ~125; C1 36.0 → 36.3. | The saturated link, not first-read latency, set the limit. |
| [Boot 2](../evidence/bios-trials/2026-09-23-boot2-t2a-jedec/) | EXPO 6400 → JEDEC 4800 dropped each CCD 63 → 56 GB/s; KT took 11–13% longer. | Auto fabric settings can follow memory speed. More than 300 GB/s nominal was still available. |
| Boot 3, EXPO restored | `scripts/hsmp-clocks.py` read FCLK 2000, MCLK 3200 MHz through `/dev/hsmp`. Controller traffic reached 174 GB/s while cores read ≤125. | Check the running kernel's `hsmp_acpi` interface. Controller traffic and CPU reads aren't interchangeable. |
| Boots 4–5 | FCLK 2100 at Auto voltage passed training but logged ~500 corrected GMI PCS machine checks/s, zero DRAM EDAC. | Stop. POST and DIMM ECC missed the interconnect fault. |
| [Boot 6](../evidence/bios-trials/2026-09-23-boot6-t3m1-memclk6600/) | DDR5-6600, FCLK held at 2000: still 62.7 GB/s per CCD. Latency-sensitive reads fell 7–10%. | Faster DIMMs alone didn't help. |
| [Boot 7](../evidence/bios-trials/2026-09-23-boot7-t3f1v-fclk2100-vddg1050-vsoc1200/) | Separately approved 2100 trial, VDDG 1050 mV / VSOC 1.20 V: zero MCEs in 45 min. 66.4 GB/s per CCD, 132 socket, C1 +3.1%. | Link bandwidth followed FCLK. The trial cost ~65 W more in decode. |
| [Boots 8–9](../evidence/bios-trials/2026-09-23-boot9-t3f1v-floor-vddg950-vsoc1050/) | Same clock at 950 mV / 1.05 V: unchanged bandwidth, idle 87–92 → 64–68 W. | Validate bytes under stress as well as speed. |
| [Boots 10–12](../evidence/bios-trials/2026-09-23-boot12-slot3-2nd-cold-boot/) | 2200 reached GRUB but not Linux at either tested voltage. A second clean cold boot at 2100 qualified slot 3. | The observed ceiling belongs to this sample and test limits. Keep outliers and their reruns. |

### E26–27, E37, E44–46: cores, scheduling and deferral

**Count physical cores.** In [E26](../evidence/e26-single-user/), 14 / 16 / 24 / 30 workers gave
33.3 / 33.8 / 29.9 / 4.9 C1 wall tok/s. KT spins for 50 ms before sleeping, so 15.6–15.8 of
16 threads looked permanently busy. Extra spinners starved GPU launch threads. HSMP showed
~98 GB/s over a whole C1 step, ~106 at C4 with ~3.1× the bytes. D0 moved similar bytes at only
64.5 GB/s: less overlap. Capturing C3 explicitly instead of padding to C4 raised summed C3 from
38.3 to 49.0 tok/s. In the E27 soak, C2 sat between C1 and C3 as expected once Bug C was fixed.

**Pin the right threads.** Restricting the whole container to CPUs 0–15 slowed one-row KT ~10×;
restricting it to one CCD roughly halved bandwidth. [E44](../evidence/t341/README.md) found C4
alternating between ~106 and ~123 tok/s. A forced scheduler collision gave 33.8.
[E46](../evidence/t352/README.md) instead started host threads on SMT siblings 16–31 and let KT
pin its own workers back to 0–15. C4 reached 123–127, C1 stayed flat, prefill lost ~1–2%.
The CPU numbering is host-specific. Background compaction is a separate effect (§11).

**D5 and D6 didn't earn the default.** The earlier D5 crash didn't recur over 63K tokens after
Bug C. But solo repeats shared just 39 characters, even after clearing the prefix cache. D5's
+4.7% C1 came with +0.00287 nats/token on the small fixture, over policy but imprecise (§9).
D6 can delay even the top expert. E21 measured +0.23 nats, 982 positions worse vs 456 better;
D4 had 144 worse vs 149 better. A clean 141K-token D4 soak qualified the tested path only.

### E28–32: what does another GPU expert buy?

**E28.** A memory fraction alone sized KV for 1,933,056 tokens when four 32K slots admitted only
131,072. Capping by admitted context plus slack recovered 2.7 GB/rank. In the [placement test](../evidence/t36g-placement/),
208 → 226 resident experts per layer removed 10.2% of CPU bytes and improved C1 / C4 wall rates
6.3 / 9.2%. The last four cost 1.28 GB of weights but 2.16 GB at peak. See §11 for the 32K fit trap.

**E29.** [Repeating the same map](../evidence/t36g2-placement-r2/) gave identical loss. Switching
from 208 to 222 / 226 / 230 gave +0.0055 / +0.0018 / +0.0088 nats/token. A route can be unchanged
yet rounded differently across tiers. Cutting prefill chunks 4,096 → 2,048 cost 40% (860 → 514
input tok/s at 16K). Reducing the *logprob* chunk instead freed memory without changing scores.

**E30, B2.** [Reading pinned host weights over unified virtual addressing](../evidence/t318-b2-prototype/README.md)
worked bit-for-bit under capture at 39–41 GiB/s per link. It gained only 2% end to end. One expert
cost 0.21 ms across PCIe vs 0.146 ms on KT, already partly hidden by D4. Without a decode-only
guard, 13 input tokens hit most of the 40 assigned experts and TTFT rose from 0.61 to 2.5 s.
Two additive bandwidth paths don't automatically give additive throughput.

**E31–32.** [mlx-stream](research/EXTERNAL-RECIPE-EVALUATION-MLX-STREAM-EXL3.md) streamed 3.0-bit
EXL3 weights from SSD once per ~134 ms verification step. Five tokens per step looked like one
token per ~23.6 ms here. A miss on our path costs CPU work. [Adjacent-layer route overlap](../evidence/e31-lookahead/README.md)
was 2.2% vs 1.6% chance, nowhere near the 90% threshold for reusing those IDs. Even 3.0 bits
left ~204.5 GB of experts. [E32](../evidence/e32-humaneval/README.md) recorded 161/164 greedy on
the old 4,096-chunk hybrid vs their published 158/164. Different stacks and graders don't isolate
quantization. See mlx-stream `docs/lookahead-predictor.md` and Eliseev & Mazur (2312.17238).

### E33–35: what made long contexts fit?

[E33](../evidence/e33-context-ladder/README.md) used a fresh server per context size and stopped
at the first failed check. The 128K solo failure wasn't KV: a `[4,096 rows, prefix]` FP32 score
matrix alone takes 2 GiB at 128K and 16 GiB at 1M. An in-place `masked_fill_` still materialized
a 448 MiB boolean comparison at 110K. The failed allocation names only the last request for space.

| E34 change | What it fixed | Why the next failure was different |
|---|---|---|
| [Tile query rows](../evidence/e34-indexer-memory/b/README.md) | Independent rows need no merge. 16K prefill 842 → 1,048 tok/s. | Raw top-k order changed on 1,000/1,000 rows. Logits and selected sets matched; the caller sorts. Test a mask that actually excludes blocks. |
| [Store block candidates](../evidence/e34-indexer-memory/b-ii/README.md) | 1 GiB → 128 MiB mask at 262K. Solo 262K passed without moving experts. | At 512K the pool silently capped at 505,856. HTTP 400, not OOM. Compare startup `full_token` with the requested size. |
| [Publish block IDs](../evidence/e34-indexer-memory/e-i/README.md) | Up to 2,048 int32 IDs = 8 KiB/row even at 1M. A bitset takes 16 KiB there. | Send `−1` padding to a spare column; clamping to zero races a real block-0 selection. Lower live bytes needn't lower the allocator peak. |
| [Change the placement and chunk](../evidence/t329/README.md) | 226 / 4,096 → 219 / 8,192: TTFT 286 → 193 s at 253K, 596 → 369 s at 508K. | Giving back seven always-resident experts paid for a temporary twice as large. [16K chunks](../evidence/e34-indexer-memory/d-iv/README.md) needed 205 experts for +22% prefill and −4.4% C1. |
| [Reuse a 980 MiB workspace](../evidence/e34-indexer-memory/d-v-i/README.md) | At 306K, 499 MiB free plus 1.87 GiB fragmented couldn't satisfy one allocation. Reuse got to 680K. | Reserving once cost ~0.95 GB after capture. It removed fragmentation, not bytes. The next failure was a 332 MiB index. |
| [Shrink temporaries](../evidence/e34-indexer-memory/d-v-ii/README.md) | Page + offset indexing cost 16 rather than 512 B/token to gather 64 B. Then remove 640 MiB and 234 MiB conversion copies. | 1M solo finished. The 64K × 4 trough improved ~0.67 GB while free memory after capture stayed flat. |
| [Grow allocator segments after capture](../evidence/e34-indexer-memory/d-v-a/README.md) | A 320 MiB request failed despite 1.05 GiB reserved but unallocated. `empty_cache()` freed zero split blocks. | Enabling growth before capture broke legacy CUDA IPC for all-reduce. After capture, four 253K requests completed, but 114 mapping retries showed little margin. |

[Memory traces](../evidence/e34-indexer-memory/e-ii/README.md) explain why extrapolating two samples
failed. A 2.6 GiB jump at 128K was 99% inactive cached blocks. Reserved memory rose only 174 MiB
from 128K to 508K. Measure `memory_allocated`, reserved and inactive bytes separately. The last
chunk's row count also matters: a retained mask scales with *last rows × prefix*, not prefix alone.

**E35, rejected.** [Bounded replay](../evidence/e35-bounded-replay/README.md) ran layers 21–39 on
only the last 128 rows. Prefill improved 34–39%, but flooring the window there dropped history:
+1.13 nats/token fresh and +0.055 on extensions. Prefix hits are page-aligned; a “one-token turn”
can extend 1–256 rows. The shortest turns lost most (+0.29 at 1–8). Refusing prompt scores inside
the forward killed the scheduler. Validate requests before admission and score affected shapes.

The [2,560-row retry](../evidence/e35ii/README.md) covered the full fresh receptive field
(`128 × (19 + 1)`, ΔNLL +0.0003) but still missed on extensions (+0.0514). The streaming pipeline
had to handle a changing row count while transferring the same weights per layer. Prefill **lost**
21–32%. Neither version shipped. The [TensorFold assessment](research/TENSORFOLD-ASSESSMENT-2026-10.md)
also found that several proposed ports were already present as unused options; copying a tuning
table without an end-to-end test wouldn't establish a gain.

### E38–42, E45: did the same attention positions survive?

The TP2 investigation separated three different sources of drift. Compare **scores, selected set,
order, then output**. A change in a later quantity doesn't identify the first one that moved.

- [E38](../evidence/t315b/README.md) found two order-sensitive reductions. Disabling FlashInfer's
  fused expert finalize stabilized short repeats. Sorting the selected 512 KV slots before sparse
  attention helped longer ones. KT itself repeated with 8 and 16 workers. SGLang's global
  deterministic mode couldn't start on this backend.
- [E39](../evidence/t315c/README.md) found that `topk_v2` broke boundary ties by atomic arrival order
  and truncated a threshold bin at 2,048 candidates. [E41](../evidence/t315d/README.md) refined a
  score/position key byte by byte. All 38 tie cases passed. The 14,775-token prompt still sometimes
  changed log probabilities. Fixing a real offline bug didn't explain the live result.
- [E42](../evidence/t315e/README.md) fingerprinted each rank, layer and step. At layer 36, positions
  4,971 and 10,595 tied at −1.1060476 for slots 512/513. One rank sometimes chose differently;
  the next reduction spread that difference. All 12,800 offline replays chose 4,971. Token IDs
  stayed the same while log probabilities changed near token 109. Preserve the serving context.
- [E45](../evidence/t351/README.md) forced the normally unused cluster path and checked stock first
  (288 passed). The rewrite failed 156 tests there. Local reductions, one published slot per rank
  and a final cluster barrier prevented lost updates and reads from an exited CTA (302 passed).
  Name which kernel variants your tests actually dispatched.

### E56–58, E73: why keep a fixed expert map?

**Placement pays when it removes CPU reads.** The [route recorder](../evidence/t38/README.md)
initially returned all zeros: even text took `vision_topk`, bypassing the hook. Check totals against
six selections per layer. Using IDs 0–218 as the GPU set sent 42–46% of real routes to CPU, close
to random (`165/384`). The busiest expert could see 13–16× the mean. [EL8 mix](../evidence/t38b/README.md)
uses published counts to permute expert weights, router rows and both biases together at load.
On that earlier test, CPU share fell from ~42% to ~15%. Summed decode rose from 42.4 to 58.0 tok/s
at C1 and from 55.8 to 123.9 at C4 without extra VRAM. Large prefill still streams the whole host set.

**Hold out prompt families, not just runs.** [A local fit on 89K tokens](../evidence/t38c/README.md)
lost to EL8 on unseen families (16.4 vs 13.3% CPU decode routes, 26.8 vs 15.0% prefill).
[E56](../evidence/e56/README.md) nearly halved CPU routes on new code reviews but nearly doubled
them on thinking math. Five GPU selections out of six can still leave a layer waiting for the sixth.
In [E57](../evidence/e57/README.md) both specialist maps won every fixed C4 coding batch. Neither
finished HumanEval generation sooner.

**Moving experts during service changes state beyond the weights.** [E58](../evidence/e58/README.md)
moved the right bytes but left the captured router unchanged as a negative control. Replay returned
wrong output. Drain both ranks, including deferred CPU reads, update the stable route table in place
and finish both weight slices before resuming. Even a correct exchange changes rounding.

| State to test | What a final score would miss |
|---|---|
| [Route history](../evidence/e58/README.md#automatic-placement-under-load) | C4 inherited 471 swaps from C1 after a prefix flush. CPU selections fell from a counterfactual 60,343 to 38,858 of 430,080 without a single new move. |
| [Intermediate placement](../evidence/e58/README.md#starting-from-el8) | After C1, ΔNLL was +0.002305 twice. Checking only after C1 then C4 passed. More moves cut CPU share 10.44 → 8.20% without saving wall time. |
| [Rollback](../evidence/e58/README.md#automatic-placement-won-at-four-streams-and-carried-over-to-one) | Reversing 965 or 967 moves took part of a third 448-token reply. All three changed despite exact scores afterward. |
| [Reset alone](../evidence/e58/README.md#idle-time-hides-transfers-but-cannot-recover-a-lost-prefix) | Flushing unchanged EL8 took under 1 ms. Recomputing 768 tokens cost the next user ~1.7 s and changed text. |
| [Queued caller](../evidence/e58/prefix.jsonl) | Preserving the first prompt's pages didn't let the next publish page four. Repeating the second took 1.11 vs ~0.50 s. Verify actual hits, not text alone. |

[E73](../evidence/e73/README.md) counted jobs **due**, including inherited work. That predicted wait
better than counting routes. Even perfect foresight and free moves in the two tested windows left
8.203–8.270% on CPU, above the 8% threshold. That's a bound on these policies, not all placement.

### E59–60: why keep the CPU kernel and 1,024-row cutoff?

**Count work at the boundary you can remove.** At C4, only 1.25% of layers had no calculation or
collection. [31.66% of individual jobs](../evidence/e59/README.md#an-empty-job-is-more-common-than-an-empty-layer)
were empty. Skipping those still left copies, callbacks and waits. Combining callbacks helped more
consistently. Even splitting total routes evenly gave both pools work in just 13% of nonempty
single-stream jobs.

- [E59c](../evidence/e59/README.md#faster-row-execution-exposed-a-kernel-opportunity) grouped rows
  by expert but still unpacked weights per row. The fast single-row kernel changed dot-product
  pairing. An ordered lookup preserved outputs and saved ~11% in replay. [Live](../evidence/e59/README.md#live-throughput-missed-the-repeatability-target),
  all 16 C4 batches started sooner but only 11 finished sooner.
- In [E60b](../evidence/e60/README.md#e60b-qualification-against-the-shipped-image), 31/32 short C4
  batches finished sooner. One HumanEval run took nine seconds *longer* as stream rate fell from
  29.01 to 27.77 tok/s. [E60c](../evidence/e60/README.md#e60c-change-only-the-callback) matched
  28/28 responses with the same first request, 0/36 when it changed. [Fixing arrival order](../evidence/e60/README.md#e60c-follow-up-fix-the-first-request)
  restored repeats but reversed the speed gain.
- [E60f](../evidence/e60/README.md#the-gain-repeated-without-heavy-paging) saved ~0.9 s of TTFT at
  927 rows but under 6 ms either way above the cutoff. In the [fourth pair](../evidence/e60/README.md#the-fourth-pair-started-sooner-and-finished-later),
  161/164 tasks started earlier and just 56 finished earlier. Saving 7.56 s of overlapping startup
  waits didn't cover 18.44 s extra after all four began. See [compaction](#when-an-unchanged-server-slows-down).

**Find the rows that actually switch paths.** [Two waves reserved 1,536 tokens](../evidence/e60/README.md#e60b-separate-kernel-time-from-admission-order).
One supplied 1,161–1,162 real rows, the other 861–862. [Four short prompts](../evidence/e60/README.md#the-stock-control-also-slowed-down)
reserved 1,024 but supplied only 187. Check `hidden_states.shape[0]` on both ranks. A faster CPU
request can also start the *next* GPU batch sooner.

| Proposed GPU cutoff | Benefit | Why it didn't ship |
|---|---|---|
| [640](../evidence/e60/README.md#e60d-confirmation-keep-1024) | First text 21% sooner on color lists. All 65,653 standard scores matched. | The shortest standard chunk had 1,355 rows. In 78 affected windows, 65,399/65,583 scores changed. Mean loss improved but exceeded the two-sided tolerance. Only four of eight same-length scoring windows ran faster. |
| [896](../evidence/e60/README.md#e60d-natural-prompts-896-starts-faster-but-misses-pacing) | Ordinary code and prose streams started sooner. | Two gaps over 25 ms became three on solo prose, pushing p95 from 19 to 25 ms. Only 11/267 E61f batches were in range; E64 projected at most 1.25–2.95% more work/hour from direct savings. |

[Test the stream already running](../evidence/e60/README.md#the-896-cutoff-saved-a-third-of-a-second-before-all-four-started).
Changing where three arrivals ran changed 60/60 leaders at 256 forced tokens. In separate
natural-stop tests, 540/540 counting and lookup answers matched. Hashes flag a difference;
these task checks test isolation, not general code quality.

### E10, E23, E43, E61, E64: when does drafting pay?

Divide **committed tokens by the cost of proposing and checking them**. On the V4-Flash sibling,
the fifth draft still landed 40% of the time and the step averaged four tokens. In early TP2,
six verified rows could cost six CPU evaluations per expert even if the user got only two or three
tokens. [Adaptive verification](ADAPTIVE.md#how-much-should-each-stream-verify) can check fewer
positions per stream. Compare queues that refill immediately with four fixed streams and solo use.

| Alternative, not a default | Where it helped | Cost or failure |
|---|---|---|
| [E43 n-gram, rejected](../evidence/t39hb/README.md) | Copying code or tables: +60–76% solo. | Review −26%, C4 −63%. Rejected rows corrupted decode state even in eager mode. One emitted token rescored at −20.5 vs ~0 log probability. |
| [E61d TP2, 64K trial](../evidence/e61/paired-refill.jsonl) | All 16 programs passed and finished sooner despite later first tokens. | [Waiting for a finished row](../evidence/e61/README.md#e61e-a-finished-row-guard-helped-starts-but-lost-throughput) started all four earlier but lost burst throughput twice. |
| [E61f TP2 `PROFILE=adaptive`](../evidence/e61/README.md#e61f-independent-coding-agents-at-262k--4) | Packed reader, 262K × 4: 680 vs 521 correct/hour solo, 982 vs 952 shared. | 204 / 180 placement. Four agents overlapped only 38–40% of the time. Sustained C4 lost 8–29%; fresh 32K TTFT grew 473–507 ms. |
| [E64 TP3 `TP3_MTP=adaptive`](../evidence/e64/README.md#adaptive-finished-more-programs-but-started-them-later) | Temperature 1, four coding clients refilling: +34–42% correct/hour vs the **same predictor build with drafts off**. | First text 93–204 ms later. Fixed C4 stayed close. No demonstrated accuracy gain. Separate export, temperature 0.2–1 even with drafts off. Use E71 for greedy. |

Three useful controls:

1. **Exercise rejection.** The original n-gram path assumed movable KV rows; compressed rings
   don't provide that API. Its chain-only replacement passed retrieval and fixed-input scoring
   because neither exercised rejected drafts. Re-score the server's own output (`scripts/spec-consistency.py`).
2. **Check what the counter counts.** In [E64's TP2 replay](../evidence/e64/verification.md),
   favoring the slowest client lost total progress. Refitting short graph costs hurt long predictions.
   A zero bonus token matched padded zeros 139 times across 30 request-steps. The cap protected
   committed text. The reproducer changed the counter, not the installed overlay.
3. **Trace arrival to submission.** TP3's [interactive policy](../evidence/e64/README.md#keep-balanced-scheduling-for-the-throughput-option)
   couldn't interrupt submitted graphs. First text improved but throughput didn't consistently hold.
   Changed prefill splits moved 81/64,529 held-out scores; each policy reproduced itself. A
   [651 ms shared interruption](../evidence/e64/README.md#a-single-prompt-also-paused-three-streams-without-drafts)
   also occurred *without* drafts: 634 ms in a 3,584-capacity prefill graph plus 17 ms to decode.
   With no arrival, the longest common pause stayed under 10 ms. Don't charge the same wait three times.

### E72: what counts as ready?

Time from launch through a **correct answer** and separately from readiness to first user text.
[E40](../evidence/t310/README.md) found ~73 GiB of ordinary shard pages left beside ~136 GiB of
shared KT weights. Releasing those pages let Engram residency grow from ~10 to 80 GiB. The short
warmup also missed a 14 s kernel compilation. Both the page cleanup and a persistent compiler
cache matter to the first caller.

| Decision | Evidence |
|---|---|
| [TP2 serial loading](../evidence/e72/README.md#startup-and-early-serving-are-separate-decisions) | Buffered submission took 12.34 s but draining took 94.50 s in the screen. Opening shards serially still uses 32 copy workers per rank. Matched packed runs saved 59.4 and 75.3 s through the first answer. |
| Keep native, sequential stages | Run:ai saved 2.0–4.8 s for 21–24% more local reads. Two Engram shards also contain projections, so skipping both files loses weights. Overlapping CPU and GPU loading increased stalls and swap. |
| Release mappings immediately | Avoiding 40 full Python heap scans removed ~15 s of cleanup. Credit the matched 10 s end-to-end saving, not a 57.8 s difference that included an unrelated drain. Merging tactic caches saved under 0.5 s. |
| [TP2 prime once](../evidence/e72/README.md#e72e-priming-halves-the-first-user-wait-but-costs-time-at-startup) | 9,205 tokens cost ~8 s before readiness and saved 3.2–3.4 s for the first unseen prompt. A caller waiting from launch paid more overall. All three packed switch tests missed 120 s to ready. |
| [TP3 verify, no long prime](../evidence/e72/tp3.md) | 16 vs 8 verification workers saved 11.2 s in both orders, checking the same five signatures and 460.5 GiB. A 400–498 ms prime saved at most 34 ms on code and nothing on prose. Require a short correct stream instead. |

## 11. What the box has taught us so far (read this before any of the sections above)

### Three GPU gaps

**Why does one GPU look busy while the other waits?** On TP2, rank 0 collects CPU expert results.
Rank 1 can reach the next all-reduce first. An all-reduce combines the two ranks' partial results,
so neither can finish until both arrive. Read both timelines against the *same clock* and identify
the phase before treating a dip in utilization as a fault.

| What you see | What happened | What to measure |
|---|---|---|
| **1. Prefill repeatedly drops to zero** | Historical bug. Two 8K chunks × 40 layers = 80 gaps in a 16K prompt. FlashInfer recomputed workspace sizes as calls alternated between 165 streamed and 219 resident experts. | Sample the native host stack. One runner per expert count fixed the cache misses. |
| **2. A blank interval in decode** | Real dependency. After the resident expert kernel, GPU 0 may have nothing left to do until KT's results are ready for the pinned host-to-device copy. | Time the CPU join, not just the copy. Placement reduces reads; D4 overlaps work. Neither guarantees zero wait. |
| **3. GPU 1 reads 96% while GPU 0 varies from 30–70%** | Accounting. `nvidia-smi` counts a resident kernel, even an NCCL spin-wait for the peer. | Compare arrival times, busy power and wall throughput. In one C4 sample the cards drew 182 / 194 W despite 48 / 96% utilization. |

**Locate the first late input.** In [E60d C4](../evidence/e60/README.md#e60d-where-the-second-gpu-waits),
GPU 1 spent 9.44 ms per step in reductions **before** GPU 0 arrived. Only 0.45 ms elapsed after
both arrived. Of that 9.44 ms, 8.87 preceded the CPU result copies and 6.33 had no visible GPU 0
activity. The 40 copies themselves took 0.075 ms total. These intervals overlap. Adding peer wait
to CPU wait double-counts the same delay. A GPU trace alone can't divide it among math, dispatch,
scheduling and synchronization.

**How we identified gap 1.** [T3.21](../evidence/t321/README.md) found dense FP8 occupied just
351 ms of an 8.76 s prefill. The whole layer pipeline consumed 81%. A blank PyTorch host track
didn't name the native function. [T3.39](../evidence/t339/README.md) used `py-spy --native`:
88% of main-thread samples landed below FlashInfer `getWorkspaceInfo`, including exception
backtraces. The KT export join took 6–17 ms, not the whole 25–35 ms gap. Reusing a runner per
count cut host calls from ~14 to 0.1 ms and raised 16K prefill from 1,659 to 2,059 tok/s.

Fixing that exposed two more costs:

1. **Host export.** The layer period fell from 90 to 65 ms. Weight copies and kernels serialized
   for ~56 ms while KT exported for ~65 ms. Fourteen workers had helped prefill by 9% before
   the fix; now they hurt by 11–25%. One rank's Engram gather also trailed by ~300 ms, visible
   as the *other* rank's long NCCL call. Fetching the next chunk early (§7) hid most of that.
2. **Copy shape.** Giving both ranks direct access to a shared, pinned `memfd` per layer removed
   CPU export. But [the first copy measurements](../evidence/t339/window2/qual/attempt3-a8537fe7/README.md)
   showed `cudaMemcpy2DAsync` managed only 0.7 GB/s on 36-byte scale rows vs 53 on 576-byte weight
   rows. Copying whole scale blocks then slicing on GPU took 1.1 instead of 44 ms with identical
   bits. Staging fell 71 → 28.5 ms/layer. [Window 2, attempt 4](../evidence/t339/README.md) found
   34–41% more prefill throughput, flat decode and no changed corpus scores. A second staging set
   would have needed another ~1.5 GiB per rank.

**How gap 2 changed.** [T3.19a](../evidence/t319/a/README.md) recorded external CUDA events at
capture and checked unsampled replay periods; synchronizing to read events perturbs the step.
The host ran ~10 ms ahead. A 23.6 ms solo step included 7.9 ms CPU wait, 8.1 other GPU work,
2.5 exporting inputs, 2.5 resident experts and 1.8 Engram gaps. At C4 the CPU wait rose to 48.6 ms.
[After EL8 and prefetch](../evidence/t327/window1/timeline/report.md), solo took 17.3 ms with
2.2 ms exposed CPU wait; C4 took 33.3 with 13.1 ms waiting. These are earlier profiles, not a
constant per-token tax. E64's present-day D4 vs D0 comparison is in §6.

Before tuning again, check which candidates already ran. [T3.27](../evidence/t327/window1/README.md)
found 480 Triton configurations across 14 M buckets and seven shapes already explored, plus
FlashInfer tactic selection at launch. cuTile block-32 reached 97–111 vs Triton's 230–291 TFLOP/s
at large M. A matched CUDA toolchain was necessary to compile it, not sufficient to win.

### Bug C: when scaling looks too good

Early TP2 appeared to deliver ~148 tok/s at C4 for the cost of a single-row step. That conflicted
with the bytes each CPU row had to read. [Four identical prompts](../evidence/e23-spec-decode/r3/batch-consistency/)
exposed the fault: only row 0 was correct, rows 1–2 differed at character 16, row 3 answered a
truncated prompt. All the solo checks had passed. C3 padded into the bad graph; C2 was fine.

The key clue was **when the buffer was allocated**. Autotuning requested the largest shape before
the runner registered it. KT put it in one temporary pinned buffer. Capture recorded its pointers
and a later shape replaced it. At K=5 the registered sizes were 6, 12 and 18, missing `4 × 6 = 24`.
The plain four-row graph had the same lifetime bug: it reused stale results beyond row 0.

| E23 failure | Diagnostic | Prevention |
|---|---|---|
| A: wrong verify tokens | Eager acceptance 0.77 vs 0.26–0.57 captured. | Gate multi-stream overlap off for DSpark on SM120 in code, not a remembered launch flag. Inspect resolved graph settings. |
| B: illegal address after scratch grew | `positions` contained 65,792 (`0x00010100`), the freed page mask's 0/1 bytes. | Reserve by pool geometry before capture, retain old storage while referenced and reject growth of sealed keys only. |
| C: stale rows or replay fault | Log pointer, size, registered sizes and capture state from **before** autotune. | Merge registrations across decode and verification. Promote matching temporary buffers. Retire replaced ones behind an event. Assert `captured ⊆ registered ⊆ cached`. |

[Patched E23](../evidence/e23-spec-decode/r3/decode-patched-c1234.json) at 325 W, 256 outputs and
distinct prompts measured 34.0 / 40.6 / 35.8 / 47.0 **wall** tok/s at C1–4. C4 summed 50.8, or
12.7 per stream. The historical “C2 dip” vanished. Correct the comparisons that used bad data,
not only the cells containing it.

### A 32K prefill at C1 is not the worst case

At 226 experts one 32K prefill left 1.5 GB, four ~30K prompts left 779 MiB. At 230, four still
fit, then `return_logprob` killed the server: `2,048 × 129,280 × 4` bytes of FP32 logits alone
cost 1.06 GB. Reducing the scoring chunk to 512 preserved every score. One-second sampling also
[missed the trough](../evidence/t329/262k-4slot-682fc6a0/README.md): 731 / 662 MiB free in samples,
~110 / 180 MiB in server logs. Inspect allocator retries, actual token counts and all request types.

| Current capacity evidence | What actually ran |
|---|---|
| [E72 TP2](../evidence/e72/README.md) | Four near-full prompts arrived together. First tokens at 63.68 / 121.82 / 179.70 / 235.67 s, all 256 outputs each by 242.47 s. Minimum free 78 / 143 MiB. Keep both cards exclusive. |
| [TP2 overrides](../evidence/e72/README.md#context-overrides) | 64K × 4, 512K × 1 and 1M × 1 passed. At 1,022,456 actual tokens, retrieval took 443.48 s to first text. Recheck the shortest input: 95% of a reduced target can be under 95% of the window. |
| [E69 TP3 pool sizing](../evidence/e69/README.md#four-full-contexts-need-more-than-four-windows-of-cache) | 8,192 pages × 128 tokens fit four windows on paper but queued the fourth. With 8,704 pages (1,114,112 tokens), snapshots took 457 extra pages, leaving 55. No host KV. |
| [E71 TP3 target](../evidence/e71/README.md#four-slots-served-the-full-load) | Four clients each used 261,120 input + 1,024 output tokens. All four streamed together for 10.25 / 10.34 s. With 16 clients at ~125K each, four ran and twelve queued. The last client waited 95.58 s for text. |

Both standard builds retrieved 6/6 planted facts through the tested solo 1M window. With the fact absent,
TP3 invented one in 1/40 trials at 32K and 3/40 at 262K. Finishing, overlapping and answering
correctly are independent checks. Follow stress with a mixed soak, cancellations and a replacement.

### When an unchanged server slows down

One patch seemed responsible for alternating fast and slow C4 periods. [27,344 matched gaps](../evidence/e60/README.md#slow-periods-occur-on-both-images)
showed them on both images. Compare the same replies at the same positions, vary launch order and
placement, and repeat without probes. Don't discard slow controls after seeing the results.

- [Free isn't contiguous](../evidence/e60/README.md#e60f3-large-free-blocks-separated-the-ten-coding-runs).
  Two runs had ~57.6 GiB free but 478 vs 2,843 large blocks. Only the former slowed repeatedly.
  `compact_stall` counts direct stalls, not background `kcompactd0` activity.
- [All 16 workers kept running](../evidence/e60/README.md#e60f13-compaction-tracked-slower-decode-across-scheduler-placements).
  Four streams took 15.5% longer as socket bandwidth fell 15.4%; bytes per update barely moved.
  [Identical replies](../evidence/e60/README.md#e60f3-identical-replies-slowed-during-compaction)
  slowed 12.3–13.0% between updates. Rank 0's CPU join accounted for 3.57 of 3.82 extra ms per
  matched step. That locates the delay, not its cause inside the CPU path.
- [Delaying cleanup](../evidence/e60/README.md#e60f3-delayed-cleanup-stopped-during-prime) hit
  56 ms of full memory pressure despite 86 GiB available. PyTorch's [allocator controls](../plan/RESEARCH.md#which-memory-controls-reach-tp2)
  don't manage KT's 136 GiB of directly registered weights. Keep normal cleanup before prime.
  Serial loading didn't fix compaction. [E72](../evidence/e72/README.md#close-the-phase-7-compaction-investigation)
  estimated 2.4–7.6% extra wall time over whole replays, not a recoverable speedup. E64's full
  workload projection stayed under 5%. Keep passive measurements, not a host change.

### Make a change reproducible

**At the CPU boundary.** Keep rank 0 responsible for KT. Validate BF16 hidden states, int64 IDs,
FP32 weights, device, shape, contiguity, TP topology and `0 ≤ D < top_k` without a host sync.
`copy_` can silently cast. [T3.19b](../evidence/t319/b/README.md) replayed adjacent layers because
`result(L) = immediate(L) + deferred(L−1)`. All 14 pairs matched. Replaying only L differed 13/14
times; the exception had nothing deferred.

**At the loader.** [T3.19c](../evidence/t319/c/README.md) separated providers, leases and coordinator
per model runner. KT fills a class-level loader slot in the wrapper constructor, before `load_weights`.
A stub with an empty slot missed the layer-0 failure. Release the plain loader; reject a stale compact
one. [T3.19d](../evidence/t319/d/README.md) tested the prefill pipeline's four buffer states and two
barriers per layer. Old and new both reached 1,823 tok/s warm on the same host. Comparing different
machine states had looked like a regression. [Removing an unused path](../evidence/t316j/README.md)
left 65,653 scores unchanged but C1 still varied 0.9%. Allow for run spread even after a no-op.

**At the build.** `pip --no-deps` doesn't exclude vendored files. KT 0.7.0.post4 replaced `deep_gemm`
and `sgl_kernel` with incompatible copies. Check the wheel's RECORD and `config/prune_wheel.py`.
`ldd` and `readelf` reveal dynamic dependencies, not static cudart. A CPU-only rebuild loaded all
40 arenas, then failed graph warmup without `submit_with_cuda_stream`. Match release flags
(`CPUINFER_USE_CUDA=1`) and check bindings in `config/kt_smoke.py`. A local sibling checkout isn't
a distributable dependency: [PROVENANCE](../PROVENANCE.md) and the patch-series test pin a tree
that a clean checkout can reproduce.

**At launch and in the harness:**

- [T3.24](../plan/TASKS.md): check `qualified.env` against the registry. Apply developer-only
  restrictions **after** environment overrides. Always-on settings must actually reach the
  container. Inspect `--print` and the resolved line; an unrecognized dry-run variable once
  started a real server. Assert stdout separately from CPU-count warnings on stderr.
- [T3.35](../evidence/t335/clamp/README.md): reserving 128,000 outputs left only 134,144 input
  tokens at 262K. Clamping output doesn't shrink the prompt. One review grew to 262,282 input
  tokens; even summarizing needed a model call. Tell clients the real window and compact early.
  With 92% prefix hits, solo review still spent ~35 of 43 minutes decoding.
- [Check credentials](../evidence/e71/README.md#switching-recipes) in logs as well as arguments
  and container inspection. Use the read-only key file and rotate older exposed TP2 keys.
  Test authenticated service after a restart; the conversation cache doesn't survive a switch.
  DNS and first-use TLS can lag server readiness (the T3.35 public DNS record took ~14 minutes).
- A [stale readiness driver](../evidence/t339/window2/qual/attempt2-double-run/README.md) adopted
  a replacement server and ran the benchmarks twice. Match the container ID and expected live
  request count. Reap samplers on exit; an old writer can leave holes in a reused output file.
- Stamp every served report with `scripts/evidence_manifest.py`. Scrub embedded home paths through
  the writer, not by editing a hashed manifest. Check tracked files, not just local existence:
  one `*.log` rule hid 29 evidence logs. Generate headlines from a single stamped run per row;
  keep the comparator with the protocol so reruns can't inherit an old test's baseline.

## Keeping this current

When evidence changes a decision, replace the old conclusion where the decision is taught. Keep
the counterexample, workload, relevant numbers and a link to the run. Put launch history in the
evidence directory, not in another copy of the table.
