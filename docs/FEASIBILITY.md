# Where Flash-1214 fits

**The routed experts alone need 268.95 GiB.** Two 96 GB cards expose 191.19 GiB combined. Moving the lookup tables to host memory saves 188.83 GiB, but still leaves more expert weights than two GPUs can hold. A third card lets Hyperflare keep every expert in VRAM.

| Measured placement across 40 layers | [TP2](../evidence/e72/README.md#tp2-freeze) | [TP3](../evidence/e71/README.md#four-slots-served-the-full-load) |
|---|---:|---:|
| GPU-resident routed experts | 8,760 | 15,360 |
| CPU-resident routed experts | 6,600 | 0 |
| Engram tables | Both on NVMe, cached by Linux | One in RAM, one on NVMe |
| Smallest sampled free space on a card, drafts off | 78 MiB | 2,948 MiB |

Both defaults served four 262,144-token windows on the [test host](HARDWARE.md). Those free-space readings are minima from different workloads. Check the whole run, including startup and long prompts, before adding another process.

## What the checkpoint weighs

The original [shard headers](../evidence/budget-upstream-bf16fp8.json) and [1214 audit](../evidence/e51/README.md#the-host-could-read-weights-that-docker-could-not) give the same total: 510,286,023,000 bytes across 48 shards. These are file sizes for the tensors. Runtime layouts, workspaces and the KV cache change the memory bill.

| Component | GiB | Use |
|---|---:|---|
| Routed experts | 268.95 | MXFP4, one UE8M0 scale per 32 weights. Each token selects six of 384 experts per layer. |
| Engram tables | 188.83 | FP8 rows with scales in layers 1 and 14. Each token needs 48 lookups of 264 bytes each. |
| DSpark | 7.39 | Three prediction stages for optional drafting. |
| Attention | 4.80 | Includes the indexer and compressor. |
| Embeddings and output head | 2.47 | Separate from Engram. |
| Shared experts | 1.32 | Separate from the routed count. |
| Vision encoder and aligner | 0.90 | Image processing. |
| Remaining projections, router, connections and norms | 0.59 | Other model weights. |
| **Total** | **475.24** | Before any export or runtime transforms. |

[NVIDIA’s NVFP4 conversion](../evidence/budget-nvidia-nvfp4.json) uses twice as many expert scales and needs 491.06 GiB. The [399.90 GiB alternative](../evidence/budget-libertai-nvfp4.json) shrinks Engram too. Neither recipe needs a new quantization or prunes experts. [REAP-inspired profiling](../evidence/e73/README.md) evaluated placement only.

## Why TP2 uses CPU experts

The [fixed map](../config/expert-map-el8-mix-219.json) keeps 219 experts per layer on the GPUs. The other 165 share host memory across the two ranks. That split describes storage. Hot experts see more traffic, so the CPU handles less than 165/384 of the selections in typical decode traces.

| Work | Where the 165 experts run |
|---|---|
| Decode and short prefill | CPU workers compute selected experts. Deferral overlaps some of that work with the next layer. |
| At least 1,024 uncached prefill tokens | The GPUs stream host weights one layer at a time. Each transfer serves many tokens. |
| Optional [adaptive TP2](CONFIG.md#choose-a-tp2-profile) | The map changes to 204 GPU and 180 CPU experts to fit the draft stages. |

Streaming weights during decode looked promising because [CPU and GPU memory reads overlap](../evidence/e4b-dram-contention-cpu-vs-dma.json). The [live split](../evidence/t318-b2-prototype/README.md) gained only 2% at 40 streamed experts per layer and lost 3% at 60. The relevant cost is how long the GPU [waits for results](../evidence/e64/architecture.md), not how many bytes the CPU reads.

### Option E — Three GPUs: native TP3 or hybrid

[Hyperflare splits each expert](../evidence/e69/README.md#resident-experts-still-leave-work-for-the-host) into three equal slices of 768 channels. Attention needs a different split. Its 64 heads form eight groups. GPUs 0, 1 and 2 take **3, 3 and 2 real groups**. Padding gives the last GPU a matching shape. All three work on the same layer and combine their partial results.

The pinned SGLang path requires [equal attention partitions](https://github.com/sgl-project/sglang/blob/da64c5cbb8cf6bfd39be19da43573fdfd484c43a/python/sglang/srt/models/deepseek_v4.py#L865-L886). Neither 32,768 nor 8,192 divides by three. Its [V4.1 validator](https://github.com/sgl-project/sglang/blob/da64c5cbb8cf6bfd39be19da43573fdfd484c43a/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L282-L289) also rules out pipelining. [TP2 plus a third worker](../evidence/e62/README.md) was a separate prototype that failed output parity. Use `tp3` to select the tested engine.

## Reproduce the original capacity estimate

```bash
python3 scripts/feasibility-calc.py evidence/budget-upstream-bf16fp8.json \
  --gpus 2,3,4 --layout hybrid-cpu --engram nvme --dram-gbps 125
```

The [calculator](../scripts/feasibility-calc.py) assumed 95% utilization, a 4 GiB reserve per GPU, uniform routing, a 64 GiB host cache, drafting and one 262K request. It put 8,958 / 13,916 / 15,360 experts on two / three / four cards. `tp_valid` tests only **even** attention splits. The calculator does not model Hyperflare’s padded layout or predict the [measured rates](BENCHMARKS.md). Four GPUs remain a sizing exercise here.
