# Build and checkpoint pins

Both recipes use `deepseek-ai/DeepSeek-V4.1-Flash-1214` at `8108c1f477ea07125394e8be834696f6f9b13cfe`. [E51](evidence/e51/README.md) found 96,085 tensors and 510,286,023,000 bytes excluding headers across 48 shards. Identical sizes across revisions do **not** identify the trained weights. Check the revision in the [launch manifest](scripts/evidence_manifest.py).

The model has 40 layers, 384 routed experts per layer, six selections per token and a 1,048,576-token context. The checkpoint stores MXFP4 routed experts with UE8M0 scales and two FP8 Engram tables in layers 1 and 14. Neither recipe requantizes the experts. See [placement](docs/FEASIBILITY.md) and the [DeepSeek license](THIRD_PARTY_LICENSES/DeepSeek-V4.1-Flash-MIT.txt), SHA-256 `f2c6c602815669d292889e5be8c802f2ed950653b77999b1584e8e6aed25d040`.

## TP2 uses SGLang and KTransformers

The [default run](evidence/e72/qual/default/manifest.json) on `fea76997` and [full ladder](evidence/e72/qual/checkpoint/manifest.json) on `71d7dc53` used the same server arguments. Both used the 67-patch tree. **Use all 69 patches today.** Patches 0068 and 0069 protect the mounted credential. [Rotate older keys](docs/CONFIG.md#authentication-and-trust). Compare the Git **tree** after `git am`, since committer metadata can change the head SHA.

| Input | Identity |
|---|---|
| [Base image](config/Dockerfile.dsv41-kt) | `lmsysorg/sglang:dev-dsv41@sha256:4a5d132a06a77c8331e15845f2e925adc788b00105097ad55409afa3f4fa4860` |
| SGLang source | `sgl-project/sglang@da64c5cbb8cf6bfd39be19da43573fdfd484c43a` |
| [Current overlay](patches/sglang/SERIES.env) | Head `4cdeec69ca0bca7ece7eb376d7fedb37e50d7c32`, tree `0b416cc0a416ba0b2418ae28b467f9fdc34dd3ea` |
| [E72 overlay](evidence/e72/README.md#tp2-freeze) | Head `f4a1410a8520387c44f0836256b40e709f4ac20b`, tree `c9466ef45ee56540f5f5d4ec0ccf74c561df2415` |
| E72 local image | `dsv41-kt:recipe` at `sha256:314749b5a268817b3f2be0664845df8a584d8d7a27cfb40c750d476aec95f04a` |
| KT source | `kvcache-ai/ktransformers@5632f7197e7a9898f0723755c2fc187a946a85a6` (`v0.7.0.post4`), llama.cpp `a94e6ff8`, pybind11 `bb05e081` |
| [PyPI wheel](https://pypi.org/project/kt-kernel/0.7.0.post4/#files) | `kt_kernel-0.7.0.post4-cp312-cp312-manylinux_2_35_x86_64.whl`, SHA-256 `b2788b96588e0e051d68f69e54a878559a66e0d19fc0d98e336c8e8b4dd372c3` |
| [Pruned wheel](config/prune_wheel.py) | SHA-256 `cf00d14d2d1367f2782fb8bc816ddca29e9e57648d91889aea85da1d7e7a02b8` |
| [Default map, 219 GPU / 165 CPU](config/expert-map-el8-mix-219.json) | SHA-256 `c5ab1ac7832ce07a68ee67ad70536ed5f94ea0eb7aad6d993eab8f18c46ab046` |
| [Adaptive map, 204 GPU / 180 CPU](config/expert-map-el8-mix-204.json) | SHA-256 `1f8894e00a2c139086da9d0dea3cda1fb9919820a96eae4381dc2ca7fee5e2a6` |
| [Adaptive verification table](evidence/e61/compact.json) | SHA-256 `0a61b0f1123a12d01925aa2d64da3d95d79ae155dd72fc05e871ab892eff46a8` |

The base provides Python 3.12, PyTorch 2.13.0+cu130, FlashInfer 0.6.18, Triton 3.7.1 and CUTLASS DSL 4.6.2. The unpruned wheel would replace the base's CUDA 13 libraries with CUDA 12 versions. The build checks the wheel before pruning, applies the [KT patches](config/kt-kernel-patches/README.md) and rebuilds only the AVX-512 BF16 extension with static CUDA runtime support. A [CPU-only build](evidence/t339/window2/qual/attempt1-cpuonly-ext/) lacked `submit_with_cuda_stream`. The [arena test](evidence/t339/window2/k2-build/smoke_arena.txt) matched the stock allocator at lengths 1, 4, 64 and 2,048.

## TP3 uses two distinct signed Hyperflare exports

The [standard build](evidence/e71/README.md#build-the-target-only-export) uses NVIDIA Hyperflare `f8be69c0`, Hyperflare Recipes `5baddad9` and the FlashInfer fork `4d616af20c564c4516a2355927221e2f7d1f3091` plus the linked patches. The [adaptive build](evidence/e64/README.md#rebuild-the-predictor-separately) includes the predictor and separate graph fixes. Both use 3,840-token prefill and four slots. Only the standard build supports greedy decoding.

| Local measurement | Identity |
|---|---|
| Target-only core | `39fec6302e53a681da66b90471d00e55f9f561de0d27779743d9f33a813bda9c` |
| DSpark MTP-5 core | `1e55c98a5dcb829e2f9686d3dba3f3f986574fe86d430fc3662b7f040b3f43ca` |
| Patched `flare` CLI | SHA-256 `4f6dedca7bd75152b8267f2ea9040680f383e3592e2a7262544a7f10242b101c` |
| Local runtime image | `sha256:9af8ae31e3ff85dcbcefcf528711d502c01d191de520ea5dc41db17f61eaf810` |

Local signing and compiler choices can change these identities. [Install](docs/CONFIG.md#install-a-local-tp3-export-once) only from a trusted publisher and check your own receipt. A valid signature establishes provenance, not quality. [E71](evidence/e71/README.md#what-changed-on-the-three-card-build) also checked target tensors against the original checkpoint after reversing the export layout.

## Test host and earlier runs

The [December 22 inventory](evidence/e67/hardware.json) records three RTX PRO 6000 Blackwell Max-Q cards at 300 W, BIOS 1405, driver 620.70.10 and Linux 7.2.6. The [original inventory](evidence/hardware-inventory.json) had two cards, BIOS 1317, driver 615.71.09 and Linux 7.0.0-31. Use the manifest for each [benchmark](docs/BENCHMARKS.md).

| Earlier comparison | Revision |
|---|---|
| [TP2 rollback](docs/CONFIG.md#using-a-cached-checkpoint) | `deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170` |
| Original budget | `deepseek-ai/DeepSeek-V4.1-Flash@dba1be0a40aa45a94ad051997016db3960a90277` |
| NVIDIA NVFP4 | `nvidia/DeepSeek-V4.1-Flash-NVFP4@3431dde3247c13b5957f682b1e3c6fcae2566079` |
| LibertAI FP4 Engram | `LibertAIDAI/DeepSeek-V4.1-Flash-NVFP4@dfce15b92ed1fa76e80e2a46ba847e5b5451f12c` |
| V4-Flash NVFP4 | `nvidia/DeepSeek-V4-Flash-0731-NVFP4@f1caa71142bd0be02f728c79f75042ac1e461579` |
| V4-Flash source | `deepseek-ai/DeepSeek-V4-Flash-0731@7872f01b1d1fe23eabc4c98b48bffcef5a386062` |
| E6 reference image | `approachingai/ktransformers:DSV4-specific@sha256:9f0747de8d10d5d36bfc38da98bf6bfe8dfeb43a59699a527c7cd303f5d743fd`, `yyj6666667/sglang@5d861db9aa5af9de44172494c8c73b234c94295f`, KT `3a19fd6d` |
| Sibling recipe changes | `deepseek-v4-flash-nvfp4-tp2` at `42e1f61` (E15), `glm-5.3-flash-2x-rtx-pro-6000-blackwell` at `324f478` (E16) |

The [patch index](patches/sglang/README.md) maps the overlay to its experiments. Historical results include [indexer memory](evidence/e34-indexer-memory/b-ii/README.md), [allocator soak](evidence/t331/64k4-lever-soak/), [Engram reads](evidence/t320-engram-prefetch/README.md), [MoE workspace](evidence/t339/README.md) and [greedy replay](evidence/t315c/README.md). The four-card path in `scripts/legacy/serve.sh` uses the SGLang cookbook and `0xSero/deepseek-v4.1-flash-4x-rtx-pro-6000` as references. Its `RECIPE_PIN.txt` preflight applies to that path only. We did not qualify it on this host.
