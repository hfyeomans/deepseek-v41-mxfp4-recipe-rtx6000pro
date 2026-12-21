# Third-party notices

This repository is licensed under Apache-2.0 (see [LICENSE](LICENSE)). It includes local patches with upstream source excerpts. It does not distribute model weights, engine binaries or container layers.

| Component | License | Notes |
|---|---|---|
| DeepSeek-V4.1-Flash, DeepSeek-V4-Flash-0731 (DeepSeek-AI) | MIT | Text retained in `THIRD_PARTY_LICENSES/DeepSeek-V4.1-Flash-MIT.txt` |
| DeepSeek-V4.1-Flash-NVFP4, DeepSeek-V4-Flash-0731-NVFP4 (NVIDIA) | MIT | As declared on the model cards |
| DeepSeek-V4.1-Flash-NVFP4 (LibertAI) | MIT | As declared on the model card |
| SGLang (`lmsysorg/sglang:dev-dsv41`) | Apache-2.0 | Container image pulled by the operator, not redistributed |
| [NVIDIA Hyperflare](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/LICENSE) | Apache-2.0 | [Local inference patches](patches/hyperflare-inference/) · [upstream notices](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/NOTICE) |
| [Hyperflare Recipes](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/LICENSE) | Apache-2.0 | [Local recipe patches](patches/hyperflare-recipes/) · [upstream notices](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/NOTICE). The separate DeepSeek assets retain their MIT license. |
| vLLM | Apache-2.0 | Referenced for the alternative profile and pitfalls |
| FlashInfer | Apache-2.0 | Inside the runtime image. The [TP3 diagnostics](evidence/e69/README.md#layer-20-made-a-different-choice-at-520-tokens) patch the [local-inference-lab fork](https://github.com/local-inference-lab/flashinfer/blob/4d616af20c564c4516a2355927221e2f7d1f3091/LICENSE). |
| PyTorch | BSD-3-Clause | Inside the runtime image; used by `bench-pcie-h2d.py` |
| NVIDIA driver, CUDA, NVIDIA Container Toolkit | NVIDIA EULA / Apache-2.0 (toolkit) | Installed by the operator |
| Docker / Moby | Apache-2.0 | Installed by the operator |
| Hugging Face Hub client (`hf`) | Apache-2.0 | Used by `download-model.sh` |
| 0xSero/deepseek-v4.1-flash-4x-rtx-pro-6000 | MIT | Design reference; no code copied |
| GLM-5.3 Flash 2× RTX PRO 6000 recipe (Cardillo / Purtell) | Apache-2.0 | Repository structure and CI pattern adapted |

No component here is under a non-commercial or no-derivatives license. If a future DSpark drafter or quantization with such terms is introduced, it must be gated the way the sibling recipe gates its DFlash2 draft.
