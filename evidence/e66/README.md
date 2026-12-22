# Keep both serving stacks pinned

**None of the three candidates reached a matched serve.** The [December 22 checks](probes.txt) ran in isolation against Flash-1214 `8108c1f4`. The installed images, signed exports and rollback are unchanged. No throughput or accuracy comparison follows from these tests.

## TP3 rotation preserved the checkpoint slices

[Hyperflare Recipes #511](https://github.com/local-inference-lab/hyperflare-recipes/tree/7e406922c25e03689b0af37b4622747d42c7ad64) assigns eight attention groups to three ranks as 3/3/2, 3/2/3 and 2/3/3 on successive layers. Padding reserves three per rank every time. Rotation removes the ninth slot but leaves two ranks with three groups at each synchronization point.

On one SM120 GPU, [the probe](rotation.py) packed all three slices and used upstream's scratch-view reconstruction. [All 301 checks](rotation.jsonl) matched the source bytes: `wq_b`, `wo_a`, `wo_b`, their expanded scales and the concatenated attention sinks across 40 target and three predictor layers. Swapping the two equal-width ranks failed at layer 0 on `wq_b`.

| Layout | Groups per rank | Estimated MiB saved per rank |
|---|---|---|
| Target, 40 layers | 107 / 107 / 106 instead of 120 each | 187.69 / 187.69 / 202.13 |
| With predictor, 43 layers | 115 / 115 / 114 instead of 129 each | 202.13 / 202.13 / 216.56 |

Multiply each rank's removed groups by [15,138,848 bytes](https://github.com/local-inference-lab/hyperflare-recipes/blob/7e406922c25e03689b0af37b4622747d42c7ad64/hyperflare_recipes/recipes/deepseek41/tp3_policy.py#L403-L422), without extra scale rows. This estimates weight storage only. The test didn't move data across cards, measure peak VRAM or run inference.

**Two independent blockers remain.** The [runtime](https://github.com/NVIDIA/hyperflare-inference/tree/06c041d8321cad8b7b7ead2880810386f4ff3c05) rejected zero both as a request temperature and as a declaration minimum. Both checks accepted 0.2 and 1. The [E71 stack](../e71/README.md#build-the-target-only-export) stopped at runtime patch 0001, recipe `prefill.patch` and [FlashInfer](https://github.com/local-inference-lab/flashinfer/tree/c0f8a318f1e1f67c46c3357a1b9dda2f4cd0ff27) `hierarchical.patch`. Check which fixes still apply before porting.

Both target and predictor fingerprints change. The largest free volume had **431 GiB**, less than even the existing target's 460.58 GiB. An earlier export peaked at 652.43 GiB including staging, kernels and temporary files. Keep the padded shards. Reopen the [two-order comparison](../../plan/EXPERIMENTS.md#hyperflare-upgrades) with a compatible stack and separate space for both builds.

To repeat, use the three revisions above in the [export environment](../e69/README.md#check-graph-coverage-before-loading-weights). Run `tests/recipes/test_deepseek41_rotated_attention_groups.py` with `FLARE_RUN_CUDA_TESTS=1` (39 passed) and `tests/preparation/test_tuning_shards.py` in the runtime (14 passed). Run `python evidence/e66/rotation.py "$SNAPSHOT"` once with `--swap` expecting the specific mismatch above, then without it.

## SGLang chose the right scores but sometimes different positions

| [72 cases × 10 calls](topk.jsonl) | Correct score multiset | Lowest positions on ties | Later calls differing from first |
|---|---:|---:|---:|
| Qualified overlay `4cdeec69` | 720/720 | 720/720 | 0/648 |
| Upstream `2f0050ea`, mode 1 (default) | 720/720 | 166/720 | 493/648 |
| Same upstream, mode 2 | 720/720 | 720/720 | 0/648 |

Run the [seeded test](../t351/topk-v2-exact-probe.py) in a fresh process per mode. It calls the paged entry with no page table, one row and 512 selections. For each returned set drop `-1` padding, check size, uniqueness and bounds, then compare sorted scores and sorted indices separately against a stable descending sort. Each case has nine later calls. Mode 1 permits arbitrary ties, so its counts can vary. Both modes also passed all 28 [overflow cases at 2,048 selections](https://github.com/sgl-project/sglang/blob/2f0050eaf9d9a4c45d670df3c993f4d0faf44fe8/test/registered/kernels/ops/attention/test_topk_v2.py#L532-L562). No reproduction of [#35257](https://github.com/sgl-project/sglang/issues/35257) after [#37941](https://github.com/sgl-project/sglang/pull/37941). Do not post the earlier draft.

The [upstream KT call](https://github.com/sgl-project/sglang/blob/2f0050eaf9d9a4c45d670df3c993f4d0faf44fe8/python/sglang/srt/layers/moe/kt_ep_wrapper.py#L216-L235) passes a count instead of the required `gpu_experts_mask`. Binding the actual keyword names against installed KT `0.7.0.post4` failed. Calling the factory confirmed the `TypeError` before weight loading. The overlay bound cleanly. Pair a compatible KT interface with ordered mode before a live TP2 comparison.

## llama.cpp now runs the cache fixture

After [#31086](https://github.com/ggml-org/llama.cpp/pull/31086), the CPU build at `a1798caa` passed [compressed-cache graph reuse](https://github.com/ggml-org/llama.cpp/blob/a1798caa4710c4e0a59bdad63f2e8aae69e1b65f/tests/llama-context/cases-kv.cpp#L797-L848) for 3, 5, 6 and 7 new tokens on one and two sequences. Use `test-llama-archs -a deepseek41 -s 1214 -o "$DIR"` and `test-llama-context --models "$DIR" --test comp_padding -j 1`. This exercises a synthetic model, not score parity.

On the real checkpoint, [the converter](https://github.com/ggml-org/llama.cpp/blob/a1798caa4710c4e0a59bdad63f2e8aae69e1b65f/conversion/deepseek41.py) preserved all 3,136 sampled MXFP4 blocks from the first and last experts and 3,584 sampled Engram values across both tables. Token mapping, moduli and multipliers matched the reference. The text-only BF16 dry run projected 698,840,581,568 tensor bytes (**650.85 GiB**, 366.22 GiB in Engram). No full GGUF was written. Revisit with sufficient storage. A smaller Q4 re-quantization changes the comparison.
