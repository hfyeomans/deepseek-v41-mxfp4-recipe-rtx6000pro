# Placement examples

The [calculator](placement_calc.py) estimates where weights fit. It calibrates speed against a reference run, so reproducing that rate checks the calculation, not performance on a new machine. For the served Flash-1214 results see [benchmarks](../docs/BENCHMARKS.md).

From the repository root, `bash recipe-generator/examples/run-examples.sh` regenerates all five outputs and runs the [self-tests](tests/test-placement-calc.py) without a GPU.

| Model budget | Hardware and calibration | Calculated C1 / cold prefill, tok/s | VRAM left, GiB |
|---|---|---:|---:|
| [Flash, 475 GiB](examples/dsv41-flash/budget.json) | [Two RTX PRO 6000s](examples/dsv41-flash/hardware.json), [local run](../evidence/t352/default-flip/) | [60.8 / 4,344](examples/dsv41-flash/result.txt) | 4.8 |
| [Flash-1017](examples/dsv41-1017/budget.json) | [Same cards](examples/dsv41-1017/hardware.json), [earlier run](../evidence/t1017/) | [61.9 / 3,095](examples/dsv41-1017/result.txt) | 4.8 |
| [Synthetic 211 GiB](examples/synthetic-211g/budget.json) | [Same cards](examples/synthetic-211g/hardware.json), Flash calibration | [73.8 / 5,270](examples/synthetic-211g/result.txt) | 24.6 |
| [Qwen3-30B-A3B](examples/qwen3-30b-a3b/budget.json) | [RTX 5090](examples/qwen3-30b-a3b/hardware-rtx5090.json), published llama.cpp run | [226.1 / 7,093](examples/qwen3-30b-a3b/result-rtx5090.txt) | 7.8 |
| Qwen3-30B-A3B | [RTX 3090](examples/qwen3-30b-a3b/hardware-rtx3090.json), published llama.cpp run | [153.6 / 2,989](examples/qwen3-30b-a3b/result-rtx3090.txt) | 2.9 |

## What changes placement

The two Flash cases keep 219 routed experts per layer on the cards and 165 on the CPU. The fitted map sends about 15% of selections to the CPU. Both use deferral 4, 8,192-token chunks, four 262K slots and NVMe-backed Engram. On the earlier run, the calculator estimated 5.4 seconds to first text at 16K against a measured 5.18 seconds. The [emitter](RECIPE-EMISSION.md) can copy the fitted map with `--expert-map`.

The synthetic model has 133.5 GiB of expert weights and 60 GiB of Engram. All 384 experts per layer fit on the cards and the tables fit in RAM. **No one served this model.** Its estimated 13.55 ms per GPU step and borrowed calibration factors need a real run.

Both Qwen plans use Q4_K_M and keep all 128 experts per layer on the card. The 5090 example reserves 3 GiB for a 32K context. The 3090 example uses 4K. Check the [actual checkpoint](../scripts/checkpoint-budget.py) before relying on the estimated component split or extrapolating to other context lengths.
