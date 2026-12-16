# E56: freeze the fit before scoring

Use the qualified packed 1214 shape, el8 and ordinary next-chunk prefetch. Only change the profile to developer to enable the stat recorder. One request at a time makes the six routes per layer and the layers touching CPU observable for each decode step. No timing claims from this serve.

* Fit on the first half of each of eight recipe reviews, eight C++ implementations and the eight distinct benchmarks. Normalize each family's decode counts separately, give each one third of the weight and take 219 experts per layer. Use el8 frequency to break ties. Freeze this map and a conservative alternative (equal weights for the family mix and the original el8 calibration). No sweep on the test set.
* Score the second halves separately from unseen families: SGLang Python, SGLang Rust, Go standard library and math with thinking. Keep prefill separate. Report CPU route share and mean layers with at least one CPU route per decode step. No updates during scoring. Compare to the physical slot boundary and verify identity after undoing the served permutation.
* Reserve HumanEval, the long reasoning suite, fresh coding tasks and the 16K/32K mixed workload for E57. Prefer a map that cuts CPU work on unseen families without a reversal. If only familiar windows improve, test the balanced map as a specialist in E57, not a new general default. E57 alone measures served performance.

## Reproduce the route capture

The [server manifest](manifest.json) pins recipe `aa33d3d` and overlay `396feb892`. After launch, the [client](record.py) at `888550e` added support for saving both ranks' dumps and its own hash. It did not change the prompts or the running server. Use that client revision for the prompt sources, the overlay in `../sglang-dsv41-overlay` and Go 1.26.8. Each request starts with an empty prefix cache. No generated code runs. The 512-token cap measures routing during generation, not task completion.

From the recipe root with the [packed cache](../../docs/CONFIG.md#packed-engram-on-flash-1214) built, use a new output directory for each run. Keep the diagnostic server on loopback without other clients. Stop it after collecting the traces.

```bash
export PROFILE=developer ENGRAM_PACKED_DIR="$HOME/.cache/dsv41-recipe/engram-1214-v1"
export EXTRA_SERVER_ARGS='--expert-distribution-recorder-mode stat --expert-distribution-recorder-buffer-size 528'
out=results/e56/repeat
mkdir -p "$out"
bash scripts/serve-hybrid.sh
python3 scripts/wait-ready.py --container dsv41-kt --timeout 900
python3 scripts/verify.py --url http://127.0.0.1:8000 --context 262144 --skip-needle --output "$out/verify.json"
TP_GPU_IDS=0,1 PYTHONPATH=scripts bash scripts/gpu-power-sample.sh "$out/thermal.csv" -- python3 evidence/e56/record.py "$out"
```

Both TP ranks are expert-parallel rank 0. Each can write the same all-reduced counts. Compare the tensors when both files exist and use one copy. Each route contributes twice. The buffer resets to zero without resetting its cursor. Find the single prefill, restore chronological order across wraparound and check each layer for exactly six distinct routes per decode step. Prefill returns the first token. The overlapping scheduler starts one extra step before it processes the last result. Verify that extra step and exclude it from both fit and scoring.

## Replay without using a GPU

Use the analysis scripts at the results revision. [Replay](replay.py) undoes the physical slot permutation, rebuilds all 8,760 el8 GPU slots from the original calibration and checks CPU route and layer counts against physical slots 219–383. The compact [scores](scores.json) and [traffic](traffic.json) suffice to recompute the tables with NumPy. The large `.pt` files stay local under `results/`.

```bash
docker run --rm --network none -u "$(id -u):$(id -g)" -v "$PWD:/w:ro" -v "$PWD/$out:/raw" \
  -w /w -e PYTHONPATH=scripts -e PYTHONDONTWRITEBYTECODE=1 --entrypoint python3 dsv41-kt:recipe evidence/e56/replay.py /raw
PYTHONPATH=scripts python3 evidence/e56/readout.py "$out"
```

Omit the directory argument to `readout.py` to use the committed scores instead. Run `python3 evidence/e56/test_replay.py` for wraparound, rank agreement, slot mapping and weighting checks.
