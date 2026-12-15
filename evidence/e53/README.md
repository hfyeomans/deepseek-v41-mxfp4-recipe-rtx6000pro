# E53: TP2 controls after maintenance

The [1214 control](control/manifest.json) ran on GPUs 0 and 1 at 300 W, 262,144 × 4, without overrides. Keep this configuration for the Engram comparison. This run checked the workload and the measurement tools. It did not measure the effect of the reboot.

## A disconnect freed a slot, and one retrieval control failed

- [Socket cancellation](control/disconnect.json): the scheduler reported four running requests 0.2 s before the cut and three 0.7 s after. All three peers generated 2,048 tokens and finished about 69 s after the cut. The surviving prompts actually used 38,659–38,783 tokens. This checks a direct HTTP disconnect during decode, not whether OMP sends one or how cancellation behaves during prefill.
- [Coding at C1](control/code-c1/report.json) and [C4](control/code-c4/report.json): the first four HumanEval tasks passed at both loads. Generation took 12 s and 7 s respectively. This is a smoke test. Use [E52](../e52/README.md) for the full evaluation.
- [Paired retrieval](control/paired.json): four clean denials for absent keys, three correct values for present keys. In context 00 the model returned 5744140, another value in the prompt, instead of 3396973. Keep the failure in the fixture. A model that always declines would pass the absent half and fail the other half.
- [API](control/api.json): ordinary text, literal markers, tool results and effort 0.5 matched reference IDs. `high` matched the recipe's numeric 50, not the encoder's 75, as [expected](../e51/README.md). Both streamed calls had the right city and distinct IDs. The image response identified red. [Basic checks](control/verify.json) passed. [Peak temperatures](control/thermal-summary.json) were 88.23 / 81.92 °C with zero thermal slowdown samples.

Repeat on the default serve with `PYTHONPATH=scripts` and a fresh results directory. Run `api.py live` with Pillow installed, `scripts/verify-disconnect-abort.py --output ...`, then `scripts/bench-humaneval.py --limit 4 --concurrency 4 --output-dir ...` and repeat at 1. For [paired.py](paired.py), append the derivative lab's `scripts` at `e3be077` to `PYTHONPATH` and pass `20261212-neutral-wording-r01/prompts/set.jsonl.gz` and an output path. The probe pins the digest, contexts 00–03, greedy presupposing wording, both labels, zero cached tokens and a 64-token cap. The corpus lives outside this repository.

## Which experimental switches actually work?

On each overlay, run the launcher with `--print` at default and separately with row cache 8192 MiB, admission on, replay tail 128, replay on, mask on, mask directory alone and mask plus directory. Mask runs use the developer profile and `--expert-distribution-recorder-mode stat`. All six accepted default. All refused both replay cases and a directory alone.

| Mounted overlay | Other settings accepted | CPU check in the recipe image |
|---|---|---|
| Shipped `ffd2f9de`, stage 3 `9636f6de`, E35-ii `ec3f6fc8` | None | No experimental settings to time |
| Row cache `d767598f` | Cache | With a 1 MiB cache, three misses then three hits |
| Admission `e496e9d3` | Admission | First-chunk hits went from zero to one |
| Stage 2 `3ce59c14` | Mask, with or without directory | Five passes reached the recorder hook; only the directory case wrote a file |

[effects.py](effects.py) takes `t348-rowcache`, `t349-admission-prefetch` or `t38d-stage2` in a fresh CPU-only recipe container with that overlay mounted. The small file table uses real gathers and checks both tensors byte for byte. The admission input uses a synthetic hasher; the mask test uses synthetic counts. These checks establish reachability, not speed or live expert movement. Test ports onto the current overlay before benchmarking them.
