# Contributing

Fix behavior in the layer that owns it. Keep recipe choices in the launcher. Reproduce a bug where it occurs, then verify the result through the client.

## Adding an experiment

1. Register the question, hypothesis, command, threshold and evidence path in [EXPERIMENTS](plan/EXPERIMENTS.md). Link the work in [TASKS](plan/TASKS.md).
2. Hold the model revision, power limit, inputs, cache state and concurrency fixed. Record the engine, image ID, overlay tree or signed core, profile and overrides. Update [build pins](PROVENANCE.md) when they change.
3. Save machine-readable results and the reproduction command in `evidence/`. Remove local paths, host identifiers and credentials. Keep negative results. Link the decision from the [roadmap](plan/ROADMAP.md).

Use Python’s standard library for host probes. Put reusable commands in `scripts/` and their tests in `scripts/tests/`. Keep generated answers inside the [isolated grader](scripts/bench-humaneval.py). Never run them on the host.

## Checks before review

| When | Command | What it checks |
|---|---|---|
| Every change | `scripts/ci.sh` | CPU tests, scripts, generated tables, pins, manifests and identifier scan. Optional image and overlay checks report a skip when prerequisites are missing. |
| GPU code or release | `scripts/release-smoke.sh units` | TP2 indexer tiling, MoE workspace and prefill memory. Run before starting the server. |
| TP2 serving change | [Full smoke below](#tp2-release-checks) | Capacity, quality, throughput and health on the running profile. |
| TP3 serving change | [Target checks](evidence/e71/README.md) or [adaptive checks](evidence/e64/README.md) | Sampler, signatures, retrieval, overlap, recovery, correctness and throughput on that build. |

Use free GPUs. Don’t interrupt another deployment. Report skipped checks and the reason. Run the [release parity plan](plan/EXPERIMENTS.md#release-parity) on a clean revision before release, including the [authenticated switch and rollback](plan/EXPERIMENTS.md#switching-recipes).

### TP2 release checks

Start with the installed [TP2 default](docs/CONFIG.md#choose-a-tp2-profile). Check `.env.tp2` for overrides. Use one shell and a fresh output directory. For a keyed server, export `API_KEY_FILE` for the probes. The smoke test waits for readiness and primes the server.

```bash
scripts/serve.sh tp2
scripts/release-smoke.sh serve --context 262144 --slots 4 --full --output-dir results/release-262k
```

For another [context setting](docs/CONFIG.md#settings-you-can-change), match `--context` and `--slots` to the launch. The smoke test checks the running container against the manifest. The default must match every token score in the [1214 reference](evidence/e52/a/nll/baseline/). Keep the identity check enabled. A different expert map needs its own reference.

Check all gates, the actual prompt lengths, GPU samples and kernel logs before publishing rates. For a new qualified TP2 result, update [the evidence paths](config/benchmarks-headline.json) and run `python3 scripts/benchmarks_headline.py write`. Keep the first-party [configuration registry](scripts/serve_config.py) and its generated table in sync. Push only with the owner’s approval.
