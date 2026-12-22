# DeepSeek-V4.1-Flash on two or three RTX PRO 6000 GPUs

Serve [Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) locally with **four 262,144-token sessions**. Both recipes use the checkpoint’s native MXFP4 routed experts and expose the same OpenAI-compatible endpoint. Switching engines takes a restart.

| | Two 96 GB cards · `tp2` | Three 96 GB cards · `tp3` |
|---|---|---|
| Engine | SGLang + KTransformers | Patched Hyperflare |
| Routed experts per layer | 219 on GPUs, 165 on CPU | All 384 on GPUs |
| Engram lookup tables | NVMe with Linux page cache | One in RAM, one on NVMe |
| Install once | [Image, overlay and checkpoint](#two-gpus) | [Signed local export](#three-gpus) |

The [test machine](docs/HARDWARE.md) has a Threadripper PRO 9955WX, 256 GB of RAM, local NVMe and 300 W Blackwell Max-Q cards. Two cards [can’t hold all the experts](docs/FEASIBILITY.md). Both setups need Linux, an NVIDIA driver with GPU peer access, Docker with NVIDIA Container Toolkit, Bash and Python 3.10+. Leave the selected cards free. TP2 had only [78 MiB left on one card](evidence/e72/README.md#tp2-freeze) under load.

## Install the recipe you need

Run commands from the repository root. On a shared machine, [create a private key file](docs/CONFIG.md#authentication-and-trust) and keep `API_KEY_FILE` exported for both server and client. Other local users can reach loopback. Rotate any key used before TP2 patch 0069.

### First run: defaults or custom settings

**Use the tested defaults:** Skip `--init-env` and go straight to [two GPUs](#two-gpus) or [three GPUs](#three-gpus).

**Save your own settings:** Run `--init-env` once for your recipe. It creates a private file in the repository root and exits without starting the server.

| Recipe | Run once | Edit | Preview without launching |
|---|---|---|---|
| TP2 | `scripts/serve.sh tp2 --init-env` | `.env.tp2` | `scripts/serve.sh tp2 --print` |
| TP3 | `scripts/serve.sh tp3 --init-env` | `.env.tp3` | `scripts/serve.sh tp3 --print` |

Uncomment only the [settings you want to change](docs/CONFIG.md#save-local-settings). Each start reads the matching file automatically. Leave `config/profiles/` unchanged.

### Two GPUs

Use Git, the `hf` CLI and a CPU with AVX-512 BF16 for this build. Allow 500 GiB on NVMe for the checkpoint, plus space for Docker and kernel caches. Skip the download if you [already have this revision](docs/CONFIG.md#using-a-cached-checkpoint).

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe --cache-dir "$HOME/.cache/huggingface/hub"
docker build -t dsv41-kt:recipe -f config/Dockerfile.dsv41-kt config
```

[Apply the SGLang overlay](patches/sglang/README.md#apply) and verify its tree. The launcher mounts it at runtime. Then start the server:

```bash
scripts/serve.sh tp2 --wait
```

### Three GPUs

Use a trusted [target-only export](evidence/e71/README.md#build-the-target-only-export) and its patched `flare` binary. A stock community build lacks the required greedy sampler. The export occupies about 461 GiB, separate from the original checkpoint. [Install it on the same filesystem](docs/CONFIG.md#install-a-local-tp3-export-once) with `scripts/tp3.py`. The installer links the weights without copying them. You don’t need the TP2 image or overlay.

```bash
scripts/serve.sh tp3 --wait
```

## Check the answer, then connect your client

`--wait` starts **one** container and checks a real answer. TP2 also primes a long prompt. Once it succeeds, you can connect your client.

**Optional check:** With either default recipe, this [request](examples/openai-request.json) should print `323`. For [adaptive TP3](docs/CONFIG.md#choose-a-tp3-build), set `body["temperature"] = 0.2` before sending it. That build rejects zero.

```bash
PYTHONPATH=scripts python3 - <<'PY'
import json
from openai_client import post_json

with open('examples/openai-request.json') as f:
    body = json.load(f)
reply = post_json('http://127.0.0.1:8000/v1/chat/completions', body, 30)
print(reply['choices'][0]['message']['content'])
PY
```

Use `http://127.0.0.1:8000/v1` on the host and model `dsv41-flash-hybrid`. Set `reasoning_effort` explicitly: `none` disables thinking on either engine. If omitted, TP2 starts with thinking off and TP3 uses effort 75. See [client settings and OMP examples](docs/TROUBLESHOOTING.md#thinking-mode-surprises).

## Switch without changing clients

Finish active requests first. Stopping removes the container and its conversation cache. In a shell without TP2 overrides, switch from TP2 to an installed TP3:

```bash
scripts/serve.sh tp3 --print
scripts/stop.sh tp2
scripts/serve.sh tp3 --wait
```

To return, run `scripts/stop.sh tp3` then `scripts/serve.sh tp2 --wait`. [Configuration](docs/CONFIG.md) lists the context limits, overrides and rollback steps. Both defaults support temperature zero.

## Measured on the same workstation

| Default, drafts off | Output tok/s, 1 / 2 / 4 clients | Fresh input tok/s, 16K / 32K | Time to first text, 16K / 32K |
|---|---:|---:|---:|
| [TP2](evidence/e72/README.md#tp2-freeze) | 58.59 / 83.34 / 117.17 | 4,489 / 4,602 | 3.57 / 6.96 s |
| [TP3](evidence/e71/README.md#throughput-includes-the-wait-for-first-text) | 154.83 / 256.44 / 387.23 | 23,977 / 25,211 | 0.67 / 1.27 s |

Output rates count all clients from dispatch to last completion, including the first-token wait. These [benchmarks](docs/BENCHMARKS.md) compare complete recipes. The engine and expert placement change along with the GPU count.

| Workload | Option at launch | Tradeoff |
|---|---|---|
| Frequent cold prompts on TP2 | [Packed Engram](docs/CONFIG.md#packed-engram-on-flash-1214) | 9–12% faster first tokens on cold code prompts for 195.32 GiB extra NVMe. |
| Solo coding on TP2 | [`PROFILE=adaptive`](docs/CONFIG.md#choose-a-tp2-profile) | With packed Engram, 680 vs 521 correct programs/hour. Slower with four sustained streams. |
| Sampled coding queue on TP3 | [`TP3_MTP=adaptive`](docs/CONFIG.md#choose-a-tp3-build) | 34–42% more correct programs/hour vs the same build with drafts off. First text took 93–204 ms longer. Requires a separate export and temperature 0.2–1. |

### Adaptive workload-aware prefetch

TP2 fetches the next chunk’s rows while processing the current one. [Reading a fifth request early](evidence/e55/adaptive/README.md) saved only 0.13 s, so it stays experimental. The adaptive options above vary **how many draft tokens to check**. Neither moves experts mid-session. See [how the policies differ](docs/ADAPTIVE.md).

[Troubleshooting](docs/TROUBLESHOOTING.md) · [Engineering notes](docs/LEARNING.md) · [Experiment results](plan/ROADMAP.md) · [Build pins](PROVENANCE.md) · [Contributing](CONTRIBUTING.md) · [Apache-2.0](LICENSE) · [Credits](ATTRIBUTIONS.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
