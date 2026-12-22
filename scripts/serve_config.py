#!/usr/bin/env python3
"""Typed knob registry for scripts/serve-hybrid.sh (T3.19e).

Every environment knob the launcher or the overlay reads is declared once here: type,
default, aliases, where it goes (server arg / container env / launcher / diagnostic) and
the evidence that set its default. The launcher evals the output of `shell` instead of
carrying its own `${VAR:-default}` lines and `fail_config` block; the guards below are the
T3.16b / E34d / T3.29 refusals, moved verbatim, and `scripts/tests/test-serve-config.sh`
plus `scripts/tests/test_serve_config.py` pin their messages and the `resolved:` line.

    python3 scripts/serve_config.py shell          # KEY='value' lines for `eval`, or rc 2
    python3 scripts/serve_config.py resolved       # the one-line resolved config
    python3 scripts/serve_config.py markdown       # knob table for the docs
    python3 scripts/serve_config.py check-overlay DIR   # every env the overlay reads is declared
    python3 scripts/serve_config.py check-profiles      # every config/profiles/*.env loads and equals the defaults
    python3 scripts/serve_config.py endpoint       # URL= MODEL= CONTAINER= of the serve this environment names

Rules: an environment variable in an owned name family (OWNED_PREFIXES: KT_*, DSPARK*, NGRAM*, ENGRAM_*,
SGLANG_DSV41_*, CUDA_GRAPH_*, EXTRA_*, MEM_FRACTION*, CONTEXT_LENGTH*, ...) that is not a declared knob is
refused (rc 2) unless `ALLOW_UNKNOWN_KNOBS=1`; a removed knob is refused with the experiment that removed it;
a value that does not parse as its type is refused. No docker, no GPU, no side effects.

Profiles (T3.24a): `PROFILE=<name>` (default `qualified`) loads `config/profiles/<name>.env`, a
file of `KNOB=value` lines, between the registry defaults and the caller's environment:

    registry default  <  profile file  <  environment

so an env override is still an experiment on top of a named profile, and the `resolved:` line
(hence the launch manifest) names the profile and every knob the environment overrode. A profile
may only name non-removed registry knobs; `unsafe` knobs and the `EXTRA_*` escape hatches are
refused in every profile except `developer`. `{repo}` in a value expands to the recipe root.
"""
from __future__ import annotations

import ast
import glob
import hashlib
import os
import re
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openai_client import read_api_key  # noqa: E402

EXPERTS_PER_LAYER = 384
# Name families this registry owns: an environment variable that starts with one of these and is not a
# declared knob is a typo (refused, rc 2), so a mistyped override cannot launch the default while its
# log claims otherwise. Explicit families, not "every prefix a knob has", so host variables the launcher
# must pass through untouched (CUDA_VISIBLE_DEVICES, HF_TOKEN, HOME, PATH, ...) are never caught
# (T3.43a / R13: before 2026-10-11 only KT_ / DSPARK / NGRAM were guarded and ENGRAM_, SGLANG_DSV41_,
# MEM_FRACTION, CUDA_GRAPH_, EXTRA_ and CONTEXT_LENGTHH typos launched silently).
OWNED_PREFIXES = (
    "KT_", "DSPARK", "NGRAM", "ENGRAM_", "SGLANG_DSV41_", "SGLANG_BCG_", "SGLANG_LOGPROB_",
    "CUDA_GRAPH_", "EXTRA_", "ALLOW_", "MEM_FRACTION", "CONTEXT_LENGTH", "CHUNKED_PREFILL",
    "MAX_RUNNING", "MAX_TOTAL", "CONTAINER_NAME", "SERVED_MODEL", "BIND_ADDRESS", "API_KEY_FILE",
    "SERIAL_SHARD_",
    "HF_MODEL_DIR", "OVERLAY_DIR", "KERNEL_CACHE_DIR", "MANIFEST_DIR", "BIOS_SLOT", "HOST_THREAD_CPUS", "TP_GPU_",
)
# Host CPU topology (HOST_THREAD_CPUS=auto). DSV41_SYSFS_CPU points it at a fake tree so the goldens
# (captured on the 9955WX: core i = {i, i+16}) stay byte-identical on a CI runner with another topology.
SYSFS_CPU = os.environ.get("DSV41_SYSFS_CPU", "/sys/devices/system/cpu")
CPULIST_RE = re.compile(r"^\d+(-\d+)?(,\d+(-\d+)?)*$")
MAX_CONTEXT_LENGTH = 1_048_576   # the top of the single-slot ladder (E34d-v (ii)); nothing larger was ever run
LOOPBACK_BINDS = ("127.0.0.1", "localhost", "::1")
# The overlay's V4.1 tier table (encoding_dsv41.REASONING_EFFORT_MAPPINGS: 25 / 50 / 75 / 100), upstream SGLang's.
REASONING_EFFORT_TIERS = ("low", "high", "xhigh", "max")

# sinks: where the resolved value is consumed
SERVER_ARG = "server-arg"      # becomes an sglang.launch_server flag
CONTAINER_ENV = "container-env"  # always forwarded with -e
DIAGNOSTIC_ENV = "diagnostic-env"  # forwarded with -e only when set by the caller
LAUNCHER = "launcher"          # used by serve-hybrid.sh itself (docker run, paths, guards)
GUARD = "guard"                # exists only to bypass a refusal


@dataclass(frozen=True)
class Knob:
    name: str
    kind: str                       # int | float | str | flag | list
    default: Any                    # literal, or callable(resolved: dict) -> str
    doc: str
    sink: str = LAUNCHER
    evidence: str = ""
    aliases: tuple[str, ...] = ()
    unsafe: bool = False            # bypasses a guard; never a deployment value
    empty_disables: bool = False    # `${VAR-default}` semantics: VAR="" means off
    container_name: str = ""        # env name inside the container when it differs
    removed: str = ""               # non-empty: refuse with this message


def _home(p: str) -> str:
    return os.path.join(os.environ.get("HOME", "~"), p)


def _repo(p: str) -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), p)


PROFILE_DIR = _repo("config/profiles")
# Only these four settings differ from the qualified, drafts-off base. They
# travel together: fixed K=5 and a 219-expert map are not the E61d recipe.
ADAPTIVE_DEFAULTS = {
    "KT_NUM_GPU_EXPERTS": "204",
    "KT_EXPERT_MAP": _repo("config/expert-map-el8-mix-204.json"),
    "DSPARK": "1",
    "DSPARK_SPS_TABLE": _repo("evidence/e61/compact.json"),
}
DEVELOPER_PROFILE = "developer"          # the only profile under which unsafe knobs / EXTRA_* / diagnostics may be set
PROFILE_ONLY_DEVELOPER = ("EXTRA_SERVER_ARGS", "EXTRA_DOCKER_ENV", "EXTRA_DOCKER_ARGS")


def developer_only(knob: Knob) -> str:
    """Why `knob` may only be set under PROFILE=developer ("" when any profile may set it): an `unsafe`
    guard bypass, an EXTRA_* escape hatch, or a diagnostic (DIAGNOSTIC_ENV sink). T3.24b."""
    if knob.unsafe:
        return "unsafe"
    if knob.name in PROFILE_ONLY_DEVELOPER:
        return "an escape hatch"
    if knob.sink == DIAGNOSTIC_ENV:
        return "a diagnostic"
    return ""
# Knobs that never count as an "override" of the profile: they select or describe the launch
# rather than change what serves.
NOT_OVERRIDES = ("PROFILE", "PROFILE_OVERRIDES", "DRY_RUN")

REGISTRY: tuple[Knob, ...] = (
    # ---- profile (T3.24a) ---------------------------------------------------------------
    Knob("PROFILE", "str", "qualified",
         "Profile file to load under the environment: a name -> config/profiles/<name>.env, or a path. "
         "`qualified` = drafts off and context ladder. `adaptive` = Flash-1214 TP2 compact DSpark at 262K x 4. "
         "`developer` = qualified settings with permission for diagnostics, EXTRA_* and unsafe knobs.",
         evidence="config/profiles/"),
    Knob("PROFILE_OVERRIDES", "str", "",
         "Derived, not settable: the knobs the environment set on top of the profile, in registry order "
         "(what the `resolved:` line prints as overrides=[...] and the launch manifest records)."),
    # ---- image / paths / network --------------------------------------------------------
    Knob("IMAGE", "str", "dsv41-kt:recipe", "Image built by config/Dockerfile.dsv41-kt (dev-dsv41 + pruned kt-kernel)."),
    Knob("TP_GPU_IDS", "str", "0,1",
         "Two ascending host nvidia-smi indices (e.g. 0,2). Docker exposes only this pair to TP2. "
         "Check PCI bus IDs after a hardware change. Release smoke takes the pair from the launch manifest.",
         evidence="evidence/e49/"),
    Knob("CONTAINER_NAME", "str", "dsv41-kt", "docker container name; `docker rm -f` it to stop."),
    Knob("SERVED_MODEL_NAME", "str", "dsv41-flash-hybrid", "Name the OpenAI-compatible API serves.", sink=SERVER_ARG),
    Knob("BIND_ADDRESS", "str", "127.0.0.1",
         "Host interface the port is published on. Empty = loopback (T3.43a / R5: before 2026-10-11 an empty value "
         "published on every interface). A non-loopback bind is refused without API_KEY_FILE unless PROFILE=developer."),
    Knob("API_KEY_FILE", "str", "",
         "Path to a file holding one bearer token; non-empty mounts it read-only into the container, where the "
         "server reads it (SGLANG_API_KEY_FILE, overlay patch 0052; T3.43c / R23: before, the key sat on the "
         "container argv, visible to `ps` and `docker inspect`), after which every "
         "endpoint but /health* and /metrics needs `Authorization: Bearer`. A path, not the key, so the manifest "
         "and the resolved line never carry the secret. The evidence scripts read the same variable "
         "(openai_client.auth_headers). Set it whenever the port is exposed beyond this host (T3.35: tailscale funnel). "
         "Checked at resolve time: a regular file holding exactly one non-empty line (openai_client.read_api_key, "
         "the reader the clients use), so a directory or a multi-line key fails the launch instead of 401-ing every "
         "evidence script against a healthy server (T3.43a / R4)."),
    Knob("PORT", "int", "8000", "Host port mapped to the container's 30000."),
    Knob("HF_MODEL_DIR", "str", lambda r: _home(".cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214"),
         "Hub model directory under ~/.cache/huggingface/hub, mounted read-only at /hfm. "
         "Set both HF_MODEL_DIR and SNAPSHOT to use another checkpoint."),
    Knob("SNAPSHOT", "str", "8108c1f477ea07125394e8be834696f6f9b13cfe", "Checkpoint snapshot under HF_MODEL_DIR/snapshots.",
         evidence="PROVENANCE.md, evidence/e52/"),
    Knob("SERIAL_SHARD_LOAD", "flag", "1",
         "Open checkpoint shards in sequence while keeping parallel tensor copies. Zero uses SGLang's buffered reader.",
         sink=SERVER_ARG, evidence="evidence/e72/"),
    Knob("OVERLAY_DIR", "str", lambda r: _home("dev/src/sglang-dsv41-overlay"),
         "SGLang overlay checkout; its python/sglang is bind-mounted over the image's."),
    Knob("KERNEL_CACHE_DIR", "str", lambda r: _home(".cache/dsv41-recipe/kernel-cache"),
         "Host directory bind-mounted at the container's /root/.cache/sglang (Triton, DeepGEMM, FlashInfer "
         "autotune and the CUDA JIT caches). Before 2026-10-11 the cache died with the container, so every serve "
         "re-compiled the first prefill's Triton kernels on the first user request (+14 s on a 16K prompt, T3.47 / "
         "E40). Keyed by kernel source hash, so an overlay or image change is a miss, not a stale hit. "
         "Empty = ephemeral, as before.", empty_disables=True, evidence="evidence/t310/"),
    # ---- evidence manifest (T3.19f) ----------------------------------------------------
    Knob("MANIFEST_DIR", "str", lambda r: _home(".cache/dsv41-recipe/manifests"),
         "Where each launch writes its evidence manifest (scripts/evidence_manifest.py); current.json is the "
         "one the evidence scripts stamp with."),
    Knob("BIOS_SLOT", "str", "3",
         "BIOS profile the operator booted, as declared (not read from firmware): 3 = FCLK 2100 / VSOC 1.05 V / "
         "VDDG 950 mV / EXPO 6400 (BIOS guide T3-F1v, Boot 12). The manifest records it beside the HSMP-measured "
         "FCLK/MCLK so a mismatch is visible.", evidence="docs/BIOS-OPTIMIZATION-GUIDE.md"),
    # ---- expert placement and CPU tier --------------------------------------------------
    Knob("KT_NUM_GPU_EXPERTS", "int", "219",
         "Adaptive K=5 uses 204 GPU / 180 CPU to fit the draft stages. Qualified uses 219 / 165. "
         "Routed experts per layer resident on the GPUs (contiguous IDs 0..N-1 of 384; the rest run on the "
         "CPU through kt-kernel). ~0.33 GB per expert per rank. 208 -> 226 at T3.6g once the KV pool was capped; "
         "230 rejected (E29: needs chunk 2048 + fraction 0.975, fails the NLL gate); 226 -> 219 on 2026-10-08 "
         "(E34d-ii + T3.28) to afford CHUNKED_PREFILL_SIZE=8192: prefill +38/+47 % at 16K/32K, C1 wall -1.9 %, "
         "pooled NLL +0.00075 +- 0.00098. 226/158 + 4096 is the measured fallback.",
         sink=SERVER_ARG, evidence="evidence/t328/README.md, evidence/t36g-placement/, evidence/t36g2-placement-r2/"),
    Knob("KT_EXPERT_MAP", "str", lambda r: _repo("config/expert-map-el8-mix-219.json"),
         "Per-layer EL8 map mounted at /expert-map.json. The loader puts the selected experts first without "
         "changing routing. Adaptive uses the 204 map; qualified uses the 219 map. Empty selects checkpoint "
         "order on the drafts-off base.", sink=SERVER_ARG, empty_disables=True, evidence="evidence/t38b/, evidence/e61/"),
    Knob("KT_CPUINFER", "int", "16",
         "kt-kernel worker threads; one per physical core. E26 A1 on the 16-core 9955WX: 14 and 16 are a plateau, "
         "24 costs -12 %, 30 collapses to 5 tok/s (workers beyond the core count float on SMT siblings and starve "
         "the two TP-rank launch threads). T3.39: 14 workers gained 9% on 16K prefill before the FlashInfer "
         "workspace fix, then lost 11–25% on 99128a7e. Both tests predate shared weight arenas. Keep 16 here.",
         sink=SERVER_ARG, evidence="evidence/e26-single-user/, evidence/t339/"),
    Knob("HOST_THREAD_CPUS", "str", "auto",
         "T3.52 / E44: cpulist (taskset syntax, e.g. `16-31`) the server process tree starts on (`docker run "
         "--entrypoint taskset -c <list> python3 ...`). kt-kernel pins its KT_CPUINFER workers to the first "
         "logical CPU of each physical core regardless of the inherited mask, while every other thread (the TP0 "
         "scheduler, the busy-spinning TP1 main thread, tokenizer, HTTP) floats on every CPU and stalls the "
         "CPU-tier fork-join whenever it lands on a worker's core: C4 reads 106 or 123 on the same serve. `auto` = "
         "the SMT siblings of the workers' cores from the host's sysfs topology (16-31 on the 9955WX; no-op "
         "with a warning on a host without SMT). A list that overlaps a worker CPU is refused (the forced "
         "collision read C4 33.8). Empty = floating threads, the pre-T3.52 behaviour. Qualified 2026-10-12 with `auto` (`evidence/t352/`) and flipped to the default the same day on owner approval: every release gate green, C4 126.7 / 123.0 with no 106 mode, C1 60.7 / 60.3, NLL bit-identical, decode numerics unchanged; paired A/B/A/B on the same serve puts prefill at -0.7…-1.9 % pinned (the Engram gather, scheduler and tokenizer share 16 logical CPUs instead of 32).",
         evidence="evidence/t341/serve-stock/, evidence/t352/"),
    Knob("KT_MAX_DEFERRED", "int", "4",
         "Expert deferral D (E21): each token's D lowest-scored routed experts are computed during the next layer "
         "and added one layer late. D=4: +22 % C1 over D=0, NLL within gate (T3.28: +0.00066 +- 0.00103 on the "
         "forced CPU path). D=5 fails the NLL gate (+0.00287, T3.15) and greedy consistency; D=6 loses 0.23 nats. "
         "0 disables.", sink=SERVER_ARG, evidence="evidence/e21-deferral/, evidence/t315-d5/, evidence/t328/"),
    Knob("KT_GPU_PREFILL_MIN_TOKENS", "int", "1024",
         "Minimum uncached rows in a prefill batch for GPU streaming. Each GPU copies weights directly from "
         "shared pinned host memory, one layer at a time. Below the cutoff, kt-kernel runs the host experts "
         "on the CPU. Set 0 to disable streaming. This does not change expert placement for decode.",
         sink=CONTAINER_ENV, evidence="evidence/t339/window2/, evidence/e60/"),
    Knob("KT_GPU_PREFILL_LOG", "flag", "0", "Log per-chunk streamed-prefill timing.", sink=CONTAINER_ENV),
    Knob("KT_NAN_PROBE_MIN_TOKENS", "int", "0",
         "Per-layer non-finite check on forwards of >= N MoE tokens (E22d/E24 diagnosis; 0 = off). Was 1 in the "
         "E24 qualification serves; a diagnostic since T3.24b now that KT_REJECT_NAN_ROWS (C10) owns rejection.",
         sink=DIAGNOSTIC_ENV, evidence="evidence/e24-nan/"),
    # ---- speculative decoding -----------------------------------------------------------
    Knob("DSPARK", "flag", "0",
         "Enable the model's MTP draft stages (3.85 GiB per rank). Use PROFILE=adaptive for compact "
         "verification. DSPARK=1 alone selects fixed verification and does not make room for the drafts.",
         sink=SERVER_ARG, evidence="evidence/e23-spec-decode/, evidence/e61/"),
    Knob("DSPARK_K", "int", "5", "DSPARK block size; tested 1..5 (E23 R0-R3).", sink=SERVER_ARG,
         evidence="evidence/e23-spec-decode/"),
    Knob("DSPARK_SPS_TABLE", "str", "", "Frozen TP2 cost table for compact verification. Adaptive uses "
         "evidence/e61/compact.json. Absent on qualified and developer.", sink=SERVER_ARG, evidence="evidence/e61/"),
    Knob("NGRAM", "flag", "0",
         "NGRAM=1 turns on SGLang n-gram speculation (--speculative-algorithm NGRAM: drafts come from a suffix "
         "cache of the request's own tokens, no draft model, no extra weights). E23 R6: pays only where the "
         "output copies spans of the prompt; a verify of N rows routes N rows' worth of CPU experts. Exclusive "
         "with DSPARK. NOT RECOMMENDED (T3.9h-b / E43): on DSV4 it runs the chain-only verify (patch 0059) and "
         "wins +60-76 % C1 on copy workloads but loses 26 % on review and 63 % at C4, and under rejected draft "
         "rows the decode state is wrong (teacher-forced probe: one emitted token at -20.5 nats, 8 flips > 0.5 "
         "nats on review; spec-off reads 0 / 1). Reproduces with the target runner eager, so it is a verify-path "
         "state defect, not a CUDA-graph one; open as T3.9h-c.",
         sink=SERVER_ARG, evidence="evidence/e23-spec-decode/r6-ngram/, evidence/t39hb/"),
    Knob("NGRAM_DRAFT_TOKENS", "int", "5",
         "--speculative-num-draft-tokens for NGRAM (verify window incl. the root; SGLang's default is 12, which "
         "would route 12 rows of CPU experts per step; 5 matches DSpark's K=4 window).", sink=SERVER_ARG,
         evidence="evidence/e23-spec-decode/r6-ngram/"),
    Knob("NGRAM_BREADTH", "int", "1",
         "--speculative-ngram-max-bfs-breadth for NGRAM (1 = one chain per step; SGLang's default 10 builds a "
         "tree, more verify rows).", sink=SERVER_ARG, evidence="evidence/e23-spec-decode/r6-ngram/"),
    # ---- memory, context, prefill -------------------------------------------------------
    Knob("MEM_FRACTION_STATIC", "float", "0.96",
         "SGLang static fraction. 0.92 -> 0.96 at T3.6g (the pool is capped by MAX_TOTAL_TOKENS, so the fraction "
         "only has to leave room for prefill transients and capture). 0.962 is the qualified value for the 512K x 1 "
         "rung, where 0.96 silently caps the pool at 505,856 tokens and 400s longer inputs.",
         sink=SERVER_ARG, evidence="evidence/e34-indexer-memory/b-ii/512k/, evidence/t329/"),
    Knob("CONTEXT_LENGTH", "int", "262144",
         "Served context. 32K -> 64K on 2026-10-07 (E34a + soak); 64K -> 262K x 4 on 2026-10-11 (T3.37 / T3.46: the "
         "262K x 4 pool costs no prefill or decode against 64K x 4 on the T3.39 overlay, 12 gates + E27-shape soak passed, "
         "stress trough 596 MiB after T3.39 removed the per-call FlashInfer workspace). 64K x 4 remains a per-rung "
         "override (CONTEXT_LENGTH=65536); 128K/512K/1M x 1 are single-slot rungs (T3.29; 512K and 1M need "
         "MEM_FRACTION_STATIC=0.962, guarded). Values above 1,048,576 are refused: the ladder stops there (T3.43a / R24).",
         sink=SERVER_ARG, evidence="evidence/t337/, evidence/e34-indexer-memory/, evidence/t329/README.md"),
    Knob("CHUNKED_PREFILL_SIZE", "int", "8192",
         "Prefill chunk. 4096 -> 8192 on 2026-10-08 together with 226 -> 219 experts (E34d-ii, T3.28): first-turn "
         "TTFT is what chunk buys for long coding sessions. 16384 is +22 % prefill but costs 14 experts (E34d-iv); "
         "2048 frees ~1.5 GB per rank but costs 40 % of prefill (E29). The fused-MoE prefill workspace scales with "
         "the chunk (E34d), so 8192 only fits beside <= 219 experts.",
         sink=SERVER_ARG, evidence="evidence/e34-indexer-memory/d-ii/, evidence/t328/README.md"),
    Knob("MAX_RUNNING_REQUESTS", "int", "4", "Decode slots. 4 at the 262K default and at 64K; above 262K: 1 "
         "(T3.29; 512K / 1M x >1 never run). 262K x 4 needs the expandable lever (T3.31 idea 8; default on).",
         sink=SERVER_ARG, evidence="evidence/t329/README.md"),
    Knob("SGLANG_LOGPROB_CHUNK_SIZE", "int", "512",
         "A return_logprob request materialises chunk x 129,280-vocab fp32 logits (1.06 GB at SGLang's 2048) and "
         "a CUDA OOM there kills the server, not the request (E29). 512 is bit-identical and no slower.",
         sink=CONTAINER_ENV, evidence="evidence/t36g2-placement-r2/"),
    Knob("MAX_TOTAL_TOKENS", "int",
         lambda r: str(int(r["MAX_RUNNING_REQUESTS"]) * int(r["CONTEXT_LENGTH"]) + 16384),
         "KV pool cap (T3.6g): slots x context + one 16K chunk. Left to the fraction SGLang sized the pool 15x too "
         "large (E26 A4). MAX_TOTAL_TOKENS=\"\" lets the fraction size it again.",
         sink=SERVER_ARG, empty_disables=True, evidence="evidence/e26-single-user/"),
    Knob("CUDA_GRAPH_MAX_BS", "int", "4", "Largest captured decode batch.", sink=SERVER_ARG),
    Knob("CUDA_GRAPH_BS", "list", "1 2 3 4",
         "Explicit decode capture list. SGLang derives [1, 2, 4] and pads bs=3 to 4, which cost C3 22 % (E26 B1); "
         "capturing 3 costs ~nothing. Qualified by the E27 served soak. CUDA_GRAPH_BS=\"\" falls back to the derived list.",
         sink=SERVER_ARG, empty_disables=True, evidence="evidence/e26-single-user/, evidence/e27-soak/"),
    Knob("ENGRAM_PACKED_DIR", "str", "",
         "Optional local Flash-1214 cache built by scripts/packed_engram.py (195.32 GiB extra). "
         "Mounted read-only at /engram-packed. Empty uses original shards; an invalid cache stops launch.",
         container_name="SGLANG_DSV41_ENGRAM_PACKED_DIR", evidence="evidence/e55/storage.md"),
    Knob("ENGRAM_FILE_PREFETCH", "str", "ahead",
         "How the Engram rows left in the checkpoint shard are fetched (T3.20/E36): ahead = layer 14's rows advised and "
         "gathered on a worker thread from layer 1's break; sync = serial MADV_WILLNEED per distinct page in the break; "
         "pool = the E18 per-row thread pool (A/B comparator).",
         sink=CONTAINER_ENV, container_name="SGLANG_DSV41_ENGRAM_FILE_PREFETCH", evidence="evidence/t320-engram-prefetch/"),
    Knob("ENGRAM_FILE_THREADS", "int", "16", "Threads of ENGRAM_FILE_PREFETCH=pool only (E18).",
         sink=CONTAINER_ENV, container_name="SGLANG_DSV41_ENGRAM_FILE_THREADS", evidence="evidence/e18-engram-file/"),
    Knob("ENGRAM_CHUNK_AHEAD", "flag", "1",
         "With ENGRAM_FILE_PREFETCH=ahead, the post-hasher break also hashes the chunked request's next prefill chunk "
         "and queues both tables' rows behind the current chunk's on the worker, so they land while this chunk's "
         "layers run instead of 0.3-0.6 s late after the next hasher on a cold page cache (T3.20 (c)). 0 = per-chunk "
         "fetch only (A/B comparator).",
         sink=CONTAINER_ENV, container_name="SGLANG_DSV41_ENGRAM_CHUNK_AHEAD", evidence="evidence/t320-engram-prefetch/chunk-ahead/"),
    Knob("ENGRAM_ADMISSION_PREFETCH", "flag", "0",
         "Off. Requires an experimental overlay. E55c fetched first-chunk rows at admission on a separate worker. "
         "It helped behind four active decodes but slowed every idle request.",
         sink=CONTAINER_ENV, container_name="SGLANG_DSV41_ENGRAM_ADMISSION_PREFETCH", evidence="evidence/e55/admission.md"),
    Knob("ENGRAM_ROW_CACHE_MB", "int", "0",
         "Off. E55b budgets MiB across both ranks and tables including tags. The older T3.48 overlay allocates "
         "per rank and rounds up. Neither ships in the default overlay.",
         sink=CONTAINER_ENV, container_name="SGLANG_DSV41_ENGRAM_ROW_CACHE_MB", evidence="evidence/e55/"),
    Knob("DECODER_SWA_BOUNDED_REPLAY", "flag", "0",
         "Off. The launcher refuses both variants: 128 rows lost accuracy and 2560 slowed prefill and failed on short extends.",
         sink=SERVER_ARG, evidence="evidence/e35-bounded-replay/, evidence/e35ii/"),
    Knob("BOUNDED_REPLAY_TAIL", "int", "2560",
         "Inactive placeholder for historical manifests. Overriding the tail is refused (E53).",
         sink=CONTAINER_ENV, container_name="SGLANG_DSV41_BOUNDED_REPLAY_TAIL", evidence="evidence/e35ii/"),
    Knob("RUNTIME_EXPERT_MASK", "flag", "0",
         "T3.8d stage 2: with the expert-distribution recorder on (EXTRA_SERVER_ARGS --expert-distribution-recorder-mode stat, "
         "developer profile), every recorder dump feeds the PR #2093 EMA hotness tracker and logs its mask's GPU share "
         "vs the static el8 mask. Log-only - the mask never remaps anything (the weight swap is stage 3). 0 = off.",
         sink=CONTAINER_ENV, container_name="SGLANG_DSV41_RUNTIME_EXPERT_MASK", evidence="evidence/t38d/"),
    Knob("RUNTIME_EXPERT_MASK_DIR", "str", "",
         "Container path the live mask is appended to as JSONL per dump (T3.8d stage 2; empty = log only).",
         sink=CONTAINER_ENV, container_name="SGLANG_DSV41_RUNTIME_EXPERT_MASK_DIR", evidence="evidence/t38d/"),
    # ---- escape hatches -----------------------------------------------------------------
    Knob("EXTRA_SERVER_ARGS", "str", "", "Appended verbatim (word-split) to the sglang.launch_server command."),
    Knob("EXTRA_DOCKER_ENV", "str", "", "Space-separated KEY=VALUE pairs passed as -e (e.g. CUDA_LAUNCH_BLOCKING=1)."),
    Knob("EXTRA_DOCKER_ARGS", "str", "", "Extra `docker run` flags, word-split (diagnosis: bind-mount an instrumented module)."),
    Knob("DRY_RUN", "flag", "0", "Stop after the resolved line, before any docker call (guard probes, config tests).", sink=GUARD),
    # ---- guard bypasses (never deployment values) ---------------------------------------
    Knob("ALLOW_UNTESTED_FIT", "flag", "0", "Bypass the VRAM-fit refusals below to run an experiment on purpose.",
         sink=GUARD, unsafe=True),
    Knob("KT_ALLOW_UNSAFE_DEFERRAL", "flag", "0", "Bypass the D>=5 refusal (fails the NLL gate, T3.15).", sink=GUARD, unsafe=True),
    Knob("ALLOW_UNKNOWN_KNOBS", "flag", "0", "Accept variables in an owned name family (OWNED_PREFIXES) this registry does not declare.", sink=GUARD, unsafe=True),
    # ---- overlay allocator lever (always forwarded; default-on since 2026-10-09) ---------
    Knob("SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE", "flag", "1",
         "T3.31 idea 8: after CUDA-graph capture, empty the cache and switch the allocator to expandable segments "
         "so chunk-sized prefill temporaries stop fragmenting (262K x 4 at chunk 8192 OOMed on a 320 MiB request "
         "with 1.05 GiB reserved-but-unallocated). Graph pools, weights and the KV pool stay ordinary segments. "
         "Default since 2026-10-09 on the T3.31 64K x 4 soak (NLL 0 moved, C1/C4/prefill within noise, "
         "+390 MiB min free under stress); set 0 for the pre-flip allocator.",
         sink=CONTAINER_ENV, evidence="evidence/t331/64k4-lever-soak/, evidence/e34-indexer-memory/d-v-a/262k-4slot-idea8/"),
    Knob("KT_REJECT_NAN_ROWS", "flag", "1",
         "T3.13 / C10: a batch row whose next-token logits hold NaN/+Inf fails that request alone (HTTP 500, "
         "err_type NonFiniteLogits, streamed as an error chunk) while the other rows keep decoding and the server "
         "stays up. Well-formed rows are bit-identical (-Inf masks are kept). 0 = stock SGLang: sample from "
         "sanitized logits / finish silently on an out-of-vocab id.",
         sink=CONTAINER_ENV, container_name="SGLANG_DSV41_REJECT_NAN_ROWS", evidence="evidence/e24-nan/c10/"),
    Knob("SGLANG_DSV41_CLAMP_MAX_NEW_TOKENS", "flag", "1",
         "T3.35: a request whose prompt fits the context but whose max_tokens would overrun it gets max_new_tokens "
         "clamped to the remaining budget (one logger.info line) instead of the stock HTTP 400. Coding agents send "
         "a fixed ceiling (Amp: max_completion_tokens 128000), which otherwise turns a 262K server into a 134K one. "
         "The scheduler already clamps the same way, so accepted requests are unchanged; over-length prompts are "
         "still rejected. 0 = stock 400.",
         sink=CONTAINER_ENV, evidence="evidence/t335/"),
    # ---- bit-reproducible greedy decode (T3.15b / T3.15c; default-on since 2026-10-11) ----
    Knob("SGLANG_FLASHINFER_MOE_FUSED_FINALIZE", "flag", "0",
         "T3.15b / E38: the FlashInfer cutlass MXFP4 fused-MoE *fused finalize* sums the top-k expert outputs "
         "in a run-dependent order on every decode step, one of the two sources of the bs=1 greedy drift. 0 "
         "(default since 2026-10-11, T3.15c) takes the unfused finalize; with SGLANG_DSV41_SORT_DECODE_TOPK=1 "
         "temperature-0 output is bit-identical run to run (C1 / C4 / prefill unchanged, pooled dNLL -0.0003 "
         "bit-stable across serves). 1 = the upstream default (fused; greedy drifts 320-390 chars at bs=1).",
         sink=CONTAINER_ENV, evidence="evidence/t315b/, evidence/t315c/"),
    Knob("SGLANG_DSV41_SORT_DECODE_TOPK", "flag", "1",
         "T3.15b / E38, overlay patches 0053 / 0054: past 512 prompt tokens the indexer top-k emits the same "
         "sparse slots in a run-dependent order and the SM120 sparse decode kernel is order-sensitive; 1 "
         "(default since 2026-10-11, T3.15c) sorts the decode top-k by logical position, the other half of "
         "bit-reproducible greedy decode. 0 = the unsorted stock order. Residual past ~14K tokens: the top-k "
         "kernel's own tie-break (T3.15d), logprobs only.",
         sink=CONTAINER_ENV, evidence="evidence/t315b/, evidence/t315c/"),
    # ---- decode-shape FP8 GEMV (T3.41 / E44; opt-in, serve-level gain is inside the noise) ----
    Knob("SGLANG_DSV41_FP8_GEMV", "flag", "0",
         "T3.41, overlay patch 0060: at decode M <= 4 the seven dense W8A8 [32, 32] block-scaled projections "
         "take an FMA row-dot GEMV (kernels/t341/) instead of the E20 tensor-core tiles; the per-(N, K, M) table "
         "in the overlay's configs/gemv,*.json holds only sweep winners (L2-cold, in-graph: 1.1-1.45 TB/s vs "
         "~780 GB/s, +3 to +51 % per call (+12 to +51 % at M=1)). Served (E44): C1 +1-2 %, C4 flat, decode numerics within the "
         "spec-off baseline, NLL cannot see it (prefill-only). Stays 0 until a pinned paired A/B shows >= +2 % C1. "
         "Prefill and M > 4 are untouched. 0 = E20 Triton path.",
         sink=CONTAINER_ENV, evidence="evidence/t341/"),
    # ---- reasoning effort default (T3.53) ----------------------------------------------
    Knob("REASONING_EFFORT", "str", "high",
         "The V4.1 reasoning budget the server renders when a thinking-mode request names no tier it knows: "
         "SGLang's tiers are low=25, high=50, xhigh=75, max=100 (a lower scale than DeepSeek's reference "
         "encoding.py, low=50 / high=75 / max=100, benchmarks at 100), or an int 1..100. Thinking itself is off "
         "unless the request asks (a `reasoning_effort` other than `none`, or `chat_template_kwargs.thinking`). "
         "A request that names a known tier or an int budget wins over this default; an unknown tier "
         "(OpenAI's minimal / medium) logs one warning and takes it. Only the prompt prefix changes; no kernel "
         "or memory effect.",
         sink=CONTAINER_ENV, container_name="SGLANG_DSV41_REASONING_EFFORT"),
    # ---- overlay diagnostics (forwarded into the container only when set) ---------------
    Knob("KT_NAN_INJECT", "str", "",
         "T3.13 / C10 test hook: row=<r>,bs=<b>,step=<n>,layer=<l> adds NaN to row r's hidden state after MoE "
         "layer l on rank 0's n-th bs=b decode replay (kt_nan_inject.py). Never set in a serve that is measured.",
         sink=DIAGNOSTIC_ENV, evidence="evidence/e24-nan/c10/"),
    Knob("KT_TIMELINE", "flag", "0", "T3.19a per-layer decode timeline recorder (kt_timeline.py).", sink=DIAGNOSTIC_ENV,
         evidence="evidence/t319/a/"),
    Knob("KT_TIMELINE_DIR", "str", "", "Where the timeline recorder writes (container path).", sink=DIAGNOSTIC_ENV),
    Knob("KT_TIMELINE_SAMPLE", "int", "0", "Record every Nth step.", sink=DIAGNOSTIC_ENV),
    Knob("KT_TIMELINE_MAX_RECORDS", "int", "0", "Stop recording after N records.", sink=DIAGNOSTIC_ENV),
    Knob("KT_TIMELINE_DUMP_MAX", "int", "0", "Max tensor dumps.", sink=DIAGNOSTIC_ENV),
    Knob("KT_TIMELINE_DUMP_MAX_TOKENS", "int", "0", "Only dump forwards of <= N tokens.", sink=DIAGNOSTIC_ENV),
    Knob("KT_TIMELINE_DUMP_LAYERS", "str", "", "Comma-separated layer ids to dump.", sink=DIAGNOSTIC_ENV),
    Knob("KT_FORCE_SYNC_SUBMIT", "flag", "0", "kt_provider: submit CPU expert work synchronously (parity debugging).", sink=DIAGNOSTIC_ENV),
    Knob("SGLANG_BCG_DEBUG_SYNC", "flag", "0", "Breakable CUDA graph: synchronise after every segment.", sink=DIAGNOSTIC_ENV),
    Knob("SGLANG_BCG_DEBUG_EAGER", "str", "",
         "Breakable CUDA graph: `draft` or `target` runs that runner's graph segments eagerly on the static "
         "buffers (the other runner keeps captured graphs); localizes a graph-only miscompute. Any other value "
         "(including `1`) is ignored by the overlay.", sink=DIAGNOSTIC_ENV),
    Knob("SGLANG_BCG_DEBUG_INPUTS", "flag", "0", "Breakable CUDA graph: log segment inputs.", sink=DIAGNOSTIC_ENV),
    Knob("SGLANG_BCG_DEBUG_LAYER_BREAKS", "flag", "0", "Breakable CUDA graph: log where the graph breaks.", sink=DIAGNOSTIC_ENV),
    Knob("SGLANG_DSV41_STEP_FINGERPRINT_DIR", "str", "",
         "T3.15e per-step per-layer decode fingerprint recorder (dsv4/step_fingerprint.py): each rank writes "
         "<dir>/rank<r>.pt with order-independent sums of the indexer input / logits / selected slots / sparse "
         "q / o for every decode step and layer (container path; bind-mount a host dir with EXTRA_DOCKER_ARGS). "
         "Bisects the 14,775-token greedy residual. Never set in a serve that is measured.",
         sink=DIAGNOSTIC_ENV, evidence="evidence/t315e/"),
    Knob("SGLANG_DSV41_STEP_FINGERPRINT_TRIGGER_SEQ_LEN", "int", "0",
         "With the recorder on: when row 0's compressed indexer sequence length equals this value, also dump "
         "that step's full top-k input row and selected set for every indexer source layer (ring of 128).",
         sink=DIAGNOSTIC_ENV, evidence="evidence/t315e/"),
    # ---- removed ------------------------------------------------------------------------
    Knob("KT_B2_UVA_EXPERTS", "str", "", "", sink=GUARD,
         removed="KT_B2_UVA_EXPERTS / KT_B2_MAX_TOKENS were removed at T3.16j (B2 rejected, E30); unset them."),
    Knob("KT_B2_MAX_TOKENS", "str", "", "", sink=GUARD,
         removed="KT_B2_UVA_EXPERTS / KT_B2_MAX_TOKENS were removed at T3.16j (B2 rejected, E30); unset them."),
)

BY_NAME: dict[str, Knob] = {k.name: k for k in REGISTRY}
for _k in REGISTRY:
    for _a in _k.aliases:
        assert _a not in BY_NAME, _a
        BY_NAME[_a] = _k

# Container env the launcher always sets, in `docker run` order (the --print goldens pin it).
# Fixed values are not knobs: the Engram tables stay in the checkpoint shard on NVMe (E18,
# overlay a1ca246a) and the SM120 indexer defaults pick paths V4.1 cannot take (TROUBLESHOOTING).
def container_env(r: dict[str, str]) -> list[str]:
    snapshot_dir = f"/hfm/snapshots/{r['SNAPSHOT']}"
    return [
        "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1",
        "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=file",
        f"SGLANG_DSV41_ENGRAM_FILE_DIR={snapshot_dir}",
        *(["SGLANG_DSV41_ENGRAM_PACKED_DIR=/engram-packed"] if r["ENGRAM_PACKED_DIR"] else []),
        f"SGLANG_DSV41_ENGRAM_FILE_PREFETCH={r['ENGRAM_FILE_PREFETCH']}",
        f"SGLANG_DSV41_ENGRAM_FILE_THREADS={r['ENGRAM_FILE_THREADS']}",
        f"SGLANG_DSV41_ENGRAM_CHUNK_AHEAD={r['ENGRAM_CHUNK_AHEAD']}",
        f"SGLANG_DSV41_ENGRAM_ADMISSION_PREFETCH={r['ENGRAM_ADMISSION_PREFETCH']}",
        f"SGLANG_DSV41_ENGRAM_ROW_CACHE_MB={r['ENGRAM_ROW_CACHE_MB']}",
        f"SGLANG_DSV41_BOUNDED_REPLAY_TAIL={r['BOUNDED_REPLAY_TAIL']}",
        f"SGLANG_DSV41_RUNTIME_EXPERT_MASK={r['RUNTIME_EXPERT_MASK']}",
        f"SGLANG_DSV41_RUNTIME_EXPERT_MASK_DIR={r['RUNTIME_EXPERT_MASK_DIR']}",
        "SGLANG_OPT_USE_TILELANG_INDEXER=0",
        "SGLANG_FP8_PAGED_MQA_LOGITS_TORCH=0",
        f"SGLANG_LOGPROB_CHUNK_SIZE={r['SGLANG_LOGPROB_CHUNK_SIZE']}",
        f"KT_GPU_PREFILL_MIN_TOKENS={r['KT_GPU_PREFILL_MIN_TOKENS']}",
        f"KT_GPU_PREFILL_LOG={r['KT_GPU_PREFILL_LOG']}",
        f"SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE={r['SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE']}",
        f"SGLANG_DSV41_REJECT_NAN_ROWS={r['KT_REJECT_NAN_ROWS']}",
        f"SGLANG_DSV41_CLAMP_MAX_NEW_TOKENS={r['SGLANG_DSV41_CLAMP_MAX_NEW_TOKENS']}",
        f"SGLANG_FLASHINFER_MOE_FUSED_FINALIZE={r['SGLANG_FLASHINFER_MOE_FUSED_FINALIZE']}",
        f"SGLANG_DSV41_SORT_DECODE_TOPK={r['SGLANG_DSV41_SORT_DECODE_TOPK']}",
        f"SGLANG_DSV41_FP8_GEMV={r['SGLANG_DSV41_FP8_GEMV']}",
        f"SGLANG_DSV41_REASONING_EFFORT={r['REASONING_EFFORT']}",
        *(["SGLANG_RAGGED_VERIFY_MODE=compact"] if r["DSPARK_SPS_TABLE"] else []),
    ] + ([f"SGLANG_API_KEY_FILE={API_KEY_MOUNT}"] if r["API_KEY_FILE"] else [])


# Where serve-hybrid.sh mounts API_KEY_FILE (read-only) and where the server reads it (overlay
# patch 0052, SGLANG_API_KEY_FILE). The path is the only key-related string on the container.
API_KEY_MOUNT = "/run/secrets/api-key"


FIXED_CONTAINER_ENV: tuple[str, ...] = (
    "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE", "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT",
    "SGLANG_DSV41_ENGRAM_FILE_DIR", "SGLANG_OPT_USE_TILELANG_INDEXER", "SGLANG_FP8_PAGED_MQA_LOGITS_TORCH",
    "SGLANG_API_KEY_FILE",
)


class ConfigError(Exception):
    pass


def _parse(knob: Knob, raw: str) -> str:
    """Validate `raw` as knob.kind; return it unchanged (the shell consumes strings)."""
    if raw == "" and knob.empty_disables:
        return ""
    try:
        if knob.kind == "int":
            int(raw)
        elif knob.kind == "float":
            float(raw)
        elif knob.kind == "flag":
            if raw not in ("0", "1"):
                raise ValueError
        elif knob.kind == "list":
            for tok in raw.split():
                int(tok)
        elif knob.kind != "str":
            raise AssertionError(knob.kind)
    except ValueError:
        raise ConfigError(f"{knob.name}={raw!r}: expected {knob.kind}") from None
    return raw


_PROFILE_LINE = re.compile(r"^([A-Z][A-Z0-9_]*)=(.*)$")


def profile_path(name: str) -> str:
    """`PROFILE` value -> file: a bare name maps into config/profiles/, anything with a separator is a path."""
    return name if os.sep in name else os.path.join(PROFILE_DIR, f"{name}.env")


def load_profile(name: str) -> dict[str, str]:
    """Parse config/profiles/<name>.env (or a path) into knob -> raw value; raise ConfigError on anything
    the registry would not accept: a missing file, a malformed line, a key that is not a (non-removed,
    canonical-name) knob, a duplicate key, PROFILE itself, or an unsafe / EXTRA_* knob outside `developer`."""
    path = profile_path(name)
    try:
        text = Path(path).read_text()
    except OSError as e:
        known = sorted(p.stem for p in Path(PROFILE_DIR).glob("*.env")) if os.path.isdir(PROFILE_DIR) else []
        raise ConfigError(f"PROFILE={name!r}: cannot read {path} ({e.strerror}); "
                          f"profiles in config/profiles/: {' '.join(known) or 'none'}") from None
    repo_root = _repo("")[:-1]
    developer = Path(path).stem == DEVELOPER_PROFILE   # by file name, so a local copy keeps its status
    out: dict[str, str] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROFILE_LINE.match(line)
        if not m:
            raise ConfigError(f"{path}:{lineno}: expected KNOB=value, got {line!r}")
        key, value = m.group(1), m.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        value = value.replace("{repo}", repo_root)
        knob = BY_NAME.get(key)
        if knob is None:
            raise ConfigError(f"{path}:{lineno}: {key} is not a knob declared in scripts/serve_config.py")
        if knob.removed:
            raise ConfigError(f"{path}:{lineno}: {knob.removed}")
        if key != knob.name:
            raise ConfigError(f"{path}:{lineno}: {key} is an alias; profiles use the canonical name {knob.name}")
        if key in NOT_OVERRIDES:
            raise ConfigError(f"{path}:{lineno}: {key} cannot be set from a profile")
        if key in out:
            raise ConfigError(f"{path}:{lineno}: {key} set twice")
        if developer_only(knob) and not developer:
            raise ConfigError(f"{path}:{lineno}: {key} is {developer_only(knob)}; "
                              f"only PROFILE={DEVELOPER_PROFILE} (a file named {DEVELOPER_PROFILE}.env) may carry it")
        out[key] = _parse(knob, value)
    return out


def _cpulist(spec: str) -> set[int]:
    """Expand a taskset cpulist ("0-3,16") into a set; ConfigError on anything else."""
    if not CPULIST_RE.match(spec):
        raise ConfigError(f"HOST_THREAD_CPUS={spec}: not a cpulist (taskset syntax: `16-31` or `16,17,20-23`), `auto` or empty")
    cpus: set[int] = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        a, b = int(lo), int(hi or lo)
        if b < a:
            raise ConfigError(f"HOST_THREAD_CPUS={spec}: range {part} is descending")
        cpus.update(range(a, b + 1))
    return cpus


def _cores() -> list[set[int]]:
    """Physical cores of the host as sets of logical CPU ids, ordered by their lowest id; [] when sysfs is absent."""
    cores: dict[int, set[int]] = {}
    for d in sorted(glob.glob(os.path.join(SYSFS_CPU, "cpu[0-9]*"))):
        try:
            sib = Path(d, "topology/thread_siblings_list").read_text().strip()
        except OSError:
            continue
        if sib:
            cpus = _cpulist(sib)
            cores[min(cpus)] = cpus
    return [cores[k] for k in sorted(cores)]


def kt_worker_cpus(n_workers: int) -> set[int]:
    """The logical CPUs kt-kernel's workers end up on: hwloc singlifies each of the first n cores to its
    first PU (observed 0-15 for KT_CPUINFER=16 on the 9955WX)."""
    return {min(c) for c in _cores()[:n_workers]}


def smt_siblings(n_workers: int) -> str:
    """cpulist of the SMT siblings of the first n cores (the CPUs that leave kt's workers alone); "" without SMT."""
    cpus = sorted(set().union(*(c - {min(c)} for c in _cores()[:n_workers])) if _cores() else set())
    out: list[str] = []
    i = 0
    while i < len(cpus):
        j = i
        while j + 1 < len(cpus) and cpus[j + 1] == cpus[j] + 1:
            j += 1
        out.append(str(cpus[i]) if i == j else f"{cpus[i]}-{cpus[j]}")
        i = j + 1
    return ",".join(out)


def resolve_tp3(env: dict[str, str]) -> dict[str, str]:
    """The signed graph fixes the fit. Share the endpoint knobs, not SGLang's profile."""
    shared = ("CONTAINER_NAME", "SERVED_MODEL_NAME", "BIND_ADDRESS", "API_KEY_FILE", "PORT",
              "BIOS_SLOT", "MANIFEST_DIR", "DRY_RUN")
    allowed = (*shared, "TP_GPU_IDS", "TP3_DIR", "TP3_MTP")
    invalid = sorted(k for k in env if (k in BY_NAME or k.startswith((*OWNED_PREFIXES, "TP3_")))
                     and k not in allowed)
    if invalid:
        raise ConfigError(f"tp3 does not accept {', '.join(invalid)}. Unset TP2 overrides before switching.")
    if env.get("TP_GPU_IDS", "0,1,2") != "0,1,2":
        raise ConfigError("tp3 requires TP_GPU_IDS=0,1,2")
    mtp = env.get("TP3_MTP", "off")
    if mtp not in ("off", "adaptive"):
        raise ConfigError("TP3_MTP must be off (greedy supported) or adaptive (sampling only)")
    r = {}
    for name in shared:
        knob = BY_NAME[name]
        r[name] = (_parse(knob, env[name]) if name in env else
                   knob.default(r) if callable(knob.default) else knob.default)
    if not r["BIND_ADDRESS"]:
        r["BIND_ADDRESS"] = "127.0.0.1"
    if r["BIND_ADDRESS"] != "127.0.0.1":
        raise ConfigError("tp3 uses host networking on BIND_ADDRESS=127.0.0.1 only")
    if not 1 <= int(r["PORT"]) <= 65535:
        raise ConfigError("PORT must be in 1..65535")
    if not r["SERVED_MODEL_NAME"].strip() or not r["CONTAINER_NAME"].strip():
        raise ConfigError("tp3 requires SERVED_MODEL_NAME and CONTAINER_NAME")
    directory = "tp3-adaptive" if mtp == "adaptive" else "tp3"
    root = Path(env.get("TP3_DIR", Path(env.get("HOME", "~")) / ".cache/dsv41-recipe" / directory))
    if not root.is_absolute():
        raise ConfigError("TP3_DIR must be absolute")
    r.update(TP3_DIR=str(root), TP3_MTP=mtp, TP_GPU_IDS="0,1,2", PROFILE="tp3", SNAPSHOT=BY_NAME["SNAPSHOT"].default,
             CONTEXT_LENGTH="1048576", MAX_RUNNING_REQUESTS="4", MAX_TOTAL_TOKENS="1114112",
             CHUNKED_PREFILL_SIZE="3840", ENGRAM_STORAGE="hybrid", ENGRAM_CACHE_SIZE="112G",
             PROFILE_OVERRIDES=" ".join(k for k in allowed if k in env and k not in NOT_OVERRIDES))
    return r


def resolve(env: dict[str, str], *, recipe: str = "tp2") -> dict[str, str]:
    """Resolve every knob: registry default < profile file < `env`; raise ConfigError on an unknown,
    removed or mistyped knob, a profile the registry would not accept, or (T3.24b) an unsafe knob,
    EXTRA_* escape hatch or diagnostic set to a non-default value under any profile but `developer`."""
    if recipe == "tp3":
        return resolve_tp3(env)
    if recipe != "tp2":
        raise ConfigError(f"unknown recipe: {recipe}")
    for k in REGISTRY:
        if k.removed and any(n in env for n in (k.name, *k.aliases)):
            raise ConfigError(k.removed)
    if "PROFILE_OVERRIDES" in env:
        raise ConfigError("PROFILE_OVERRIDES is derived from the environment, not set in it")
    profile_name = _parse(BY_NAME["PROFILE"], env.get("PROFILE", BY_NAME["PROFILE"].default))
    if not profile_name:
        raise ConfigError("PROFILE='': name a profile (config/profiles/*.env) or leave it unset for `qualified`")
    profile = load_profile(profile_name)
    if Path(profile_path(profile_name)).stem != DEVELOPER_PROFILE:
        for k in REGISTRY:
            if k.removed or not developer_only(k):
                continue
            src = next((n for n in (k.name, *k.aliases) if n in env), None)
            if src is not None and not callable(k.default) and _parse(k, env[src]) != k.default:
                raise ConfigError(
                    f"{src}={env[src]}: {k.name} is {developer_only(k)}; PROFILE={profile_name} refuses it. "
                    f"Run the experiment as PROFILE={DEVELOPER_PROFILE} (config/profiles/{DEVELOPER_PROFILE}.env), "
                    "which the resolved line and the manifest then record (T3.24b).")
    if env.get("ALLOW_UNKNOWN_KNOBS", "0") != "1":
        unknown = sorted(n for n in env if n.startswith(OWNED_PREFIXES) and n not in BY_NAME)
        if unknown:
            raise ConfigError(
                f"unknown knob(s) {' '.join(unknown)}: not declared in scripts/serve_config.py "
                f"(declare it there, or ALLOW_UNKNOWN_KNOBS=1 under PROFILE={DEVELOPER_PROFILE} to pass it through unchecked)")
    out: dict[str, str] = {}
    overrides: list[str] = []
    for k in REGISTRY:
        if k.removed:
            continue
        src = next((n for n in (k.name, *k.aliases) if n in env), None)
        if src is not None:
            out[k.name] = _parse(k, env[src])
            if k.name not in NOT_OVERRIDES:
                overrides.append(k.name)
        elif k.name in profile:
            out[k.name] = profile[k.name]
        else:
            out[k.name] = k.default(out) if callable(k.default) else k.default
    out["PROFILE"] = profile_name
    out["PROFILE_OVERRIDES"] = " ".join(overrides)
    if not out["BIND_ADDRESS"]:
        out["BIND_ADDRESS"] = "127.0.0.1"   # R5: empty must never mean `-p :PORT:30000` (all interfaces)
    if out["HOST_THREAD_CPUS"] == "auto":   # T3.52: record the list the host resolves to, not the word
        out["HOST_THREAD_CPUS"] = smt_siblings(int(out["KT_CPUINFER"]))
        out["HOST_THREAD_CPUS_AUTO"] = "1"   # for warnings(): the list came from `auto` (default, profile or env)
    elif out["HOST_THREAD_CPUS"]:
        _cpulist(out["HOST_THREAD_CPUS"])
    return out


def warnings(r: dict[str, str], env: dict[str, str] | None = None) -> list[str]:
    """Non-fatal advice (printed to stderr). `env` is the caller's environment (for advice about how a value
    was requested, e.g. HOST_THREAD_CPUS=auto resolving to nothing)."""
    msgs = []
    try:
        import subprocess
        cores = subprocess.run(["lscpu", "-p=CORE"], capture_output=True, text=True, check=False).stdout
        phys = len({ln for ln in cores.splitlines() if ln and not ln.startswith("#")})
    except OSError:
        phys = 0
    if phys and int(r["KT_CPUINFER"]) > phys:
        msgs.append(f"WARNING: KT_CPUINFER={r['KT_CPUINFER']} exceeds the {phys} physical cores; "
                    "E26 A1 measured -12 % at 24 and a 7x collapse at 30 threads")
    if r.get("HOST_THREAD_CPUS_AUTO") and not r["HOST_THREAD_CPUS"]:
        msgs.append("WARNING: HOST_THREAD_CPUS=auto found no SMT siblings for the kt worker cores (no SMT, or "
                    "no sysfs topology); the server's host threads float as before (T3.52)")
    return msgs


def check_experiments(r: dict[str, str]) -> None:
    # The experiment branches are independent. An env declaration alone does not
    # mean the mounted worker or scheduler ever reads the value.
    readers = {
        'ENGRAM_PACKED_DIR': 'layers/engram.py',
        'ENGRAM_ROW_CACHE_MB': 'layers/engram.py',
        'ENGRAM_ADMISSION_PREFETCH': 'managers/scheduler.py',
        'RUNTIME_EXPERT_MASK': 'eplb/expert_distribution.py',
        'RUNTIME_EXPERT_MASK_DIR': 'layers/moe/runtime_expert_mask.py',
    }
    args = r['EXTRA_SERVER_ARGS'].split()
    if r['SERIAL_SHARD_LOAD'] == '1' and any(a.split('=')[0] == '--model-loader-extra-config' for a in args):
        raise ConfigError('Set SERIAL_SHARD_LOAD=0 before passing your own --model-loader-extra-config')
    if (r['DECODER_SWA_BOUNDED_REPLAY'] == '1' or r['BOUNDED_REPLAY_TAIL'] != '2560'
            or any(a.split('=')[0] == '--enable-decoder-swa-bounded-replay' for a in args)):
        raise ConfigError('DECODER_SWA_BOUNDED_REPLAY and BOUNDED_REPLAY_TAIL: both replay variants rejected (E35/E35-ii)')
    if int(r['ENGRAM_ROW_CACHE_MB']) < 0:
        raise ConfigError('ENGRAM_ROW_CACHE_MB must be nonnegative')
    if r['RUNTIME_EXPERT_MASK_DIR'] and (r['RUNTIME_EXPERT_MASK'] != '1' or any(c.isspace() for c in r['RUNTIME_EXPERT_MASK_DIR'])):
        raise ConfigError('RUNTIME_EXPERT_MASK_DIR requires RUNTIME_EXPERT_MASK=1 and a path without spaces')
    if r['RUNTIME_EXPERT_MASK'] == '1' and not re.search(
            r'(?:^|\s)--expert-distribution-recorder-mode(?:=|\s+)stat(?:$|\s)', r['EXTRA_SERVER_ARGS']):
        raise ConfigError('RUNTIME_EXPERT_MASK requires PROFILE=developer and --expert-distribution-recorder-mode stat')
    extras = r['EXTRA_DOCKER_ENV'] + ' ' + r['EXTRA_DOCKER_ARGS']
    for knob in (*readers, 'BOUNDED_REPLAY_TAIL'):
        name = BY_NAME[knob].container_name
        if name in extras:
            raise ConfigError(f'Set {knob} directly, not {name} in EXTRA_DOCKER_*')
        if r[knob] == BY_NAME[knob].default:
            continue
        if knob.startswith('ENGRAM_') and r['ENGRAM_FILE_PREFETCH'] != 'ahead':
            raise ConfigError(f'{knob} requires ENGRAM_FILE_PREFETCH=ahead')
        path = Path(r['OVERLAY_DIR']) / 'python/sglang/srt' / readers[knob]
        try:
            tree = ast.parse(path.read_bytes())
        except (OSError, SyntaxError) as e:
            raise ConfigError(f'{knob}: cannot check overlay reader in {path}: {e}') from None
        if not any(isinstance(node, ast.Call) and (
                ast.unparse(node.func) == f'envs.{name}.get' or
                (ast.unparse(node.func) == 'os.environ.get' and node.args and
                 isinstance(node.args[0], ast.Constant) and node.args[0].value == name))
                for node in ast.walk(tree)):
            raise ConfigError(f'{knob}: no reader in {path}. Select the experimental OVERLAY_DIR or leave it off (E53).')


def check_api_key(r: dict[str, str]) -> None:
    if r["API_KEY_FILE"]:
        try:
            read_api_key(r["API_KEY_FILE"])
        except (OSError, ValueError) as e:
            raise ConfigError(f"API_KEY_FILE={r['API_KEY_FILE']}: {e} (T3.43a / R4)") from None


def guards(r: dict[str, str]) -> None:
    """Refuse combinations the evidence condemned (T3.16b / E34d / T3.29), each with an override."""
    check_experiments(r)
    pair = re.fullmatch(r"(0|[1-9][0-9]*),([1-9][0-9]*)", r["TP_GPU_IDS"])
    if not pair or int(pair[1]) >= int(pair[2]):
        raise ConfigError("TP_GPU_IDS must be two distinct ascending host GPU indices, e.g. 0,1 or 0,2")
    experts = int(r["KT_NUM_GPU_EXPERTS"]); chunk = int(r["CHUNKED_PREFILL_SIZE"])
    ctx = int(r["CONTEXT_LENGTH"]); slots = int(r["MAX_RUNNING_REQUESTS"]); d = int(r["KT_MAX_DEFERRED"])
    if d >= 5 and r["KT_ALLOW_UNSAFE_DEFERRAL"] != "1":
        raise ConfigError(
            f"KT_MAX_DEFERRED={d}: D>=5 fails the NLL gate (+0.00287, T3.15) and the greedy "
            "consistency gate; D=6 loses 0.23 nats/token (E21). Set KT_ALLOW_UNSAFE_DEFERRAL=1 to run it anyway.")
    if ctx > MAX_CONTEXT_LENGTH:
        raise ConfigError(
            f"CONTEXT_LENGTH={ctx}: the ladder stops at 1M x 1 (E34d-v (ii)); larger pools were never run and "
            "either cap silently or OOM minutes into the load (T3.43a / R24). No override: a 1M+ rung is a new experiment.")
    if r["HOST_THREAD_CPUS"]:
        clash = sorted(_cpulist(r["HOST_THREAD_CPUS"]) & kt_worker_cpus(int(r["KT_CPUINFER"])))
        if clash:
            raise ConfigError(
                f"HOST_THREAD_CPUS={r['HOST_THREAD_CPUS']} overlaps kt-kernel's worker CPUs "
                f"{','.join(map(str, clash))} (the first logical CPU of each of the first KT_CPUINFER={r['KT_CPUINFER']} "
                "cores): a host thread sharing a worker's core stalls the CPU-tier fork-join (forced collision C4 33.8, "
                "E44). Use `auto` (the SMT siblings) or a list outside those CPUs.")
    bind = r["BIND_ADDRESS"]
    if bind not in LOOPBACK_BINDS and not r["API_KEY_FILE"] and r["PROFILE"] != DEVELOPER_PROFILE:
        raise ConfigError(
            f"BIND_ADDRESS={bind} without API_KEY_FILE: a non-loopback bind publishes the model to the network unkeyed "
            "(T3.43a / R5). Set API_KEY_FILE=<file with one bearer token>, bind to 127.0.0.1, or PROFILE=developer "
            "for a deliberately open experiment.")
    check_api_key(r)
    if r["PROFILE"] == "adaptive" or r["DSPARK_SPS_TABLE"]:
        # The table prices 6/12/18/24-row graphs for this fit only. Do not
        # generalize the 204-expert exception to fixed drafts or other rungs.
        fit = ADAPTIVE_DEFAULTS.copy()
        for key in ("SNAPSHOT", "DSPARK_K", "CONTEXT_LENGTH", "MAX_RUNNING_REQUESTS", "CHUNKED_PREFILL_SIZE",
                    "MEM_FRACTION_STATIC", "CUDA_GRAPH_BS", "CUDA_GRAPH_MAX_BS", "SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE"):
            fit[key] = BY_NAME[key].default
        fit["MAX_TOTAL_TOKENS"] = BY_NAME["MAX_TOTAL_TOKENS"].default(fit)
        for key, value in fit.items():
            if r[key] != value:
                raise ConfigError(f"{key}={r[key]!r}: adaptive DSpark requires {key}={value} (E61d). "
                                  "Use PROFILE=qualified for the drafts-off ladder.")
    elif r["ALLOW_UNTESTED_FIT"] != "1":
        if experts > 226 and chunk >= 4096:
            raise ConfigError(
                f"KT_NUM_GPU_EXPERTS={experts} with CHUNKED_PREFILL_SIZE={chunk}: "
                "226 is the fit ceiling for 4 x 32K slots (E28; 230 needed chunk 2048 + fraction 0.975 and failed "
                "the NLL gate, E29). Set ALLOW_UNTESTED_FIT=1 to try, then run stress-kv-full.py followed by nll-score.py.")
        if chunk >= 8192 and experts > 219:
            raise ConfigError(
                f"CHUNKED_PREFILL_SIZE={chunk} needs ~2.2 GB more than 4096 and only fits "
                f"beside KT_NUM_GPU_EXPERTS<=219 (E22/E28/E34d-ii; at 226 the fused-MoE prefill workspace OOMs on the "
                "first 16K prefill, E34d, and expandable_segments breaks the custom all-reduce). Set ALLOW_UNTESTED_FIT=1 "
                "to try, then run stress-kv-full.py followed by nll-score.py --corpus.")
        # T3.29 / T3.31 / T3.37: above 64K the multi-slot rung that is qualified is 262K x <=4 at 219 / 8192 with
        # the expandable-segments lever (idea 8; re-qualified on overlay 682fc6a0, 2026-10-10, at a 110-180 MiB
        # free-VRAM trough; on the T3.39 overlay the trough is 596-665 MiB and the rung became the launcher default,
        # T3.46, 2026-10-11). Without the lever 262K x 4 OOMs on the third chunk (fragmentation); 512K / 1M x >1
        # never run.
        lever = r["SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE"] == "1"
        if ctx > 65536 and slots > 1 and not (ctx <= 262144 and slots <= 4 and chunk == 8192 and experts == 219 and lever):
            raise ConfigError(
                f"CONTEXT_LENGTH={ctx} with MAX_RUNNING_REQUESTS={slots}: above 64K the qualified rungs are "
                "262K / 512K x 1 at 219 / 8192 (T3.29; 512K needs MEM_FRACTION_STATIC=0.962) and 262K x <=4 at 219 / 8192 "
                "with SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE=1 (T3.31 idea 8, re-qualified 2026-10-10; without the "
                "lever it OOMs on the third chunk). Larger multi-slot pools were never run. Set MAX_RUNNING_REQUESTS=1, "
                "CONTEXT_LENGTH=65536 (the 64K x 4 rung admits every placement the fit guards accept), or "
                "PROFILE=developer ALLOW_UNTESTED_FIT=1 to try (then stress-kv-full.py at that concurrency, nll-score.py --corpus).")
        # T3.29: at 0.96 the 512K x 1 pool silently caps at 505,856 tokens (prompts near 512K then 400) and the
        # 1M x 1 rung was only ever run at 0.962 (E34d-v (ii)); both rungs are single-slot, so the only other
        # thing 0.962 has to leave room for is the prefill transient, which those serves measured.
        if ctx > 262144 and abs(float(r["MEM_FRACTION_STATIC"]) - 0.962) > 1e-9:
            raise ConfigError(
                f"CONTEXT_LENGTH={ctx} with MEM_FRACTION_STATIC={r['MEM_FRACTION_STATIC']}: the 512K x 1 and 1M x 1 "
                "rungs were qualified at MEM_FRACTION_STATIC=0.962 (T3.29; E34d-v (ii)) - at 0.96 the pool caps "
                "below the context. Set MEM_FRACTION_STATIC=0.962, or PROFILE=developer ALLOW_UNTESTED_FIT=1 to try "
                "another fraction (then stress-kv-full.py at context - 2048).")
        if ctx > 65536 and (chunk != 8192 or experts != 219) and not (chunk == 4096 and experts == 226):
            raise ConfigError(
                f"CONTEXT_LENGTH={ctx} with KT_NUM_GPU_EXPERTS={experts} CHUNKED_PREFILL_SIZE={chunk}: "
                "the single-slot ladder rungs are qualified at 219 / 8192 (T3.29) and at 226 / 4096 (E33/E34); "
                "other placements above 64K need ALLOW_UNTESTED_FIT=1 and the E33 gates a-f + nll-score.py --corpus.")
        if r["DSPARK"] == "1" and experts > 208:
            raise ConfigError(
                "DSPARK=1 adds 3.85 GiB/rank of draft stages. Use PROFILE=adaptive at 262K x 4, or the "
                "64K fixed-depth setup at KT_NUM_GPU_EXPERTS=208 with MEM_FRACTION_STATIC=0.935 (E23).")
    if r["DSPARK"] == "1" and not 1 <= int(r["DSPARK_K"]) <= 5:
        raise ConfigError(f"DSPARK_K={r['DSPARK_K']} outside the tested 1..5 (E23 R0-R3).")
    if r["NGRAM"] == "1" and r["DSPARK"] == "1":
        raise ConfigError("NGRAM=1 and DSPARK=1 are two speculative algorithms; SGLang runs one. Pick one.")
    if r["NGRAM"] == "1" and not 2 <= int(r["NGRAM_DRAFT_TOKENS"]) <= 12:
        raise ConfigError(f"NGRAM_DRAFT_TOKENS={r['NGRAM_DRAFT_TOKENS']} outside 2..12 (SGLang's default is 12; "
                          "every row above 1 is CPU-expert bytes per step).")
    if r["NGRAM"] == "1" and not 1 <= int(r["NGRAM_BREADTH"]) <= 10:
        raise ConfigError(f"NGRAM_BREADTH={r['NGRAM_BREADTH']} outside 1..10 (SGLang's default is 10).")
    effort = r["REASONING_EFFORT"]
    if effort not in REASONING_EFFORT_TIERS and not (effort.isdigit() and 1 <= int(effort) <= 100):
        raise ConfigError(
            f"REASONING_EFFORT={effort!r}: the V4.1 encoder accepts {', '.join(REASONING_EFFORT_TIERS)} or an int 1..100 "
            "(the overlay would refuse it at server boot, after the weights load).")


def resolved_line(r: dict[str, str]) -> str:
    """The one line a launch log carries so every knob that decides the result is named."""
    if "TP3_DIR" in r:
        drafts = "adaptive-5 temperature=0.2..1" if r["TP3_MTP"] == "adaptive" else "off"
        return (f"resolved: engine=hyperflare snapshot={r['SNAPSHOT']} tp_gpu_ids={r['TP_GPU_IDS']} "
                f"context={r['CONTEXT_LENGTH']} slots={r['MAX_RUNNING_REQUESTS']} shared_kv={r['MAX_TOTAL_TOKENS']} "
                f"chunk={r['CHUNKED_PREFILL_SIZE']} engram={r['ENGRAM_STORAGE']}:{r['ENGRAM_CACHE_SIZE']} drafts={drafts} "
                f"endpoint=http://{r['BIND_ADDRESS']}:{r['PORT']} model={r['SERVED_MODEL_NAME']}")
    mtt = r["MAX_TOTAL_TOKENS"] or "fraction-sized"
    cap = r["CUDA_GRAPH_BS"] or f"derived<={r['CUDA_GRAPH_MAX_BS']}"
    emap = os.path.basename(r["KT_EXPERT_MAP"]) if r["KT_EXPERT_MAP"] else "positional"
    compact = "verify=compact sps=compact.json " if r["DSPARK_SPS_TABLE"] else ""
    reader = "shard_reader=serial " if r["SERIAL_SHARD_LOAD"] == "1" else ""
    return (f"resolved: experts gpu={r['KT_NUM_GPU_EXPERTS']} cpu={EXPERTS_PER_LAYER - int(r['KT_NUM_GPU_EXPERTS'])} "
            f"deferral D={r['KT_MAX_DEFERRED']} cpuinfer={r['KT_CPUINFER']} chunk={r['CHUNKED_PREFILL_SIZE']} "
            f"mem_fraction={r['MEM_FRACTION_STATIC']} context={r['CONTEXT_LENGTH']} slots={r['MAX_RUNNING_REQUESTS']} "
            f"max_total_tokens={mtt} capture_bs=[{cap}] dspark={r['DSPARK']} dspark_k={r['DSPARK_K']} "
            f"{compact}ngram={r['NGRAM']} ngram_draft={r['NGRAM_DRAFT_TOKENS']} ngram_breadth={r['NGRAM_BREADTH']} "
            f"gpu_prefill_min={r['KT_GPU_PREFILL_MIN_TOKENS']} logprob_chunk={r['SGLANG_LOGPROB_CHUNK_SIZE']} "
            f"reject_nan_rows={r['KT_REJECT_NAN_ROWS']} "
            f"expandable_after_capture={r['SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE']} "
            f"fused_finalize={r['SGLANG_FLASHINFER_MOE_FUSED_FINALIZE']} sort_decode_topk={r['SGLANG_DSV41_SORT_DECODE_TOPK']} "
            f"fp8_gemv={r['SGLANG_DSV41_FP8_GEMV']} host_thread_cpus={r['HOST_THREAD_CPUS'] or 'floating'} "
            f"engram_prefetch={r['ENGRAM_FILE_PREFETCH']} engram_chunk_ahead={r['ENGRAM_CHUNK_AHEAD']} "
            f"{reader}expert_map={emap} tp_gpu_ids={r['TP_GPU_IDS']} image={r['IMAGE']} profile={r['PROFILE']} overrides=[{r['PROFILE_OVERRIDES']}]")


def diagnostic_env(r: dict[str, str], env: dict[str, str]) -> list[str]:
    """KEY=VALUE pairs for -e: diagnostics only when the caller set them (keeps the default docker cmd stable)."""
    return [f"{k.name}={r[k.name]}" for k in REGISTRY
            if k.sink == DIAGNOSTIC_ENV and any(n in env for n in (k.name, *k.aliases))]


def shared_blob_mounts(repo: Path, snapshot: str) -> list[str]:
    """Hub v2 links repo/blobs/<sha> to ../../blobs/xx/<hash>, outside /hfm."""
    repo = repo.resolve()
    mounts = set()
    for entry in (repo / "snapshots" / snapshot).rglob("*"):
        if not entry.is_symlink():
            continue
        target = entry.resolve()
        if target.is_relative_to(repo):
            continue
        expected = Path("blobs") / target.name[:2] / target.name
        if (not re.fullmatch(r"[0-9a-f]{64}", target.name) or target != repo.parent / expected
                or not target.is_file()):
            raise ConfigError(f"{entry.name}: missing or unsupported shared Hub blob")
        mounts.add(f"{target}:/{expected}:ro")
    return sorted(mounts)


def shell_fragment(env: dict[str, str]) -> str:
    if "TP3_MTP" in env:
        raise ConfigError("TP3_MTP requires the tp3 recipe. Use PROFILE=adaptive for TP2.")
    r = resolve(env)
    guards(r)
    package = Path(r["OVERLAY_DIR"]) / "python/sglang"

    def require_overlay(files: dict[str, str], reason: str) -> None:
        # Previews work before installation. Check the mounted files, since git am changes commit IDs.
        if not package.is_dir():
            return
        for path, digest in files.items():
            source = package / "srt" / path
            if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise ConfigError(f"{source}: {reason}")

    if r["API_KEY_FILE"]:
        # Older overlays accept the mounted key but include it in startup logs and /server_info.
        require_overlay({
            "server_args.py": "ee70e4d049f675ad906b78fa3dda92d9b4e53f0a2d8a57bf1967de371e7dca54",
            "arg_groups/overrides.py": "7114051e905710d3e8f6e1850ed47a7d4f9c1fe1115ddfd2ea3c41ae9dc9e8c9",
        }, "API_KEY_FILE requires overlay patches 0068 and 0069. Update the overlay from patches/sglang.")
    if r["DSPARK_SPS_TABLE"]:
        # Earlier trees accept the flag but can assign one request's state to another.
        require_overlay({
            "layers/engram.py": "bbadbbbb1e7b4e9502719aa52a10acdfa6b0ba30e418d04be9696a6f351eec09",
            "layers/attention/deepseek_v4_backend.py": "1498acf597745756bd9a5896dadb2271506bf5feeaf904be8bbf1079dc5a324d",
        }, "adaptive DSpark requires overlay patches 0065 and 0066. Rebuild from patches/sglang or use PROFILE=qualified.")
        if not Path(r["DSPARK_SPS_TABLE"]).is_file():
            raise ConfigError("Missing DSPARK_SPS_TABLE: restore evidence/e61/compact.json")
    if r['ENGRAM_PACKED_DIR']:
        import packed_engram
        root = Path(r['ENGRAM_PACKED_DIR'])
        if not root.is_absolute():
            raise ConfigError('ENGRAM_PACKED_DIR requires an absolute path')
        try:
            packed_engram.check(Path(r['HF_MODEL_DIR']) / 'snapshots' / r['SNAPSHOT'], root)
        except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
            raise ConfigError(f'ENGRAM_PACKED_DIR: {exc}') from None
    lines = [f"{k.name}={shlex.quote(r[k.name])}" for k in REGISTRY if not k.removed]
    blobs = shared_blob_mounts(Path(r["HF_MODEL_DIR"]), r["SNAPSHOT"])
    lines.append(f"SHARED_BLOBS=({shlex.join(blobs)})")
    lines.append(f"RESOLVED_LINE={shlex.quote(resolved_line(r))}")
    emitted = {p.split("=", 1)[0] for p in container_env(r)}
    for k in REGISTRY:
        if k.sink == CONTAINER_ENV:
            assert (k.container_name or k.name) in emitted, f"{k.name} declared container-env but not emitted"
    lines.append("CONTAINER_ENV=" + shlex.quote(" ".join(container_env(r))))
    lines.append("DIAG_ENV=" + shlex.quote(" ".join(diagnostic_env(r, env))))
    return "\n".join(lines) + "\n"


def endpoint_lines(r: dict[str, str]) -> list[str]:
    """`URL=... MODEL=... CONTAINER=...` for the clients: the published port on loopback (a 0.0.0.0 bind is
    reached at 127.0.0.1 from this host), the served model name and the container whose log is scanned."""
    host = r["BIND_ADDRESS"] if r["BIND_ADDRESS"] not in ("0.0.0.0", "::", "") else "127.0.0.1"
    return [f"URL=http://{host}:{r['PORT']}", f"MODEL={r['SERVED_MODEL_NAME']}", f"CONTAINER={r['CONTAINER_NAME']}"]


def profile_drift(name: str) -> list[str]:
    """Knobs a shipped profile sets to something other than the registry default (single source of truth:
    the registry carries type / doc / evidence / default; a shipped profile restates the serve shape and
    must agree with it). Returns `KNOB: profile=... registry=...` lines; empty means no drift."""
    profile = load_profile(name)
    pure: dict[str, str] = {}   # the registry alone, no profile, no environment
    for k in REGISTRY:
        if not k.removed:
            pure[k.name] = k.default(pure) if callable(k.default) else k.default
    if name == "adaptive":
        pure.update(ADAPTIVE_DEFAULTS)
    return [f"{k}: profile={v!r} registry={pure[k]!r}" for k, v in profile.items() if v != pure[k]]


def markdown_table() -> str:
    rows = ["| knob | type | default | sink | doc | evidence |", "|---|---|---|---|---|---|"]
    for k in REGISTRY:
        default = "derived" if callable(k.default) else (k.default or '""')
        tag = " **(unsafe)**" if k.unsafe else (" *(removed)*" if k.removed else "")
        doc = (k.removed or k.doc).replace("|", "\\|")
        rows.append(f"| `{k.name}`{tag} | {k.kind} | `{default}` | {k.sink} | {doc} | {k.evidence} |")
    return "\n".join(rows) + "\n"


_ENV_READ = re.compile(r'(?:environ(?:\.get)?\(?\[?|get_bool_env_var\(|get_int_env_var\()\s*"((?:KT_|DSPARK|NGRAM|SGLANG_DSV41|SGLANG_BCG|SGLANG_LOGPROB)[A-Z_0-9]*)"')


def overlay_env_reads(overlay_dir: Path) -> set[str]:
    names: set[str] = set()
    for p in (overlay_dir / "python" / "sglang").rglob("*.py"):
        try:
            names.update(_ENV_READ.findall(p.read_text(errors="replace")))
        except OSError:
            continue
    return names


def undeclared_overlay_reads(overlay_dir: Path) -> set[str]:
    declared = set(BY_NAME) | {k.container_name for k in REGISTRY if k.container_name} | set(FIXED_CONTAINER_ENV)
    return {n for n in overlay_env_reads(overlay_dir) if n not in declared}


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "shell"
    env = dict(os.environ)
    try:
        if cmd == "tp3":
            import tp3
            r = resolve(env, recipe="tp3")
            check_api_key(r)
            try:
                bundle = tp3.installation(Path(r["TP3_DIR"]), mtp=r["TP3_MTP"], preview="--print" in argv or r["DRY_RUN"] == "1")
            except (OSError, ValueError) as exc:
                raise ConfigError(f"tp3 installation: {exc}") from None
            r["IMAGE"] = bundle["image"]
            r["RESOLVED_LINE"] = resolved_line(r)
            for name, value in r.items():
                print(f"{name}={shlex.quote(value)}")
        elif cmd == "shell":
            for w in warnings(resolve(env), env):
                print(w, file=sys.stderr)
            sys.stdout.write(shell_fragment(env))
        elif cmd == "resolved":
            r = resolve(env); guards(r); print(resolved_line(r))
        elif cmd == "endpoint":
            # One source of the client-side defaults (T3.43a / R3): wait-ready.py, release-smoke.sh and stop.sh
            # read the port / model / container from here instead of carrying their own literals, so the
            # hybrid never answers on one port while its probe waits on another. No guards: the serve may
            # already be up, and a probe must find it even when the shell's env would fail a fit guard.
            for line in endpoint_lines(resolve(env)):
                print(line)
        elif cmd == "markdown":
            sys.stdout.write(markdown_table())
        elif cmd == "check-overlay":
            missing = undeclared_overlay_reads(Path(argv[2]))
            if missing:
                print("FAIL undeclared overlay env reads: " + " ".join(sorted(missing)), file=sys.stderr)
                return 1
            print("ok every overlay env read is declared")
        elif cmd == "check-profiles":
            names = sorted(p.stem for p in Path(PROFILE_DIR).glob("*.env"))
            if not names:
                print(f"FAIL no profiles under {PROFILE_DIR}", file=sys.stderr); return 1
            bad = {n: profile_drift(n) for n in names}
            for n, drift in bad.items():
                for line in drift:
                    print(f"FAIL config/profiles/{n}.env drifts from the registry: {line}", file=sys.stderr)
            if any(bad.values()):
                return 1
            print(f"ok profiles {' '.join(names)} load and agree with the registry defaults")
        else:
            print(__doc__, file=sys.stderr); return 2
    except ConfigError as e:
        print(f"FAIL config: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
