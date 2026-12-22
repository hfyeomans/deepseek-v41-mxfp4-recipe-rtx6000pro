#!/usr/bin/env python3
"""Settings for scripts/serve.sh tp2|tp3. See docs/CONFIG.md.

Precedence: registry < config/profiles/*.env < .env.tp2 or .env.tp3 < environment.
Only init-env writes a file. Profile values are data, never shell code.
"""
from __future__ import annotations

import ast
import glob
import hashlib
import os
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openai_client import read_api_key  # noqa: E402

EXPERTS_PER_LAYER = 384
OWNED_PREFIXES = (
    "KT_", "DSPARK", "NGRAM", "ENGRAM_", "SGLANG_DSV41_", "SGLANG_BCG_", "SGLANG_LOGPROB_",
    "CUDA_GRAPH_", "EXTRA_", "ALLOW_", "MEM_FRACTION", "CONTEXT_LENGTH", "CHUNKED_PREFILL",
    "MAX_RUNNING", "MAX_TOTAL", "CONTAINER_NAME", "SERVED_MODEL", "BIND_ADDRESS", "API_KEY_FILE",
    "SERIAL_SHARD_",
    "HF_MODEL_DIR", "OVERLAY_DIR", "KERNEL_CACHE_DIR", "MANIFEST_DIR", "BIOS_SLOT", "HOST_THREAD_CPUS", "TP_GPU_",
)
SYSFS_CPU = os.environ.get("DSV41_SYSFS_CPU", "/sys/devices/system/cpu")
CPULIST_RE = re.compile(r"^\d+(-\d+)?(,\d+(-\d+)?)*$")
MAX_CONTEXT_LENGTH = 1_048_576
LOOPBACK_BINDS = ("127.0.0.1", "[::1]")
REASONING_EFFORT_TIERS = ("low", "high", "xhigh", "max")

SERVER_ARG = "server-arg"
CONTAINER_ENV = "container-env"
DIAGNOSTIC_ENV = "diagnostic-env"
LAUNCHER = "launcher"
GUARD = "guard"


@dataclass(frozen=True)
class Knob:
    name: str
    kind: str
    default: str | Callable[[dict[str, str]], str]
    doc: str
    sink: str = LAUNCHER
    evidence: str = ""
    unsafe: bool = False
    empty_disables: bool = False
    container_name: str = ""
    removed: str = ""

    def default_value(self, resolved: dict[str, str]) -> str:
        return self.default(resolved) if callable(self.default) else self.default


def _home(p: str) -> str:
    return os.path.join(os.environ.get("HOME", "~"), p)


def _repo(p: str) -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), p)


PROFILE_DIR = _repo("config/profiles")
ADAPTIVE_DEFAULTS = {
    "KT_NUM_GPU_EXPERTS": "204",
    "KT_EXPERT_MAP": _repo("config/expert-map-el8-mix-204.json"),
    "DSPARK": "1",
    "DSPARK_SPS_TABLE": _repo("evidence/e61/compact.json"),
}
DEVELOPER_PROFILE = "developer"
PROFILE_ONLY_DEVELOPER = ("EXTRA_SERVER_ARGS", "EXTRA_DOCKER_ENV", "EXTRA_DOCKER_ARGS")
NOT_OVERRIDES = ("PROFILE", "PROFILE_OVERRIDES", "DRY_RUN")
TP3_SHARED = ("CONTAINER_NAME", "SERVED_MODEL_NAME", "BIND_ADDRESS", "API_KEY_FILE", "PORT", "BIOS_SLOT", "MANIFEST_DIR")
TP3_SETTINGS = (*TP3_SHARED, "TP_GPU_IDS", "TP3_DIR", "TP3_MTP")


def developer_only(knob: Knob) -> str:
    if knob.unsafe:
        return "unsafe"
    if knob.name in PROFILE_ONLY_DEVELOPER:
        return "an escape hatch"
    if knob.sink == DIAGNOSTIC_ENV:
        return "a diagnostic"
    return ""


REGISTRY: tuple[Knob, ...] = (
    Knob("PROFILE", "str", "qualified",
         "Profile file to load under the environment: a name -> config/profiles/<name>.env, or a path. "
         "`qualified` = drafts off and context ladder. `adaptive` = Flash-1214 TP2 compact DSpark at 262K x 4. "
         "`developer` = qualified settings with permission for diagnostics, EXTRA_* and unsafe knobs.",
         evidence="config/profiles/"),
    Knob("PROFILE_OVERRIDES", "str", "",
         "Derived: names set by the local file or shell, recorded in the launch manifest."),
    Knob("IMAGE", "str", "dsv41-kt:recipe", "Image built by config/Dockerfile.dsv41-kt (dev-dsv41 + pruned kt-kernel)."),
    Knob("TP_GPU_IDS", "str", "0,1",
         "Two ascending host nvidia-smi indices (e.g. 0,2). Docker exposes only this pair to TP2. "
         "Check PCI bus IDs after a hardware change. Release smoke takes the pair from the launch manifest.",
         evidence="evidence/e49/"),
    Knob("CONTAINER_NAME", "str", "dsv41-kt", "Both recipes share this name by default. Stop the running recipe with `scripts/stop.sh tp2` or `scripts/stop.sh tp3`."),
    Knob("SERVED_MODEL_NAME", "str", "dsv41-flash-hybrid", "Name the OpenAI-compatible API serves.", sink=SERVER_ARG),
    Knob("BIND_ADDRESS", "str", "127.0.0.1",
         "Host interface. Empty selects loopback. Other interfaces require `API_KEY_FILE` unless `PROFILE=developer`."),
    Knob("API_KEY_FILE", "str", "",
         "Path to a private file you own (`chmod 0600`) containing one bearer token. The launcher mounts it "
         "read-only. Export the path for standalone clients. See [authentication](#authentication-and-trust)."),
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
         "Host path for compiled kernels and tuning results. Empty disables reuse across container restarts.",
         empty_disables=True, evidence="evidence/t310/"),
    Knob("MANIFEST_DIR", "str", lambda r: _home(".cache/dsv41-recipe/manifests"),
         "Where each launch writes its evidence manifest (scripts/evidence_manifest.py); current.json is the "
         "one the evidence scripts stamp with."),
    Knob("BIOS_SLOT", "str", "3",
         "BIOS profile the operator booted, as declared (not read from firmware): 3 = FCLK 2100 / VSOC 1.05 V / "
         "VDDG 950 mV / EXPO 6400 (BIOS guide T3-F1v, Boot 12). The manifest records it beside the HSMP-measured "
         "FCLK/MCLK so a mismatch is visible.", evidence="docs/BIOS-OPTIMIZATION-GUIDE.md"),
    Knob("KT_NUM_GPU_EXPERTS", "int", "219",
         "GPU-resident routed experts per layer, selected by `KT_EXPERT_MAP`. The CPU holds the remaining "
         "165 of 384. Adaptive uses 204 GPU and 180 CPU to fit the predictor.",
         sink=SERVER_ARG, evidence="evidence/t328/README.md, evidence/t36g-placement/, evidence/t36g2-placement-r2/"),
    Knob("KT_EXPERT_MAP", "str", lambda r: _repo("config/expert-map-el8-mix-219.json"),
         "Per-layer EL8 map mounted at /expert-map.json. The loader puts the selected experts first without "
         "changing routing. Adaptive uses the 204 map; qualified uses the 219 map. Empty selects checkpoint "
         "order on the drafts-off base.", sink=SERVER_ARG, empty_disables=True, evidence="evidence/t38b/, evidence/e61/"),
    Knob("KT_CPUINFER", "int", "16",
         "CPU expert workers. One per physical core on the 9955WX. Extra workers compete with GPU launch threads.",
         sink=SERVER_ARG, evidence="evidence/e26-single-user/, evidence/t339/"),
    Knob("HOST_THREAD_CPUS", "str", "auto",
         "CPU list for server threads. `auto` selects the expert workers’ SMT siblings (`16-31` here) and warns "
         "if none exist. Explicit lists must avoid worker CPUs. Empty leaves server threads unpinned.",
         evidence="evidence/t341/serve-stock/, evidence/t352/"),
    Knob("KT_MAX_DEFERRED", "int", "4",
         "Maximum low-scoring expert contributions per token added one layer late. Zero disables overlap. "
         "Five and six failed quality tests.", sink=SERVER_ARG, evidence="evidence/e21-deferral/, evidence/t315-d5/, evidence/t328/"),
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
    Knob("DSPARK", "flag", "0",
         "Enable the model's MTP draft stages (3.85 GiB per rank). Use PROFILE=adaptive for compact "
         "verification. DSPARK=1 alone selects fixed verification and does not make room for the drafts.",
         sink=SERVER_ARG, evidence="evidence/e23-spec-decode/, evidence/e61/"),
    Knob("DSPARK_K", "int", "5", "DSPARK block size; tested 1..5 (E23 R0-R3).", sink=SERVER_ARG,
         evidence="evidence/e23-spec-decode/"),
    Knob("DSPARK_SPS_TABLE", "str", "", "Frozen TP2 cost table for compact verification. Adaptive uses "
         "evidence/e61/compact.json. Absent on qualified and developer.", sink=SERVER_ARG, evidence="evidence/e61/"),
    Knob("NGRAM", "flag", "0",
         "Draft from the request's own tokens instead of DSpark. **Avoid:** rejected drafts can leave incorrect "
         "decode state (E43). Copy tasks gained speed, but reviews and four-client runs slowed down.",
         sink=SERVER_ARG, evidence="evidence/e23-spec-decode/r6-ngram/, evidence/t39hb/"),
    Knob("NGRAM_DRAFT_TOKENS", "int", "5",
         "--speculative-num-draft-tokens for NGRAM (verify window incl. the root; SGLang's default is 12, which "
         "would route 12 rows of CPU experts per step; 5 matches DSpark's K=4 window).", sink=SERVER_ARG,
         evidence="evidence/e23-spec-decode/r6-ngram/"),
    Knob("NGRAM_BREADTH", "int", "1",
         "--speculative-ngram-max-bfs-breadth for NGRAM (1 = one chain per step; SGLang's default 10 builds a "
         "tree, more verify rows).", sink=SERVER_ARG, evidence="evidence/e23-spec-decode/r6-ngram/"),
    Knob("MEM_FRACTION_STATIC", "float", "0.96",
         "Static memory fraction. Use `0.962` above 262K for a single slot. At `0.96` the KV pool can fall short of the advertised context.",
         sink=SERVER_ARG, evidence="evidence/e34-indexer-memory/b-ii/512k/, evidence/t329/"),
    Knob("CONTEXT_LENGTH", "int", "262144",
         "Combined input and output tokens per request, up to 1,048,576. See [tested combinations](BENCHMARKS.md#qualified-contexts) for slot counts and memory settings.",
         sink=SERVER_ARG, evidence="evidence/t337/, evidence/e34-indexer-memory/, evidence/t329/README.md"),
    Knob("CHUNKED_PREFILL_SIZE", "int", "8192",
         "Maximum prefill tokens per step. Larger chunks need more temporary VRAM. At 8,192 the launcher allows at most 219 GPU experts.",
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
         "With `ENGRAM_FILE_PREFETCH=ahead`, fetch both tables’ rows for the next chunk while the current chunk runs. Zero fetches only the current chunk.",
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
    Knob("EXTRA_SERVER_ARGS", "str", "", "Appended verbatim (word-split) to the sglang.launch_server command."),
    Knob("EXTRA_DOCKER_ENV", "str", "", "Space-separated KEY=VALUE pairs passed as -e (e.g. CUDA_LAUNCH_BLOCKING=1)."),
    Knob("EXTRA_DOCKER_ARGS", "str", "", "Extra `docker run` flags, word-split (diagnosis: bind-mount an instrumented module)."),
    Knob("DRY_RUN", "flag", "0", "Stop after the resolved line, before any docker call (guard probes, config tests).", sink=GUARD),
    Knob("ALLOW_UNTESTED_FIT", "flag", "0", "Bypass the VRAM-fit refusals below to run an experiment on purpose.",
         sink=GUARD, unsafe=True),
    Knob("KT_ALLOW_UNSAFE_DEFERRAL", "flag", "0", "Bypass the D>=5 refusal (fails the NLL gate, T3.15).", sink=GUARD, unsafe=True),
    Knob("ALLOW_UNKNOWN_KNOBS", "flag", "0", "Accept variables in an owned name family (OWNED_PREFIXES) this registry does not declare.", sink=GUARD, unsafe=True),
    Knob("SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE", "flag", "1",
         "Reduce fragmentation by using expandable segments for prefill buffers after graph capture. "
         "Weights, graph pools and KV stay in ordinary segments. Required for 262K × 4.",
         sink=CONTAINER_ENV, evidence="evidence/t331/64k4-lever-soak/, evidence/e34-indexer-memory/d-v-a/262k-4slot-idea8/"),
    Knob("KT_REJECT_NAN_ROWS", "flag", "1",
         "Fail only requests with NaN or positive infinity in next-token logits (`NonFiniteLogits`, HTTP 500 or "
         "a stream error). Keep negative-infinity masks. Other requests continue.",
         sink=CONTAINER_ENV, container_name="SGLANG_DSV41_REJECT_NAN_ROWS", evidence="evidence/e24-nan/c10/"),
    Knob("SGLANG_DSV41_CLAMP_MAX_NEW_TOKENS", "flag", "1",
         "Cap requested output at the space left after the prompt instead of returning HTTP 400. Prompts that exceed context still fail.",
         sink=CONTAINER_ENV, evidence="evidence/t335/"),
    Knob("SGLANG_FLASHINFER_MOE_FUSED_FINALIZE", "flag", "0",
         "Leave off for repeatable greedy decoding. Fused finalization can sum expert outputs in a different order on each run.",
         sink=CONTAINER_ENV, evidence="evidence/t315b/, evidence/t315c/"),
    Knob("SGLANG_DSV41_SORT_DECODE_TOPK", "flag", "1",
         "Sort selected sparse attention slots by logical position before decode. On SM120 the same slots in a different order can change the result.",
         sink=CONTAINER_ENV, evidence="evidence/t315b/, evidence/t315c/"),
    Knob("SGLANG_DSV41_FP8_GEMV", "flag", "0",
         "Use FP8 matrix-vector kernels for selected dense projections at decode batches of one to four. "
         "Gained 1–2% solo, none at C4. No effect on prefill.",
         sink=CONTAINER_ENV, evidence="evidence/t341/"),
    Knob("REASONING_EFFORT", "str", "high",
         "Fallback when thinking is requested without a recognized tier. Use `low` (25), `high` (50), `xhigh` (75), "
         "`max` (100) or 1–100. This does not enable thinking. [Client fields differ](TROUBLESHOOTING.md#thinking-mode-surprises).",
         sink=CONTAINER_ENV, container_name="SGLANG_DSV41_REASONING_EFFORT"),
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
         "Container directory for per-rank decode fingerprints by layer and step. Bind-mount it to retain the files. Leave unset for timing runs.",
         sink=DIAGNOSTIC_ENV, evidence="evidence/t315e/"),
    Knob("SGLANG_DSV41_STEP_FINGERPRINT_TRIGGER_SEQ_LEN", "int", "0",
         "With the recorder on: when row 0's compressed indexer sequence length equals this value, also dump "
         "that step's full top-k input row and selected set for every indexer source layer (ring of 128).",
         sink=DIAGNOSTIC_ENV, evidence="evidence/t315e/"),
    Knob("KT_B2_UVA_EXPERTS", "str", "", "", sink=GUARD,
         removed="KT_B2_UVA_EXPERTS / KT_B2_MAX_TOKENS were removed at T3.16j (B2 rejected, E30); unset them."),
    Knob("KT_B2_MAX_TOKENS", "str", "", "", sink=GUARD,
         removed="KT_B2_UVA_EXPERTS / KT_B2_MAX_TOKENS were removed at T3.16j (B2 rejected, E30); unset them."),
)

BY_NAME: dict[str, Knob] = {k.name: k for k in REGISTRY}
API_KEY_MOUNT = "/run/secrets/api-key"


def container_env(r: dict[str, str]) -> list[str]:
    def forward(*names: str) -> list[str]:
        return [f"{BY_NAME[name].container_name or name}={r[name]}" for name in names]

    return [
        "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1",
        "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=file",
        f"SGLANG_DSV41_ENGRAM_FILE_DIR=/hfm/snapshots/{r['SNAPSHOT']}",
        *(["SGLANG_DSV41_ENGRAM_PACKED_DIR=/engram-packed"] if r["ENGRAM_PACKED_DIR"] else []),
        *forward("ENGRAM_FILE_PREFETCH", "ENGRAM_FILE_THREADS", "ENGRAM_CHUNK_AHEAD",
                 "ENGRAM_ADMISSION_PREFETCH", "ENGRAM_ROW_CACHE_MB", "BOUNDED_REPLAY_TAIL",
                 "RUNTIME_EXPERT_MASK", "RUNTIME_EXPERT_MASK_DIR"),
        "SGLANG_OPT_USE_TILELANG_INDEXER=0",
        "SGLANG_FP8_PAGED_MQA_LOGITS_TORCH=0",
        *forward("SGLANG_LOGPROB_CHUNK_SIZE", "KT_GPU_PREFILL_MIN_TOKENS", "KT_GPU_PREFILL_LOG",
                 "SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE", "KT_REJECT_NAN_ROWS",
                 "SGLANG_DSV41_CLAMP_MAX_NEW_TOKENS", "SGLANG_FLASHINFER_MOE_FUSED_FINALIZE",
                 "SGLANG_DSV41_SORT_DECODE_TOPK", "SGLANG_DSV41_FP8_GEMV", "REASONING_EFFORT"),
        *(["SGLANG_RAGGED_VERIFY_MODE=compact"] if r["DSPARK_SPS_TABLE"] else []),
        *([f"SGLANG_API_KEY_FILE={API_KEY_MOUNT}"] if r["API_KEY_FILE"] else []),
    ]


FIXED_CONTAINER_ENV: tuple[str, ...] = (
    "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE", "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT",
    "SGLANG_DSV41_ENGRAM_FILE_DIR", "SGLANG_OPT_USE_TILELANG_INDEXER", "SGLANG_FP8_PAGED_MQA_LOGITS_TORCH",
    "SGLANG_API_KEY_FILE",
)


class ConfigError(Exception):
    pass


def _parse(knob: Knob, raw: str) -> str:
    if raw == "" and knob.empty_disables:
        return ""
    if knob.name in PROFILE_ONLY_DEVELOPER and re.search(r"--(?:admin-)?api-key(?:[=\s]|$)|API_KEY\w*=", raw, re.I):
        raise ConfigError(f"{knob.name} is recorded in the manifest. Use API_KEY_FILE for authentication.")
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
    return name if os.sep in name else os.path.join(PROFILE_DIR, f"{name}.env")


def init_env(recipe: str) -> None:
    if recipe not in ("tp2", "tp3"):
        raise ConfigError("choose tp2 or tp3")
    template = Path(profile_path("tp3" if recipe == "tp3" else "qualified"))
    path = Path(_repo(f".env.{recipe}"))
    try:
        lines = template.read_text().splitlines()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            print(f"# Uncomment only your overrides. Check with scripts/serve.sh {recipe} --print.", file=f)
            print("# Use API_KEY_FILE for a key path. Never put the token here.\n", file=f)
            for line in lines:
                print(line if not line or line.startswith("#") else "# " + line, file=f)
    except FileExistsError:
        raise ConfigError(f"{path} already exists. Edit it in place.") from None
    except OSError as exc:
        raise ConfigError(f"cannot initialize {path}: {exc}") from None
    print(f"Created {path}. Edit it, then run scripts/serve.sh {recipe} --print.")


def load_profile(name: str, *, local: bool = False) -> dict[str, str]:
    path = Path(_repo(f".env.{name}") if local else profile_path(name))
    try:
        text = path.read_text()
    except OSError as e:
        if local and isinstance(e, FileNotFoundError) and not path.is_symlink():
            return {}
        known = sorted(p.stem for p in Path(PROFILE_DIR).glob("*.env") if p.stem != "tp3")
        raise ConfigError(f"PROFILE={name!r}: cannot read {path} ({e.strerror}); "
                          f"profiles in config/profiles/: {' '.join(known) or 'none'}") from None
    repo_root = str(Path(_repo("")))
    developer = path.stem == DEVELOPER_PROFILE
    out: dict[str, str] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROFILE_LINE.match(line)
        if not m:
            raise ConfigError(f"{path}:{lineno}: expected KNOB=value")
        key, value = m.group(1), m.group(2).strip()
        if key in out:
            raise ConfigError(f"{path}:{lineno}: {key} set twice")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        value = value.replace("{repo}", repo_root)
        knob = BY_NAME.get(key)
        if name == "tp3":
            if key not in TP3_SETTINGS:
                raise ConfigError(f"{path}:{lineno}: tp3 does not accept {key}")
            out[key] = _parse(knob, value) if knob else value
            continue
        if local and key == "PROFILE":
            if value not in ("qualified", "adaptive"):
                raise ConfigError(f"{path}:{lineno}: PROFILE must be qualified or adaptive")
            out[key] = value
            continue
        if knob is None:
            raise ConfigError(f"{path}:{lineno}: {key} is not a knob declared in scripts/serve_config.py")
        if knob.removed:
            raise ConfigError(f"{path}:{lineno}: {knob.removed}")
        if key in NOT_OVERRIDES:
            raise ConfigError(f"{path}:{lineno}: {key} cannot be set from a profile")
        if not developer and (reason := developer_only(knob)):
            raise ConfigError(f"{path}:{lineno}: {key} is {reason}; "
                              f"only PROFILE={DEVELOPER_PROFILE} (a file named {DEVELOPER_PROFILE}.env) may carry it")
        out[key] = _parse(knob, value)
    return out


def _cpulist(spec: str) -> set[int]:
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
    return {min(c) for c in _cores()[:n_workers]}


def smt_siblings(n_workers: int) -> str:
    cpus = sorted({cpu for core in _cores()[:n_workers] for cpu in core - {min(core)}})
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
    invalid = sorted(k for k in env if (k in BY_NAME or k.startswith((*OWNED_PREFIXES, "TP3_")))
                     and k not in TP3_SETTINGS and k != "DRY_RUN")
    if invalid:
        raise ConfigError(f"tp3 does not accept {', '.join(invalid)}. Unset TP2 overrides before switching.")
    overrides = " ".join(k for k in TP3_SETTINGS if k in env)
    env = {**load_profile("tp3"), **env}
    if env.get("TP_GPU_IDS", "0,1,2") != "0,1,2":
        raise ConfigError("tp3 requires TP_GPU_IDS=0,1,2")
    mtp = env.get("TP3_MTP", "off")
    if mtp not in ("off", "adaptive"):
        raise ConfigError("TP3_MTP must be off (greedy supported) or adaptive (sampling only)")
    r = {}
    for name in (*TP3_SHARED, "DRY_RUN"):
        knob = BY_NAME[name]
        r[name] = _parse(knob, env[name]) if name in env else knob.default_value(r)
    if not r["BIND_ADDRESS"]:
        r["BIND_ADDRESS"] = "127.0.0.1"
    if r["BIND_ADDRESS"] != "127.0.0.1":
        raise ConfigError("tp3 uses host networking on BIND_ADDRESS=127.0.0.1 only")
    directory = "tp3-adaptive" if mtp == "adaptive" else "tp3"
    root = Path(env.get("TP3_DIR", Path(env.get("HOME", "~")) / ".cache/dsv41-recipe" / directory))
    if not root.is_absolute():
        raise ConfigError("TP3_DIR must be absolute")
    r.update(TP3_DIR=str(root), TP3_MTP=mtp, TP_GPU_IDS="0,1,2", PROFILE="tp3", SNAPSHOT=BY_NAME["SNAPSHOT"].default,
             CONTEXT_LENGTH="1048576", MAX_RUNNING_REQUESTS="4", MAX_TOTAL_TOKENS="1114112",
             CHUNKED_PREFILL_SIZE="3840", ENGRAM_STORAGE="hybrid", ENGRAM_CACHE_SIZE="112G",
             PROFILE_OVERRIDES=overrides)
    return r


def resolve(env: dict[str, str], *, recipe: str = "tp2") -> dict[str, str]:
    if recipe not in ("tp2", "tp3"):
        raise ConfigError(f"unknown recipe: {recipe}")
    if os.environ.get("DSV41_NO_LOCAL") != "1":
        env = {**load_profile(recipe, local=True), **env}
    r = resolve_tp3(env) if recipe == "tp3" else resolve_tp2(env)
    if not 1 <= int(r["PORT"]) <= 65535:
        raise ConfigError("PORT must be in 1..65535")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", r["CONTAINER_NAME"]):
        raise ConfigError("CONTAINER_NAME must be a Docker name")
    for name in ("SERVED_MODEL_NAME", "BIND_ADDRESS"):
        if not r[name].strip() or len(r[name].splitlines()) != 1:
            raise ConfigError(f"{name} must be a nonempty line")
    return r


def resolve_tp2(env: dict[str, str]) -> dict[str, str]:
    for k in REGISTRY:
        if k.removed and k.name in env:
            raise ConfigError(k.removed)
    if "PROFILE_OVERRIDES" in env:
        raise ConfigError("PROFILE_OVERRIDES is derived from the environment, not set in it")
    profile_name = _parse(BY_NAME["PROFILE"], env.get("PROFILE", BY_NAME["PROFILE"].default))
    if not profile_name:
        raise ConfigError("PROFILE='': name a profile (config/profiles/*.env) or leave it unset for `qualified`")
    if profile_name == "tp3":
        raise ConfigError("PROFILE=tp3 is not a TP2 profile. Run scripts/serve.sh tp3 instead.")
    profile = load_profile(profile_name)
    if Path(profile_path(profile_name)).stem != DEVELOPER_PROFILE:
        for k in REGISTRY:
            if k.name not in env:
                continue
            reason = developer_only(k)
            if reason and _parse(k, env[k.name]) != k.default:
                raise ConfigError(
                    f"{k.name}={env[k.name]}: {k.name} is {reason}; PROFILE={profile_name} refuses it. "
                    f"Run the experiment as PROFILE={DEVELOPER_PROFILE} (config/profiles/{DEVELOPER_PROFILE}.env), "
                    "which the resolved line and the manifest then record (T3.24b).")
    if env.get("ALLOW_UNKNOWN_KNOBS", "0") != "1":
        unknown = sorted(n for n in env if n.startswith(OWNED_PREFIXES) and n not in BY_NAME)
        if unknown:
            raise ConfigError(
                f"unknown knob(s) {' '.join(unknown)}: not declared in scripts/serve_config.py "
                f"(declare it there, or ALLOW_UNKNOWN_KNOBS=1 under PROFILE={DEVELOPER_PROFILE} to pass it through unchecked)")
    out: dict[str, str] = {}
    for k in REGISTRY:
        if k.removed:
            continue
        if k.name in env:
            out[k.name] = _parse(k, env[k.name])
        elif k.name in profile:
            out[k.name] = profile[k.name]
        else:
            out[k.name] = k.default_value(out)
    out["PROFILE_OVERRIDES"] = " ".join(name for name in out if name in env and name not in NOT_OVERRIDES)
    bind = out["BIND_ADDRESS"]
    if bind in ("", "localhost"):
        out["BIND_ADDRESS"] = "127.0.0.1"
    elif ":" in bind and not bind.startswith("["):
        out["BIND_ADDRESS"] = f"[{bind}]"
    if out["HOST_THREAD_CPUS"] == "auto":
        out["HOST_THREAD_CPUS"] = smt_siblings(int(out["KT_CPUINFER"]))
        out["HOST_THREAD_CPUS_AUTO"] = "1"
    elif out["HOST_THREAD_CPUS"]:
        _cpulist(out["HOST_THREAD_CPUS"])
    return out


def warnings(r: dict[str, str]) -> list[str]:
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
        path = os.path.realpath(os.path.expanduser(r["API_KEY_FILE"]))
        try:
            read_api_key(path)
            info = os.stat(path)
            if info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise ValueError("use a private key file owned by the launching user (chmod 0600)")
        except (OSError, ValueError) as e:
            raise ConfigError(f"API_KEY_FILE={r['API_KEY_FILE']}: {e} (T3.43a / R4)") from None
        r["API_KEY_FILE"] = path


def guards(r: dict[str, str]) -> None:
    check_experiments(r)
    pair = re.fullmatch(r"(0|[1-9][0-9]*),([1-9][0-9]*)", r["TP_GPU_IDS"])
    if not pair or int(pair[1]) >= int(pair[2]):
        raise ConfigError("TP_GPU_IDS must be two distinct ascending host GPU indices, e.g. 0,1 or 0,2")
    experts = int(r["KT_NUM_GPU_EXPERTS"])
    chunk = int(r["CHUNKED_PREFILL_SIZE"])
    ctx = int(r["CONTEXT_LENGTH"])
    slots = int(r["MAX_RUNNING_REQUESTS"])
    d = int(r["KT_MAX_DEFERRED"])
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
        # E61d prices the 6/12/18/24-row graphs for this fit only.
        fit = ADAPTIVE_DEFAULTS.copy()
        for key in ("SNAPSHOT", "DSPARK_K", "CONTEXT_LENGTH", "MAX_RUNNING_REQUESTS", "CHUNKED_PREFILL_SIZE",
                    "MEM_FRACTION_STATIC", "CUDA_GRAPH_BS", "CUDA_GRAPH_MAX_BS",
                    "SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE", "MAX_TOTAL_TOKENS"):
            fit[key] = BY_NAME[key].default_value(fit)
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
        lever = r["SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE"] == "1"
        if ctx > 65536 and slots > 1 and not (ctx <= 262144 and slots <= 4 and chunk == 8192 and experts == 219 and lever):
            raise ConfigError(
                f"CONTEXT_LENGTH={ctx} with MAX_RUNNING_REQUESTS={slots}: above 64K the qualified rungs are "
                "262K / 512K x 1 at 219 / 8192 (T3.29; 512K needs MEM_FRACTION_STATIC=0.962) and 262K x <=4 at 219 / 8192 "
                "with SGLANG_DSV41_EXPANDABLE_SEGMENTS_AFTER_CAPTURE=1 (T3.31 idea 8, re-qualified 2026-10-10; without the "
                "lever it OOMs on the third chunk). Larger multi-slot pools were never run. Set MAX_RUNNING_REQUESTS=1, "
                "CONTEXT_LENGTH=65536 (the 64K x 4 rung admits every placement the fit guards accept), or "
                "PROFILE=developer ALLOW_UNTESTED_FIT=1 to try (then stress-kv-full.py at that concurrency, nll-score.py --corpus).")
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
    return [f"{k.name}={r[k.name]}" for k in REGISTRY if k.sink == DIAGNOSTIC_ENV and k.name in env]


def shared_blob_mounts(repo: Path, snapshot: str) -> list[str]:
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


def shell_fragment(r: dict[str, str], env: dict[str, str]) -> str:
    if "TP3_MTP" in env:
        raise ConfigError("TP3_MTP requires the tp3 recipe. Use PROFILE=adaptive for TP2.")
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
    forwarded = container_env(r)
    emitted = {p.split("=", 1)[0] for p in forwarded}
    for k in REGISTRY:
        if k.sink == CONTAINER_ENV:
            assert (k.container_name or k.name) in emitted, f"{k.name} declared container-env but not emitted"
    lines.append("CONTAINER_ENV=" + shlex.quote(" ".join(forwarded)))
    lines.append("DIAG_ENV=" + shlex.quote(" ".join(diagnostic_env(r, env))))
    return "\n".join(lines) + "\n"


def endpoint_lines(r: dict[str, str]) -> list[str]:
    bind = r["BIND_ADDRESS"]
    host = {"0.0.0.0": "127.0.0.1", "[::]": "[::1]"}.get(bind, bind)
    return [f"URL=http://{host}:{r['PORT']}", f"MODEL={r['SERVED_MODEL_NAME']}", f"CONTAINER={r['CONTAINER_NAME']}"]


def profile_drift(name: str) -> list[str]:
    profile = load_profile(name)
    pure: dict[str, str] = {}
    for k in REGISTRY:
        if not k.removed:
            pure[k.name] = k.default_value(pure)
    if name == "adaptive":
        pure.update(ADAPTIVE_DEFAULTS)
    elif name == "tp3":
        pure.update(TP3_MTP="off", TP_GPU_IDS="0,1,2", TP3_DIR=_home(".cache/dsv41-recipe/tp3"))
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
        if cmd == "init-env" and len(argv) == 3:
            init_env(argv[2])
        elif cmd == "tp3":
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
            r = resolve(env)
            for w in warnings(r):
                print(w, file=sys.stderr)
            sys.stdout.write(shell_fragment(r, env))
        elif cmd == "resolved":
            r = resolve(env)
            guards(r)
            print(resolved_line(r))
        elif cmd == "endpoint":
            # A failed fit guard must not hide an already-running server from stop.sh.
            recipe = argv[2] if len(argv) > 2 else "tp2"
            for line in endpoint_lines(resolve(env, recipe=recipe)):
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
