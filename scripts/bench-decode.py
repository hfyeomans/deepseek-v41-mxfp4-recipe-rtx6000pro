#!/usr/bin/env python3
"""Decode throughput at fixed concurrency levels.

Method (matches the GLM and V4-Flash sibling recipes so numbers are comparable):
  - fixed code-agent style fixture, temperature 0.2, fixed seed, thinking off
  - --max-tokens forced output per sequence (default 256); min_tokens where supported
  - --warmup runs discarded, then --runs measured runs per concurrency level
  - each sequence is timed from its own first to last streamed token; aggregate
    decode = sum of per-sequence rates; TTFT excluded and reported separately
  - nearest-rank p95 of within-stream event gaps pooled per run. A server can
    batch multiple tokens per event; this measures pauses seen by the client.
  - median / min / max across runs

If the server exposes Prometheus /metrics with spec-decode counters, the
acceptance rate delta is recorded per run (SGLang and vLLM both do).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_manifest import stamp_or_exit  # noqa: E402
from openai_client import chat_stream, get_json  # noqa: E402

FIXTURE = (
    "You are a senior engineer. Review the following Python module for correctness and performance, then rewrite it "
    "with type hints, docstrings, and a small pytest suite. Explain each change briefly.\n\n"
    "```python\nimport os, json\n\ndef load(path):\n    d = {}\n    for f in os.listdir(path):\n        if f.endswith('.json'):\n"
    "            d[f] = json.load(open(os.path.join(path, f)))\n    return d\n\ndef merge(a, b):\n    for k in b:\n"
    "        if k in a and isinstance(a[k], dict):\n            merge(a[k], b[k])\n        else:\n            a[k] = b[k]\n"
    "    return a\n\ndef main():\n    cfg = merge(load('base'), load('override'))\n    print(json.dumps(cfg))\n```\n"
)

# Domain-diverse prompts for --distinct-prompts. With one shared fixture, every
# concurrent stream routes to nearly the same experts, so a CPU/DRAM expert tier
# reads each expert once for all streams and the aggregate rate overstates what
# mixed traffic gets. Streams cycle through these; stream i also gets its own seed.
DISTINCT_FIXTURES = [
    FIXTURE,
    "Write a 600-word short story set in a lighthouse during a winter storm, told from the keeper's point of view. "
    "Include dialogue with a stranded sailor and end on an unresolved note.",
    "Explain, for a strong undergraduate, why the Fourier transform of a Gaussian is a Gaussian. Derive it, then "
    "discuss what this implies for the uncertainty principle and for the heat equation.",
    "Draft a detailed itinerary for a 10-day cycling trip through the Pyrenees in September: daily distances, climbs, "
    "towns to sleep in, food, and how to handle a mechanical failure far from a bike shop.",
    "Compare the tax treatment of a sole proprietorship, an S corporation, and a C corporation for a US consultant "
    "earning about $300k a year. Walk through the arithmetic for each and name the assumptions.",
    "Translate the following into idiomatic Spanish and then critique your own translation line by line: "
    "'The committee, having reviewed the evidence at length, declined to act, citing procedural concerns it never specified.'",
    "You are a Kubernetes SRE. A deployment's pods are OOMKilled every 40 minutes although the container's RSS never "
    "exceeds half its limit. List the hypotheses in order of likelihood and the exact commands to test each.",
    "Summarize the causes of the 1873 financial panic and compare them with 2008. Where do the analogies break down?",
]

# Copy-heavy prompts for --fixture-set copy (E23 R6, n-gram speculation): the right answer
# re-emits long spans of the prompt, which is where a suffix-cache drafter can accept many
# tokens per verify. Built deterministically so the prompt is the same in every run.
def _copy_module() -> str:
    lines = ["import json", "import os", "from dataclasses import dataclass, field", "from pathlib import Path", "",
             "", "@dataclass", "class Record:", "    key: str", "    value: float", "    tags: list[str] = field(default_factory=list)",
             "", "    def scaled(self, factor: float) -> 'Record':", "        return Record(self.key, self.value * factor, list(self.tags))", "", ""]
    for i in range(1, 13):
        lines += [f"def step_{i:02d}(records: list[Record], threshold: float = {i * 0.25:.2f}) -> list[Record]:",
                  f"    \"\"\"Keep records whose value exceeds the threshold and tag them with 'step{i:02d}'.\"\"\"",
                  "    out = []", "    for r in records:", "        if r.value > threshold:",
                  f"            out.append(Record(r.key, r.value, r.tags + ['step{i:02d}']))", "    return out", "", ""]
    lines += ["def load(path: Path) -> list[Record]:", "    data = json.loads(path.read_text())",
              "    return [Record(d['key'], float(d['value']), list(d.get('tags', []))) for d in data]", ""]
    return "\n".join(lines)


def _copy_table() -> str:
    rows = ["| id | host | region | cpu_pct | mem_gib | status |", "|---|---|---|---|---|---|"]
    regions = ("us-east-1", "us-west-2", "eu-central-1", "ap-south-1")
    for i in range(1, 41):
        rows.append(f"| {i:03d} | node-{(i * 7919) % 1000:03d}.internal | {regions[i % 4]} | {(i * 37) % 100}.{i % 10} | "
                    f"{(i * 13) % 256} | {'ok' if i % 5 else 'degraded'} |")
    return "\n".join(rows)


COPY_FIXTURES = [
    "Rename the function `load` to `load_records` and change every `step_NN` function's docstring to say "
    "'Keep records above the threshold' instead of its current text. Output the complete module with those "
    "edits and nothing else, in one ```python block.\n\n```python\n" + _copy_module() + "```\n",
    "Re-emit the following table in full, sorted by `id` descending, keeping every column and value exactly as "
    "given. Output only the table.\n\n" + _copy_table() + "\n",
]

FIXTURE_SETS = {"distinct": DISTINCT_FIXTURES, "copy": COPY_FIXTURES}

SPEC_PATTERNS = {
    "accepted": re.compile(r"^(?:sglang:|vllm:)?spec_decode_num_accepted_tokens_total(?:\{[^}]*\})?\s+([0-9.e+]+)", re.M),
    "draft": re.compile(r"^(?:sglang:|vllm:)?spec_decode_num_draft_tokens_total(?:\{[^}]*\})?\s+([0-9.e+]+)", re.M),
}


def spec_counters(url: str) -> dict[str, float] | None:
    try:
        text = urllib.request.urlopen(f"{url}/metrics", timeout=5).read().decode()
    except Exception:  # noqa: BLE001
        return None
    out = {}
    for k, rx in SPEC_PATTERNS.items():
        vals = [float(m.group(1)) for m in rx.finditer(text)]
        if vals:
            out[k] = sum(vals)
    return out or None


def one_run(url: str, model: str, concurrency: int, max_tokens: int, seed: int, distinct: bool = False,
            fixture_offset: int = 0, fixture_set: str = "distinct") -> dict:
    before = spec_counters(url)
    t0 = time.perf_counter()
    fixtures = FIXTURE_SETS[fixture_set]

    def prompt(i: int) -> str:
        return fixtures[(i + fixture_offset) % len(fixtures)] if distinct else FIXTURE

    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(chat_stream, url, model, [{"role": "user", "content": prompt(i)}], max_tokens=max_tokens,
                          temperature=0.2, seed=seed + i, thinking=False,
                          extra={"min_tokens": max_tokens, "ignore_eos": True}) for i in range(concurrency)]
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    after = spec_counters(url)
    rates = [r.decode_tps() or 0.0 for r in results]
    gaps = sorted(gap for r in results for gap in r.stream_gaps_ms)
    # Wall-clock aggregate: honest when the server queues requests (e.g. max-num-seqs
    # below the concurrency level); the summed per-sequence rate is not, because
    # queued sequences run one after another yet each still reports its own full rate.
    total_tokens = sum(r.completion_tokens or 0 for r in results)
    wall_tps = total_tokens / wall_s if wall_s > 0 else 0.0
    acc = None
    if before and after and "draft" in before and "draft" in after:
        d = after["draft"] - before["draft"]
        a = after.get("accepted", 0) - before.get("accepted", 0)
        acc = (a / d) if d > 0 else None
    return {
        "aggregate_decode_tps": sum(rates),
        "wall_tps": wall_tps,
        "wall_s": wall_s,
        "per_seq_tps": rates,
        "ttft_s": [r.ttft_s for r in results],
        "stream_gap_count": len(gaps),
        "p95_stream_gap_ms": gaps[math.ceil(0.95 * len(gaps)) - 1] if gaps else None,
        "completion_tokens": [r.completion_tokens for r in results],
        "finish_reasons": [r.finish_reason for r in results],
        "spec_acceptance": acc,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8010")
    ap.add_argument("--model", default=None)
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--distinct-prompts", action="store_true", default=True,
                    help="give each concurrent stream a different-domain prompt (defeats expert-routing overlap "
                         "between streams; the default since T3.43c / R28, as every recorded C2+ figure is)")
    ap.add_argument("--same-prompt", dest="distinct_prompts", action="store_false",
                    help="every stream gets the same fixture (the pre-R28 default; the headline marks such rows)")
    ap.add_argument("--fixture-offset", type=int, default=0,
                    help="with --distinct-prompts, start the fixture cycle at this index (isolate one prompt at C=1)")
    ap.add_argument("--fixture-set", choices=sorted(FIXTURE_SETS), default="distinct",
                    help="with --distinct-prompts: 'distinct' = the 8 domain-diverse prompts; 'copy' = the 2 copy-heavy "
                         "prompts (edit a module given in the prompt; re-emit a table) for speculation (E23 R6)")
    args = ap.parse_args()

    model = args.model or get_json(f"{args.url}/v1/models")["data"][0]["id"]
    levels = [int(x) for x in args.concurrency.split(",")]
    report = {"url": args.url, "model": model, "max_tokens": args.max_tokens, "runs": args.runs, "warmup": args.warmup,
              "distinct_prompts": args.distinct_prompts, "fixture_offset": args.fixture_offset,
              "fixture_set": args.fixture_set,
              "method": "per-sequence first-to-last-token rate summed (median_tps); total tokens / batch wall time incl. TTFT (median_wall_tps)",
              "levels": []}
    print(f"model={model}  runs={args.runs} warmup={args.warmup} max_tokens={args.max_tokens}"
          f"{'  distinct-prompts' if args.distinct_prompts else ''}")
    print(f"{'C':>3} {'median tok/s':>13} {'min':>9} {'max':>9} {'wall tok/s':>11} {'med TTFT s':>11} {'accept':>7}")
    for c in levels:
        for _ in range(args.warmup):
            one_run(args.url, model, c, args.max_tokens, args.seed, args.distinct_prompts, args.fixture_offset,
                    args.fixture_set)
        runs = [one_run(args.url, model, c, args.max_tokens, args.seed + 100 * i, args.distinct_prompts,
                        args.fixture_offset, args.fixture_set)
                for i in range(args.runs)]
        aggs = [r["aggregate_decode_tps"] for r in runs]
        walls = [r["wall_tps"] for r in runs]
        ttfts = [t for r in runs for t in r["ttft_s"]]
        accs = [r["spec_acceptance"] for r in runs if r["spec_acceptance"] is not None]
        level = {"concurrency": c, "median_tps": statistics.median(aggs), "min_tps": min(aggs), "max_tps": max(aggs),
                 "median_wall_tps": statistics.median(walls),
                 "median_ttft_s": statistics.median(ttfts), "median_spec_acceptance": statistics.median(accs) if accs else None,
                 "runs": runs}
        report["levels"].append(level)
        acc_s = f"{level['median_spec_acceptance'] * 100:6.2f}%" if accs else "    n/a"
        print(f"{c:>3} {level['median_tps']:13.2f} {level['min_tps']:9.2f} {level['max_tps']:9.2f} {level['median_wall_tps']:11.2f} "
              f"{level['median_ttft_s']:11.3f} {acc_s}")
    report["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    if args.output:
        stamp_or_exit(report, args.output, "bench-decode.py")
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
