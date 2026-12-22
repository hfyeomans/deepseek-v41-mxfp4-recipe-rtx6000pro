#!/usr/bin/env python3
"""HumanEval pass@1, greedy, on the served hybrid (E32)."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_manifest import stamp_or_exit  # noqa: E402
from openai_client import chat_stream, get_json  # noqa: E402

# Dataset (MIT): https://github.com/openai/human-eval/blob/master/data/HumanEval.jsonl.gz
DEFAULT_DATASET = Path.home() / ".cache" / "dsv41-recipe" / "humaneval" / "HumanEval.jsonl.gz"
DATA_SHA = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
MLX_STREAM_FAILS = (32, 83, 132, 140, 145, 163)
INSTRUCTION = (
    "Complete the following Python function. Reply with the complete, runnable function (its imports, "
    "signature and body) in one ```python code block and nothing else.\n\n```python\n{prompt}\n```"
)
FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)

RUNNER = r'''
import json, os, subprocess, sys
timeout = float(sys.argv[1])
# HumanEval 38, 50 and 53 draw test inputs from Python's global RNG.
seed = int(sys.argv[2])
os.environ["PYTHONHASHSEED"] = "0"
run = f"import random, runpy, sys; random.seed({seed}); runpy.run_path(sys.argv[1], run_name='__main__')"
path = os.path.join("/work/programs", sys.argv[3])
with open(path, 'wb') as f:
    f.write(sys.stdin.buffer.read())
with open(path + '.err', 'w+b') as log:
    try:
        p = subprocess.run([sys.executable, "-c", run, path], stdout=subprocess.DEVNULL, stderr=log, timeout=timeout)
        log.seek(max(0, log.tell() - 2400))
        print(json.dumps(dict(passed=p.returncode == 0, returncode=p.returncode,
                              stderr_tail=log.read(2400).decode(errors='replace')[-600:])))
    except subprocess.TimeoutExpired:
        print(json.dumps(dict(passed=False, returncode=None, stderr_tail='timeout')))
'''


def save(path: Path, text: str) -> None:
    # Prior graders created root-owned files. Replace the entry without following it.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / path.name
        target.write_text(text)
        target.replace(path)


def load_problems(path: Path) -> list[dict]:
    data = path.read_bytes()
    if path == DEFAULT_DATASET and hashlib.sha256(data).hexdigest() != DATA_SHA:
        raise SystemExit(f"HumanEval SHA256 mismatch: {path}. For custom data use --dataset with another path.")
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def task_index(task_id: str) -> int:
    return int(task_id.split("/")[-1])


def extract_program(problem: dict, text: str) -> tuple[str, str]:
    """Last fenced code block; if it does not define the entry point, treat it as a completion of
    the dataset prompt (prompt + code), the classic HumanEval mode. Returns (program, mode)."""
    blocks = FENCE.findall(text)
    code = blocks[-1] if blocks else text
    code = code.rstrip() + "\n"
    if re.search(rf"^\s*def\s+{re.escape(problem['entry_point'])}\s*\(", code, re.M):
        return code, "full-function"
    return problem["prompt"] + code, "completion"


def generate(args, model: str, problems: list[dict], out: Path, *, hyperflare: bool = False) -> dict:
    programs = out / "programs"
    if programs.is_symlink():
        raise SystemExit(f"refusing linked program directory: {programs}")
    programs.mkdir(parents=True, exist_ok=True)
    salt = time.time_ns()

    def one(problem: dict) -> dict:
        messages = [{"role": "user", "content": INSTRUCTION.format(prompt=problem["prompt"].rstrip())}]
        options = {}
        if hyperflare:
            # Reusing previous turns can change the prefill path. Benchmark fresh prompts.
            options["extra"] = dict(top_p=1.0, top_k=-1, chat_template_kwargs=dict(enable_thinking=args.thinking),
                                    cache_salt=f"human-{salt}-{task_index(problem['task_id'])}")
        r = chat_stream(args.url, model, messages, max_tokens=args.max_tokens, temperature=0.0, seed=args.seed,
                        thinking=args.thinking, **options)
        if hyperflare and ((r.reasoning and not args.thinking) or not r.prompt_tokens or not r.completion_tokens
                           or not r.stream_token_events or r.finish_reason not in ("stop", "length")
                           or (r.raw_usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)):
            raise ValueError(f"Unexpected thinking, usage, stop or cache hit for {problem['task_id']}")
        program, mode = extract_program(problem, r.text)
        return {"task_id": problem["task_id"], "text": r.text, "program": program, "mode": mode,
                "reasoning_chars": len(r.reasoning),
                "ttft_s": r.ttft_s, "total_s": r.total_s, "decode_tps": r.decode_tps(),
                "completion_tokens": r.completion_tokens, "prompt_tokens": r.prompt_tokens,
                "finish_reason": r.finish_reason}

    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        samples = list(ex.map(one, problems))
    wall = time.perf_counter() - t0
    save(out / "samples.jsonl", "".join(json.dumps(s) + "\n" for s in samples))
    by_id = {p["task_id"]: p for p in problems}
    for s in samples:
        p = by_id[s["task_id"]]
        name = f"{task_index(s['task_id']):03d}.py"
        save(programs / name, s["program"] + "\n\n" + p["test"] + f"\n\ncheck({p['entry_point']})\n")
    tps = [s["decode_tps"] for s in samples if s["decode_tps"]]
    ttft = [s["ttft_s"] for s in samples]
    toks = [s["completion_tokens"] or 0 for s in samples]
    gen = {"wall_s": wall, "n": len(samples), "concurrency": args.concurrency, "max_tokens": args.max_tokens,
           "seed": args.seed, "temperature": 0.0, "thinking": args.thinking,
           "median_reasoning_chars": statistics.median([s["reasoning_chars"] for s in samples]),
           "median_decode_tps": statistics.median(tps) if tps else None,
           "min_decode_tps": min(tps) if tps else None, "max_decode_tps": max(tps) if tps else None,
           "median_ttft_s": statistics.median(ttft), "max_ttft_s": max(ttft),
           "median_completion_tokens": statistics.median(toks), "total_completion_tokens": sum(toks),
           "finish_reasons": {k: sum(1 for s in samples if s["finish_reason"] == k)
                              for k in sorted({str(s["finish_reason"]) for s in samples})},
           "modes": {k: sum(1 for s in samples if s["mode"] == k) for k in ("full-function", "completion")}}
    print(f"generated {len(samples)} in {wall:.0f} s: decode median {gen['median_decode_tps']:.2f} tok/s "
          f"(min {gen['min_decode_tps']:.2f}), TTFT median {gen['median_ttft_s']:.3f} s, "
          f"finish {gen['finish_reasons']}, modes {gen['modes']}")
    return gen


def run_programs(programs: Path, image: str, timeout: float, seed: int) -> dict:
    paths = sorted(programs.glob('*.py'))
    if not paths or programs.is_symlink() or any(
            not re.fullmatch(r'[0-9]{3,}\.py', p.name) or p.is_symlink() or not p.is_file() for p in paths):
        raise SystemExit(f"expected numbered program files under {programs}; run the generate phase first")
    cmd = ["docker", "run", "--rm", "-i", "--pull", "never", "--network", "none", "--read-only",
           "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
           "--pids-limit", "32", "--memory", "512m", "--cpus", "1",
           "--tmpfs", "/work/programs:noexec,nosuid,nodev,size=16m,mode=1777",
           "--entrypoint", "python3", "--", image, "-c", RUNNER, str(timeout), str(seed)]

    def grade(path: Path) -> tuple[str, dict]:
        p = subprocess.run([*cmd, path.name], input=path.read_bytes(), capture_output=True)
        if p.returncode:
            raise SystemExit(f"scoring container failed rc={p.returncode}\n{p.stderr[-2000:].decode(errors='replace')}")
        return path.stem, json.loads(p.stdout)

    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(grade, paths))


def score(args, out: Path, *, test_seed: int = 0) -> dict:
    results = run_programs(out / "programs", args.image, args.timeout, test_seed)
    save(out / "runner.py", RUNNER)
    save(out / "results.json", json.dumps(results, indent=1))
    n = len(results)
    passed = sorted(int(k) for k, v in results.items() if v["passed"])
    failed = sorted(int(k) for k, v in results.items() if not v["passed"])
    common = set(map(int, results)).difference(MLX_STREAM_FAILS)
    sc = {"image": args.image, "timeout_s": args.timeout, "n": n, "passed": len(passed), "failed": failed,
          "random_seed": test_seed, "python_hash_seed": 0,
          "pass_at_1": len(passed) / n,
          "mlx_stream_fails": {"ids": list(MLX_STREAM_FAILS),
                               "ours_passed": sorted(i for i in MLX_STREAM_FAILS if i in passed)},
          "excluding_mlx_stream_fails": {"n": len(common), "passed": len(common.intersection(passed))},
          "failed_detail": {str(i): results[str(i).zfill(3)]["stderr_tail"].strip().splitlines()[-1:]
                            for i in failed}}
    print(f"pass@1 {len(passed)}/{n} = {sc['pass_at_1']:.4f}; failed {failed}; "
          f"on mlx-stream's 6 failures we pass {sc['mlx_stream_fails']['ours_passed']}; "
          f"excluding those six: {sc['excluding_mlx_stream_fails']['passed']}/{len(common)}")
    return sc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0, help="model generation seed")
    ap.add_argument("--test-seed", type=int, default=0, help="Python seed for randomized test cases (default: 0)")
    ap.add_argument("--concurrency", type=int, default=1, help="1 keeps per-request decode/TTFT single-stream")
    ap.add_argument("--limit", type=int, default=None, help="first N problems (smoke test)")
    ap.add_argument("--thinking", action="store_true",
                    help="thinking on (long-reasoning decode traffic; the answer is still the last fenced block of the "
                         "content, the reasoning is kept per sample as a length only)")
    ap.add_argument("--phase", choices=("all", "generate", "score"), default="all")
    ap.add_argument("--image", default="dsv41-kt:recipe", help="image for the no-network scoring container")
    ap.add_argument("--timeout", type=float, default=20.0, help="per-problem wall timeout in the scorer")
    args = ap.parse_args()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.json"
    for path in (report_path, out / "manifest.json"):
        if path.is_symlink():
            raise SystemExit(f"refusing linked evidence: {path}")
    report = json.loads(report_path.read_text()) if report_path.exists() else {}

    def save_report():
        report["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        stamp_or_exit(report, report_path, "bench-humaneval.py")
        save(report_path, json.dumps(report, indent=2) + "\n")

    if args.phase in ("all", "generate"):
        if not args.dataset.exists():
            raise SystemExit(f"dataset not found: {args.dataset} (data/HumanEval.jsonl.gz from "
                             f"github.com/openai/human-eval)")
        problems = load_problems(args.dataset)[: args.limit]
        models = get_json(f"{args.url.rstrip('/')}/v1/models")["data"]
        selected = next((m for m in models if not args.model or m["id"] == args.model), None)
        if selected is None:
            raise SystemExit(f"No matching served model at {args.url}: {args.model}")
        model = selected["id"]
        if "flare" in selected:
            limits = selected["flare"]["sampling_ranges"]["temperature"]
            if not limits or limits["min"] != 0:
                raise SystemExit(f"{model} does not advertise greedy decoding at temperature 0")
        report = {"url": args.url, "model": model, "dataset": str(args.dataset).replace(str(Path.home()), "~"),
                  "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(), "n_problems": len(problems),
                  "method": f"chat completion, greedy (temperature 0), one sample, thinking {'on' if args.thinking else 'off'}, last fenced block "
                            "(+ dataset prompt when the block lacks the entry point) run against check() in a "
                            "no-network container",
                  "generate": generate(args, model, problems, out, hyperflare="flare" in selected)}
        save_report()
    if args.phase in ("all", "score"):
        if "generate" not in report:
            raise SystemExit(f"{report_path} has no generate phase; run --phase generate first")
        report["score"] = score(args, out, test_seed=args.test_seed)
        save_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
