#!/usr/bin/env python3
"""Deterministic inputs shared by the serving and offline benchmarks."""
import random
from pathlib import Path

DEFAULT_PROMPTS = [
    "Explain, in three short paragraphs, why the sky appears blue during the day and red at sunset.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, then show its output for n=10.",
    "List the planets of the solar system in order from the Sun, one per line, with one fact about each.",
    "Summarize the plot of Romeo and Juliet in five sentences without naming any character other than the two leads.",
]

FILLER_WORDS = ("ledger", "granite", "harbor", "signal", "meadow", "copper", "lantern", "orbit", "timber", "quartz",
                "velvet", "canyon", "pixel", "saffron", "anchor", "glacier", "marble", "cobalt", "ember", "willow")
BENCH_WORDS = FILLER_WORDS + ("compile", "buffer", "kernel", "socket", "thread", "cache", "vector", "schema", "token", "stride")
NEEDLE_DEPTHS = (0.05, 0.25, 0.50, 0.75, 0.95, 0.99)


def numbered_words(count: int, rng: random.Random, words=BENCH_WORDS) -> str:
    return " ".join(rng.choice(words) + (str(rng.randrange(1000)) if rng.random() < 0.2 else "") for _ in range(count))


def prefill_prompt(tokens: int, rng: random.Random) -> str:
    return numbered_words(int(tokens / 1.3), rng) + "\n\nReply with the single word DONE."


def stress_prompt(tokens: int, rng: random.Random) -> str:
    return numbered_words(int(tokens / 1.3), rng) + "\n\nWrite a long, detailed essay about the words above."


def build_needle_prompt(context_tokens: int, needles: int, rng: random.Random) -> tuple[str, dict[str, str]]:
    keys = {f"record-{rng.randrange(10**6):06d}": f"{rng.randrange(10**8):08d}" for _ in range(needles)}
    body_tokens = int(context_tokens * 0.975) - 600

    def filler(fraction):
        count = int(int(body_tokens * fraction) / 1.10)
        return " ".join(rng.choice(FILLER_WORDS) for _ in range(count))

    segments = []
    prev = 0.0
    for (key, code), depth in zip(keys.items(), NEEDLE_DEPTHS):
        segments.append(filler(depth - prev))
        segments.append(f"\nThe access code for {key} is {code}.\n")
        prev = depth
    segments.append(filler(1.0 - prev))
    question = "\n\nList the access code for each of these records, one per line as 'record: code', and nothing else: " + ", ".join(keys)
    return "".join(segments) + question, keys


def corpus_document(target_tokens: int) -> str:
    corpus = Path(__file__).resolve().parent / "fixtures" / "nll-corpus"
    text = ""
    for path in sorted(corpus.glob("*.txt")):
        text += path.read_text(errors="replace") + "\n\n"
        if len(text) >= target_tokens * 4:
            break
    return "Here is a document:\n\n" + text[:target_tokens * 4] + "\n\n"


FIXTURE = (
    "You are a senior engineer. Review the following Python module for correctness and performance, then rewrite it "
    "with type hints, docstrings, and a small pytest suite. Explain each change briefly.\n\n"
    "```python\nimport os, json\n\ndef load(path):\n    d = {}\n    for f in os.listdir(path):\n        if f.endswith('.json'):\n"
    "            d[f] = json.load(open(os.path.join(path, f)))\n    return d\n\ndef merge(a, b):\n    for k in b:\n"
    "        if k in a and isinstance(a[k], dict):\n            merge(a[k], b[k])\n        else:\n            a[k] = b[k]\n"
    "    return a\n\ndef main():\n    cfg = merge(load('base'), load('override'))\n    print(json.dumps(cfg))\n```\n"
)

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
