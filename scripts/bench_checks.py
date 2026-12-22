#!/usr/bin/env python3
import re
from collections.abc import Sequence

WORD_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9'’\-.,:;!?()\[\]{}`\"/+*=<>_#%&$]*$")


def gibberish_score(text: str) -> float:
    words = text.split()
    if not words:
        return 1.0
    return sum(1 for word in words if not WORD_RE.match(word)) / len(words)


def common_prefix_len(a: Sequence, b: Sequence) -> int:
    for i, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return i
    return min(len(a), len(b))


def compare_logprobs(a, b):
    """First token mismatch (including truncation), max and mean logprob drift before it."""
    diffs = []
    for (token_a, lp_a), (token_b, lp_b) in zip(a, b):
        if token_a != token_b:
            break
        diffs.append(abs(lp_a - lp_b))
    n = len(diffs)
    first = None if n == len(a) == len(b) else n
    return first, max(diffs, default=0.0), sum(diffs) / n if n else 0.0
