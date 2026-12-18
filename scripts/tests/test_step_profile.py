#!/usr/bin/env python3
"""Keep FP8 decode work visible when dispatch switches between GEMM and GEMV."""
import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def test_dense_fp8_breakdown():
    kernels = [('_w8a8_block_fp8_matmul', 100), ('_fp8_gemv_block32', 60),
               ('_reduce_block_fp8_split_k', 20), ('cublas_bf16_gemv', 80)]
    events = [dict(ph='X', cat='kernel', ts=200*i, dur=duration, name=name)
              for i, (name, duration) in enumerate(kernels)]
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / 'rank.trace.json.gz'
        output = Path(tmp) / 'summary.json'
        with gzip.open(trace, 'wt') as f:
            json.dump({'traceEvents': events}, f)
        script = Path(__file__).resolve().parents[1] / 'step-profile.py'
        subprocess.run([sys.executable, script, trace, '--steps', '2', '--output', output],
                       check=True, stdout=subprocess.DEVNULL)
        categories = json.loads(output.read_text())['trace']['by_category_ms_per_step']
        assert categories == {'dense_fp8_gemm': 0.05, 'dense_fp8_gemv': 0.03,
                              'dense_fp8_split_k': 0.01, 'bf16_gemm': 0.04}, categories


if __name__ == '__main__':
    test_dense_fp8_breakdown()
