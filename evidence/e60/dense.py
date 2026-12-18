"""E60d: check complete Flash-1214 TP2 decode steps and pair the custom reductions."""
from bisect import bisect_left
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import runpy
import sys

profile = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'scripts/step-profile.py'))
STEPS = 8
REDUCTIONS = 83


def rank_trace(path, width, multiplies_per_step):
    with gzip.open(path) as f:
        trace = json.load(f)
    # Each layer returns one BF16 hidden vector per stream, on rank 0 only.
    returns = [e for e in trace['traceEvents'] if e.get('cat') == 'gpu_memcpy'
               and e['name'].startswith('Memcpy HtoD (Pinned') and e['args']['bytes'] == width*5120*2]
    kernels = sorted((e for e in trace['traceEvents'] if e.get('cat') == 'kernel' and e['ph'] == 'X'),
                     key=lambda e: e['ts'])
    calls, us = Counter(), Counter()
    reductions, dense = [], []
    steps = pages = multiplies = 0
    for event in kernels:
        name = event['name']
        start = event['ts']
        end = start + event['dur']
        category = profile['categorize'](name)
        if category.startswith('dense_fp8_'):
            calls[category] += 1
            us[category] += event['dur']
            dense.append((start, end))
            multiplies += category != 'dense_fp8_split_k'
        if 'cross_device_reduce_1stage' in name:
            reductions.append((start, end))
        if name == '_page_split_kernel':
            pages += 1
        if 'ncclDevKernel_AllGather' in name:
            steps += 1
            assert (pages, multiplies, len(reductions)) == (40*steps, multiplies_per_step*steps, REDUCTIONS*steps), path
    assert steps == STEPS and (pages, multiplies, len(reductions)) == (40*steps, multiplies_per_step*steps, REDUCTIONS*steps), path
    assert all(t <= s for (_, t), (s, _) in zip(reductions, reductions[1:]))
    activity = [(e['ts'], e['ts'] + e['dur']) for e in trace['traceEvents']
                if e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset') and e['ph'] == 'X']
    busy_ms, _ = profile['union_ms'](dense)
    record = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), calls=dict(calls),
                  kernel_us=dict(us), dense_ms_per_step=busy_ms/steps)
    return trace['baseTimeNanoseconds'], reductions, record, returns, activity


def paired(directory, multiplies_per_step=202):
    paths = sorted(directory.glob('*-TP-*.trace.json.gz'))
    left, right = paths
    assert left.name.replace('-TP-0.', '-TP-1.') == right.name
    width = int(directory.name[1:])
    epoch0, a, rank0, copies, activity = rank_trace(left, width, multiplies_per_step)
    epoch1, b, rank1, peer_copies, _ = rank_trace(right, width, multiplies_per_step)
    assert epoch0 == epoch1 and rank0['calls'] == rank1['calls']
    assert len(copies) == 40*STEPS and not peer_copies
    starts = [s for s, _ in a]
    handoffs = set()
    waiting = []
    copy_us = 0
    for copy in copies:
        start = copy['ts']
        i = bisect_left(starts, start)
        assert 0 < i < len(a) and a[i-1][1] <= start and start + copy['dur'] <= starts[i]
        handoffs.add(i)
        if b[i][0] < start:
            waiting.append((b[i][0], start))
        copy_us += copy['dur']
    assert len(handoffs) == len(copies) and len({i % REDUCTIONS for i in handoffs}) == 40
    # Count only the part of rank 1's wait with no recorded work on any rank 0 stream.
    before_copy, _ = profile['union_ms'](waiting)
    busy, _ = profile['union_ms'](activity)
    combined, _ = profile['union_ms'](activity + waiting)
    # An early rank waiting for the other one is not extra serial step time.
    late0 = late1 = last_arrival_to_exit = max_exit_skew = 0
    for (s0, e0), (s1, e1) in zip(a, b, strict=True):
        assert max(s0, s1) < min(e0, e1), 'unpaired reductions or clock skew'
        late0 += max(s0-s1, 0)
        late1 += max(s1-s0, 0)
        last_arrival_to_exit += max(e0, e1) - max(s0, s1)
        max_exit_skew = max(max_exit_skew, abs(e0-e1))
    handoff_late = sum(max(a[i][0] - b[i][0], 0) for i in handoffs)
    scale = STEPS * 1000
    return dict(launch=directory.parent.name, width=width, ranks=[rank0, rank1],
                late_ms_per_step=[late0/scale, late1/scale], after_arrival_ms_per_step=last_arrival_to_exit/scale,
                handoff_late_ms_per_step=handoff_late/scale, before_copy_ms_per_step=before_copy/STEPS,
                idle_before_copy_ms_per_step=(combined-busy)/STEPS, copy_ms_per_step=copy_us/scale,
                max_exit_skew_us=max_exit_skew)


if __name__ == '__main__':
    for directory in sys.argv[1:]:
        print(json.dumps(paired(Path(directory))))
