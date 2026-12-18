"""E58l.1: intersect TP2 handoff stalls with work due in the CPU queue."""
from bisect import bisect_left
import gzip
import hashlib
import json
from pathlib import Path
import struct
import sys

from evidence.e58.prefix import audit
from evidence.e60.dense import paired, profile, rank_trace, STEPS
from evidence_manifest import load


def overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def repair(ranks):
    total = max(r['done'] for r in ranks) - min(r['begin'] for r in ranks)
    a, b = [r['stamps'] for r in ranks]
    for r in ranks:
        times = [r['begin'], *r['stamps'], r['done']]
        assert times == sorted(times)
    # Optimistic: give both streams a simultaneous start and free drains and
    # barriers. Host enqueue and GPU execution overlap within this span.
    span = max(t[5]-t[3] for t in (a, b))
    for i in (2, 5):
        assert max(a[i], b[i]) <= min(a[i+1], b[i+1])
    return dict(total_ns=total, span_ns=span, outside_ns=total-span,
                stream_ms=[r['stream_ms'] for r in ranks],
                enqueue_ns=[t[4]-t[3] for t in (a, b)],
                drain_ns=[t[5]-t[4] for t in (a, b)],
                barrier_skew_ns=sum(abs(a[i]-b[i]) for i in (2, 5)),
                barrier_tail_ns=sum(max(a[i+1], b[i+1])-max(a[i], b[i]) for i in (2, 5)))


def collectives(paths):
    gathers, waits = [], []
    for path in paths:
        with gzip.open(path) as f:
            events = json.load(f)['traceEvents']
        gathers.append(sorted((e['ts'], e['ts'] + e['dur']) for e in events
                              if e.get('cat') == 'kernel' and 'ncclDevKernel_AllGather' in e['name']))
        # API duration is not time that the GPU stalled on the dependency.
        waits.append(sum(e['dur'] for e in events if e['name'] == 'cudaStreamWaitEvent'))
    skew = tail = 0
    for (s, e), (u, v) in zip(*gathers, strict=True):
        assert max(s, u) <= min(e, v)
        skew += abs(s-u)
        tail += max(e, v) - max(s, u)
    return dict(gather_skew_us=skew/STEPS, gather_tail_us=tail/STEPS,
                wait_api_us=[w/STEPS for w in waits])


def handoffs(directory, records):
    paths = sorted(directory.glob('*-TP-*.trace.json.gz'))
    width = int(directory.name[1:])
    count = 202 if width == 1 else 210
    check = paired(directory, count)
    epoch, left, _, copies, activity = rank_trace(paths[0], width, count)
    _, right, _, _, _ = rank_trace(paths[1], width, count)
    _, gaps = profile['union_ms'](activity)
    starts = [s for s, _ in left]
    jobs, syncs = [], []
    for tag, start, end in records:
        # Queue and Kineto clocks are both Unix time. Subtract the epoch as
        # integers before converting to the trace's relative microseconds.
        t = ((tag if tag > 0 else start)-epoch)/1000
        if starts[0] <= t < left[-1][1]:
            if tag > 0:
                jobs.append((t, (start-epoch)/1000, (end-epoch)/1000))
            else:
                syncs.append(((start-epoch)/1000, (end-epoch)/1000, -1-tag))
    jobs.sort()
    syncs.sort()
    queued = [r[0] for r in jobs]
    entered = [r[0] for r in syncs]
    immediate = inherited = idle = callback = 0
    margins = []
    pending = None
    for j, copy in enumerate(sorted(copies, key=lambda e: e['ts'])):
        stop = copy['ts']
        i = bisect_left(starts, stop)
        lo = left[i-1][1]
        batch = jobs[bisect_left(queued, lo):bisect_left(queued, stop)]
        sync, = syncs[bisect_left(entered, lo):bisect_left(entered, stop)]
        assert sync[2] == int(j % 40 != 39) and len(batch) == sync[2]+1, (j, batch, sync)
        _, begin, end = batch[0]
        assert end <= sync[1] and (pending is None or pending[1] <= begin)
        margins.append(stop-sync[1])
        # Intersect only the idle part of the peer's wait with required jobs.
        # Deferred work from *this* layer is due at the next handoff.
        start = right[i][0]
        k = bisect_left(gaps, (start,))
        for a, b in gaps[max(0, k-1):bisect_left(gaps, (stop,))]:
            interval = (max(a, start), min(b, stop))
            idle += max(0, interval[1]-interval[0])
            immediate += overlap(interval, (begin, end))
            if pending is not None:
                inherited += overlap(interval, pending)
            callback += overlap(interval, sync)
        pending = batch[1][1:] if sync[2] else None
    assert pending is None and abs(idle/1000/STEPS-check['idle_before_copy_ms_per_step']) < .001
    assert min(margins) >= -1, min(margins)
    return dict(width=width, traces=[r['sha256'] for r in check['ranks']],
                idle_us=idle/STEPS, immediate_us=immediate/STEPS, inherited_us=inherited/STEPS,
                residual_us=(idle-immediate-inherited)/STEPS, sync_us=callback/STEPS,
                min_sync_to_copy_us=min(margins), **collectives(paths))


def main(root):
    manifest = load(root/'manifest.json')
    data = (root/'jobs.bin').read_bytes()
    # The private server was still alive at collection. Ignore an incomplete
    # stdio buffer after the final identity check, outside all trace windows.
    records = list(struct.iter_unpack('<qqq', data[:len(data)//24*24]))
    for kind in ('fixed', 'frozen', 'keep'):
        report = json.loads((root/f'{kind}.json').read_text())
        stamp = report['evidence']
        assert stamp['manifest_hash'] == manifest['content_hash'] and stamp['container_check'] == 'match'
        assert stamp['container_id'] == manifest['container']['id'] and report['kind'] == kind
        assert [r['profile'] for r in report['runs']] == [False, True, False]
        runs = []
        for r in report['runs']:
            if kind != 'frozen':
                audit(r)
            assert r['batches'] == [[1, 1024, 0], [3, 768, 0], [1, 256, 768]]
            item = dict(ttft_ms=r['answer']['ttft_ms'], digest=r['answer']['digest'])
            if kind == 'keep':
                assert all(t['trigger'] == 'arrival' and t['moves'] == 80 for t in r['ranks'])
                item.update(repair(sorted(r['ranks'], key=lambda t: t['rank'])))
            runs.append(item)
        print(json.dumps(dict(kind=kind, manifest=manifest['content_hash'], runs=runs,
                              queue_sha256=hashlib.sha256(data).hexdigest(),
                              samples=[handoffs(root/kind/w, records) for w in ('c1', 'c4')]), allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
