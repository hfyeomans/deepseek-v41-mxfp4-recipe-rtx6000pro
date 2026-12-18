"""E58l.2: bound disposable GPU replicas on the same E56 C4 route orders."""
import json
from pathlib import Path
import sys

import numpy as np

from evidence.e58.swaps import load
from evidence.e58.width import aligned


def replay(ids, size, capacity, warmup, window, rate, reset):
    # ids contains only CPU selections, padded with size (never cached).
    misses = fills = 0
    for origin in range(0, len(ids), reset):
        session = ids[origin:origin+reset]
        misses += np.count_nonzero(session[:warmup] != size)
        cached = np.zeros(size+1, dtype=bool)
        for t in range(warmup, len(session), window):
            block = session[t:t+window]
            # None is a clairvoyant upper bound for a fixed map per block.
            history = block if rate is None else session[max(0,t-window):t]
            counts = np.bincount(history.ravel(), minlength=size+1)[:size]
            score = 2*counts + cached[:size]
            top = np.argsort(-score, kind='stable')[:capacity]
            new = top[~cached[top] & (counts[top] > 0)]
            if rate is not None:
                new = new[:len(block)*rate]
            # Empty slots first, then evict the lowest counts. Each slot
            # changes owner once, at the next step boundary that can fill it.
            old = np.flatnonzero(cached)
            old = old[np.argsort(counts[old], kind='stable')]
            ready = np.where(cached, 0, len(block))
            expiry = np.full(size+1, len(block))
            times = np.zeros(len(new), dtype=int) if rate is None else np.arange(len(new))//rate
            ready[new] = times
            evictions = times[capacity-len(old):]
            drop = old[:len(evictions)]
            expiry[drop] = evictions
            cached[drop] = False
            cached[new] = True
            assert cached.sum() <= capacity and not cached[size]
            step = np.arange(len(block))[:, None]
            misses += np.count_nonzero((block != size) & ((ready[block] > step) | (expiry[block] <= step)))
            fills += len(new)
    return int(misses), fills


def main(root):
    tasks, _, maps, _ = load(root)
    home = maps['el8']
    cpu = np.full(home.shape, (~home).sum())
    cpu[~home] = np.arange((~home).sum())
    rng = np.random.default_rng(58)
    controls = Path(__file__).with_name('oracle.jsonl').read_text().splitlines()
    for trial, row in enumerate(controls):
        order = np.stack([rng.permutation(8) if trial else np.arange(8) for _ in range(4)], axis=1)
        ids = aligned(tasks, order)
        cold = cpu[np.arange(len(home))[:, None], ids].reshape(len(ids), -1)
        size = int(cpu.max())
        misses = int((cold != size).sum())
        ref = json.loads(row)
        assert (trial, ids.size, misses) == (ref['trial'], ref['routes'], ref['static'])
        # Each (layer, expert) can occur at most once per individual token.
        assert np.all(np.diff(np.sort(ids.reshape(-1, 6)), axis=1) > 0)
        cold.sort(axis=1)
        cold = cold[:, :(cold != size).sum(axis=1).max()]
        for capacity in (9, 165):
            for reset in (448, len(ids)):
                for window in (64, 256):
                    for rate in (None, 1, 4):
                        remaining, fills = replay(cold, size, capacity, 64, window, rate, reset)
                        assert misses-remaining <= capacity*4*(len(ids)-64*(len(ids)//reset))
                        print(json.dumps(dict(trial=trial, capacity=capacity, reset=reset, window=window,
                                              rate=rate, routes=ids.size, cpu=remaining, fills=fills)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
