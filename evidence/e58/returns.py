"""E58i: restore el8 by physical slot, with no redundant PCIe exchanges."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def exchanges(slots, gpu):
    """slots[expert] is its physical location. Yield pairs of physical slots."""
    home = list(range(len(slots)))
    assert sorted(slots) == home
    contents = home.copy()
    for expert, slot in enumerate(slots):
        contents[slot] = expert
    # A run of host slots in a mixed cycle starts with a displaced GPU
    # expert. Exchange it with the GPU slot holding the run's last host
    # expert. This closes that run into its own CPU-only cycle.
    for host in slots[:gpu]:
        if host < gpu:
            continue
        device = slots[host]
        while device >= gpu:
            device = slots[device]
        contents[host], contents[device] = contents[device], contents[host]
        yield device, host
    # Each remaining swap puts at least one expert in its original slot.
    for i in home:
        while contents[i] != i:
            j = contents[i]
            assert i < j and (i < gpu) == (j < gpu)
            contents[i], contents[j] = contents[j], contents[i]
            yield i, j


def main(root, paths):
    # The isolated serving overlay imports only the physical exchange planner.
    from evidence.e56.replay import G, calibration
    from evidence.e58.demand import layouts
    from evidence.e58.recovery import restore_cost

    _, perm, _ = calibration()
    home = np.arange(perm.shape[1])
    for label, slots in layouts(root, paths, perm):
        assert slots.shape == perm.shape
        cross, dirty, cycles = restore_cost(slots, np.broadcast_to(home < G, slots.shape))
        link, device, host = [], [], []
        for row in slots:
            plan = list(exchanges(row.tolist(), G))
            # Apply physical writes to an independent buffer of expert IDs.
            contents = row.argsort()
            for a, b in plan:
                contents[a], contents[b] = contents[b], contents[a]
            assert np.array_equal(contents, home)
            link.append(sum(a < G <= b for a, b in plan))
            device.append(sum(b < G for a, b in plan))
            host.append(sum(a >= G for a, b in plan))
        assert sum(link) == cross and cross + sum(device) + sum(host) == dirty - len(cycles)
        print(json.dumps(dict(layout=label, map_sha256=hashlib.sha256(slots.tobytes()).hexdigest(),
                              cross=link, gpu_local=device, cpu_local=host)))


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2:])
