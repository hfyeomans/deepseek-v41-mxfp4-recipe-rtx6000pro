"""Hold a speculative fetch open. Demand and later arrivals must not wait on it."""
from concurrent.futures import ThreadPoolExecutor
import runpy
from threading import Event
from pathlib import Path

import torch

scope = runpy.run_path(str(Path(__file__).with_name('admission-test.py')))
table = scope['table']
fetch = table._fetch
started, release = Event(), Event()
first = torch.tensor([9, 12, 25])
second = torch.tensor([10, 13, 26])
demand = torch.tensor([18])

def stall(local, *args):
    if torch.equal(local, first):
        started.set()
        assert release.wait(10)
    return fetch(local, *args)

table._fetch = stall
with ThreadPoolExecutor(1) as pool:
    try:
        table.submit(first, admission=True)
        assert started.wait(3)
        table.submit(demand)
        assert table._pending[1].result(timeout=1)[0].shape[0] == 1
        table.gather(demand)
        pool.submit(table.submit, second, admission=True).result(timeout=1)
        assert torch.equal(table._admission[0], first)
    finally:
        release.set()
table.submit(first)
assert torch.equal(table.gather(first)[0].view(torch.uint8), table.weight.view(torch.uint8)[first])
print('Demand and second admission returned before speculative fetch completed')
