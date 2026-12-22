#!/usr/bin/env python3
"""E36: measure Engram page residency, prefetch cost and gather time on two passes over the same rows."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import mmap
import os
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from bench_engram import DIM, SCALE_COLS, MappedTable, locate

PAGE = mmap.PAGESIZE
NR_process_madvise = 440  # x86_64
NR_pidfd_open = 434
IOV_MAX = 1024

_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_libc.syscall.restype = ctypes.c_long


class iovec(ctypes.Structure):
    _fields_ = [("iov_base", ctypes.c_void_p), ("iov_len", ctypes.c_size_t)]


class FileTable(MappedTable):
    def __init__(self, loc: dict):
        super().__init__(loc, DIM)
        self.pidfd = _libc.syscall(NR_pidfd_open, os.getpid(), 0)
        if self.pidfd < 0:
            raise OSError(ctypes.get_errno(), "pidfd_open")

    def pages(self, ids: np.ndarray) -> np.ndarray:
        w0 = self.loc["w_off"] + ids * DIM
        s0 = self.loc["s_off"] + ids * SCALE_COLS
        w = np.concatenate([w0 // PAGE * PAGE, (w0 + DIM - 1) // PAGE * PAGE])
        s = np.concatenate([s0 // PAGE * PAGE, (s0 + SCALE_COLS - 1) // PAGE * PAGE])
        return np.unique(np.concatenate([w, s]))

    def resident_fraction(self, pages: np.ndarray) -> float:
        """mincore on each page: fraction already in the page cache."""
        vec = (ctypes.c_ubyte * 1)()
        hit = 0
        for p in pages.tolist():
            if _libc.mincore(ctypes.c_void_p(self.base_addr + p), ctypes.c_size_t(PAGE), vec) == 0 and vec[0] & 1:
                hit += 1
        return hit / max(1, len(pages))

    def issue_pool(self, pages: np.ndarray, threads: int) -> None:
        mm, pl = self.mm, pages.tolist()
        n = len(pl)

        def advise(lo: int, hi: int) -> None:
            for p in pl[lo:hi]:
                mm.madvise(mmap.MADV_WILLNEED, p, PAGE)

        step = max(1, (n + threads - 1) // threads)
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(lambda k: advise(k, min(n, k + step)), range(0, n, step)))

    def issue_serial(self, pages: np.ndarray) -> None:
        mm = self.mm
        for p in pages.tolist():
            mm.madvise(mmap.MADV_WILLNEED, p, PAGE)

    def issue_ctypes(self, pages: np.ndarray) -> None:
        """One thread, libc madvise(2) through ctypes: the GIL is released around each call."""
        base, adv = self.base_addr, _libc.madvise
        for p in pages.tolist():
            adv(ctypes.c_void_p(base + p), ctypes.c_size_t(PAGE), mmap.MADV_WILLNEED)

    def issue_background(self, pages: np.ndarray) -> threading.Thread:
        """ctypes madvise on a helper thread; the caller gathers concurrently and joins afterwards."""
        t = threading.Thread(target=self.issue_ctypes, args=(pages,), daemon=True)
        t.start()
        return t

    def issue_pmadv(self, pages: np.ndarray) -> None:
        base = self.base_addr
        pl = pages.tolist()
        for lo in range(0, len(pl), IOV_MAX):
            chunk = pl[lo : lo + IOV_MAX]
            arr = (iovec * len(chunk))()
            for j, p in enumerate(chunk):
                arr[j].iov_base = base + p
                arr[j].iov_len = PAGE
            r = _libc.syscall(NR_process_madvise, self.pidfd, arr, len(chunk), mmap.MADV_WILLNEED, 0)
            if r < 0:
                raise OSError(ctypes.get_errno(), "process_madvise(MADV_WILLNEED)")

    def gather(self, ids: torch.Tensor, pin: bool) -> tuple[torch.Tensor, torch.Tensor]:
        n = ids.numel()
        if pin:
            w = torch.empty(n, DIM, dtype=torch.float8_e4m3fn, pin_memory=torch.cuda.is_available())
            s = torch.empty(n, SCALE_COLS, dtype=torch.float8_e8m0fnu, pin_memory=torch.cuda.is_available())
            torch.index_select(self.weight, 0, ids, out=w)
            torch.index_select(self.scale, 0, ids, out=s)
            return w, s
        return self.gather_torch(ids)


def timed(tbl: FileTable, issue, pages: np.ndarray, ids: torch.Tensor) -> tuple[float, float]:
    """(issue ms, gather ms); a mechanism returning a thread is joined inside the gather phase."""
    t0 = time.perf_counter()
    pending = issue(pages)
    t1 = time.perf_counter()
    tbl.gather(ids, pin=False)
    if pending is not None:
        pending.join()
    t2 = time.perf_counter()
    return (t1 - t0) * 1e3, (t2 - t1) * 1e3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True, type=Path)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokens", default="1,4,16,8192")
    ap.add_argument("--rows-per-token", type=int, default=48)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--torch-threads", type=int, default=16)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    torch.set_num_threads(args.torch_threads)
    rng = np.random.default_rng(args.seed)
    loc = locate(args.snapshot, args.layer)
    tbl = FileTable(loc)
    print(f"layer {args.layer}: {loc['shard'].name}  rows {loc['rows']:,}  page {PAGE}")
    try:
        tbl.issue_pmadv(tbl.pages(rng.integers(0, loc["rows"], 4)))
        pmadv_ok = True
    except OSError as e:
        pmadv_ok = False
        print(f"process_madvise unavailable: {e}")

    mechanisms = [("pool-16", lambda pg: tbl.issue_pool(pg, 16)), ("one-thread", tbl.issue_serial),
                  ("ctypes", tbl.issue_ctypes), ("bg", tbl.issue_background)]
    if pmadv_ok:
        mechanisms.append(("pmadv", tbl.issue_pmadv))
    mechanisms.append(("none", lambda pg: None))

    report = {"layer": args.layer, "rows_per_token": args.rows_per_token, "page": PAGE,
              "process_madvise": pmadv_ok, "reps": args.reps, "results": []}
    print(f"{'tokens':>6} {'mech':>8} {'resident':>8} {'issue ms':>9} {'gather ms':>9} {'total ms':>9} | warm: issue gather")
    for tok in [int(t) for t in args.tokens.split(",") if t]:
        n = tok * args.rows_per_token
        for name, issue in mechanisms:
            cold, warm, res = [], [], []
            for _ in range(args.reps):
                ids_np = rng.integers(0, loc["rows"], n, dtype=np.int64)
                ids = torch.from_numpy(ids_np)
                pages = tbl.pages(ids_np)
                res.append(tbl.resident_fraction(pages))
                cold.append(timed(tbl, issue, pages, ids))
                warm.append(timed(tbl, issue, pages, ids))
            ci = statistics.median(c[0] for c in cold)
            cg = statistics.median(c[1] for c in cold)
            wi = statistics.median(w[0] for w in warm)
            wg = statistics.median(w[1] for w in warm)
            row = {"tokens": tok, "rows": n, "mechanism": name, "resident_before": statistics.median(res),
                   "cold_issue_ms": ci, "cold_gather_ms": cg, "cold_total_ms": ci + cg,
                   "warm_issue_ms": wi, "warm_gather_ms": wg, "warm_total_ms": wi + wg,
                   "cold_samples": cold, "warm_samples": warm}
            report["results"].append(row)
            print(f"{tok:>6} {name:>8} {row['resident_before']:>8.1%} {ci:>9.3f} {cg:>9.3f} {ci + cg:>9.3f} | "
                  f"{wi:>7.3f} {wg:>7.3f}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=1))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
