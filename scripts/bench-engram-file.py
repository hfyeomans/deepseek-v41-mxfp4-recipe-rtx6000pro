#!/usr/bin/env python3
"""T3.6c / E18: Engram lookups straight from the checkpoint shard on NVMe."""

from __future__ import annotations

import argparse
import json
import mmap
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from bench_engram import DIM, FP8_BLOCK, SCALE_COLS, MappedTable, locate

ROW_BYTES = DIM + SCALE_COLS


class FileTable(MappedTable):
    def __init__(self, loc: dict):
        super().__init__(loc, loc["dim"])

    def gather_preadv(self, ids: torch.Tensor, threads: int) -> tuple[torch.Tensor, torch.Tensor]:
        n = ids.numel()
        w_out = torch.empty(n, DIM, dtype=torch.uint8)
        s_out = torch.empty(n, SCALE_COLS, dtype=torch.uint8)
        w_np, s_np = w_out.numpy(), s_out.numpy()
        idl = ids.tolist()
        w_off, s_off = self.loc["w_off"], self.loc["s_off"]

        def work(lo: int, hi: int) -> None:
            for j in range(lo, hi):
                r = idl[j]
                os.preadv(self.fd, [memoryview(w_np[j])], w_off + r * DIM)
                os.preadv(self.fd, [memoryview(s_np[j])], s_off + r * SCALE_COLS)

        step = (n + threads - 1) // threads
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(lambda k: work(k, min(n, k + step)), range(0, n, step)))
        return w_out.view(torch.float8_e4m3fn), s_out.view(torch.float8_e8m0fnu)

    def gather_willneed(self, ids: torch.Tensor, threads: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Advise every row's page first (kernel issues the reads asynchronously,
        queue depth limited only by the device), then gather from the mapping."""
        page = mmap.PAGESIZE
        idl = ids.tolist()
        w_off, s_off = self.loc["w_off"], self.loc["s_off"]

        def advise(lo: int, hi: int) -> None:
            for j in range(lo, hi):
                r = idl[j]
                a0 = w_off + r * DIM
                a = a0 // page * page
                self.mm.madvise(mmap.MADV_WILLNEED, a, (a0 + DIM - 1) // page * page - a + page)
                b0 = s_off + r * SCALE_COLS
                b = b0 // page * page
                self.mm.madvise(mmap.MADV_WILLNEED, b, (b0 + SCALE_COLS - 1) // page * page - b + page)

        n = len(idl)
        step = (n + threads - 1) // threads
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(lambda k: advise(k, min(n, k + step)), range(0, n, step)))
        return self.gather_torch(ids)


def dequant(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    rows = w.float().unflatten(-1, (-1, FP8_BLOCK))
    return (rows * s.float().unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def timed(fn, *a):
    t = time.perf_counter()
    out = fn(*a)
    return out, (time.perf_counter() - t) * 1e3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True, type=Path)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokens", default="1,16,4096", help="tokens per lookup; 48 rows each")
    ap.add_argument("--rows-per-token", type=int, default=48)
    ap.add_argument("--threads", default="16,64", help="thread counts for preadv/willneed")
    ap.add_argument("--torch-threads", type=int, default=16)
    ap.add_argument("--reps", type=int, default=3, help="cold reps use fresh ids each")
    ap.add_argument("--skip-exact", action="store_true")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    loc = locate(args.snapshot, args.layer)
    tbl = FileTable(loc)
    print(f"layer {args.layer}: {loc['shard'].name}  rows {loc['rows']:,}  "
          f"table {(loc['w_len'] + loc['s_len']) / 2**30:.1f} GiB  {ROW_BYTES} B/row")
    report = {"layer": args.layer, "rows": loc["rows"], "shard": loc["shard"].name,
              "row_bytes": ROW_BYTES, "torch_threads": args.torch_threads, "results": []}

    def fresh_ids(n: int) -> torch.Tensor:
        return torch.randint(0, loc["rows"], (n,), dtype=torch.int64)

    if not args.skip_exact:
        from safetensors import safe_open

        ids = fresh_ids(64)
        w, s = tbl.gather_torch(ids)
        with safe_open(str(loc["shard"]), framework="pt") as f:
            ws = f.get_slice(f"layers.{args.layer}.engram.embed.weight")
            ss = f.get_slice(f"layers.{args.layer}.engram.embed.scale")
            ok = all(
                torch.equal(w[j].view(torch.uint8), ws[int(r)].view(torch.uint8).view(-1))
                and torch.equal(s[j].view(torch.uint8), ss[int(r)].view(torch.uint8).view(-1))
                for j, r in enumerate(ids.tolist())
            )
        print(f"bit-exact vs safetensors get_slice on 64 random rows: {ok}")
        report["bit_exact_64_rows"] = ok
        if not ok:
            return 1
        y = dequant(w, s)
        print(f"dequant ok: {tuple(y.shape)} bf16, mean|y| {y.float().abs().mean():.4f}")

    thread_list = [int(t) for t in args.threads.split(",") if t]
    strategies = [("torch", lambda ids: tbl.gather_torch(ids))]
    for t in thread_list:
        strategies.append((f"preadv-{t}", lambda ids, t=t: tbl.gather_preadv(ids, t)))
        strategies.append((f"willneed-{t}", lambda ids, t=t: tbl.gather_willneed(ids, t)))

    print(f"{'tokens':>7} {'rows':>8} {'strategy':<14} {'cold ms (per rep)':<34} {'warm ms':>9} {'µs/row cold':>12}")
    for T in [int(t) for t in args.tokens.split(",") if t]:
        n = T * args.rows_per_token
        for name, fn in strategies:
            cold = []
            last_ids = None
            for _ in range(args.reps):
                ids = fresh_ids(n)
                _, ms = timed(fn, ids)
                cold.append(ms)
                last_ids = ids
            _, warm = timed(fn, last_ids)
            med = sorted(cold)[len(cold) // 2]
            print(f"{T:>7} {n:>8} {name:<14} {' '.join(f'{c:8.1f}' for c in cold):<34} {warm:9.2f} {med * 1e3 / n:12.1f}")
            report["results"].append({"tokens": T, "rows": n, "strategy": name,
                                      "cold_ms": [round(c, 2) for c in cold],
                                      "cold_ms_median": round(med, 2), "warm_ms": round(warm, 3),
                                      "cold_us_per_row": round(med * 1e3 / n, 2)})
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
        print("wrote", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
