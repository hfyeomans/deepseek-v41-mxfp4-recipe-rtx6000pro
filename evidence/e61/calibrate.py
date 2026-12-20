"""Audit scheduled rows inside a disposable K=5 calibration server. Stop it after use."""

import json
import math
import sys
from pathlib import Path
from statistics import median
import requests
from sglang.benchmark import dspark_sps_profiler as p

url = "http://127.0.0.1:30000"
out = Path("/tmp/sps")
mode = sys.argv[1]
assert mode in ("static", "compact")
context = p.fetch_server_context(
    base_url=url, local_tokenizer_path=None, allowed_modes=(mode,)
)
assert (
    context.tp_size == 2
    and context.dp_size == 1
    and context.verify_num_draft_tokens == 6
)
assert (
    context.simulate_acc_len == 1 and context.skip_max_running_requests_threshold >= 4
)
out.mkdir(exist_ok=True)
if any(out.iterdir()):
    raise RuntimeError("Use an empty /tmp/sps directory for each calibration server")
orig = p.append_round_files


def audit(**kwargs):
    o = kwargs["outcome"]
    width = o.batch_size_per_rank
    assert (
        o.load_info.reached_target
        and o.match_fraction == 1
        and o.num_steady_steps >= 32
    )
    resp = requests.get(url + "/server_info", timeout=60)
    resp.raise_for_status()
    (state,) = resp.json()["internal_states"]
    info = state["dspark_info_record"]
    assert (
        info["simulate_acc_len"] == 1
        and info["mode"] == mode
        and "reqs" in info["components"]
    )
    data = {r["forward_ct"]: r for r in info["records"]}
    (rank,) = o.rank_rows
    times = sorted(r.forward_ct for r in rank if r.num_running_reqs == width)[
        p.ROUND_WARMUP_STEPS :
    ]
    rows = [data[i] for i in times]
    assert len(rows) == o.num_steady_steps
    assert math.isclose(median(x["step_cpu_ms"] for x in rows), 1000 / o.steps_per_sec)
    tiers = set()
    lengths = set()
    budgets = set()
    for x in rows:
        assert x["bs"] == len(x["reqs"]) == width and all(
            r["acc_len"] == 1 for r in x["reqs"]
        )
        lengths.add(sum(r["verify_len"] for r in x["reqs"]))
        tiers.add(x["num_verify_tokens"])
        budgets.add(x.get("budget"))
    detail = dict(
        mode=mode,
        width=width,
        rows=o.batch_tokens,
        steps=len(rows),
        scheduled=sorted(lengths),
        graph=sorted(tiers),
        budgets=list(budgets),
        step_ms=1000 / o.steps_per_sec,
    )
    print("audit", detail, flush=True)
    with (out / "audit.jsonl").open("a") as f:
        print(json.dumps(detail), file=f)
    assert (
        lengths == {o.batch_tokens} and len(tiers) == 1 and min(tiers) >= o.batch_tokens
    )
    if mode == "compact":
        assert budgets == {o.batch_tokens - width}
    orig(**kwargs)
    resp = requests.post(
        url + "/set_internal_state",
        json={"server_args": {"dspark_clear_info_records": True}},
        timeout=60,
    )
    resp.raise_for_status()


p.append_round_files = audit
opts = [
    "--base-url",
    url,
    "--temperature",
    "0",
    "--min-steady-steps",
    "32",
    "--min-steady-seconds",
    "2",
    "--round-timeout",
    "90",
]
if mode == "static":
    sys.argv = [
        "sps",
        "all",
        *opts,
        "--batch-size",
        "1",
        "2",
        "3",
        "4",
        "--out",
        str(out / "static.json"),
        "--no-plot",
    ]
    p.cli_main()
    assert p.load_sps_table_from_path(str(out / "static.json")).sample_batch_tokens == [
        6,
        12,
        18,
        24,
    ]
else:
    for b in range(1, 5):
        fracs = [str((i + 0.5) / (5 * b)) for i in range(5 * b)] + ["1"]
        sys.argv = [
            "sps",
            "run",
            *opts,
            "--batch-size",
            str(b),
            "--fracs",
            *fracs,
            "--out",
            str(out / f"c{b}.json"),
        ]
        p.cli_main()
    # This server's HTTP schema rejects a null budget reset.
    print(
        "Copy /tmp/sps and destroy the calibration server. The last budget remains pinned."
    )
