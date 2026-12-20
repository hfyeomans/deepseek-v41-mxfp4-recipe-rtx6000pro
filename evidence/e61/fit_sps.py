"""Fit the E61d C1–4 verification cost table from compact DSpark profiler rounds."""
import argparse
import math
from pathlib import Path

from sglang.benchmark import dspark_sps_profiler as profiler


def fit(rounds, k):
    expected = {(b, m) for b in range(1, 5) for m in range(b, b * (k + 1) + 1)}
    observed = set()
    for row in rounds:
        b, m = row['batch_size_per_rank'], row['batch_tokens']
        frac, rate = row['frac'], row['steps_per_sec']
        if frac is None or not 0 < frac <= 1:
            raise ValueError('Expected a compact profiling fraction in (0, 1]')
        # The profiler and planner multiply in different orders before truncating.
        if not int(frac * b * k) == m - b == int(frac * (b * k)):
            raise ValueError(f'Expected a pinned compact budget at K={k}, got C{b}, M={m}, frac={frac}')
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(f'Invalid steps/s at C{b}, M={m}')
        observed.add((b, m))
    if observed != expected:
        raise ValueError(f'Unexpected or missing (clients, rows): {sorted(observed ^ expected)}')

    # The upstream 64-row bins round every TP2 probe (1–24 rows) to zero.
    cells = profiler.summaries_to_cells(summaries=rounds)
    bias, alpha, theta, _, _ = profiler.ols_resid_backfit(cells, mbin_w=1)
    table = profiler.SpsAdditiveCostTable(
        bias_seconds=bias,
        bs_probes=sorted(alpha), alpha_seconds=[alpha[b] for b in sorted(alpha)],
        m_probes=sorted(theta), theta_seconds=[theta[m] for m in sorted(theta)],
    )
    for b, m in expected:
        seconds = table.step_time(num_reqs=b, budget=m - b)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f'Invalid fitted time at C{b}, M={m}')
    return table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('k', type=int, choices=range(1, 6))
    parser.add_argument('rounds', type=Path, nargs='+')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    rows = [row for path in args.rounds for row in profiler.load_round_summaries(rounds_path=path)]
    result = fit(rows, args.k)
    with args.out.open('x') as out:
        out.write(result.to_json() + '\n')
