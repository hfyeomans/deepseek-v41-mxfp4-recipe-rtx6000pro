#!/usr/bin/env python3
import runpy
import unittest
from pathlib import Path

bench = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'compare-agent-sessions.py'))
compare = bench['compare']


class AgentSessions(unittest.TestCase):
    def test_first_block_can_account_for_the_entire_gain(self):
        def block(seconds, passed, sessions):
            return dict(wall_s=seconds, passed=passed, strict=10, sessions_s=sessions)

        old = [block(4, 10, [1, 2, 3, 4]), block(6, 10, [2, 3, 4, 5]), block(10, 10, [7, 8, 9, 10])]
        new = [block(2, 13, [1, 1, 1, 2]), block(6, 10, [3, 4, 5, 6]), old[-1]]
        result = compare(old, new, 'passed')
        self.assertEqual(result['correct_h'], [5400, 6600])
        self.assertEqual(result['gain_pct'], 22.222)
        self.assertEqual(result['time_only_pct'], 11.111)
        self.assertEqual(result['without_first_pct'], 0)
        self.assertEqual(result['sessions_faster'], 3)
        self.assertEqual(result['draws'], 27)
        self.assertEqual(compare(old, new, 'strict')['gain_pct'], 11.111)

    def test_resample_concurrent_sessions_together(self):
        steady = dict(wall_s=10, passed=10, sessions_s=[1, 2, 3, 4])
        result = compare([steady]*6, [dict(steady, passed=13)] + [steady]*5, 'passed')
        self.assertEqual(result['gain_pct'], 5)
        self.assertEqual(result['draws'], 46656)
        self.assertEqual(result['central_pct'], [0, 15])

    def test_reject_missing_block_or_session(self):
        row = dict(wall_s=10, passed=10, sessions_s=[1, 2, 3, 4])
        for bad in ([row]*2, [row, row, dict(row, sessions_s=[1, 2, 3])]):
            with self.assertRaises(ValueError):
                compare([row]*3, bad, 'passed')

    def test_equal_counts_do_not_make_different_tasks_comparable(self):
        records = [dict(test='paired', control='a', run='b', clients=4)]
        for name in ['a', 'b']:
            records.append(dict(test='coding', run=name, clients=4, turns=48, turn_hash=name))
        with self.assertRaisesRegex(ValueError, 'turn'):
            list(bench['report'](records))


if __name__ == '__main__':
    unittest.main()
