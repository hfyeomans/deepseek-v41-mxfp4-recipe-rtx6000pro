#!/usr/bin/env python3
import runpy
import unittest
from pathlib import Path

bench = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'bench-tp3-prefill.py'))


class Prefill(unittest.TestCase):
    def test_late_dispatch_and_a_pause_crossing_the_last_start(self):
        rows = [dict(sent=1., first=1.01, ttft=.01, end=1.56, gaps=[510, 20]),
                dict(sent=1.2, first=1.3, ttft=.1, end=1.5, gaps=[150, 40])]
        stats = bench['timing'](rows, 'stagger')
        self.assertEqual(stats['median_ms'], 55)
        self.assertEqual(stats['last_ms'], 300)
        self.assertEqual(stats['early_max_ms'], 510)
        self.assertEqual(stats['after_max_ms'], 150)
        self.assertEqual(stats['overlap_ms'], 190)

    def test_one_output_per_request_measures_prefill_without_claiming_overlap(self):
        rows = [dict(sent=1., first=1.1, ttft=.1, end=1.5, prompt=100, tokens=1, gaps=[]),
                dict(sent=1.05, first=1.4, ttft=.35, end=1.6, prompt=300, tokens=1, gaps=[])]
        stats = bench['timing'](rows, 'four')
        self.assertEqual(stats['input_tps'], 1000)
        self.assertEqual(stats['overlap_ms'], 0)
        self.assertIsNone(stats['after_max_ms'])
        rows[1]['tokens'] = 3
        self.assertNotIn('input_tps', bench['timing'](rows, 'stream'))

    def test_fourth_arrival_requires_three_active_streams(self):
        short = dict(sent=1., first=1.1, ttft=.1, end=2., gaps=[500, 200])
        long = dict(sent=1.25, first=1.7, ttft=.45, end=2.5, gaps=[400])
        rows = [short, short, short, long]
        self.assertEqual(bench['timing'](rows, 'join')['overlap_ms'], 100)
        for changed in (short | {'gaps': [50]}, short | {'first': 1.3}):
            with self.assertRaises(ValueError):
                bench['timing']([changed, *rows[1:]], 'join')

    def test_count_each_clients_own_clock_and_include_the_gap_crossing_arrival(self):
        a = dict(sent=1., first=1.1, ttft=.1, gaps=[600, 400, 30], end=2.2)
        b = dict(sent=1., first=1.6, ttft=.6, gaps=[300, 200], end=2.3)
        c = dict(sent=1., first=1.5, ttft=.5, gaps=[220, 290], end=2.1)
        joiner = dict(sent=1.8, first=2.25, ttft=.45, gaps=[700], end=3.)
        wave = bench['timing']([a, b, c, joiner], 'join')
        self.assertEqual(wave['end_ms'], 2000)
        self.assertEqual(wave['sum_ms'], 4800)
        self.assertEqual(wave['peer_end_ms'], 1300)
        self.assertEqual(wave['peer_post_max_ms'], 400)
        self.assertEqual(wave['large_ms'], 450)
        earlier = joiner | {'sent': .5, 'ttft': 1.75}
        reverse = bench['timing']([a, b, c, earlier], 'late')
        self.assertEqual(reverse['peer_end_ms'], 1300)
        self.assertEqual(reverse['sum_ms'], 6100)
        self.assertNotIn('peer_post_max_ms', reverse)

    def test_three_peers_keep_the_same_inputs_in_each_arrival_order(self):
        cases = {(kind, rep): jobs for kind, _, rep, jobs in bench['peer_cases']()}
        for rep in range(3):
            joined, late = cases['join', rep], cases['late', rep]
            self.assertEqual(joined[:3], cases['absent', rep])
            self.assertEqual([j['delay'] for j in joined], [0, 0, 0, 1])
            self.assertEqual([j['delay'] for j in late], [.45, .45, .45, 0])
            self.assertEqual([j | {'delay': 0} for j in joined], [j | {'delay': 0} for j in late])


if __name__ == '__main__':
    unittest.main()
