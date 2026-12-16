import unittest

import numpy as np

from swaps import proposals, replay


class SwapTests(unittest.TestCase):
    def test_score_before_update_and_charge_only_useful_boundaries(self):
        # Two steps on host expert 2, then one hit and one miss after evicting 0.
        mask = np.array([[True, True, False]])
        prior = np.array([[.2, .7, .1]])
        ids = np.array([2, 2, 2, 0]).reshape(4, 1, 1)
        result = replay(ids, mask, prior, window=2, limit=1, margin=0)
        self.assertEqual(result['routes'].tolist(), [1, 1, 0, 1])
        self.assertEqual((result['pairs'], result['boundaries']), (1, 1))
        self.assertEqual(mask.tolist(), [[True, True, False]])
        self.assertEqual(replay(ids, mask, prior, 2, 0, 0)['routes'].tolist(), [1, 1, 1, 0])

    def test_spread_moves_spend_one_pair_per_step_busiest_first(self):
        mask = np.array([[True, False]] * 3)
        ids = np.array([[1, 1, 1], [0, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]])[:, :, None]
        # Window 1: layer 0's gain is one, layers 1 and 2 gain three.
        # Only two further steps remain. Charge those two and discard layer 0.
        r = replay(ids, mask, mask.astype(float), 3, 1, 0, spread=True)
        self.assertEqual(r['routes'].tolist(), [3, 2, 3, 2, 1])
        self.assertEqual((r['pairs'], r['boundaries'], r['peak']), (2, 2, 1))
        burst = replay(ids, mask, mask.astype(float), 3, 1, 0)
        self.assertEqual((burst['pairs'], burst['boundaries'], burst['peak']), (3, 1, 3))
        self.assertEqual(burst['routes'].tolist(), [3, 2, 3, 0, 0])

    def test_margin_is_inclusive_and_layer_local(self):
        mask = np.array([[True, True, False, False]] * 2)
        counts = np.array([[1, 4, 17, 19], [1, 1, 16, 16]])
        moves = proposals(mask, counts, counts, 2, 16)
        self.assertEqual(list(zip(*moves)), [(0, 3, 0)])
        self.assertEqual(len(proposals(mask, counts * 0, counts, 2, 0)[0]), 0)
        counts[1, 2] += 1
        self.assertEqual(list(zip(*proposals(mask, counts, counts, 1, 16))), [(0, 3, 0), (1, 2, 0)])


if __name__ == '__main__':
    unittest.main()
