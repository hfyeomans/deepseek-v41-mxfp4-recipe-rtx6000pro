"""CPU checks: the stat recorder's circular cursor survives a reset."""
import unittest

import numpy as np

from replay import fit, metric, recover


class ReplayTests(unittest.TestCase):
    def test_wraparound_and_post_remap_counts(self):
        # 2 ranks, 1 layer, 6 of 8 experts, 5 input tokens. The prefill
        # lands just before wrap and the first decode stays at the end.
        ring = np.zeros((5, 1, 8), dtype=np.int32)
        ring[3, 0, :6] = 10
        ring[4, 0, :6] = 2
        ring[0, 0, 2:] = 2
        ring[1, 0, 1:7] = 2  # Overlap launches this step but returns no token for it.
        perm = np.array([[1, 2, 3, 4, 6, 7, 0, 5]])
        pre, ids = recover(ring, 5, 3, perm)
        self.assertEqual(pre.tolist(), [[0, 5, 5, 5, 5, 0, 5, 5]])
        self.assertEqual(ids[:, 0].tolist(), [[1, 2, 3, 4, 6, 7], [3, 4, 6, 7, 0, 5]])
        mask = np.array([[False, True, True, True, True, False, True, True]])
        self.assertEqual(metric(ids, mask), {'steps': 2, 'cpu_routes': 2, 'cpu_layers': 1})
        ring[0, 0, 2:4] = [1, 3]
        with self.assertRaises(AssertionError):
            recover(ring, 5, 3, perm)

    def test_equal_family_weight_and_prior_tiebreak(self):
        prior = np.array([[.2, .5, .3]])
        # With pooled counts expert 0 wins. Equal weights favor expert 1.
        a, b = np.array([[60, 40, 0]]), np.array([[0, 1, 1]])
        self.assertEqual(fit([a, b], prior, 1)['balanced'].tolist(), [[False, True, False]])
        self.assertEqual(fit([b], prior, 1)['balanced'].tolist(), [[False, True, False]])


if __name__ == '__main__':
    unittest.main()
