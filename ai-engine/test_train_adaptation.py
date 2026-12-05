import unittest

import numpy as np
from scipy.sparse import csr_matrix
from train_adaptation import incremental


class IncrementalAdaptationTest(unittest.TestCase):
    def test_checkpoints_are_deterministic_probability_distributions(self):
        x = csr_matrix(np.vstack([np.eye(16), np.eye(16), np.eye(16)]))
        y = np.tile(np.arange(16), 3)
        check = csr_matrix(np.eye(16)[:3])
        first = incremental(x, check, y, 16, 16)
        second = incremental(x, check, y, 16, 16)
        self.assertEqual(set(first), {2, 5})
        for i in first:
            self.assertEqual(first[i].shape, (3, 16))
            np.testing.assert_allclose(first[i].sum(axis=1), 1)
            np.testing.assert_allclose(first[i], second[i])
        self.assertFalse(np.allclose(first[2], first[5]))

