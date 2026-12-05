"""Small checks for deterministic image transformations and honest data splitting."""
import unittest
import numpy as np
from study import corrupt, split_data, ece, summarize


class DigitAuditTests(unittest.TestCase):
    def test_stratified_splits_cover_all_digits(self):
        parts = split_data()
        self.assertEqual(sum(len(y) for _, y in parts), 1797)
        for x, y in parts:
            self.assertEqual(x.shape[1:], (8, 8))
            self.assertEqual(set(y), set(range(10)))

    def test_random_pixel_erasure_deterministic_and_pure(self):
        x = np.arange(64, dtype=float).reshape(1, 8, 8) / 4
        before = x.copy()
        a = corrupt(x, 'pixel_dropout', .3, seed=3)
        b = corrupt(x, 'pixel_dropout', .3, seed=3)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(x, before)
        self.assertTrue(((a == 0) | (a == x)).all())

    def test_blur_does_not_mix_images(self):
        x = np.zeros((2, 8, 8), dtype=float)
        x[0, 3, 3] = 16
        y = corrupt(x, 'gaussian_blur', .8)
        self.assertEqual(float(y[1].sum()), 0.0)

    def test_confidence_metrics_perfect_prediction(self):
        y = np.array([0, 1, 2])
        p = np.eye(10)[y]
        d = summarize(y, p, .8)
        self.assertEqual(d['accuracy'], 1.0)
        self.assertEqual(d['coverage'], 1.0)
        self.assertEqual(d['brier'], 0.0)
        self.assertEqual(ece(y, p), 0.0)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            corrupt(np.zeros((2, 8, 8)), 'pixel_dropout', 1.3)
        with self.assertRaises(ValueError):
            corrupt(np.zeros((2, 8, 8)), 'central_occlusion', 2.5)


if __name__ == '__main__':
    unittest.main()