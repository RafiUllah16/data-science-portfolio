import unittest
import numpy as np
from study import (
    CALIBRATION, HORIZON, ALPHA, SCENARIOS, METHODS,
    conservative_quantile, generate_series, predict_online, blocks,
)

class ConformalStudyTests(unittest.TestCase):
    def test_correct_finite_sample_order_statistic(self):
        scores = np.arange(1, 21, dtype=float)
        self.assertEqual(conservative_quantile(scores, .10), 19.)
        self.assertEqual(conservative_quantile(scores, .05), 20.)
        self.assertEqual(conservative_quantile(scores, .01), np.inf)

    def test_refuses_bad_inputs(self):
        for scores in [[], [1, np.nan], [1, np.inf]]:
            with self.assertRaises(ValueError):
                conservative_quantile(scores, ALPHA)
        with self.assertRaises(ValueError):
            generate_series(1,'unknown')

    def test_repeatable_series(self):
        for scenario in SCENARIOS:
            a = generate_series(5, scenario)
            b = generate_series(5, scenario)
            for x, y in zip(a,b):
                np.testing.assert_array_equal(x,y)

    def test_strict_prequential_no_future_leak(self):
        mean, y, _ = generate_series(8,'abrupt_variance')
        for method in METHODS:
            old = predict_online(mean,y,method,True)
            changed = y.copy()
            changed[CALIBRATION+400:] += 1000
            new = predict_online(mean,changed,method,True)
            np.testing.assert_allclose(old[1][:401],new[1][:401])
            np.testing.assert_array_equal(old[0][:400],new[0][:400])

    def test_interval_shapes_and_monotonicity(self):
        mean,y,_ = generate_series(8,'bias_and_variance')
        for method in METHODS:
            covered,q,_ = predict_online(mean,y,method,True)
            self.assertEqual(len(q),HORIZON)
            self.assertEqual(len(covered),HORIZON)
            self.assertTrue(np.all(q > 0))
            self.assertEqual(len(blocks(covered,q)),HORIZON//90)

    def test_no_shift_in_initial_calibration(self):
        a = generate_series(77,'stable')
        b = generate_series(77,'abrupt_variance')
        np.testing.assert_allclose(a[1][:CALIBRATION], b[1][:CALIBRATION])

if __name__ == '__main__':
    unittest.main()
