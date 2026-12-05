import unittest
import numpy as np
from study import Transport, initial_field, candidate_indices, select_d_optimal, \
    fit_coefficients, SCALES, NOMINAL, TRUE, TIMES, BUDGET, N


class TransportChecks(unittest.TestCase):
    def setUp(self):
        self.model = Transport(initial_field())

    def test_mass_is_conserved(self):
        images, _ = self.model.images_and_sensitivity(TRUE)
        self.assertTrue(np.allclose(images.sum(axis=(1, 2)),
                                    initial_field().sum(), atol=1e-8))

    def test_analytic_sensitivities_match_finite_differences(self):
        images, jac = self.model.images_and_sensitivity(TRUE)
        for k, step in enumerate([1e-5, 1e-5, 1e-6]):
            plus, _ = self.model.images_and_sensitivity(TRUE + np.eye(3)[k]*step)
            minus, _ = self.model.images_and_sensitivity(TRUE - np.eye(3)[k]*step)
            derivative = (plus-minus)/(2*step)
            self.assertLess(float(np.max(abs(derivative-jac[...,k]))), 2e-3)

    def test_information_design_is_unique_and_within_grid(self):
        coords = candidate_indices()
        _, j = self.model.images_and_sensitivity(NOMINAL)
        selected = select_d_optimal(j, coords)
        self.assertEqual(len(selected), BUDGET)
        self.assertEqual(len(np.unique(selected, axis=0)), BUDGET)
        self.assertTrue(np.all(selected[:,0] < len(TIMES)))
        self.assertTrue(np.all(selected[:,1:] < N))

    def test_noise_free_inverse_recovers_parameters(self):
        im, _ = self.model.images_and_sensitivity(TRUE)
        coords = candidate_indices()[::18]
        est, success, _ = fit_coefficients(self.model, im[tuple(coords.T)], coords)
        self.assertTrue(success)
        self.assertTrue(np.allclose(est, TRUE, atol=1e-6))

    def test_invalid_diffusivity_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model.images_and_sensitivity([0.1, 0.1, -0.001])


if __name__ == '__main__':
    unittest.main()
