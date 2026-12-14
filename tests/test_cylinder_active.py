"""Independent checks for single-point integrated variance reduction."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from botorch.acquisition.active_learning import qNegIntegratedPosteriorVariance
from gpytorch.settings import fast_pred_var
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
import cylinder_active as active


def kernel(x, y):
    return .25 * np.exp(-cdist(x, y, "sqeuclidean") / (2 * .22**2))


class ActiveLearning(unittest.TestCase):
    def test_gain_and_gradient(self):
        rows = active.initial
        model, _, v = active.posterior(rows)
        x = rows[:, :2] / active.LIMIT
        z = active.grid.numpy()
        k = kernel(x, x) + 1e-6 * np.eye(len(x))
        def objective(point):
            weights = np.linalg.solve(k, kernel(x, point))
            cross = kernel(z, point) - kernel(z, x) @ weights
            denominator = .250001 - (kernel(point, x) @ weights).item()
            return np.mean(cross**2) / denominator - v.mean().item()

        p = torch.tensor([[[.52, .15]]], dtype=torch.double, requires_grad=True)
        with fast_pred_var(False):
            value = qNegIntegratedPosteriorVariance(model, mc_points=active.grid)(p)
            gradient = torch.autograd.grad(value, p)[0].flatten()
        candidate = p.detach().numpy()[0]
        self.assertAlmostEqual(value.item(), objective(candidate), places=9)
        fd = [(objective(candidate+d)-objective(candidate-d))/2e-5
              for d in np.eye(2)*1e-5]
        np.testing.assert_allclose(gradient, fd, atol=1e-7)

    def test_saved_updates(self):
        rows = np.loadtxt(active.HERE / "cylinder_active.csv", delimiter=",")
        self.assertEqual(rows.shape, (13, 8))
        np.testing.assert_array_equal(rows[:8], active.initial)
        np.testing.assert_allclose(rows[:, 4], active.cost(*rows[:, [2, 3, 6, 7]].T))
        uncertainty = active.history(rows)
        self.assertTrue(np.all(np.diff(uncertainty) < 0))
        for n in range(8, 14):
            x = rows[:n, :2] / active.LIMIT
            k = kernel(x, x) + 1e-6 * np.eye(n)
            cross = kernel(x, active.grid.numpy())
            expected = .25 - (cross*np.linalg.solve(k, cross)).sum(0).mean()
            self.assertAlmostEqual(uncertainty[n-8], expected, places=9)
        with self.assertRaises(AssertionError):
            active.saved_step(active.initial, [0., 0.])
