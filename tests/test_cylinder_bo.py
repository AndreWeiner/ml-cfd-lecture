"""Numerical checks of the cylinder derivation against the lab's acquisition."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial.distance import cdist, pdist

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
sys.path.insert(0, str(NOTEBOOKS))
import bayesian_optimization_code as lab
import cylinder_trial


def kernel(a, b):
    lengths = np.array([.77, .308])
    return .5**2 * np.exp(-.5 * cdist(a / lengths, b / lengths, "sqeuclidean"))


def log_gain(rewards, best_cost):
    u = (rewards + best_cost - .002) / 1e-6
    h = np.log(1e-6 * (np.logaddexp(0, u) + .1 / (1 + u**2)))
    maximum = h.max(axis=1, keepdims=True)
    t = (maximum - h) / .01
    v = maximum[:, 0] + .01 * np.log((2 / (2 + 2*t + t**2)).sum(axis=1))
    return np.log(np.exp(v).mean())


class CylinderChecks(unittest.TestCase):
    def test_inlet_and_forcing(self):
        np.testing.assert_allclose(lab.LIMITS, [3.5, 1.4])
        with tempfile.TemporaryDirectory() as folder:
            case = Path(folder) / "upper"
            cylinder_trial.configure(case, [3.5, 1.4])
            inlet = (case / "system/setExprBoundaryFieldsDict").read_text()
            self.assertIn("4*1.5*pos().y()", inlet)
            wall = (case / "0/U").read_text()
            for entry in ("amplitude 3.5;", "frequency 14;", "scale 20;"):
                self.assertIn(entry, wall)
            for x in ([-.01, 0], [0, -.01], [3.51, 0], [0, 1.41]):
                with self.assertRaises(ValueError):
                    cylinder_trial.configure(Path(folder) / "invalid", x)

    def test_reference_samples(self):
        settings = np.loadtxt(NOTEBOOKS / "cylinder_settings.csv", delimiter=",")
        np.testing.assert_array_equal(settings[0], [0., 0.])
        expected = np.random.default_rng(42).uniform([0, 0], [3.5, 1.4], (2, 2))
        np.testing.assert_allclose(settings[1:], expected)
        history = np.loadtxt(NOTEBOOKS / "cylinder_histories.csv", delimiter=",")
        self.assertEqual(history.shape, (2500, 7))
        np.testing.assert_allclose(history[:, 0], np.arange(10001, 12501) * .002)
        self.assertTrue(np.isfinite(history).all())

    def test_comparison_window(self):
        paired = np.loadtxt(NOTEBOOKS / "cylinder_comparison.csv", delimiter=",")
        history = np.loadtxt(NOTEBOOKS / "cylinder_histories.csv", delimiter=",")
        self.assertEqual(paired.shape, (2500, 5))
        np.testing.assert_array_equal(paired[:, :3], history[:, :3])
        self.assertTrue(np.isfinite(paired).all())
        self.assertGreater(np.ptp(paired[:, 4]), 0)

    def test_marginal_likelihood(self):
        rows = np.loadtxt(NOTEBOOKS / "cylinder_sequential.csv", delimiter=",")
        for n in (8, 20):
            x, y = rows[:n, :2], rows[:n, 4]
            scores = []
            for fit in (False, True):
                model = lab.model_for(x, y, fit=fit)
                self.assertFalse(list(model.named_priors()))
                kernel = model.covar_module
                lengths = kernel.base_kernel.lengthscale.numpy()
                z = x / lab.LIMITS.numpy() / lengths
                K = kernel.outputscale.item() * np.exp(-.5 * cdist(z, z, "sqeuclidean"))
                L = np.linalg.cholesky(K + 1e-6 * np.eye(n))
                v = np.linalg.solve(L, y + model.mean_module.constant.item())
                scores.append(-.5 * (v @ v + n*np.log(2*np.pi)) - np.log(L.diagonal()).sum())
            self.assertGreater(scores[1], scores[0])
            self.assertAlmostEqual(scores[1], {8: -19.237269, 20: -24.335214}[n], places=5)
            self.assertGreater(abs(np.diff(lengths).item()), .05)

    def test_sequential_equations(self):
        self.check_equations("cylinder_sequential.csv", 1)

    def test_parallel_comparison_equations(self):
        self.check_equations("cylinder_bo.csv", 4)

    def check_equations(self, filename, q):
        rows = np.loadtxt(NOTEBOOKS / filename, delimiter=",")
        self.assertEqual(rows.shape, (20, 8))
        np.testing.assert_allclose(rows[:, 4], lab.cost(*rows[:, [2, 3, 6, 7]].T))
        np.testing.assert_allclose(rows[:8, :2], lab.initial())
        for n in range(8, 20, q):
            with self.subTest(n=n):
                x, y = rows[:n, :2], rows[:n, 4]
                points = rows[n:n+q, :2]
                z = torch.tensor(points) / lab.LIMITS
                self.assertTrue(((z >= .02) & (z <= 1)).all())
                if q > 1:
                    self.assertGreaterEqual(pdist(z).min(), .02)
                self.assertGreaterEqual(cdist(z, x / lab.LIMITS.numpy()).min(), .02)

                # Capture the actual acquisition without running the multistart search.
                with patch.object(lab, "optimize_acqf", return_value=(z[None], torch.zeros(1))) as opt:
                    lab.batch(x, y, size=q)
                acquisition = opt.call_args.args[0]
                posterior = acquisition.model.posterior(z[None])
                C = kernel(x, x) + 1e-6 * np.eye(n)
                cross = kernel(x, points)
                # GPyTorch casts the Python scalar through the default torch
                # dtype before assigning it to the double-precision mean.
                prior = torch.tensor(3.4).item()
                self.assertEqual(acquisition.model.mean_module.constant.item(), -prior)
                mean = prior + cross.T @ np.linalg.solve(C, y - prior)
                cov = kernel(points, points) - cross.T @ np.linalg.solve(C, cross)
                np.testing.assert_allclose(-posterior.mean[0, :, 0], mean, atol=1e-9, rtol=0)
                np.testing.assert_allclose(posterior.distribution.covariance_matrix[0],
                                           cov, atol=1e-9, rtol=0)
                actual = acquisition(z).item()
                rewards = acquisition.sampler(posterior)[:, 0, :, 0].numpy()
                self.assertEqual(rewards.shape, (512, q))
                self.assertAlmostEqual(actual, log_gain(rewards, y.min()), places=9)
