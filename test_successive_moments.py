import unittest
from math import erf, sqrt

import numpy as np

from grids import velocity_grid
from successive_moments import axis_integrals, components, mixture_moments, tensor_errors
from vdf import core_beam


class SuccessiveMomentsTest(unittest.TestCase):
    def test_analytic_references(self):
        full = mixture_moments()
        self.assertAlmostEqual(full[0][0], 1)
        self.assertAlmostEqual(full[1][-1], 0.1)
        self.assertAlmostEqual(full[2][-1], 1.148)
        self.assertAlmostEqual(axis_integrals(8, 0, 1, 0, None, None)[8], 105)
        for L in (4, 6, 8):
            exact = axis_integrals(8, 0, 1, 0, L, None)
            self.assertAlmostEqual(exact[0], erf(L / sqrt(2)))
            # Independent high-order Gauss-Legendre quadrature on the finite interval.
            nodes, weights = np.polynomial.legendre.leggauss(96)
            x = L * nodes
            pdf = np.exp(-x*x/2) / np.sqrt(2*np.pi)
            self.assertAlmostEqual(exact[8], L * np.dot(weights, x**8 * pdf), places=10)

    def test_factored_grid_and_tensor_norm(self):
        L, N = 4, 12
        vx, vy, vz, dv = velocity_grid(N, L)
        f = core_beam(vx, vy, vz)
        mass = np.sum(f) * dv**3
        ux = np.sum(f * vx) * dv**3 / mass
        factored = mixture_moments(8, L, N)
        np.testing.assert_allclose(factored[0], [mass])
        np.testing.assert_allclose(factored[1], [0, 0, ux])
        for k in range(2, 9):
            direct = [np.sum(f * (vx-ux)**a * vy**b * vz**c) * dv**3
                      for a, b, c in components(k)]
            np.testing.assert_allclose(factored[k], direct, atol=1e-12)
        full = mixture_moments()
        # P is diagonal for this VDF. Qxyy and Qxzz each occur three times.
        comps = list(components(3))
        multiplicities = { (3, 0, 0): 1, (1, 2, 0): 3, (1, 0, 2): 3 }
        indices = [comps.index(p) for p, count in multiplicities.items() for _ in range(count)]
        q, ref = factored[3][indices], full[3][indices]
        self.assertAlmostEqual(tensor_errors(factored, full, full)[3],
                               np.linalg.norm(q-ref) / np.linalg.norm(ref))
