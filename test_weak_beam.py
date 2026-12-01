import unittest

import numpy as np

from weak_beam import alignment_results, entropy, results


class WeakBeamTest(unittest.TestCase):
    def test_controls_and_undefined_density_ratio(self):
        rows = list(results())
        self.assertEqual(len(rows), 40)
        self.assertTrue(all(row["perturb_rel"] is None for row in rows if row["order"] == 0))
        self.assertLess(max(row["entropy_reference_abs_difference"] for row in rows), 1e-10)
        baseline = rows[2]
        self.assertAlmostEqual(baseline["total_rel"], .000519768280711447)
        self.assertAlmostEqual(baseline["perturb_rel"], .2671477098352821)
        phases = list(alignment_results())
        self.assertAlmostEqual(phases[-1]["peak_fraction"], 1.)
        self.assertAlmostEqual(phases[0]["pressure_total_rel"], rows[12]["total_rel"])

    def test_core_entropy_against_gaussian_formula(self):
        nodes, weights = np.polynomial.legendre.leggauss(80)
        actual = entropy(9*nodes, 9*weights, 0, .4)
        self.assertAlmostEqual(actual, 1.5*np.log(2*np.pi*np.e), places=12)
