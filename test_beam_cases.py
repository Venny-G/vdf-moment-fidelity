import unittest

import numpy as np

from beam_cases import narrow_beam_alignment, sweep, synthetic_populations, wind_populations
from successive_moments import components, population_moments
from vdf import core_beam, population_vdf
from wind_spectrum import coarsen, profile_moments


class PopulationTest(unittest.TestCase):
    def test_zero_injection_recovers_existing_background(self):
        x = np.linspace(-4, 4, 15)
        background = synthetic_populations(.05, 0., .4, -2.)
        np.testing.assert_allclose(population_vdf(x, .2, -.3, background), core_beam(x, .2, -.3))
        mixture = synthetic_populations(.05, .001, .4, -2.)
        self.assertAlmostEqual(sum(p[0] for p in mixture), 1.)
        self.assertEqual(mixture[1], background[1])
        self.assertAlmostEqual(population_moments(mixture)[1][-1], .098)

    def test_narrow_beam_placement(self):
        mixture = synthetic_populations(.05, .001, .2, -2.)
        control = synthetic_populations(.05, 0., .2, -2.)
        baseline = next(r for r in sweep("narrow", mixture, control, 6., "core_sigma")
                        if r["N"] == 24 and r["order"] == 2)
        rows = list(narrow_beam_alignment())
        np.testing.assert_allclose([r["beam_peak_fraction"] for r in rows],
                                   np.exp(-3*(.25-np.array([0., .125, .25]))**2/(2*.2**2)))
        np.testing.assert_allclose([rows[0]["pressure_total_rel"], rows[0]["pressure_perturb_rel"]],
                                   [baseline["total_rel"], baseline["perturb_rel"]])
        self.assertAlmostEqual(rows[-1]["pressure_perturb_rel"], .3264937920, places=8)

    def test_anisotropic_moments_against_direct_grid(self):
        row = dict(core_fraction=.77,beam_fraction=.23,core_beta_parallel=.40,beam_beta_parallel=.55,
                   core_Tperp_over_Tpar=2.3,beam_Tperp_over_Tpar=.9,drift_kms=47,alfven_kms=40)
        pops = wind_populations(row)
        self.assertAlmostEqual(pops[0][2]**2, 40**2*.4/(2*.77))
        self.assertAlmostEqual((pops[0][3]/pops[0][2])**2, 2.3)
        L, N = 200., 24
        dv = 2*L/N
        v = (np.arange(N)+.5)*dv-L
        x,y,z = np.meshgrid(v,v,v,indexing='ij',sparse=True)
        f = population_vdf(x,y,z,pops)
        ux = (f*x).sum()/f.sum()
        results = population_moments(pops,4,L,N)
        for k in (2,3,4):
            direct = [np.sum(f*(x-ux)**a*y**b*z**c)*dv**3 for a,b,c in components(k)]
            np.testing.assert_allclose(results[k], direct, rtol=1e-12, atol=1e-8)

    def test_coarsening_unequal_and_partial_bins(self):
        edges = np.array([0.,1.,3.,6.,8.])
        h = np.array([1.,3.,2.,4.])
        a,b,v = coarsen(edges[:-1],edges[1:],h,3)
        np.testing.assert_allclose(a, [0.,6.])
        np.testing.assert_allclose(v, [13/6,4.])
        self.assertAlmostEqual(profile_moments(a,b,v)[0],np.dot(np.diff(edges),h))
