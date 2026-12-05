import unittest

import numpy as np

from helios_spectrum import group_profile, native_profiles, velocity_moments


class HeliosSpectrumTest(unittest.TestCase):
    def test_archive_window_and_grouped_mass(self):
        left, right, height, radial, directions = native_profiles()
        self.assertEqual(radial.shape, (49, 23))
        np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1.)
        self.assertAlmostEqual(height.max(), 1.)
        self.assertAlmostEqual(height[21], .07725, places=4)
        for size in (1, 2, 3):
            for offset in range(size):
                a, b, h = group_profile(left, right, height, size, offset)
                self.assertEqual((a[0], b[-1]), (left[0], right[-1]))
                self.assertAlmostEqual(h @ (b-a), height @ (right-left))
                np.testing.assert_allclose(a[1:], b[:-1])

    def test_radial_and_angular_integration(self):
        # Equal populations traveling in opposite directions, uniform speed [1, 3].
        moments = velocity_moments(np.array([1.]), np.array([3.]), np.ones((2, 1)),
                                   np.array([[1., 0., 0.], [-1., 0., 0.]]))
        self.assertAlmostEqual(moments[0], 4)
        np.testing.assert_allclose(moments[1], 0, atol=1e-14)
        self.assertAlmostEqual(moments[2][0, 0], 13/3)
        np.testing.assert_allclose(moments[3], 0, atol=1e-14)
        self.assertAlmostEqual(moments[4][0, 0, 0, 0], 121/5)
