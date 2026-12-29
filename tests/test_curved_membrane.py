"""
Tests for curved membranes (-curv): unrolling the protein about MemPrO's sphere, and reading the curvature from its
dummy membrane.

Run from the repository root with:  python -m unittest discover tests
"""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from memprod.MemPrOD import dummy_curvature, roll, unroll  # noqa: E402


def dummy_membrane(curv, lateral=100.0, rng=np.random.default_rng(0)):
    """MemPrO's four layers, 14 and 19 A either side of a sphere through the origin with its centre at z = -1/curv."""
    layers = []
    for h in (-19, -14, 14, 19):
        arc = lateral * np.sqrt(rng.uniform(0, 1, 400))
        ang = rng.uniform(0, 2 * np.pi, 400)
        if curv == 0:
            layers.append(np.stack((arc * np.cos(ang), arc * np.sin(ang), np.full(400, h)), axis=1))
        else:
            rho = 1 / curv + h
            r = rho * np.sin(curv * arc)
            layers.append(np.stack((r * np.cos(ang), r * np.sin(ang), rho * np.cos(curv * arc) - 1 / curv), axis=1))
    return np.round(np.concatenate(layers), 3)


class TestUnroll(unittest.TestCase):

    def test_round_trip(self):
        xyz = np.random.default_rng(1).uniform(-50, 50, (2000, 3))
        for curv in (0.0, 1e-6, 0.004, -0.0081, 0.0125, -0.0125):
            self.assertLess(np.abs(roll(unroll(xyz, curv), curv) - xyz).max(), 1e-6)

    def test_heights_and_distances_are_the_spheres(self):
        # a point 90 degrees round a dome of radius 100 A, 10 A outside it, is 157 A along it at a height of 10 A
        np.testing.assert_allclose(unroll([[110, 0, -100]], 0.01), [[50 * np.pi, 0, 10]], atol=1e-9)
        # and for a bowl, whose centre is above, up (+height) is towards the centre
        np.testing.assert_allclose(unroll([[0, 90, 100]], -0.01), [[0, 50 * np.pi, 10]], atol=1e-9)
        # on the axis nothing changes
        np.testing.assert_allclose(unroll([[0, 0, 17]], -0.01), [[0, 0, 17]], atol=1e-9)

    def test_rotation_about_z_commutes(self):
        xyz = np.random.default_rng(2).uniform(-40, 40, (200, 3))
        rot = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
        np.testing.assert_allclose(unroll(xyz @ rot.T, -0.009), unroll(xyz, -0.009) @ rot.T, atol=1e-9)


class TestTwoCurvatures(unittest.TestCase):
    """A curvature along x and another along y (MemPrO -cs two)."""

    PAIRS = ((0.0164, 0.0107), (0.0125, 0.0), (0.0, -0.0125), (0.012, -0.008), (-0.0084, -0.008))

    def test_round_trip(self):
        xyz = np.random.default_rng(3).uniform(-45, 45, (2000, 3))
        for pair in self.PAIRS:
            self.assertLess(np.abs(roll(unroll(xyz, pair), pair) - xyz).max(), 1e-6)

    def test_equal_curvatures_are_the_sphere(self):
        xyz = np.random.default_rng(4).uniform(-45, 45, (200, 3))
        np.testing.assert_array_equal(unroll(xyz, (0.01, 0.01)), unroll(xyz, 0.01))
        # and the heights of nearly equal ones are nearly the sphere's
        np.testing.assert_allclose(unroll(xyz, (0.01, 0.010001))[:, 2], unroll(xyz, 0.01)[:, 2], atol=0.01)

    def test_ridge(self):
        # a ridge along y of radius 80 A: a quarter of the way round it and 5 A outside
        np.testing.assert_allclose(unroll([[85, 33, -80]], (1 / 80, 0)), [[40 * np.pi, 33, 5]], atol=1e-9)

    def test_curvature_at_the_origin(self):
        for kx, ky in self.PAIRS:
            x, y = roll([[1, 0, 0]], (kx, ky))[0], roll([[0, 1, 0]], (kx, ky))[0]
            self.assertAlmostEqual(-2 * x[2], kx, places=5)
            self.assertAlmostEqual(-2 * y[2], ky, places=5)

    def test_distances_hold_near_the_protein(self):
        # 40 A from the axis, lengths on the membrane are within 6% of those on the map
        for pair in self.PAIRS:
            for ang in np.linspace(0, np.pi, 13):
                at = 40 * np.array([np.cos(ang), np.sin(ang), 0])
                step = [(roll([at + d], pair) - roll([at - d], pair))[0] / 0.02 for d in ([0.01, 0, 0], [0, 0.01, 0])]
                stretch = np.linalg.svd(np.array(step), compute_uv=False)
                self.assertLess(np.abs(stretch - 1).max(), 0.06)


class TestDummyCurvature(unittest.TestCase):

    def test_curvature_and_sign(self):
        for curv in (0.0108, -0.0108, -0.0081, 0.0015):
            self.assertAlmostEqual(dummy_curvature(dummy_membrane(curv)), curv, delta=2e-5)

    def test_whole_bowl(self):
        # MemPrO draws a tight bowl to beyond the height of its centre
        self.assertAlmostEqual(dummy_curvature(dummy_membrane(-0.0108, lateral=170.0)), -0.0108, delta=2e-5)

    def test_flat_or_missing(self):
        self.assertEqual(dummy_curvature(dummy_membrane(0.0)), 0.0)
        self.assertEqual(dummy_curvature([]), 0.0)


if __name__ == "__main__":
    unittest.main()
