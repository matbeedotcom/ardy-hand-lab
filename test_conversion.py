import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from mano_to_soma import convert


class TestConversion(unittest.TestCase):
    def test_formats(self):
        a = np.random.default_rng(126).normal(size=(4, 16, 3))
        rot = Rotation.from_rotvec(a.reshape(-1, 3))
        q = rot.as_quat()[:, [3, 0, 1, 2]].reshape(4, 16, 4)
        expected = convert(a)
        for x in [q, -q, rot.as_matrix().reshape(4, 16, 3, 3)]:
            actual = convert(x)
            for name in ["fingers", "wrist_R", "y"]:
                np.testing.assert_allclose(actual[name], expected[name], atol=1e-6)

    def test_order_and_wrist(self):
        pose = np.zeros((16, 3))
        base = convert(pose, np.zeros(3))
        self.assertEqual(base["slots"].tolist(), [48,49,50,53,54,55,58,59,60,63,64,65,43,44,45])
        np.testing.assert_allclose(base["wrist_t"], [.00936343, .01252648, -.0022719], atol=1e-8)
        for src, dest in [(7, 9), (10, 6), (13, 12), (1, 0)]:
            change = pose.copy()
            change[src, 0] = .4
            diff = convert(change)["fingers"] - base["fingers"]
            self.assertEqual(np.flatnonzero(np.linalg.norm(diff, axis=(1, 2)) > 1e-6).tolist(), [dest])
        pose[0] = [0, .5, 0]
        turned = convert(pose, np.ones(3))
        np.testing.assert_allclose(turned["y"], base["y"])
        np.testing.assert_allclose(turned["wrist_t"], 1 + Rotation.from_rotvec(pose[0]).apply(base["wrist_t"]))

    def test_calibration_regression(self):
        # Identity source rotations still contain the rest-basis and thumb corrections.
        expected = [[-0.2792994 ,  0.15675208, -0.01274417],
                    [-0.30042025, -0.09268621,  0.07146221],
                    [-0.26281828, -0.28700918,  0.21922046],
                    [-0.22349761, -0.5998818 ,  0.25604352],
                    [-0.4226754 ,  0.48203662,  0.09120968],
                    [-0.05578432,  0.17509632, -0.06132498],
                    [ 0.01464054,  0.16708572,  0.04441611]]
        actual = convert(np.zeros((16, 3)))["y"].reshape(15, 3)
        np.testing.assert_allclose(actual[[0, 3, 6, 9, 12, 13, 14]], expected, atol=2e-7)

    def test_invalid(self):
        for bad in [np.zeros((15, 3)), np.zeros((16, 4)), np.zeros((16, 3, 3)), np.full((16, 3), np.nan)]:
            with self.assertRaises(ValueError):
                convert(bad)
