import base64
import json
import unittest
from pathlib import Path

import numpy as np
from hand_lab import FingerHead


class TestModel(unittest.TestCase):
    def setUp(self):
        self.model = FingerHead()
        data = json.loads(Path(__file__).with_name("web").joinpath("geometry.json").read_text())
        self.apple = np.frombuffer(base64.b64decode(data["objects"][0]["cloud"]), "<f4").reshape(-1, 3)

    def test_prediction(self):
        pred = self.model.predict(self.apple)
        self.assertEqual(pred.shape, (15, 3))
        np.testing.assert_allclose(pred[0], [-.14350015, -.12677598, .53291643], atol=1e-6)
        self.assertEqual(self.model.matrices(self.apple).shape, (15, 3, 3))

    def test_world_frame(self):
        R = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        t = np.array([1., 2., 3.])
        np.testing.assert_allclose(self.model.predict(self.apple @ R.T + t, R, t),
                                   self.model.predict(self.apple), atol=1e-6)

    def test_physical_left(self):
        left = FingerHead(hand="left")
        xyz = self.apple * [-1, 1, 1]
        predicted = left.predict(xyz)
        self.assertEqual(left.hand, "left")
        self.assertEqual(left.joints, tuple(j - 28 for j in self.model.joints))
        np.testing.assert_allclose(predicted[0], [-.25280747, .01230747, -.35491374], atol=1e-6)
        np.testing.assert_allclose(left.weights["grid"], self.model.weights["grid"] * [-1, 1, 1])
        # Mirroring an axis-angle vector across X reverses Y and Z.
        self.assertFalse(np.allclose(predicted, self.model.predict(self.apple) * [1, -1, -1]))
        R = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        t = np.array([1., 2., 3.])
        np.testing.assert_allclose(left.predict(xyz @ R.T + t, R, t), predicted, atol=1e-6)
        np.testing.assert_allclose(np.linalg.det(left.matrices(xyz)), 1, atol=1e-6)
        self.assertIsNone(left.predict(xyz + 1))

    def test_model_folders(self):
        root = Path(__file__).resolve().parent
        explicit = FingerHead(root, hand="right")
        self.assertEqual(explicit.hand, "right")
        np.testing.assert_array_equal(explicit.predict(self.apple), self.model.predict(self.apple))
        np.testing.assert_array_equal(FingerHead(root / "left").predict(self.apple),
                                      FingerHead(root, hand="left").predict(self.apple))
        with self.assertRaises(ValueError):
            FingerHead(root / "left", hand="right")
        with self.assertRaises(ValueError):
            FingerHead(hand="both")

    def test_rejection(self):
        self.assertIsNone(self.model.predict(self.apple + 1))
        with self.assertRaises(ValueError):
            self.model.predict(self.apple, np.diag([-1., 1., 1.]))
        with self.assertRaises(ValueError):
            self.model.predict([[np.nan, 0, 0]])
