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

    def test_rejection(self):
        self.assertIsNone(self.model.predict(self.apple + 1))
        with self.assertRaises(ValueError):
            self.model.predict(self.apple, np.diag([-1., 1., 1.]))
        with self.assertRaises(ValueError):
            self.model.predict([[np.nan, 0, 0]])
