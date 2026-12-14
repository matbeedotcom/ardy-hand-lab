"""ARDY Hand Lab. Left or right finger prediction in the supplied wrist frame."""
from pathlib import Path
import json

import numpy as np
from safetensors.numpy import load_file
from scipy.spatial import cKDTree
from scipy.special import expit
from scipy.spatial.transform import Rotation


class FingerHead:
    """Load a local model directory without network access."""

    def __init__(self, folder=None, *, hand=None):
        """Use the root right head, its left subfolder or an explicit model folder."""
        if hand not in (None, "left", "right"):
            raise ValueError("Expected 'left' or 'right'")
        root = Path(folder) if folder else Path(__file__).resolve().parent
        if hand == "left" and (root / "left" / "config.json").is_file():
            root = root / "left"
        self.config = json.loads((root / "config.json").read_text(encoding="utf8"))
        self.hand = self.config.get("hand", "right")
        if self.hand not in ("left", "right") or hand is not None and self.hand != hand:
            raise ValueError("Model folder does not match the requested hand")
        self.weights = load_file(str(root / "model.safetensors"))
        self.joints = tuple(self.config["joint_indices"])

    def predict(self, points, wrist_R=None, wrist_t=None):
        """Return (15, 3) rotation vectors, or None for an unreachable cloud."""
        xyz = np.asarray(points, dtype=float)
        R = np.eye(3) if wrist_R is None else np.asarray(wrist_R, dtype=float)
        t = np.zeros(3) if wrist_t is None else np.asarray(wrist_t, dtype=float)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError("Expected finite (N, 3) surface points in metres")
        if R.shape != (3, 3) or t.shape != (3,) or not np.isfinite(t).all():
            raise ValueError("Expected a 3x3 wrist rotation and 3-vector position")
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or np.linalg.det(R) < .999:
            raise ValueError("Expected a proper wrist rotation")
        xyz = (xyz - t) @ R
        dist = np.linalg.norm(xyz, axis=1)
        if dist.min() > self.config["reach_m"]:
            return None
        xyz = xyz[dist < self.config["point_radius_m"]]
        w = self.weights
        cutoff = self.config["grid_cutoff_m"]
        gap = cKDTree(xyz).query(w["grid"], distance_upper_bound=cutoff)[0]
        x = (np.maximum(0, 1 - gap / cutoff) ** 2).astype("f")
        for layer in ("0", "3", "5"):
            x = x @ w[layer + ".weight"].T + w[layer + ".bias"]
            if layer != "5":
                x *= expit(x)
        return (x + w["mean"]).reshape(15, 3)

    def matrices(self, *args, **kwargs):
        vectors = self.predict(*args, **kwargs)
        return None if vectors is None else Rotation.from_rotvec(vectors).as_matrix()


if __name__ == "__main__":
    import base64
    root = Path(__file__).resolve().parent
    scene = json.loads((root / "web/geometry.json").read_text())
    apple = scene["objects"][0]
    points = np.frombuffer(base64.b64decode(apple["cloud"]), "<f4").reshape(-1, 3)
    print(apple["name"], FingerHead().predict(points))
