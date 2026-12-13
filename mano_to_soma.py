"""Convert numeric right-hand MANO rotations to ARDY Hand Lab SOMA77 labels."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
CAL = json.loads((ROOT / "training/mano_to_soma.json").read_text())
SLOTS = np.array(json.loads((ROOT / "config.json").read_text())["joint_indices"])
# MANO has the little finger before the ring finger.
ORDER = [0, 1, 2, 3, 4, 5, 9, 10, 11, 6, 7, 8, 12, 13, 14]


def matrices(pose):
    """Accept (...,16,4) wxyz, (...,16,3) radians or (...,16,3,3) matrices."""
    a = np.asarray(pose, dtype=float)
    if not a.size or not np.isfinite(a).all():
        raise ValueError("Expected finite nonempty rotations")
    if a.shape[-3:] == (16, 3, 3):
        if not np.allclose(a.swapaxes(-1, -2) @ a, np.eye(3), atol=1e-4) or np.any(np.linalg.det(a) < .999):
            raise ValueError("Expected proper rotation matrices")
        return a
    if a.shape[-2:] == (16, 4):
        r = Rotation.from_quat(a[..., [1, 2, 3, 0]].reshape(-1, 4))
    elif a.shape[-2:] == (16, 3):
        r = Rotation.from_rotvec(a.reshape(-1, 3))
    else:
        raise ValueError("Provide wrist and 15 local rotations, not PCA coefficients")
    return r.as_matrix().reshape(a.shape[:-1] + (3, 3))


def convert(pose, translation=None):
    """Input consists of a global wrist and 15 local joints, in MANO order."""
    h = matrices(pose)
    wrist = Rotation.from_rotvec(CAL["wrist_rotvec"]).as_matrix()
    digits = Rotation.from_rotvec(CAL["finger_rotvec"]).as_matrix()
    basis = np.repeat(digits, 3, axis=0)
    parent_basis = basis.copy()
    parent_basis[::3] = wrist
    fingers = parent_basis.transpose(0, 2, 1) @ h[..., 1:, :, :][..., ORDER, :, :] @ basis
    fingers[..., 13:, :, :] = (fingers[..., 13:, :, :] @
                              Rotation.from_rotvec(CAL["thumb_corrections"]).as_matrix())
    root = h[..., 0, :, :]
    labels = Rotation.from_matrix(fingers.reshape(-1, 3, 3)).as_rotvec()
    result = dict(wrist_R=root @ wrist, fingers=fingers, slots=SLOTS.copy(),
                  y=labels.reshape(h.shape[:-3] + (45,)).astype("f4"))
    if translation is not None:
        t = np.asarray(translation, dtype=float)
        if t.shape != h.shape[:-3] + (3,) or not np.isfinite(t).all():
            raise ValueError("Expected one finite wrist translation in metres per pose")
        result["wrist_t"] = t + root @ np.asarray(CAL["wrist_offset_m"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Numeric NPZ with pose and optional translation")
    parser.add_argument("dest", type=Path, help="New output NPZ")
    args = parser.parse_args()
    with np.load(args.source, allow_pickle=False) as data:
        result = convert(data["pose"], data.get("translation"))
    with args.dest.open("xb") as output:
        np.savez_compressed(output, **result)
