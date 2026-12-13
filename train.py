"""Train or evaluate the neural right-hand head from the released feature archive."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from safetensors.numpy import load_file, save_file
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
SHA256 = "24170980cd65237bd7ddf4abadb0f9daac314a95edf6a7375dd815a161497ab9"


def read_data(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the published v1.1.0 train.npz. Check the download.")
    with np.load(path, allow_pickle=False) as data:
        x, y, val, ids = (data[k] for k in ("x", "y", "val", "objects"))
    if x.shape != (11604, 576) or y.shape != (11604, 45) or val.sum() != 1069:
        raise ValueError("Unexpected data dimensions")
    if set(ids[val]) & set(ids[~val]):
        raise ValueError("Training and validation share object identities")
    return x, y, val


def tips(y, rig):
    """Right wrist frame, thumb first. Common rigid transforms preserve error norms."""
    n = len(y)
    local = np.broadcast_to(np.asarray(rig["rest"]), (n, 25, 3, 3)).copy()
    local[:, rig["slots"]] = Rotation.from_rotvec(y.reshape(-1, 3)).as_matrix().reshape(n, 15, 3, 3)
    delta = np.asarray(rig["delta"])
    pos = np.zeros((n, 25, 3))
    for j in range(1, 25):
        parent = rig["parent"][j]
        pos[:, j] = pos[:, parent] + local[:, parent] @ delta[j]
        local[:, j] = local[:, parent] @ local[:, j]
    return pos[:, [4, 9, 14, 19, 24]]


def metrics(pred, target, rig):
    errors = 1000 * np.linalg.norm(tips(pred, rig) - target, axis=-1)
    return dict(mean_mm=float(errors.mean()), thumb_mm=float(errors[:, 0].mean()),
                p90_mm=float(np.percentile(errors, 90)))


def evaluate(path, x, target, rig):
    from scipy.special import expit
    weights = load_file(str(path))
    for key in ("0", "3", "5"):
        x = x @ weights[key + ".weight"].T + weights[key + ".bias"]
        if key != "5":
            x *= expit(x)
    return metrics(x + weights["mean"], target, rig)


def train(args, x, y, val, target, rig):
    import torch
    from torch import nn

    if args.steps < 1:
        raise ValueError("steps must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(126)
    X, Y = [torch.as_tensor(a, device=args.device) for a in (x, y)]
    x, y = X[~val], Y[~val]
    mean = y.mean(0)
    net = nn.Sequential(nn.Linear(576, 384), nn.SiLU(), nn.Dropout(.1),
                        nn.Linear(384, 256), nn.SiLU(), nn.Linear(256, 45)).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0015)
    grid = np.stack(np.meshgrid(np.linspace(-.18, -.02, 9), np.linspace(-.115, .025, 8),
                                np.linspace(-.07, .07, 8), indexing="ij"), -1).reshape(-1, 3)
    records = []
    best = float("inf")
    shutil.copyfile(ROOT / "config.json", args.output / "config.json")
    for step in range(args.steps + 1):
        if step:
            net.train()
            indices = torch.randint(len(x), (192,), device=args.device)
            pred = net(x[indices] + .012 * torch.randn_like(x[indices])) + mean
            loss = nn.functional.smooth_l1_loss(pred, y[indices], beta=.14)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if step % 50 and step != args.steps:
            continue
        net.eval()
        with torch.no_grad():
            pred = (mean + net(X[val]) if step else mean.expand(len(target), -1)).cpu().numpy()
        record = dict(step=step, **metrics(pred, target, rig))
        print(record, flush=True)
        records.append(record)
        if step and record["mean_mm"] < best:
            best = record["mean_mm"]
            params = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
            params.update(mean=mean.cpu().numpy(), grid=grid.astype("f"))
            save_file(params, str(args.output / "model.safetensors"),
                      metadata=dict(format="numpy", architecture="ARDYHandLab",
                                    checkpoint_step=str(step), dataset_sha256=SHA256))
        (args.output / "loss.json").write_text(json.dumps(records, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Path to the original train.npz")
    parser.add_argument("--evaluate", type=Path, help="Evaluate weights instead of training")
    parser.add_argument("--output", type=Path, default=Path("runs/hand"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--steps", default=500, type=int)
    args = parser.parse_args()
    x, y, val = read_data(args.data)
    rig = json.loads((ROOT / "training/rig.json").read_text())
    target = tips(y[val], rig)
    if args.evaluate:
        print(json.dumps(evaluate(args.evaluate, x[val], target, rig), indent=2))
    else:
        train(args, x, y, val, target, rig)


if __name__ == "__main__":
    main()
