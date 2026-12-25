"""Predict probabilities from a locally trained model and ascending IR spectra."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from data import GRID
from data.labeling import LABELS
from models.baselines import build_model
from models.phasebridge import PhaseBridgeIR
from models.trunk import Trunk


def load_model(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if tuple(state["labels"]) != LABELS:
        raise ValueError("Label order differs from labels.json")
    if state["model"] == "PhaseBridge-IR":
        net = Trunk(GRID) if state["stage"] == "trunk" else PhaseBridgeIR()
    else:
        net = build_model(state["model"])
    net.load_state_dict(state["state_dict"], strict=True)
    return net.eval()


@torch.inference_mode()
def predict(net, grid, x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None]
    if x.ndim != 2 or not len(x) or x.shape[1] != len(GRID) or not np.array_equal(grid, GRID):
        raise ValueError("Expected one or more spectra on the ascending 700:2:3700 grid")
    if not np.isfinite(x).all() or (np.ptp(x, axis=1) < 1e-6).any():
        raise ValueError("Invalid or constant spectrum")
    parts = []
    for batch in torch.from_numpy(x.copy()).split(48):
        out = net(batch)
        parts.append(out["logits"] if isinstance(out, dict) else out)
    z = torch.cat(parts)
    if not z.isfinite().all():
        raise ValueError("Nonfinite prediction")
    return z.double().sigmoid().numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "spectra", type=Path, help="NPZ with grid (1501,) and absorbance X (n,1501)"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/probabilities.csv"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    with np.load(args.spectra, allow_pickle=False) as f:
        p = predict(load_model(args.checkpoint), f["grid"], f["X"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf8", newline="") as f:
        out = csv.writer(f)
        out.writerow(LABELS)
        out.writerows(p)
