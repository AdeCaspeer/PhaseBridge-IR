"""CrossPhaseIR-Bench v2.0.3. Row numbers are local to each phase."""

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
GRID = np.arange(700, 3701, 2)
SEEDS = (1016, 1017, 1018)
PHASES = ("gas", "solid", "liquid")


@lru_cache
def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache
def manifest():
    records = rows("manifest.csv")
    result = {p: [r for r in records if r["phase"] == p] for p in PHASES}
    for phase, group in result.items():
        if any(int(r["phase_index"]) != i for i, r in enumerate(group)):
            raise ValueError(f"Unexpected row order in {phase}")
    return result


def folds(phase):
    return np.asarray([int(r["fold"]) for r in manifest()[phase]])


def partition(phase, fold, budget, draw):
    if phase not in ("solid", "liquid") or fold not in range(5):
        raise ValueError("Choose a target phase and fold 0-4.")
    candidates = [
        r
        for r in rows("splits.csv")
        if (r["phase"], int(r["fold"]), int(r["budget"]), int(r["draw"]))
        == (phase, fold, budget, draw)
    ]
    if len(candidates) != 1:
        raise ValueError("Use draw 1016 for 100% and solid only for partial budgets.")
    records = manifest()[phase]
    tr = np.fromstring(candidates[0]["phase_indices"], sep=" ", dtype=np.int64)
    te = np.asarray([i for i, r in enumerate(records) if int(r["fold"]) == fold])
    if len(set(tr)) != len(tr) or tr.min() < 0 or tr.max() >= len(records):
        raise ValueError("Invalid support indices")
    for key in ("block", "split_cluster"):
        if {records[i][key] for i in tr} & {records[i][key] for i in te}:
            raise ValueError(f"{key} overlaps between train and test.")
    # Different measurement indices can belong to the same NIST species.
    species = [r["record_id"].split("_IR_", 1)[0] for r in records]
    if {species[i] for i in tr} & {species[i] for i in te}:
        raise ValueError("NIST species overlap between train and test.")
    return tr, te


def local_targets(path, phase):
    """Read targets only from the user's local, ID-aligned preparation output."""
    with np.load(path, allow_pickle=False) as archive:
        expected = [r["record_id"] for r in manifest()[phase]]
        if archive[phase + "_ids"].tolist() != expected:
            raise ValueError(f"Unexpected {phase} membership or ordering")
        y = archive[phase + "_Y"]
        if y.shape != (len(expected), 16) or not np.isin(y, [0, 1]).all():
            raise ValueError(f"Invalid local labels for {phase}")
        return y.astype(bool)


def load(path, phase):
    """Load the 5,473 gas training rows or the complete target cohort."""
    import torch

    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive["grid"], GRID):
            raise ValueError("Incorrect spectral grid")
        records = manifest()[phase]
        if phase == "gas":
            records = [r for r in records if r["role"] == "gas_train"]
        if [r["record_id"] for r in records] != archive[phase + "_ids"].tolist():
            raise ValueError(f"Unexpected {phase} membership or ordering")
        return tuple(
            torch.as_tensor(archive[phase + "_" + k], dtype=torch.float32)
            for k in ("X", "Y", "aux")
        )
