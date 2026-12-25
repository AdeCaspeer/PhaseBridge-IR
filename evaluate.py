"""Five-fold scores and paired, molecule-block Bayesian bootstrap intervals."""

import argparse
from pathlib import Path

import numpy as np
from data import SEEDS, local_targets, manifest, partition
from sklearn.metrics import average_precision_score, f1_score

CORE = [1, 4, 5, 6, 7, 8, 9, 10, 11, 12]
METRICS = ("Macro-F1", "Macro-AP", "Poly-F1", "Ring exact (multiple)", "Micro-F1")


def metrics(y, fold, z):
    y = np.asarray(y, dtype=bool)
    pred = z >= 0
    if not np.isfinite(z).all() or z.shape != y.shape:
        raise ValueError("Invalid logits")
    mf = np.mean(
        [
            f1_score(y[fold == f], pred[fold == f], average="macro", zero_division=0)
            for f in range(5)
        ]
    )
    ap = average_precision_score(y, z, average="macro")
    active = y[:, CORE].sum(1) >= 2
    poly = f1_score(y[active][:, CORE], pred[active][:, CORE], average="samples", zero_division=0)
    ring = y[:, 13:].sum(1) >= 2
    exact = (y[ring, 13:] == pred[ring, 13:]).all(1).mean()
    micro = np.mean(
        [
            f1_score(y[fold == f], pred[fold == f], average="micro", zero_division=0)
            for f in range(5)
        ]
    )
    return 100 * np.array([mf, ap, poly, exact, micro])


def summarize(y, fold, logits):
    """Input axes are seed, draw, molecule and label, in that order."""
    scores = np.array([[metrics(y, fold, z) for z in draws] for draws in logits])
    seed_means = scores.mean(axis=1)
    sd = seed_means.std(axis=0, ddof=1) if len(seed_means) > 1 else None
    return seed_means.mean(axis=0), sd


def load_oof(root, model, stage, phase, budget, seeds, draws, truth):
    all_z = []
    for seed in seeds:
        z_draws = []
        for draw in draws:
            path = root / model / f"{phase}_p{budget}_d{draw}"
            z = np.full(truth.shape, np.nan, dtype=np.float32)
            for f in range(5):
                src = path / f"fold{f}" / f"{stage}_{seed}.npz"
                train, test = partition(phase, f, budget, draw)
                with np.load(src, allow_pickle=False) as run:
                    expected = dict(
                        stage=stage,
                        model=model,
                        fold=f,
                        budget=budget,
                        seed=seed,
                        draw=draw,
                        phase=phase,
                        smoke=False,
                    )
                    if any(run[k].item() != v for k, v in expected.items()):
                        raise ValueError(f"Wrong run metadata in {src}")
                    if not np.array_equal(run["index"], test) or not np.array_equal(
                        run["Y"], truth[test]
                    ):
                        raise ValueError(f"Test membership or labels changed in {src}")
                    support = train[:0] if stage == "zero" else train
                    if not np.array_equal(run["support"], support):
                        raise ValueError(f"Support changed in {src}")
                    if run["logits"].shape != truth[test].shape:
                        raise ValueError(f"Invalid shape in {src}")
                    z[test] = run["logits"]
            if not np.isfinite(z).all():
                raise ValueError("Incomplete predictions")
            z_draws.append(z)
        all_z.append(z_draws)
    return np.asarray(all_z)


def weighted_scores(y, fold, runs, w):
    """Per-replicate fold F1 and pooled AP, grouping ties at common thresholds."""
    out = np.zeros((2, w.shape[1]))
    y = y.astype(float)
    for f in range(5):
        mask = fold == f
        wt = w[mask]
        pos = y[mask].T @ wt
        for j in range(16):
            calls = (runs[:, mask, j] >= 0).astype(float)
            tp = (calls * y[mask, j]) @ wt
            den = calls @ wt + pos[j]
            out[0] += np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0).mean(0) / 80
    for z in runs:
        for j in range(16):
            idx = np.argsort(-z[:, j], kind="stable")
            scores = z[idx, j]
            # Only the last instance in a tied group contributes a recall increment.
            ends = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]
            mass = w[idx]
            hit = mass * y[idx, j, None]
            total = np.cumsum(mass, axis=0)[ends]
            tp = np.cumsum(hit, axis=0)[ends]
            precision = tp / total
            out[1] += (
                (precision * np.diff(tp, axis=0, prepend=0)).sum(0)
                / np.maximum(tp[-1], 1e-30)
                / (16 * len(runs))
            )
    return out * 100


def paired_interval(y, fold, blocks, a, b, replicates=10_000, seed=2026122450):
    if a.shape != b.shape or replicates < 1:
        raise ValueError("Expected matched runs and positive replicate count")
    _, inv = np.unique(blocks, return_inverse=True)
    rng = np.random.default_rng(seed)
    a, b = (v.reshape(-1, *y.shape) for v in (a, b))
    # Reserve column zero for the unweighted estimate as in the original protocol.
    draws = rng.exponential(size=(int(inv.max()) + 1, replicates + 1))[:, 1:]
    deltas = []
    for start in range(0, replicates, 128):
        count = min(128, replicates - start)
        weights = draws[inv, start : start + count]
        deltas.append(weighted_scores(y, fold, a, weights) - weighted_scores(y, fold, b, weights))
    return np.quantile(np.concatenate(deltas, axis=1), [0.025, 0.975], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument(
        "--data", type=Path, default=Path("runs/data.npz"), help="Local output of prepare.py"
    )
    parser.add_argument("--model", default="PhaseBridge-IR")
    parser.add_argument(
        "--stage", default="final", help="final, trunk, two, three, zero, target15 or target30"
    )
    parser.add_argument("--phase", choices=["solid", "liquid"], default="solid")
    parser.add_argument("--budget", type=int, choices=[5, 10, 25, 50, 100], default=100)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=1016)
    parser.add_argument("--draw", type=int, choices=range(1016, 1021), default=1016)
    parser.add_argument(
        "--all", action="store_true", help="Require all three seeds and all applicable draws"
    )
    parser.add_argument("--against", help="Reference model for paired intervals")
    parser.add_argument("--reference-stage", default="three")
    parser.add_argument("--replicates", type=int, default=10_000)
    args = parser.parse_args()
    meta = manifest()[args.phase]
    y = local_targets(args.data, args.phase)
    fold = np.array([int(r["fold"]) for r in meta])
    blocks = np.array([r["block"] for r in meta])
    seeds = SEEDS if args.all else [args.seed]
    draws = (range(1016, 1021) if args.budget < 100 else [1016]) if args.all else [args.draw]

    def read(model, stage):
        z = load_oof(args.root, model, stage, args.phase, args.budget, seeds, draws, y)
        means, sd = summarize(y, fold, z)
        print(model, stage, f"({len(seeds)} seed(s), {len(draws)} draw(s), 5 folds)")
        for i, name in enumerate(METRICS):
            print(name, f"{means[i]:.2f}" + (f" +/- {sd[i]:.2f}" if sd is not None else ""))
        return z

    a = read(args.model, args.stage)
    if args.against:
        b = read(args.against, args.reference_stage)
        intervals = paired_interval(
            y, fold, blocks, a, b, args.replicates, 2026122450 if args.phase == "solid" else 318164
        )
        for name, (lo, hi) in zip(METRICS, intervals.T):
            print(name, f"paired difference 95% interval [{lo:.2f}, {hi:.2f}] pp")


if __name__ == "__main__":
    main()
