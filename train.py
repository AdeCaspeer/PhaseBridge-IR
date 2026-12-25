"""Train one split or an entire five-fold experiment from local spectra."""

import argparse
from pathlib import Path

import numpy as np
import torch
from adaptation import fit_full, fit_low, nuisance, reset, run_stage, seed_for, style
from data import GRID, SEEDS, load, partition
from data.labeling import LABELS
from models.baselines import build_model
from models.geometry import warp_and_broaden
from models.phasebridge import CrossStream, PatchIR, PhaseBridgeIR, encode, fields
from models.trunk import BandContextIR, Trunk
from training import fit_correction, fit_peak, fit_queries, sample_gas, transform

MODELS = (
    "PhaseBridge-IR",
    "DualHead",
    "DualHead_P64",
    "ResNet1D",
    "IRCNN",
    "FcgFormer",
    "LECFormer",
    "DualHead_GasZeroShot",
    "DualHead_TargetOnly",
)


def cached(path, build):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        value = build()
        tmp = path.with_suffix(".tmp")
        torch.save(value, tmp)
        tmp.replace(path)
        return value
    return torch.load(path, map_location="cpu", weights_only=True)


def gas_fields(x):
    """One clean view and four perturbed views of training spectra."""
    g = torch.Generator().manual_seed(seed_for("fields", "gas"))
    power = ((torch.arange(1501) - 125) / 75.0).clamp(0, 1)[None, None, :]
    views = []
    for i in range(5):
        parts = []
        for batch in x.split(160):
            a = batch[:, None]
            if i:
                a = a + (warp_and_broaden(a, g) - a) * (0.34 + 0.66 * power)
                a = style(a, g) if i % 2 == 0 else nuisance(a, g)
            parts.append(fields(a[:, 0]).half())
        views.append(torch.cat(parts))
    return torch.stack(views)


def source(gas, seed, device, short):
    x, y = (v.to(device) for v in gas[:2])
    reset(seed)
    model = BandContextIR(grid=GRID, augment=True).to(device)
    run_stage(model, x, y, 1 if short else 15, seed_for("gas_pretrain", seed), 1e-4)
    return model.cpu().state_dict(), fit_peak(seed, x, y, 1 if short else 14)


def source_query(gas, seed, short):
    reset(seed)
    model = PatchIR()
    x, y, a = gas
    fit_queries(model, (gas_fields(x), y, a), seed_for("p7gas", seed), 1 if short else 24)
    return model.state_dict()


def target_trunk(state, gas, train, s, args):
    reset(seed_for("target_init", s, args.fold))
    model = Trunk(GRID)
    model.load_gas(*state, reset_rows=(7,) if args.budget < 100 else ())
    model.to(args.device)
    x, y = (v.to(args.device) for v in train[:2])
    seed = seed_for("target", s, args.fold, args.budget, args.draw)
    if args.budget < 100:
        gx, gy = (v.to(args.device) for v in gas[:2])
        pos = np.flatnonzero(gas[1][:, 11].numpy())
        fit_low(model, x, y, seed, gx, gy, pos, 1 if args.smoke else 45)
    else:
        fit_full(model, x, y, seed, 1 if args.smoke else 24)
    return model.cpu().state_dict()


@torch.no_grad()
def features(net, query, x, replay, view_seed, low):
    """Generate matching trunk and patch views using only the current support."""

    def trunk(v):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            return torch.cat([encode(net, b) for b in v.split(64)])

    g = torch.Generator().manual_seed(view_seed)
    views = [x]
    for i in range(4 if low else 1):
        v = warp_and_broaden(x[:, None], g)
        v = nuisance(v, g) if i % 2 == 0 else style(v, g)
        views.append(v[:, 0])
    p = torch.stack([trunk(v) for v in views])
    teacher = 0.78 * p[0, :, :16] + 0.22 * p[1:, :, :16].mean(0)
    if query is None:
        return teacher, None, None
    query.eval()
    hidden = torch.stack([transform(query, v) for v in views])
    return teacher, {"train": p, "gas": trunk(replay)}, (hidden, transform(query, replay))


def phasebridge(gas, train, args, dest):
    # The three teachers see the same training molecules and never the held-out fold.
    short = args.smoke
    s = args.seed
    mode = args.phase if args.budget == 100 else "low" if args.budget == 5 else f"p{args.budget}"
    fold, draw = args.fold, args.draw
    cache = args.out / "source"
    small = tuple(v[:128] for v in gas) if short else gas
    pre = cached(cache / f"queries_{s}.pt", lambda: source_query(small, s, short))
    run_seed = seed_for("cross7", s, mode, fold, draw)
    reset(run_seed)
    decoder = CrossStream()
    result = decoder.load_state_dict(pre, strict=False)
    if result.unexpected_keys or any(not v.startswith("fine.") for v in result.missing_keys):
        raise ValueError("Incompatible query pretraining state")
    replay = sample_gas(gas, s, mode, fold, draw)
    teachers = []
    for other in SEEDS:
        print(f"Fitting trunk {other}, {dest.name}", flush=True)
        parent = cached(cache / f"gas_{other}.pt", lambda: source(small, other, args.device, short))
        weights = cached(
            dest / "cache" / f"trunk_{other}.pt",
            lambda: target_trunk(parent, gas, train, other, args),
        )
        trunk = Trunk(GRID).eval()
        trunk.load_state_dict(weights)
        teacher, values, views = features(
            trunk,
            decoder if s == other else None,
            train[0],
            gas[0][replay],
            seed_for("views", other, mode, fold, draw),
            args.budget < 100,
        )
        teachers.append(teacher)
        if s == other:
            own = weights
            payload, patches = values, views
    payload["ref"] = torch.stack(teachers).mean(0)
    fit_correction(
        decoder,
        payload,
        train[1:],
        tuple(v[replay] for v in gas[1:]),
        run_seed,
        "low" if args.budget < 100 else args.phase,
        patches,
        short,
    )
    final = PhaseBridgeIR()
    final.net.load_state_dict(own)
    params = decoder.state_dict()
    final.decoder.load_state_dict({k: params[k] for k in final.decoder.state_dict()})
    return final.eval()


def baseline(gas, train, args):
    s, p, f, d, b = args.seed, args.phase, args.fold, args.draw, args.budget
    x, y = (v.to(args.device) for v in train[:2])
    gx, gy = (v[:128].to(args.device) if args.smoke else v.to(args.device) for v in gas[:2])
    zero = args.model == "DualHead_GasZeroShot"
    reset(seed_for("gas_zs_init", s) if zero else seed_for("si_init", s, p, f))
    net = build_model(args.model).to(args.device)
    if zero:
        stages = [("zero", gx, gy, 15, 1e-4, seed_for("gas_zs", s))]
    elif args.model == "DualHead_TargetOnly":
        stages = [
            ("target15", x, y, 15, 1e-4, seed_for("si", s, p, b, f, d, 1)),
            ("target30", x, y, 15, 1e-4, seed_for("target30", s, p, b, f, d, 2)),
        ]
    else:
        stages = [
            (
                "joint",
                torch.cat([gx, x]),
                torch.cat([gy, y]),
                15,
                1e-4,
                seed_for("si", s, p, b, f, d, 0),
            ),
            ("two", x, y, 15, 1e-4, seed_for("si", s, p, b, f, d, 1)),
            ("three", x, y, 5, 2e-5, seed_for("si", s, p, b, f, d, 2)),
        ]
    for name, sx, sy, epochs, lr, seed in stages:
        run_stage(net, sx, sy, 1 if args.smoke else epochs, seed, lr)
        if name != "joint":
            yield name, net.eval()


@torch.no_grad()
def output(net, model, stage, target, tr, te, dest, args):
    device = next(net.parameters()).device
    logits = []
    for x in target[0][te].split(64):
        result = net(x.to(device))
        logits.append((result["logits"] if isinstance(result, dict) else result).cpu())
    z = torch.cat(logits).numpy()
    if not np.isfinite(z).all() or z.shape != (len(te), 16):
        raise ValueError("Invalid model output")
    path = dest / f"{stage}_{args.seed}"
    meta = dict(
        model=model,
        phase=args.phase,
        fold=args.fold,
        draw=args.draw,
        budget=args.budget,
        seed=args.seed,
        stage=stage,
        smoke=args.smoke,
    )
    np.savez_compressed(
        path.with_suffix(".npz"), **meta, index=te, support=tr, Y=target[1][te].numpy(), logits=z
    )
    if not args.no_save:
        torch.save(
            {**meta, "state_dict": net.state_dict(), "labels": list(LABELS)},
            path.with_suffix(".pt"),
        )
    print(path.with_suffix(".npz"), flush=True)


def run(args):
    torch.set_num_threads(3)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.smoke:
        args.out = args.out / "smoke"
    gas = load(args.data, "gas")
    target = load(args.data, args.phase)
    for fold in range(5) if args.fold is None else [args.fold]:
        args.fold = fold
        tr, te = partition(args.phase, fold, args.budget, args.draw)
        if args.smoke:
            tr, te = tr[:16], te[:8]
        train = tuple(v[tr] for v in target)
        dest = args.out / args.model / f"{args.phase}_p{args.budget}_d{args.draw}" / f"fold{fold}"
        dest.mkdir(parents=True, exist_ok=True)
        if args.model == "PhaseBridge-IR":
            model = phasebridge(gas, train, args, dest)
            output(model, args.model, "final", target, tr, te, dest, args)
            if not args.smoke:
                output(model.net, args.model, "trunk", target, tr, te, dest, args)
        else:
            for stage, net in baseline(gas, train, args):
                output(
                    net,
                    args.model,
                    stage,
                    target,
                    tr if stage != "zero" else tr[:0],
                    te,
                    dest,
                    args,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/data.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--phase", choices=["solid", "liquid"], default="solid")
    parser.add_argument("--model", choices=MODELS, default="PhaseBridge-IR")
    parser.add_argument("--budget", type=int, choices=[5, 10, 25, 50, 100], default=100)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=1016)
    parser.add_argument("--draw", type=int, choices=range(1016, 1021), default=1016)
    parser.add_argument("--fold", type=int, choices=range(5), help="One fold (default: all five)")
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Tiny training test, excluded from evaluation"
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip final model files, retain the local training cache",
    )
    run(parser.parse_args())
