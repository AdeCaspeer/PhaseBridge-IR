"""Gas pretraining and within-support label-query adaptation."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
from adaptation import reset, seed_for, style
from models.geometry import warp_and_broaden
from models.loss import kong_bce_softf1_loss
from models.phasebridge import fields
from models.trunk import _PeakWindow
from torch.nn import functional as F


def prior(a):
    p = (a.sum(0) + 1) / (len(a) + 2)
    return ((1 - p) / p).sqrt().clamp(1, 6)


def ramp(i, n):
    f = i / max(n - 1, 1)
    return 0.30 + 7 * f if f < 0.1 else 0.06 + 0.47 * (1 + math.cos(math.pi * (f - 0.10) / 0.90))


def batches_small(n, seed, epochs, bs):
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        yield list(torch.as_tensor(rng.permutation(n), dtype=torch.long).split(bs))


def gas_pools_local(y, a):
    return [
        np.flatnonzero(b.numpy())
        for b in (
            (a[:, 6] > 0) & (y[:, 11] == 0),
            y[:, 11] > 0,
            a[:, 0] > 0,
            a[:, 2] > 0,
            y[:, 10] > 0,
            y[:, 12] > 0,
        )
    ]


def gas_pools(gas):
    x, y, a = gas
    cc = (a[:, 6] == 1) & (y[:, 11] == 0)
    assert cc.sum() == 158
    return [
        np.flatnonzero(t.numpy())
        for t in (cc, (y[:, 11] > 0), (a[:, 0] > 0), (a[:, 2] > 0), (y[:, 10] > 0), (y[:, 12] > 0))
    ]


def sample_gas(gas, s, mode, fold, d):
    rng = np.random.default_rng(seed_for("decoys", s, mode, fold, d))
    pos = gas_pools(gas)
    keep = np.unique(
        np.concatenate(
            [rng.choice(pool, n, replace=False) for pool, n in zip(pos, [40, 40, 20, 20, 24, 16])]
            + [rng.choice(len(gas[0]), 160, replace=False)]
        )
    )
    return keep


def grab(batch, i, rng, clean=0.35):
    v, y, a = batch
    view = rng.integers(1, len(v), size=len(i))
    view[rng.random(len(i)) < clean] = 0
    return v[view, i].float(), y[i], a[i]


def fit_queries(model, batch, seed, epochs=24):
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.006, foreach=True)
    bs = 112
    n = len(batch[1])
    steps = math.ceil(n / bs) * epochs
    rng = np.random.default_rng(seed)
    noise = np.random.default_rng(seed ^ 1091)
    reset(seed)
    h = hashlib.sha256()
    gh = hashlib.sha256()
    hist = []
    step = 0
    avg = {}
    mass = 0
    model.train()
    for ep in range(1, epochs + 1):
        order = rng.permutation(n)
        cum = 0.0
        for j in range(0, n, bs):
            ids = order[j : j + bs]
            b = len(ids)
            h.update(ids.astype("<i4").tobytes())
            tok, y, a = grab(batch, ids, noise, 0.35)
            frac = step / max(steps - 1, 1)
            scale = (
                0.16 + 10.5 * frac
                if frac < 0.08
                else 0.06 + 0.47 * (1 + math.cos(math.pi * (frac - 0.08) / 0.92))
            )
            opt.param_groups[0]["lr"] = scale * 0.0015
            opt.zero_grad(set_to_none=True)
            ret = model.from_tokens(tok)
            z = ret["logits"]
            t = y[:b]
            p = z[:b].sigmoid()
            soft = 1 - ((2 * (t * p).sum(0) + 1e-07) / ((t + p).sum(0) + 1e-07)).mean()
            loss = 0.5 * soft + 0.5 * F.binary_cross_entropy_with_logits(z[:b], t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            step += 1
            cum += float(loss.detach()) * b
        hist.append(cum / n)
        if ep >= int(0.62 * epochs):
            mass += 1
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if mass == 1:
                        avg[k] = v.clone()
                    else:
                        avg[k].lerp_(v, 1 / mass)
    model.load_state_dict(avg)
    assert step == steps and np.isfinite(hist).all()
    return dict(n=n, order=h.hexdigest(), replay=gh.hexdigest(), steps=steps, loss=hist)


def transform(net, x):
    with torch.no_grad():
        return torch.cat([net.enc(fields(u)) for u in x.split(160)]).half()


def fit_correction(net, p, ds, gas, seed, m, features, short=False):
    h, gh = features
    y, a = ds
    gy, ga = gas
    reset(seed)
    x = p["train"]
    g = p["gas"]
    ref = p["ref"]
    order = hashlib.sha256()
    replay_order = hashlib.sha256()
    low = m == "low"
    n = len(y)
    bs = 48 if low else 96
    epochs = 1 if short else 34 if low else 16
    steps = math.ceil(n / bs) * epochs
    step = 0
    history = []
    rng = np.random.default_rng(seed)
    replay = np.random.default_rng(seed ^ 914)
    w = prior(torch.cat([a, ga]))
    pool = gas_pools_local(gy, ga)
    net.enc.requires_grad_(False)
    groups = [[], []]
    for name, param in net.named_parameters():
        if param.requires_grad:
            groups[int(name.startswith("fine."))].append(param)
    opt = torch.optim.AdamW(
        [{"params": q} for q in groups], lr=0.0005, weight_decay=0.006, foreach=True
    )
    net.train()
    net.enc.eval()
    for ep, sets in enumerate(batches_small(n, seed, epochs, bs)):
        cum = 0.0
        for ids in sets:
            b = len(ids)
            j = rng.integers(1, len(x), size=b)
            order.update(ids.numpy().astype("<i4").tobytes())
            order.update(j.astype("<i4").tobytes())
            ri = replay.integers(0, len(gy), 24)
            ri[:3] = replay.choice(pool[0], 3, replace=False)
            ri[3:6] = replay.choice(pool[1], 3, replace=False)
            for k in range(2, 6):
                if len(pool[k]):
                    ri[k + 4] = replay.choice(pool[k])
            replay_order.update(ri.astype("<i4").tobytes())
            feat = torch.cat([x[0, ids], x[j, ids], g[ri]])
            u = torch.cat([h[0, ids], h[j, ids], gh[ri]]).float()
            target = y[ids].repeat(2, 1)
            soft = ref[ids].repeat(2, 1)
            aux_target = torch.cat([a[ids], a[ids], ga[ri]])
            all_y = torch.cat([target, gy[ri]])
            opt.zero_grad(set_to_none=True)
            factor = ramp(step, steps)
            opt.param_groups[0]["lr"] = 0.00048 * factor
            opt.param_groups[1]["lr"] = 0.0011 * factor
            z, branch, aux, rings, triple, cc = net.hidden(u, feat)
            v = z[: 2 * b]
            loss = kong_bce_softf1_loss(v, target) + 0.12 * F.binary_cross_entropy_with_logits(
                z[2 * b :], gy[ri]
            )
            loss += 0.1 * F.smooth_l1_loss(
                branch[: 2 * b], (soft - feat[: 2 * b, :16]).clamp(-4, 4)
            )
            loss += 0.14 * F.binary_cross_entropy_with_logits(branch, all_y)
            loss += 0.16 * F.binary_cross_entropy_with_logits(aux, aux_target, pos_weight=w)
            loss += 0.025 * F.binary_cross_entropy_with_logits(cc, aux_target[:, 6])
            ix = (all_y[:, 13:].long() * torch.tensor([1, 2, 4])).sum(1)
            loss += 0.035 * F.cross_entropy(rings, ix)
            loss += (
                0.04
                * F.softplus(1 + z[2 * b : 2 * b + 3, 11] - z[2 * b + 3 : 2 * b + 6, 11]).mean()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            step += 1
            cum += float(loss.detach()) * b
        history.append(cum / n)
    assert step == steps and np.isfinite(history).all()
    return dict(
        epochs=epochs,
        steps=step,
        order=order.hexdigest(),
        replay=replay_order.hexdigest(),
        loss=history,
    )


def fit_peak(seed, xg, yg, epochs=14):
    reset(seed + 9082)
    model = _PeakWindow().to(xg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    g = torch.Generator(device=xg.device).manual_seed(seed + 765)
    for ep in range(epochs):
        model.train()
        for j in torch.randperm(len(xg), device=xg.device, generator=g).split(96):
            x = warp_and_broaden(xg[j, None, :], g)
            x = style(x, g)
            x -= x.amin(-1, keepdim=True)
            x = x / x.amax(-1, keepdim=True).clamp_min(1e-8)
            z = model(x).flatten()
            loss = F.binary_cross_entropy_with_logits(z, yg[j, 11], pos_weight=z.new_tensor(5.0))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.cpu().state_dict()
