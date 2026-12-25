"""Gas/target schedules, target consistency, superposition and gas replay."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
from models.geometry import warp_and_broaden
from models.loss import kong_bce_softf1_loss, make_non_singleton_batches
from torch.nn import functional as F


def seed_for(*keys):
    return int(hashlib.sha256("|".join(map(str, keys)).encode()).hexdigest()[:8], 16)


def reset(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batches(n, seed, epochs):
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        yield make_non_singleton_batches(rng.permutation(n), 64)


def style(x, g):
    b = len(x)
    axis = torch.linspace(-1, 1, x.shape[-1], device=x.device)[None, None]

    def r(n=1):
        return torch.rand((b, 1, n), device=x.device, generator=g) * 2 - 1

    slope = 0.35 * r()
    ripple = F.interpolate(r(6), size=x.shape[-1], mode="linear", align_corners=True)
    base = F.interpolate(r(5), size=x.shape[-1], mode="linear", align_corners=True)
    y = x.clamp_min(0).pow(1 + 0.18 * r()) * torch.exp(slope * axis + 0.12 * ripple) + 0.045 * base
    return y + 0.004 * torch.randn(x.shape, device=x.device, generator=g) * r().abs()


def nuisance(x, g):
    """Smooth gain, throughput, nonlinear intensity and resolution variation."""
    n = len(x)
    L = x.shape[-1]
    device = x.device

    def r(t=1):
        return torch.rand(n, 1, t, device=device, generator=g)

    u = torch.linspace(-1, 1, L, device=device)
    gain = F.interpolate(2 * r(9) - 1, size=L, mode="linear", align_corners=True)
    baseline = F.interpolate(2 * r(6) - 1, size=L, mode="linear", align_corners=True)
    v = x.clamp_min(0)
    power = 0.7 + 0.6 * r()
    tilt = (0.35 - r() * 1.8) * u
    v = v.pow(power) * torch.exp(0.24 * gain + tilt)
    scale = v.amax(-1, keepdim=True).clamp_min(0.001)
    v = v / scale
    v = (
        v
        + 0.045 * baseline
        + 0.012 * (r() - 0.5) * torch.randn(v.shape, device=device, generator=g)
    )
    blurred = F.avg_pool1d(v, 5, 1, 2, count_include_pad=False)
    return v + (blurred - v) * 0.65 * r()


CORE = (1, 4, 5, 6, 7, 8, 9, 10, 11, 12)


def paired(x, g, low):
    signal = x[:, None, :]
    v = warp_and_broaden(signal, None)
    if not low:
        power = ((torch.arange(1501, device=x.device) - 125) / 75).clamp(0, 1)[None, None, :]
        v = signal + (v - signal) * (0.28 + 0.72 * power)
    v = style(v, g)
    if not low:
        axis = torch.linspace(700, 3700, 1501, device=x.device)
        a = torch.rand((len(signal), 1, 1), device=x.device, generator=g) * 1.15 - 0.2
        v = v * (1700 / axis).pow(a)
    return torch.cat((signal, v))


def objective(out, y, low, cost):
    y = y.repeat(2, 1)
    z = out["logits"]
    p = y[:, 13:]
    idx = (p.long() * p.new_tensor([1, 2, 4], dtype=torch.long)).sum(1)
    cnt = p.sum(1).long()
    loss = kong_bce_softf1_loss(z, y)
    a, b = z.sigmoid().chunk(2)
    loss = loss + 0.5 * (a - b).square().mean()
    if low:
        loss = loss + 0.06 * (y[:, 11] * F.softplus(-z[:, 11])).mean()
    co = F.cross_entropy(out["joint"], idx, reduction="none")
    ca = F.cross_entropy(out["count"], cnt, reduction="none")
    wt = (0.3 + 0.7 * y[:, 2]) * (1 + 0.45 * (cnt >= 2).float())
    scale = 0.35 if low else 1.0
    loss = loss + scale * (
        0.03 * (wt * co).mean()
        + 0.035 * (wt * ca).mean()
        + 0.055 * F.binary_cross_entropy_with_logits(z[:, 13:], p)
    )
    if low:
        loss = loss + 0.5 * (cost * y * F.softplus(-z)).mean()
        loss = loss + 0.1 * F.binary_cross_entropy_with_logits(
            z[:, 7], y[:, 7], pos_weight=(1 + cost[7]).square().clamp(max=6.0)
        )
    return loss


def coverage(z, y):
    ix = list(CORE)
    yp = y[:, ix]
    zp = z[:, ix]
    rp = y[:, 13:]
    rz = z[:, 13:]
    groups = [(yp, zp), (rp, rz)]
    loss = 0
    for truth, score in groups:
        total = truth.sum(1)
        active = (total >= 2).float()
        missed = (truth * F.softplus(-score)).sum(1) / total.clamp_min(1)
        loss = loss + 0.17 * (active * missed).mean()
        est = score.sigmoid().sum(1)
        loss = loss + 0.03 * F.smooth_l1_loss(est, total)
    return loss


def fit_full(model, x, y, seed, epochs=24):
    reset(seed)
    g = torch.Generator(device=x.device).manual_seed(seed ^ 929)
    gen = torch.Generator(device=x.device).manual_seed(seed ^ 7891)
    opt = torch.optim.Adam(model.parameters(), lr=0.0001, foreach=False)
    h = hashlib.sha256()
    avg = {}
    n = 0
    hist = []
    step = 0
    total = epochs * math.ceil(len(y) / 64)
    model.train()
    for ep, epoch in enumerate(batches(len(y), seed, epochs), 1):
        running = torch.zeros((), device=x.device)
        for ix in epoch:
            h.update(ix.astype("<i4").tobytes())
            j = torch.as_tensor(ix, device=x.device)
            frac = step / max(1, total - 1)
            scale = (
                0.25 + 7.5 * frac
                if frac < 0.1
                else 0.04 + 0.48 * (1 + math.cos(math.pi * (frac - 0.1) / 0.9))
            )
            opt.param_groups[0]["lr"] = 0.00025 * scale
            opt.zero_grad(set_to_none=True)
            a = paired(x[j], g, False)
            b = len(ix)
            yy = y[j]
            v = nuisance(a[b:], gen)
            where = torch.rand((b, 1, 1), device=x.device, generator=gen) < 0.65
            a = torch.cat((a[:b], torch.where(where, v, a[b:])))
            k = max(1, b // 2)
            mix = torch.randperm(b, device=x.device, generator=gen)
            mix2 = mix.roll(max(1, b // 2))[:k]
            mix = mix[:k]
            t = 0.32 + 0.36 * torch.rand(k, 1, device=x.device, generator=gen)
            extra = t * x[j[mix]] + (1 - t) * x[j[mix2]]
            a = torch.cat((a, extra[:, None]))
            o = model(a)
            clean = {key: o[key][: 2 * b] for key in ("logits", "joint", "count")}
            loss = objective(clean, yy, False, None)
            loss = loss + coverage(clean["logits"], yy.repeat(2, 1))
            label = torch.maximum(yy[mix], yy[mix2])
            auxz = o["logits"][2 * b :]
            shape_loss = F.binary_cross_entropy_with_logits(auxz[:, :13], label[:, :13])
            ring = label[:, 13:]
            state = (ring.long() * ring.new_tensor([1, 2, 4], dtype=torch.long)).sum(1)
            ring_loss = F.binary_cross_entropy_with_logits(
                auxz[:, 13:], ring
            ) + 0.2 * F.cross_entropy(o["joint"][2 * b :], state)
            weight = 1.0
            loss = loss + weight * (0.17 * shape_loss + 0.095 * ring_loss)
            loss.backward()
            opt.step()
            running += loss.detach() * b
            step += 1
        hist.append(float(running) / len(y))
        if ep >= min(epochs, 10):
            n += 1
            with torch.no_grad():
                for key, w in model.state_dict().items():
                    if w.is_floating_point():
                        if n == 1:
                            avg[key] = w.detach().clone()
                        else:
                            avg[key].lerp_(w.detach(), 1 / n)
    assert n == max(1, epochs - 9) and step == total and np.isfinite(hist).all()
    with torch.no_grad():
        for key, w in model.state_dict().items():
            if key in avg:
                w.copy_(avg[key])
    return dict(steps=total, order=h.hexdigest(), loss=hist, epochs=epochs)


def fit_low(net, x, y, ps, xg, yg, pos, epochs=45):
    low = True
    gen = torch.Generator(device=x.device).manual_seed(ps ^ 7891)
    reset(ps)
    gasgen = np.random.default_rng(ps ^ 503)
    auxgen = np.random.default_rng(ps ^ 1707)
    g = torch.Generator(device=x.device).manual_seed(ps ^ 929)
    prev = (y.sum(0) + 16 * yg.mean(0) + 0.5) / (len(y) + 17)
    cost = ((1 - prev) / prev).sqrt().clamp(1, 3.5) - 1
    ne = epochs
    opt = torch.optim.Adam(net.parameters(), lr=0.0001, foreach=False)
    total = ne * math.ceil(len(y) / 64)
    ph = hashlib.sha256()
    gh = hashlib.sha256()
    step = 0
    hist = []
    net.train()
    for ep, epoch in enumerate(batches(len(x), ps, ne), 1):
        epochloss = torch.zeros((), device=x.device)
        for ix in epoch:
            frac = step / max(1, total - 1)
            scale = (
                0.25 + 7.5 * frac
                if frac < 0.1
                else 0.04 + 0.48 * (1 + math.cos(math.pi * (frac - 0.1) / 0.9))
            )
            opt.param_groups[0]["lr"] = 0.00025 * scale
            j = torch.as_tensor(ix, device=x.device)
            ph.update(ix.astype("<i4").tobytes())
            opt.zero_grad(set_to_none=True)
            originals = paired(x[j], g, low)
            b = len(ix)
            m = max(1, b // 2)
            first = torch.randperm(b, device=x.device, generator=gen)
            second = first.roll(max(1, b // 2))[:m]
            first = first[:m]
            ratio = 0.32 + 0.36 * torch.rand(m, 1, device=x.device, generator=gen)
            extra = ratio * x[j[first]] + (1 - ratio) * x[j[second]]
            label = torch.maximum(y[j[first]], y[j[second]])
            outputs = net(torch.cat([originals, extra[:, None]]))
            old = {name: outputs[name][: 2 * b] for name in ["logits", "count", "joint"]}
            loss = objective(old, y[j], low, cost) + 0.5 * coverage(
                old["logits"], y[j].repeat(2, 1)
            )
            loss = loss + 0.12 * F.binary_cross_entropy_with_logits(
                outputs["logits"][2 * b :], label
            )
            if low:
                gi = gasgen.integers(0, len(xg), size=32, dtype="i4")
                gi[:2] = auxgen.choice(pos, size=2)
                gh.update(gi.astype("<i4").tobytes())
                batch = torch.as_tensor(gi, device=x.device, dtype=torch.long)
                net.eval()
                gz = net(xg[batch])["logits"]
                gy = yg[batch]
                net.train()
                each_gas = F.binary_cross_entropy_with_logits(gz, gy, reduction="none")
                loss = (
                    loss
                    + 0.25 * (each_gas.sum() - each_gas[:, 7].sum()) / each_gas.numel()
                    + 0.025 * (gy[:, 11] * F.softplus(-gz[:, 11])).mean()
                )
            loss.backward()
            opt.step()
            step += 1
            epochloss += loss.detach() * len(ix)
        hist.append(float(epochloss) / len(y))
    assert np.isfinite(hist).all() and step == total
    return dict(
        steps=step,
        epochs=ne,
        n=len(y),
        positive_addition=cost.cpu().tolist(),
        order=ph.hexdigest(),
        gas_order=gh.hexdigest(),
        loss=hist,
    )


def run_stage(
    net: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int, seed: int, lr: float
) -> dict:
    net.train()
    reset(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr, foreach=False)
    order = hashlib.sha256()
    losses: list[float] = []
    steps = 0
    for batches_now in batches(len(x), seed, epochs):
        ep_loss = torch.zeros((), device=x.device)
        for ix in batches_now:
            order.update(ix.astype("<i4").tobytes())
            j = torch.as_tensor(ix, device=x.device)
            opt.zero_grad(set_to_none=True)
            loss = kong_bce_softf1_loss(net(x[j])["logits"], y[j])
            loss.backward()
            opt.step()
            steps += 1
            ep_loss += loss.detach() * len(ix)
        losses.append(float(ep_loss) / len(x))
    assert np.isfinite(losses).all(), f"Non-finite training losses: {losses}"
    assert steps == math.ceil(len(x) / 64) * epochs
    return dict(
        seed=seed, n=len(x), epochs=epochs, steps=steps, lr=lr, order=order.hexdigest(), loss=losses
    )
