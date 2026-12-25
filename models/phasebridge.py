"""Patch encoder, two queries per label and fixed-strength fusion."""

from __future__ import annotations

import torch
from data import GRID
from torch import nn
from torch.nn import functional as F

from .trunk import Trunk


def fields(x):
    if x.ndim != 2 or x.shape[-1] != 1501:
        raise ValueError("Expected ascending 700:2:3700")
    a = x[:, None].float()
    a = a - a.amin(-1, keepdim=True)
    a = a / a.amax(-1, keepdim=True).clamp(min=1.0e-6)

    def smooth(x, k):
        return F.avg_pool1d(x, k, 1, k // 2, count_include_pad=False)

    def mx(x, k):
        return F.max_pool1d(x, k, 1, k // 2)

    # Preserve spectral strength alongside weak-peak-enhanced local geometry.
    g = [a, a.sqrt(), torch.asinh(a * 40) / 4]
    for k in (9, 21, 45):
        high = a - smooth(a, k)
        span = mx(a, k) + mx(-a, k)
        top = (a - mx(-mx(-a, k), k)).clamp_min(0.0)
        g.extend(
            [
                torch.asinh(15 * high) / 3,
                torch.asinh(-15 * high) / 3,
                span.clamp_min(0).sqrt(),
                (smooth(top.square(), 15) + 1.0e-10).pow(0.25),
            ]
        )
    diff = F.pad(a[:, :, 2:] - a[:, :, :-2], (1, 1), mode="replicate")
    g.append(torch.asinh(35 * diff.abs()) / 3)
    g = torch.cat(g, 1)
    # Per-channel scaling retains a global amplitude reference. No local amplitude division.
    z = F.max_pool1d(g, 4, 3)
    z = (z - z.mean(-1, keepdim=True)) / (z.std(-1, keepdim=True, unbiased=False) + 0.04)
    return z.transpose(1, 2).reshape(-1, 125, 64).contiguous()


class ShiftBlock(nn.Module):
    def __init__(self, dim, gap):
        super().__init__()
        self.gap = gap
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, 2 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(0.10)

    def forward(self, x):
        q = self.norm(x)
        b, n, c = q.shape
        g = self.gap
        left, m, r = q.split([c // 4, c // 2, c // 4], -1)
        u = torch.cat([F.pad(left[:, :-g], (0, 0, g, 0)), m, F.pad(r[:, g:], (0, 0, 0, g))], -1)
        v, key = self.in_proj(u).chunk(2, -1)
        return x + self.drop(self.out_proj(v * F.silu(key)))


class PatchIR(nn.Module):
    """Inputs B x 1501 or precomputed B x 125 x 64. No training-only covariates at inference."""

    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(64, 64), nn.GELU(), ShiftBlock(64, 1), ShiftBlock(64, 3), nn.LayerNorm(64)
        )
        self.direct = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(125 * 16, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.compress = nn.Linear(64, 16)
        self.position = nn.Parameter(torch.zeros(125, 64))
        nn.init.normal_(self.position, std=0.1)
        self.context = nn.Linear(256, 64)
        self.query = nn.Parameter(torch.randn(32, 64) * 0.095)
        self.bias = nn.Parameter(torch.randn(32, 125) * 0.1)
        self.values = nn.Linear(64, 32)
        self.local = nn.Sequential(nn.Linear(64, 48), nn.GELU(), nn.Linear(48, 1))
        self.readout = nn.Linear(256, 16)
        self.shortcut = nn.Sequential(nn.Dropout(0.16), nn.Linear(2000, 16))
        self.aux = nn.Linear(256, 30)
        self.ring = nn.Linear(256, 8)
        self.peaks = nn.Linear(256, 3)
        self.norm = nn.LayerNorm(64)

    def from_tokens(self, x):
        u = self.enc(x)
        comp = self.compress(u).flatten(1)
        s = self.direct(comp)
        h = self.norm(u + self.position)
        h = h * (1 + 0.45 * torch.tanh(self.context(s))[:, None])
        weights = (self.query @ h.transpose(1, 2) + self.bias).softmax(-1)
        pooled = weights @ self.values(u)
        # Two distinct evidence pools for each class. No label requires exclusive attention.
        evidence = self.local(pooled.reshape(len(x), 16, 64)).squeeze(-1)
        z = self.readout(s) + 0.18 * self.shortcut(comp)
        z = z + evidence
        return dict(
            logits=z.float(),
            aux=self.aux(s).float(),
            ring=self.ring(s).float(),
            peaks=self.peaks(s).float(),
            h=s.float(),
        )

    def forward(self, x):
        return self.from_tokens(fields(x))["logits"]


def descriptors(x):
    a = x.reshape(len(x), 1, -1).float()
    a = a - a.amin(-1, keepdim=True)
    a = a / a.amax(-1, keepdim=True).clamp_min(1.0e-6)
    d = a - F.avg_pool1d(a, 11, 1, 5, count_include_pad=False)
    triple = torch.cat(
        [
            torch.asinh(20 * a[:, :, 705:826]),
            torch.asinh(70 * d[:, :, 705:826]),
            torch.asinh(-70 * d[:, :, 705:826]),
        ],
        dim=1,
    )
    return F.max_pool1d(triple, 4, 3).flatten(1)


def encode(net, x):
    """Base logits, triple-bond window descriptors and the only shared hidden features."""
    out = net(x, return_diagnostics=True)
    return torch.cat(
        [out["logits"].float(), descriptors(x), out["peak_features"].float() * 0.25], dim=1
    )


class CrossStream(PatchIR):
    def __init__(self):
        super().__init__()
        # Match the initialization stream used before pruning unused projection layers.
        for n, m in ((1568, 192), (192, 128), (192, 256), (192, 16)):
            nn.Linear(n, m)
        self.fine = nn.Sequential(nn.Linear(120 + 64, 48), nn.GELU(), nn.Linear(48, 2))
        nn.init.zeros_(self.fine[-1].weight)
        nn.init.zeros_(self.fine[-1].bias)

    def correction(self, h, local):
        comp = self.compress(h).flatten(1)
        s = self.direct(comp)
        t = self.norm(h + self.position) * (1 + 0.45 * torch.tanh(self.context(s))[:, None])
        att = (self.query @ t.transpose(1, 2) + self.bias).softmax(-1)
        evidence = self.local((att @ self.values(h)).reshape(len(h), 16, 64)).squeeze(-1)
        out = self.readout(s) + 0.18 * self.shortcut(comp) + evidence
        tri = self.fine(local)
        out = torch.cat((out[:, :11], out[:, 11:12] + tri[:, :1], out[:, 12:]), 1)
        return out, s, tri

    def hidden(self, h, feat):
        # Preserve the training RNG sequence of the original fixed-fusion run.
        if self.training:
            F.dropout(h.new_ones(len(h), 192), p=0.15)
        out, s, tri = self.correction(h, feat[:, 16:])
        return feat[:, :16] + 0.46 * out, out, self.aux(s), self.ring(s), self.peaks(s), tri[:, 1]


class Readout(CrossStream):
    def __init__(self):
        super().__init__()
        del self.aux, self.ring, self.peaks

    def forward(self, x, local):
        return self.correction(self.enc(fields(x)), local)[0]


class PhaseBridgeIR(nn.Module):
    def __init__(self, grid=GRID):
        super().__init__()
        self.net = Trunk(grid)
        self.decoder = Readout()

    def forward(self, x):
        v = encode(self.net, x)
        return v[:, :16] + 0.46 * self.decoder(x, v[:, 16:])
