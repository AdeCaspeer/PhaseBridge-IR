"""Full-spectrum encoder, scale-specific filters and regional classifiers."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .geometry import GeoSqrtTransform, grid_points, warp_and_broaden


def _conv_stem(k1: int, k2: int, k3: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(1, 32, k1, padding=k1 // 2),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.MaxPool1d(2),
        nn.Conv1d(32, 64, k2, padding=k2 // 2),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.MaxPool1d(2),
        nn.Conv1d(64, 64, k3, padding=k3 // 2),
        nn.BatchNorm1d(64),
        nn.ReLU(),
    )


class GeoDH(nn.Module):
    """Full-spectrum dual-head encoder with a gated geometric residual."""

    def __init__(self, num_classes=16, *, grid=None, gate_init=0.1):
        super().__init__()
        self.signal_size = grid_points(grid)

        # Preserve exact registration & RNG initialization order through classifier
        self.medium_conv = _conv_stem(71, 61, 25)
        self.local_conv = _conv_stem(25, 17, 11)
        self.q_proj = nn.Conv1d(64, 64, 1)
        self.k_proj = nn.Conv1d(64, 64, 1)
        self.v_proj = nn.Conv1d(64, 64, 1)
        self.scale = math.sqrt(64)
        self.fuse_conv = nn.Sequential(nn.Conv1d(128, 64, 1), nn.BatchNorm1d(64), nn.ReLU())
        self.refine_conv = nn.Sequential(
            nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.GELU()
        )
        self.dropout = nn.Dropout(0.1)
        self.penultimate = nn.Sequential(
            nn.Linear(4096, 512),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        self.classifier = nn.Linear(256, num_classes)

        self.geometry = GeoSqrtTransform()
        self.residual = nn.Sequential(
            nn.Conv1d(10, 16, 13, padding=6, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 9, padding=4, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 1, bias=False),
        )
        self.beta = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, signal: Tensor):
        if signal.ndim == 2:
            signal = signal.unsqueeze(1)
        if (
            signal.ndim != 3
            or signal.shape[1:] != (1, self.signal_size)
            or not signal.is_floating_point()
        ):
            raise ValueError(
                f"Expected floating (B, {self.signal_size}) or (B, 1, {self.signal_size}) absorbance"
            )

        x = signal.float()
        low = x.amin(-1, keepdim=True)
        x = (x - low) / (x.amax(-1, keepdim=True) - low).clamp_min(1e-8)

        medium = F.adaptive_avg_pool1d(self.medium_conv(x), self.signal_size // 4)
        local = F.adaptive_avg_pool1d(self.local_conv(x), self.signal_size // 4)
        q = self.q_proj(medium).transpose(1, 2).float()
        k = self.k_proj(local).float()
        v = self.v_proj(local).transpose(1, 2).float()
        a = (torch.bmm(q, k) / self.scale).softmax(-1)
        attended = torch.bmm(a, v).transpose(1, 2).to(dtype=medium.dtype)
        raw = self.refine_conv(self.fuse_conv(torch.cat((medium, self.dropout(attended)), 1)))

        geom = self.geometry(x)
        fused = raw + self.beta * self.residual(geom)
        h = self.penultimate(F.adaptive_max_pool1d(fused, 64).flatten(1))
        return h, geom


FINE_IDX: tuple[int, ...] = (0, 1, 4, 7)  # SG2, MG9, TH9, DoG1-2
MED_IDX: tuple[int, ...] = (2, 5, 8)  # MG21, TH21, DoG2-4
BROAD_IDX: tuple[int, ...] = (3, 6, 9)  # MG45, TH45, DoG4-8

DPOOL_K, DPOOL_S, DPOOL_P = 11, 6, 5


def direct_max_pool(x: Tensor) -> Tensor:
    return F.max_pool1d(x, kernel_size=DPOOL_K, stride=DPOOL_S, padding=DPOOL_P).transpose(1, 2)


def _gn(ch: int) -> nn.GroupNorm:
    for g in (8, 6, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


def _pure_gn_cnn(in_ch: int, dim: int, k1: int, k2: int, k3: int) -> nn.Sequential:
    mid = dim // 2
    return nn.Sequential(
        nn.Conv1d(in_ch, mid, k1, padding=k1 // 2, bias=False),
        _gn(mid),
        nn.GELU(),
        nn.MaxPool1d(2),
        nn.Conv1d(mid, dim, k2, padding=k2 // 2, bias=False),
        _gn(dim),
        nn.GELU(),
        nn.MaxPool1d(2),
        nn.Conv1d(dim, dim, k3, padding=k3 // 2, bias=False),
        _gn(dim),
        nn.GELU(),
    )


class BandContextIR(nn.Module):
    """Keep local shape information separately addressable until after global conditioning.

    Each location and scale preserves a direct connection to the only classifier.
    Coupling controls the local channels using the global spectrum and adjusts
    the global vector using the local bands. Zero coupling is an ablation.
    """

    def __init__(self, num_classes=16, *, grid=None, coupling=True, augment=False):
        super().__init__()
        self.coupling, self.augment = coupling, augment
        self.backbone = GeoDH(num_classes, grid=grid)
        self.backbone.classifier = nn.Identity()
        self.channels = (FINE_IDX, MED_IDX, BROAD_IDX)
        self.banks = nn.ModuleList(
            [
                _pure_gn_cnn(4, 48, 11, 9, 5),
                _pure_gn_cnn(3, 48, 19, 13, 9),
                _pure_gn_cnn(3, 48, 31, 21, 13),
            ]
        )
        self.norm = nn.ModuleList([nn.LayerNorm(48) for _ in self.banks])
        self.global_to_local = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 144))
        self.local_to_global = nn.Sequential(nn.LayerNorm(144), nn.Linear(144, 256))
        self.loc_drop = nn.Dropout(0.2)
        n = (self.backbone.signal_size // 4 - 1) // 6 + 1
        self.classifier = nn.Linear(n * 144 + 256, num_classes)
        nn.init.normal_(self.classifier.weight, std=0.003)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, signal: Tensor, *, return_diagnostics=False):
        if self.training and self.augment:
            signal = warp_and_broaden(signal.reshape(len(signal), 1, -1), None)
        h, shape = self.backbone(signal)
        z = torch.cat(
            [
                norm(direct_max_pool(bank(shape[:, idx, :])))
                for norm, bank, idx in zip(self.norm, self.banks, self.channels)
            ],
            dim=-1,
        )
        gl = self.global_to_local(h).tanh()
        lg = self.local_to_global(z.amax(1)).tanh()
        if self.coupling:
            z = z * (1 + 0.5 * gl.unsqueeze(1))
            h = h * (1 + 0.5 * lg)
        features = torch.cat((self.loc_drop(z.flatten(1)) * 0.5, h), dim=1)
        out = {
            "logits": self.classifier(features),
            "embedding": F.normalize(h, dim=-1),
            "aux_logits": None,
        }
        if return_diagnostics:
            out["modulation"] = gl.view(len(z), 3, 48).abs().mean(-1)
        return out


class _PeakWindow(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(3, 24, 9, padding=4),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv1d(24, 32, 7, padding=3),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 32, 7, padding=3),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.AdaptiveMaxPool1d(10),
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(320, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def features(self, x: Tensor) -> Tensor:
        # 2110–2350 with flanking context, including both endpoints.
        a = x[:, :, 705:826]
        high = a - F.avg_pool1d(a, 21, stride=1, padding=10, count_include_pad=False)
        h = high / (0.0025 + high.square().mean(-1, keepdim=True).sqrt())
        z = (a - a.mean(-1, keepdim=True)) / (0.003 + a.std(-1, keepdim=True))
        return self.encoder[:-1](torch.cat((z, h, (30 * high).asinh()), dim=1))

    def forward(self, x):
        return self.encoder[-1](self.features(x))


class Trunk(BandContextIR):
    """One shared encoder, a local nitrile window and eight joint ring states.

    A caller chooses one phase-trained state_dict. Neither the true aromatic
    status nor the number of positive labels is an inference input.
    """

    def __init__(self, grid=None):
        super().__init__(16, grid=grid, augment=False)
        if self.backbone.signal_size != 1501:
            raise ValueError("Trunk requires the ascending 700:2:3700 grid")
        self.fp = nn.Sequential(
            nn.Conv1d(3, 32, 9, padding=4, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv1d(32, 32, 7, padding=3, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 48, 7, padding=3, bias=False),
            nn.GroupNorm(6, 48),
            nn.GELU(),
            nn.AdaptiveMaxPool1d(28),
            nn.Flatten(),
            nn.Dropout(0.20),
            nn.Linear(48 * 28, 160),
            nn.GELU(),
        )
        self.interaction = nn.Sequential(
            nn.Linear(416, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 8)
        )
        self.register_buffer("bits", ((torch.arange(8)[:, None] >> torch.arange(3)) & 1).float())
        self.peak = _PeakWindow()
        self.peak_gate = nn.Linear(256, 1)
        self.cardinality = nn.Sequential(nn.Linear(416, 64), nn.GELU(), nn.Linear(64, 4))
        for layer in [self.interaction[-1], self.peak_gate, self.cardinality[-1]]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("counts", self.bits.sum(1).long())
        self.register_buffer("subsets", self.bits.bool().T.contiguous())

    def forward(self, signal: Tensor, *, return_diagnostics: bool = False) -> dict:
        out = super().forward(signal)
        x = signal.reshape(len(signal), 1, -1).float()
        x = x - x.amin(-1, keepdim=True)
        x = x / x.amax(-1, keepdim=True).clamp_min(1e-8)
        h = 8 * out["embedding"]
        base = out["logits"]
        peak_features = self.peak.features(x)
        peak = self.peak.encoder[-1](peak_features)
        gate = 0.15 + 0.70 * self.peak_gate(h).sigmoid()
        cn = 1.35 * ((1 - gate) * base[:, 11:12] + gate * peak)

        # 700–1100 fingerprint shape, first difference and local background.
        a = x[..., :201]
        a = (a - a.mean(-1, keepdim=True)) / a.std(-1, keepdim=True).clamp_min(1e-4)
        local = a - F.avg_pool1d(a, 17, stride=1, padding=8, count_include_pad=False)
        grad = F.pad(a[:, :, 2:] - a[:, :, :-2], (1, 1))
        cue = self.fp(torch.cat((a, local, grad), dim=1))
        inp = torch.cat([cue, h], 1)
        count = self.cardinality(inp)
        joint = (
            base[:, 13:] @ self.bits.T + self.interaction(inp) + count.index_select(1, self.counts)
        )
        energy = joint[:, None, :]
        marginal = energy.masked_fill(~self.subsets[None], -torch.inf).logsumexp(
            2
        ) - energy.masked_fill(self.subsets[None], -torch.inf).logsumexp(2)
        out["logits"] = torch.cat([base[:, :11], cn, base[:, 12:13], marginal], 1)
        if self.training or return_diagnostics:
            out.update(
                joint=joint, count=count, gate=gate, local_cn=peak, peak_features=peak_features
            )
        return out

    @torch.no_grad()
    def load_gas(self, base: dict, peak: dict, reset_rows=()):
        """Warm start from a gas-only trunk and local window. Keep all output biases."""
        rows = list(reset_rows)
        if not set(rows) <= set(range(16)):
            raise ValueError("Expected classifier row indices from 0 through 15")
        fresh = self.classifier.weight[rows].clone()
        info = self.load_state_dict(base, strict=False)
        additions = (
            "peak.",
            "fp.",
            "interaction.",
            "bits",
            "peak_gate.",
            "counts",
            "subsets",
            "cardinality.",
        )
        if info.unexpected_keys or any(not k.startswith(additions) for k in info.missing_keys):
            raise ValueError("Incompatible gas trunk checkpoint")
        self.peak.load_state_dict(peak, strict=True)
        if rows:
            self.classifier.weight[rows] = fresh
