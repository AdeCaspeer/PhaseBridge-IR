"""Fixed geometric channels and spectral augmentation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

GRID_POINTS: int = 1501
GRID_LIMITS = {1501: (700, 3700)}
GEO_CHANNELS: tuple[str, ...] = (
    "SG2",
    "MG9",
    "MG21",
    "MG45",
    "TH9",
    "TH21",
    "TH45",
    "DoG1-2",
    "DoG2-4",
    "DoG4-8",
)


def check_wavenumber_grid(grid) -> None:
    """Validate the coordinates, including orientation and exact endpoint spacing."""
    if grid is None:
        return
    actual = torch.as_tensor(grid).detach().to(device="cpu", dtype=torch.float64)
    limits = GRID_LIMITS.get(actual.numel())
    if limits is None or not torch.equal(
        actual, torch.arange(limits[0], limits[1] + 1, 2, dtype=torch.float64)
    ):
        raise ValueError("Expected ascending 700:2:3700 cm^-1")


def grid_points(grid) -> int:
    """Keep the 1,501-point default for model construction."""
    check_wavenumber_grid(grid)
    return GRID_POINTS if grid is None else len(grid)


def half_sample_reflect(x: Tensor, pad: int) -> Tensor:
    """Half-sample reflection matching ``scipy.ndimage`` ``mode='reflect'``."""
    return torch.cat((x[..., :pad].flip(-1), x, x[..., -pad:].flip(-1)), dim=-1)


def _gaussian_kernel(sigma: int) -> Tensor:
    t = torch.arange(-4 * sigma, 4 * sigma + 1, dtype=torch.float64)
    g = torch.exp(-0.5 * (t / sigma).square())
    return (g / g.sum()).float()


def _z_standardize(x: Tensor) -> Tensor:
    centered = x - x.mean(-1, keepdim=True)
    return centered / (centered.square().mean(-1, keepdim=True) + 1e-8).sqrt()


class GeoSqrtTransform(nn.Module):
    """Ten fixed geometric channels with local RMS and square-root compression."""

    def __init__(self):
        super().__init__()
        t = torch.arange(-5, 6, dtype=torch.float64)
        v = torch.stack([t**i for i in range(4)], dim=1)
        self.register_buffer(
            "sg2",
            (2 * torch.linalg.pinv(v)[2]).float().view(1, 1, 11),
            persistent=False,
        )
        dogs = [F.pad(_gaussian_kernel(s), (32 - 4 * s, 32 - 4 * s)) for s in (1, 2, 4, 8)]
        self.register_buffer("smooth", torch.stack(dogs).unsqueeze(1), persistent=False)
        self.register_buffer("rms", _gaussian_kernel(6).view(1, 1, -1), persistent=False)

    def rms_bands(self, x: Tensor) -> Tensor:
        """Compute ten unsubsampled RMS bands on the input grid."""
        if x.ndim != 3 or x.shape[1] != 1 or x.size(-1) not in GRID_LIMITS:
            raise ValueError("Expected [B, 1, L] on a supported grid")
        n = x.size(-1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            sg = F.conv1d(F.pad(x, (5, 5), mode="reflect"), self.sg2)
            gradients, top_hats = [], []
            for w in (9, 21, 45):
                padded = half_sample_reflect(x, w // 2)
                hi = F.max_pool1d(padded, w, stride=1)
                lo = -F.max_pool1d(-padded, w, stride=1)
                opened = F.max_pool1d(half_sample_reflect(lo, w // 2), w, stride=1)
                gradients.append(hi - lo)
                top_hats.append((x - opened).clamp_min(0))
            blurred = F.conv1d(half_sample_reflect(x, 32), self.smooth)
            dogs = blurred[:, :-1] - blurred[:, 1:]
            bands = torch.cat([sg, *gradients, *top_hats, dogs], 1)
            ms = F.conv1d(half_sample_reflect(bands.square().reshape(-1, 1, n), 24), self.rms)
            return (ms.clamp_min(0) + 1e-12).sqrt().reshape(-1, 10, n)

    def forward(self, x: Tensor) -> Tensor:
        """Transform min-max scaled absorbance [B, 1, L] -> [B, 10, L]."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            return _z_standardize((self.rms_bands(x) + 1e-8).sqrt())


@torch.no_grad()
def warp_and_broaden(x: Tensor, generator: torch.Generator) -> Tensor:
    """Apply smooth local wavenumber warping and Gaussian peak broadening."""
    if x.ndim != 3 or x.shape[1] != 1 or x.shape[-1] not in GRID_LIMITS:
        raise ValueError("Expected Bx1xL on a supported grid")
    x = x.float()
    b, _, n = x.shape

    def u(w: int = 1) -> Tensor:
        return torch.rand((b, 1, w), device=x.device, generator=generator)

    z = u(12) * 2.0 - 1.0
    amp = (3.0 + 11.0 * u()) / 2.0
    sh = z / z.abs().amax(-1, keepdim=True).clamp_min(1e-6) * amp
    pos = torch.arange(n, device=x.device).float() + F.interpolate(
        sh, n, mode="linear", align_corners=True
    )
    pos = pos.clamp(0, n - 1)
    left = pos.long()
    w = pos - left
    warped = torch.lerp(x.gather(-1, left), x.gather(-1, (left + 1).clamp_max(n - 1)), w)
    x = torch.where(u() < 0.8, warped, x)

    s = (0.8 + 3.7 * u()) / 2.0
    t = torch.arange(-9, 10, device=x.device).float()
    ker = (-0.5 * (t / s).square()).softmax(-1)
    smooth = F.conv1d(F.pad(x.transpose(0, 1), (9, 9), mode="reflect"), ker, groups=b).transpose(
        0, 1
    )
    return torch.where(u() < 0.75, smooth, x)
