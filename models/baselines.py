"""DualHead, DualHead-P64, ResNet-50, IRCNN, Fcg-Former and LEC-former."""

from __future__ import annotations

import math

import torch
from data import GRID
from torch import Tensor, nn
from torch.nn import functional as F


def _dh_conv_path(k1: int, k2: int, k3: int, embed_dim: int = 64) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(1, 32, k1, padding=k1 // 2),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.MaxPool1d(2),
        nn.Conv1d(32, 64, k2, padding=k2 // 2),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.MaxPool1d(2),
        nn.Conv1d(64, embed_dim, k3, padding=k3 // 2),
        nn.BatchNorm1d(embed_dim),
        nn.ReLU(),
    )


class KongFullDH(nn.Module):
    """DualHead with an unpooled readout. Defaults to the 1,501-point grid."""

    def __init__(self, num_classes: int = 16, input_length: int = 1501):
        super().__init__()
        if input_length < 4:
            raise ValueError("Two pooling stages require at least four input points")
        self.input_length = int(input_length)
        self.medium_conv = _dh_conv_path(71, 61, 25)
        self.local_conv = _dh_conv_path(25, 17, 11)
        self.q_proj = nn.Conv1d(64, 64, 1)
        self.k_proj = nn.Conv1d(64, 64, 1)
        self.v_proj = nn.Conv1d(64, 64, 1)
        self.scale = math.sqrt(64)
        self.fuse_conv = nn.Sequential(nn.Conv1d(128, 64, 1), nn.BatchNorm1d(64), nn.ReLU())
        self.refine_conv = nn.Sequential(
            nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.GELU()
        )
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Sequential(
            nn.Linear(64 * (self.input_length // 4), 1024),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, num_classes),
        )

    def forward(self, signal: Tensor) -> dict:
        if signal.ndim not in (2, 3) or signal.shape[-1] != self.input_length:
            raise ValueError(f"Expected {self.input_length} spectral points per example")
        if signal.ndim == 2:
            signal = signal.unsqueeze(1)
        x = signal.float()
        low = x.amin(-1, keepdim=True)
        x = (x - low) / (x.amax(-1, keepdim=True) - low).clamp_min(1e-8)
        m = self.medium_conv(x)
        local = self.local_conv(x)
        q = self.q_proj(m).transpose(1, 2)
        k = self.k_proj(local)
        v = self.v_proj(local).transpose(1, 2)
        a = (torch.bmm(q, k) / self.scale).softmax(-1)
        att = torch.bmm(a, v).transpose(1, 2)
        h = self.refine_conv(self.fuse_conv(torch.cat((m, self.dropout(att)), dim=1)))
        return {"logits": self.head(h.flatten(1))}


def minmax_norm_1d(signal: Tensor, eps: float = 1e-8) -> Tensor:
    """Ensure shape [B, 1, L] float32 and per-spectrum [0, 1] min-max scaling."""
    if signal.ndim == 2:
        signal = signal.unsqueeze(1)
    elif signal.ndim != 3 or signal.shape[1] != 1:
        raise ValueError(f"Expected [B, L] or [B, 1, L], got {tuple(signal.shape)}")
    x = signal.float()
    low = x.amin(dim=-1, keepdim=True)
    span = (x.amax(dim=-1, keepdim=True) - low).clamp_min(eps)
    return (x - low) / span


# ---------------------------------------------------------------------------
# 1 & 2. Kong (2026) Dual-Head CNN (Full & Segment-Max-Pooled P=64)
# ---------------------------------------------------------------------------
class DualHeadP64(nn.Module):
    """Kong (2026) SI §S15 segment-max-pooled DualHead with P=64."""

    def __init__(
        self,
        num_classes: int = 16,
        signal_size: int = 1501,
        embed_dim: int = 64,
        segment_pool_p: int = 64,
    ) -> None:
        super().__init__()
        self.signal_size = int(signal_size)
        self.num_classes = int(num_classes)
        self.segment_pool_p = int(segment_pool_p)

        self.medium_conv = _dh_conv_path(71, 61, 25, embed_dim=embed_dim)
        self.local_conv = _dh_conv_path(25, 17, 11, embed_dim=embed_dim)
        self.q_proj = nn.Conv1d(embed_dim, embed_dim, 1)
        self.k_proj = nn.Conv1d(embed_dim, embed_dim, 1)
        self.v_proj = nn.Conv1d(embed_dim, embed_dim, 1)
        self.scale = math.sqrt(embed_dim)
        self.fuse_conv = nn.Sequential(
            nn.Conv1d(embed_dim * 2, embed_dim, 1),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
        )
        self.refine_conv = nn.Sequential(
            nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
        )
        self.dropout = nn.Dropout(0.1)
        flat_dim = embed_dim * self.segment_pool_p
        self.penultimate = nn.Sequential(
            nn.Linear(flat_dim, 512),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        self.classifier = nn.Linear(256, self.num_classes)

    def forward(self, signal: Tensor) -> dict[str, Tensor]:
        x = minmax_norm_1d(signal)
        m = self.medium_conv(x)
        local = self.local_conv(x)
        q = self.q_proj(m).transpose(1, 2)
        k = self.k_proj(local)
        v = self.v_proj(local).transpose(1, 2)
        attn = (torch.bmm(q, k) / self.scale).softmax(dim=-1)
        att = torch.bmm(attn, v).transpose(1, 2)
        h = self.refine_conv(self.fuse_conv(torch.cat((m, self.dropout(att)), dim=1)))
        h = F.adaptive_max_pool1d(h, self.segment_pool_p)
        logits = self.classifier(self.penultimate(h.flatten(1)))
        return {"logits": logits}


# ---------------------------------------------------------------------------
# 3. Kong (2026) SI §S4 / Table S2 ResNet-50 1D Base 64 (15.99M params)
# ---------------------------------------------------------------------------
class _Bottleneck1D(nn.Module):
    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
    ) -> None:
        super().__init__()
        outplanes = planes * self.expansion
        self.conv1 = nn.Conv1d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = nn.Conv1d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.conv3 = nn.Conv1d(planes, outplanes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(outplanes)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out


class ResNet50Base64_1D(nn.Module):
    """Kong (2026) SI §S4 ResNet-50 1D Base64 (3-4-6-3 bottleneck, GAP, dropout, linear head; 15.99M params)."""

    def __init__(
        self,
        num_classes: int = 16,
        signal_size: int = 1501,
        base_width: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.signal_size = int(signal_size)
        self.num_classes = int(num_classes)
        self.inplanes = int(base_width)

        self.stem = nn.Sequential(
            nn.Conv1d(1, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(self.inplanes),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(base_width, 3, stride=1)
        self.layer2 = self._make_layer(base_width * 2, 4, stride=2)
        self.layer3 = self._make_layer(base_width * 4, 6, stride=2)
        self.layer4 = self._make_layer(base_width * 8, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(base_width * 8 * _Bottleneck1D.expansion, self.num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        outplanes = planes * _Bottleneck1D.expansion
        downsample = None
        if stride != 1 or self.inplanes != outplanes:
            downsample = nn.Sequential(
                nn.Conv1d(self.inplanes, outplanes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(outplanes),
            )
        layers = [_Bottleneck1D(self.inplanes, planes, stride=stride, downsample=downsample)]
        self.inplanes = outplanes
        for _ in range(1, blocks):
            layers.append(_Bottleneck1D(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, signal: Tensor) -> dict[str, Tensor]:
        x = minmax_norm_1d(signal)
        x = self.stem(x)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = self.avgpool(x).flatten(1)
        logits = self.fc(self.dropout(x))
        return {"logits": logits}


# ---------------------------------------------------------------------------
# 4. Jung et al. (Chem. Sci. 2023) IRCNN (exact geospectra/external_baselines.py spec)
# ---------------------------------------------------------------------------
class IRCNNBaseline(nn.Module):
    """Jung et al. (Chem. Sci. 2023) 2-conv + 3-dense 1D CNN adapted to signal_size=1501, C=16."""

    def __init__(
        self,
        num_classes: int = 16,
        signal_size: int = 1501,
        hidden1: int = 4959,
        hidden2: int = 2785,
        dropout: float = 0.486,
    ) -> None:
        super().__init__()
        self.signal_size = int(signal_size)
        self.num_classes = int(num_classes)
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 31, kernel_size=11, stride=1, padding=5),
            nn.BatchNorm1d(31),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(31, 62, kernel_size=11, stride=1, padding=5),
            nn.BatchNorm1d(62),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        flat_dim = 62 * (self.signal_size // 4)
        self.fc1 = nn.Sequential(
            nn.Linear(flat_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden2, self.num_classes)

    def forward(self, signal: Tensor) -> dict[str, Tensor]:
        x = minmax_norm_1d(signal)
        feat = self.conv2(self.conv1(x))
        h = self.fc2(self.fc1(feat.flatten(1)))
        return {"logits": self.head(h)}


# ---------------------------------------------------------------------------
# 5. Doan et al. (Anal. Chem. 2024) Fcg-Former (paper-validated architecture)
# ---------------------------------------------------------------------------
class _FcgMultiHeadAttention(nn.Module):
    """Exact per-head projection MultiHeadAttention from Doan et al.'s released Fcg-Former."""

    def __init__(self, embed_dim: int = 768, n_heads: int = 4) -> None:
        super().__init__()
        if embed_dim % n_heads != 0:
            raise ValueError("embed_dim must be divisible by n_heads")
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.query_matrix = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.key_matrix = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.value_matrix = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.out = nn.Linear(embed_dim, embed_dim)

    def forward(self, key: Tensor, query: Tensor, value: Tensor) -> Tensor:
        bsz, key_len, _ = key.shape
        query_len = query.shape[1]
        key = self.key_matrix(key.view(bsz, key_len, self.n_heads, self.head_dim)).transpose(1, 2)
        query = self.query_matrix(
            query.view(bsz, query_len, self.n_heads, self.head_dim)
        ).transpose(1, 2)
        value = self.value_matrix(value.view(bsz, key_len, self.n_heads, self.head_dim)).transpose(
            1, 2
        )
        scores = F.softmax(
            torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.head_dim), dim=-1
        )
        out = (
            torch.matmul(scores, value)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, query_len, self.embed_dim)
        )
        return self.out(out)


class _FcgTransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int = 768,
        expansion_factor: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
        ffn_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attention = _FcgMultiHeadAttention(embed_dim, n_heads)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, expansion_factor * embed_dim),
            nn.GELU(),
            nn.Dropout(ffn_dropout),
            nn.Linear(expansion_factor * embed_dim, embed_dim),
        )
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = self.dropout1(self.norm1(self.attention(x, x, x) + x))
        x = self.dropout2(self.norm2(self.feed_forward(x) + x))
        return x


class FcgFormerPaper(nn.Module):
    """Doan et al. (Anal. Chem. 2024) Fcg-Former adapted to 1,501 points (replicate pad -> 1504 = 94x16)."""

    def __init__(
        self,
        num_classes: int = 16,
        signal_size: int = 1501,
        patch_size: int = 16,
        embed_dim: int = 768,
        num_layers: int = 2,
        expansion_factor: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
        block_dropout: float = 0.1,
        ffn_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.signal_size = int(signal_size)
        self.num_classes = int(num_classes)
        self.patch_size = int(patch_size)
        self.num_patches = math.ceil(self.signal_size / self.patch_size)
        self.padded_len = self.num_patches * self.patch_size

        self.patch_proj = nn.Conv1d(1, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(self._sinusoidal_embedding(1 + self.num_patches, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            _FcgTransformerBlock(
                embed_dim=embed_dim,
                expansion_factor=expansion_factor,
                n_heads=n_heads,
                dropout=block_dropout,
                ffn_dropout=ffn_dropout,
            )
            for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Linear(embed_dim, self.num_classes)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @staticmethod
    def _sinusoidal_embedding(num_positions: int, embed_dim: int) -> Tensor:
        position = torch.arange(num_positions, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / embed_dim)
        )
        emb = torch.zeros(num_positions, embed_dim)
        emb[:, 0::2] = torch.sin(position * div_term)
        emb[:, 1::2] = torch.cos(position * div_term[: embed_dim // 2])
        return emb.unsqueeze(0)

    def forward(self, signal: Tensor) -> dict[str, Tensor]:
        x = minmax_norm_1d(signal)
        pad_needed = self.padded_len - x.shape[-1]
        if pad_needed > 0:
            x = F.pad(x, (0, pad_needed), mode="replicate")
        tokens = self.patch_proj(x).transpose(1, 2)
        cls_tok = self.cls_token.expand(x.shape[0], -1, -1)
        out = self.pos_drop(torch.cat((cls_tok, tokens), dim=1) + self.pos_embed)
        for layer in self.layers:
            out = layer(out)
        logits = self.head(self.norm(out)[:, 0])
        return {"logits": logits}


# ---------------------------------------------------------------------------
# 6. Xie et al. (Anal. Methods 2025) LEC-Former (Section 2.4)
# ---------------------------------------------------------------------------
class _LECResidualBlock(nn.Module):
    def __init__(self, channels: int = 512, kernel_size: int = 9, dropout: float = 0.2) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=channels,
            bias=False,
        )
        self.norm = nn.BatchNorm1d(channels)
        self.activation = nn.GELU()
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.dropout(self.pointwise(self.activation(self.norm(self.depthwise(x)))))


class LECFormerPaper(nn.Module):
    """Xie et al. (Anal. Methods 2025) LEC-Former adapted to 1,501 points (replicate pad -> 1504 = 94x16)."""

    def __init__(
        self,
        num_classes: int = 16,
        signal_size: int = 1501,
        patch_size: int = 16,
        embed_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        feedforward_dim: int = 1024,
        transformer_dropout: float = 0.1,
        lec_depth: int = 4,
        lec_kernel_size: int = 9,
        lec_dropout: float = 0.2,
        cross_attention_dropout: float = 0.1,
        lstm_hidden_size: int = 256,
        lstm_num_layers: int = 1,
        recurrent_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.signal_size = int(signal_size)
        self.num_classes = int(num_classes)
        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)
        self.num_patches = math.ceil(self.signal_size / self.patch_size)
        self.padded_len = self.num_patches * self.patch_size

        self.patch_projection = nn.Conv1d(
            1, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.class_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.position_embedding = nn.Parameter(torch.zeros(1, self.num_patches + 1, self.embed_dim))
        self.input_dropout = nn.Dropout(transformer_dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=transformer_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(self.embed_dim),
            enable_nested_tensor=False,
        )
        self.lec = nn.Sequential(
            *(
                _LECResidualBlock(self.embed_dim, kernel_size=lec_kernel_size, dropout=lec_dropout)
                for _ in range(lec_depth)
            )
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=num_heads,
            dropout=cross_attention_dropout,
            batch_first=True,
        )
        self.cross_attention_dropout = nn.Dropout(cross_attention_dropout)
        self.fusion_norm = nn.LayerNorm(self.embed_dim)

        self.bilstm = nn.LSTM(
            input_size=self.embed_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=recurrent_dropout if lstm_num_layers > 1 else 0.0,
        )
        self.recurrent_dropout = nn.Dropout(recurrent_dropout)
        self.classifier = nn.Linear(self.embed_dim, self.num_classes)
        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        nn.init.trunc_normal_(self.class_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, signal: Tensor) -> dict[str, Tensor]:
        x = minmax_norm_1d(signal)
        pad_needed = self.padded_len - x.shape[-1]
        if pad_needed > 0:
            x = F.pad(x, (0, pad_needed), mode="replicate")
        patch_tokens = self.patch_projection(x).transpose(1, 2)
        cls_tok = self.class_token.expand(x.shape[0], -1, -1)
        global_tokens = self.input_dropout(
            torch.cat((cls_tok, patch_tokens), dim=1) + self.position_embedding
        )
        global_features = self.transformer(global_tokens)
        local_features = self.lec(patch_tokens.transpose(1, 2)).transpose(1, 2)
        attended, _ = self.cross_attention(
            query=global_features,
            key=local_features,
            value=local_features,
            need_weights=False,
        )
        fused = self.fusion_norm(global_features + self.cross_attention_dropout(attended))
        fused, _ = self.bilstm(fused)
        fused = self.recurrent_dropout(fused)
        logits = self.classifier(fused[:, 0])
        return {"logits": logits}


def build_model(name: str) -> torch.nn.Module:
    if name in ("DualHead", "DualHead_GasZeroShot", "DualHead_TargetOnly"):
        return KongFullDH(16, len(GRID))
    if name == "DualHead_P64":
        return DualHeadP64(num_classes=16, signal_size=len(GRID))
    if name == "ResNet1D":
        return ResNet50Base64_1D(num_classes=16, signal_size=len(GRID))
    if name == "IRCNN":
        return IRCNNBaseline(num_classes=16, signal_size=len(GRID))
    if name == "FcgFormer":
        return FcgFormerPaper(num_classes=16, signal_size=len(GRID))
    if name == "LECFormer":
        return LECFormerPaper(num_classes=16, signal_size=len(GRID))
    raise ValueError(f"Unknown model name: {name}")
