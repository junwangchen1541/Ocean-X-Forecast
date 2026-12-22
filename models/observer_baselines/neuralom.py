"""OISST adapter derived from the official NeuralOM implementation.

The released model depends on a DGL/nvFuser stack tied to PyTorch 2.4 and
CUDA 11.8. This adapter ports its defining physics-guided messages, adaptive
aggregation, multiscale processing, and progressive residual correction to
native PyTorch for the common experiment environment.
"""

from __future__ import annotations

from typing import Any
from math import gcd

import torch
from torch import nn
from torch.nn import functional as F

UPSTREAM_REPOSITORY = "https://github.com/YuanGao-YG/NeuralOM"
UPSTREAM_COMMIT = "ef917de9ee85a63db9526820dc21a0cff2091957"
ADAPTER_VERSION = "native-grid-port-v1"


def _neighbors(padded):
    center = padded[..., 1:-1, :]
    yield torch.roll(center, 1, dims=-1)
    yield torch.roll(center, -1, dims=-1)
    yield padded[..., :-2, :]
    yield padded[..., 2:, :]


class _PhysicsMessageBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.src = nn.Conv2d(channels, channels, 1)
        self.dst = nn.Conv2d(channels, channels, 1)
        self.message = nn.Sequential(
            nn.Conv2d(channels * 3 + 1, channels * 2, 1), nn.SiLU(),
            nn.Conv2d(channels * 2, channels, 1),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1), nn.SiLU(),
            nn.Conv2d(channels, 1, 1), nn.Sigmoid(),
        )
        self.node = nn.Sequential(
            nn.Conv2d(channels * 2, channels * 2, 1), nn.SiLU(),
            nn.Conv2d(channels * 2, channels, 1),
        )
        self.norm = nn.GroupNorm(gcd(8, channels), channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dst = self.dst(x)
        # Project once before shifting. Pad first so polar rows retain the bias.
        projected = self.src(F.pad(x, (0, 0, 1, 1)))
        src_norm = torch.linalg.vector_norm(projected, dim=1, keepdim=True).clamp_min(1e-6)
        dst_norm = torch.linalg.vector_norm(dst, dim=1, keepdim=True).clamp_min(1e-6)
        # Place the four directions along height for a single pointwise convolution.
        src = torch.stack(tuple(_neighbors(projected)), dim=2)
        product = src * dst.unsqueeze(2)
        norms = torch.stack(tuple(_neighbors(src_norm)), dim=2) * dst_norm.unsqueeze(2)
        cosine = product.sum(dim=1, keepdim=True) / norms
        # Fold W_diff (src-dst) + W_src src into two shared projections.
        first, activation, last = self.message
        c = x.shape[1]
        diff, prod, cos, source = first.weight.split([c, c, 1, c], dim=1)
        common = F.conv2d(dst, -diff, first.bias)
        features = torch.cat((src, product, cosine), dim=1).flatten(2, 3)
        kernel = torch.cat((source + diff, prod, cos), dim=1)
        terms = F.conv2d(features, kernel).unflatten(2, (4, x.shape[2]))
        message_sum = activation(terms + common.unsqueeze(2)).sum(2)
        # A linear readout commutes with the four-direction sum.
        message_sum = F.conv2d(message_sum, last.weight, last.bias * 4)
        left, right = self.gate[0].weight.chunk(2, 1)
        hidden = F.conv2d(message_sum, left + .25 * right, self.gate[0].bias)
        gamma = self.gate[2](self.gate[1](hidden)).sigmoid()
        aggregate = message_sum * (.25 + .75 * gamma)
        update = self.node(torch.cat((x, aggregate), dim=1))
        return x + self.norm(update)


class _MultiScaleProcessor(nn.Module):
    def __init__(self, channels: int, layers: int = 3) -> None:
        super().__init__()
        self.fine = nn.ModuleList([_PhysicsMessageBlock(channels) for _ in range(layers)])
        self.coarse = nn.ModuleList([_PhysicsMessageBlock(channels) for _ in range(max(1, layers - 1))])
        self.fuse = nn.Conv2d(channels * 2, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fine = x
        for block in self.fine:
            fine = block(fine)
        coarse = F.avg_pool2d(x, 2, 2, ceil_mode=True)
        for block in self.coarse:
            coarse = block(coarse)
        coarse = F.interpolate(coarse, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return fine + self.fuse(torch.cat((fine, coarse), dim=1))


class _NeuralOMStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, width: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(in_channels, width, 1), nn.SiLU())
        self.processor = _MultiScaleProcessor(width)
        self.decoder = nn.Sequential(
            nn.Conv2d(width, width, 1), nn.SiLU(), nn.Conv2d(width, out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.processor(self.encoder(x)))


class OfficialNeuralOMAdapter(nn.Module):
    def __init__(self, in_channels: int, horizon: int, history: int, width: int = 24, layers: int = 4):
        super().__init__()
        self.horizon = int(horizon)
        self.history = int(history)
        stacked_channels = int(in_channels) * self.history
        self.base = _NeuralOMStage(stacked_channels, self.horizon, width)
        self.residual = _NeuralOMStage(self.horizon, self.horizon, width)
        self.correction_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError("NeuralOM adapter expects [B,T,C,H,W]")
        b, t, c, h, w = x.shape
        if t != self.history:
            raise ValueError(f"NeuralOM expected history={self.history}, got {t}")
        field = x.reshape(b, t * c, h, w).contiguous(memory_format=torch.channels_last)
        base = self.base(field)
        correction = self.residual(base)
        return torch.sigmoid(base + torch.tanh(self.correction_scale) * correction)


def build_model(*, in_channels: int, horizon: int, task: str, config: Any, history: int, spatial_shape: tuple[int, int]) -> nn.Module:
    del task, spatial_shape
    width = max(16, min(32, int(getattr(config, "latent_dim", 96)) // 3))
    return OfficialNeuralOMAdapter(
        in_channels=int(in_channels), horizon=int(horizon), history=int(history), width=width,
    )
