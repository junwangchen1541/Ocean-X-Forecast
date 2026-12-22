"""Memory-bounded true 3-D U-Net adapter for 28-to-30 field forecasting."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

UPSTREAM_REPOSITORY = "task-specific implementation"
UPSTREAM_COMMIT = "0000000000000000000000000000000000000000"
ADAPTER_VERSION = "true-conv3d-coarse-volume-v1"


class _Block3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = max(1, min(4, out_channels))
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            nn.Conv3d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MemoryBoundedUNet3D(nn.Module):
    """True Conv3d encoder-decoder on a coarsened global space-time volume."""

    def __init__(self, *, in_channels: int, history: int, horizon: int, width: int = 4) -> None:
        super().__init__()
        self.history = int(history)
        self.horizon = int(horizon)
        self.enc1 = _Block3D(in_channels, width)
        self.enc2 = _Block3D(width, width * 2)
        self.bottleneck = _Block3D(width * 2, width * 4)
        self.dec2 = _Block3D(width * 6, width * 2)
        self.dec1 = _Block3D(width * 3, width)
        self.readout = nn.Conv3d(width, 1, 1)
        self.temporal = nn.Linear((history + 2) // 3, horizon)

    def forward_static(self, field, support):
        # Static support is identical in all 28 frames, including the partial last bin.
        coarse = F.avg_pool3d(field[:, None], (3, 4, 4), ceil_mode=True)
        water = F.avg_pool2d(support[None, None], 4, ceil_mode=True)
        return self._decode(torch.cat((coarse, water.expand_as(coarse)), 1), field.shape[-2:])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError("3D U-Net expects [B,T,C,H,W]")
        if x.shape[1] != self.history:
            raise ValueError(f"3D U-Net expected history={self.history}, got {x.shape[1]}")
        original_hw = x.shape[-2:]
        # Coarsening all three axes before the encoder keeps
        # genuine spatiotemporal convolution while bounding activation memory.
        z = x.permute(0, 2, 1, 3, 4).contiguous()
        z = F.avg_pool3d(z, kernel_size=(3, 4, 4), stride=(3, 4, 4), ceil_mode=True)
        return self._decode(z, original_hw)

    def _decode(self, z, original_hw):
        e1 = self.enc1(z)
        e2 = self.enc2(F.avg_pool3d(e1, (1, 2, 2)))
        b = self.bottleneck(F.avg_pool3d(e2, (1, 2, 2)))
        d2 = F.interpolate(b, size=e2.shape[-3:], mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat((d2, e2), dim=1))
        d1 = F.interpolate(d2, size=e1.shape[-3:], mode="trilinear", align_corners=False)
        d1 = self.dec1(torch.cat((d1, e1), dim=1))
        y = self.readout(d1).squeeze(1)
        y = self.temporal(y.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        y = F.interpolate(y, size=original_hw, mode="bilinear", align_corners=False)
        return torch.sigmoid(y)


def build_model(
    *, in_channels: int, horizon: int, task: str, config: Any,
    history: int, spatial_shape: tuple[int, int],
) -> nn.Module:
    del task, config, spatial_shape
    return MemoryBoundedUNet3D(
        in_channels=int(in_channels), history=int(history), horizon=int(horizon), width=4,
    )
