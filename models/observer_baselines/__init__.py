"""Isolated 28-to-30-day observer adapters. No training on import."""
from importlib import import_module
from types import SimpleNamespace

import torch
from torch import nn

NAMES = ("unet3d", "ffno", "sstode", "neuralom")


class Observer(nn.Module):
    def __init__(self, name, bound, latent_dim=96):
        super().__init__()
        if name not in NAMES:
            raise ValueError(name)
        if not 0 < bound < float("inf"):
            raise ValueError("Use a positive anomaly scale from training dates only")
        self.register_buffer("bound", torch.tensor(float(bound)))
        self.model = import_module(f".{name}", __package__).build_model(
            history=28, horizon=30, in_channels=2, task="sst",
            spatial_shape=(180, 360), config=SimpleNamespace(latent_dim=latent_dim))
        self.supports_amp = getattr(self.model, "supports_amp", True)

    def forward(self, history, mask):
        """Oldest first, anomalies in degrees C. Return 30 daily anomalies."""
        if history.ndim != 4 or history.shape[1:] != (28, 180, 360):
            raise ValueError("Expected [batch,28,180,360]")
        if mask.shape != (180, 360):
            raise ValueError("Expected a static ocean mask")
        land = ~mask.bool()
        scale = self.bound * 2
        field = (history.float() / scale).add_(0.5).clamp_(0, 1).masked_fill_(land, 0)
        support = (~land).float()
        amp = self.supports_amp and history.is_cuda and torch.cuda.is_bf16_supported()
        with torch.autocast(history.device.type, enabled=amp, dtype=torch.bfloat16):
            if hasattr(self.model, "forward_static"):
                y = self.model.forward_static(field, support)
            else:
                y = self.model(torch.stack((field, support.expand_as(field)), 2))
        return (y.float() - 0.5).mul_(scale).masked_fill_(land, 0)

    def optimizer(self, lr=1e-3):
        return torch.optim.AdamW(self.parameters(), lr=lr, fused=False)


def training_bound(ocean):
    """Compute once per dataset. Only 1982-2015 are used."""
    end = int((ocean.years <= 2015).sum())
    lo, hi = torch.aminmax(ocean.sst[:end])
    return max(-lo.item(), hi.item())
