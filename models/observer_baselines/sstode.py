"""OISST-only task adapter for SSTODE.

The upstream implementation targets OceanVP with ERA5 surface forcing and an
ocean-specific data loader. This adapter keeps the identifiable model
ingredients from that work--a latent velocity field, advection--diffusion
evolution, and an energy-exchange forcing term--while exposing the common
OISST input/output contract. It is therefore reported as adapted/reimplemented
and never as a reproduction of the native OceanVP/ERA5 experiment.
"""

from __future__ import annotations

from typing import Any
from math import gcd

import torch
from torch import nn
from torch.nn import functional as F


UPSTREAM_REPOSITORY = "https://github.com/nicezheng/SSTODE-code"
UPSTREAM_COMMIT = "f4f9e7ae63b102f7edc3501eef6fe836ccdcf8a9"
ADAPTER_VERSION = "oisst-only-physics-port-v1"


def _bounded_neighbors(field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return west/east periodic and north/south bounded neighbors."""

    west = torch.roll(field, 1, dims=-1)
    east = torch.roll(field, -1, dims=-1)
    north = F.pad(field[..., :-1, :], (0, 0, 1, 0))
    south = F.pad(field[..., 1:, :], (0, 0, 0, 1))
    return west, east, north, south


class _BoundaryConv(nn.Module):
    """Convolution with periodic longitude and bounded latitude padding."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.pad = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.pad
        x = F.pad(x, (p, p, 0, 0), mode="circular")
        x = F.pad(x, (0, 0, p, p), mode="reflect")
        return self.conv(x)


class SSTODEAdapter(nn.Module):
    """Memory-bounded SSTODE-style Neural ODE for direct field forecasting."""

    def __init__(
        self,
        *,
        in_channels: int,
        horizon: int,
        history: int,
        spatial_shape: tuple[int, int],
        hidden: int = 24,
    ):
        super().__init__()
        self.horizon = int(horizon)
        self.history = int(history)
        self.spatial_shape = tuple(map(int, spatial_shape))
        # Evolve the physical SST channel; validity is summarized as support.
        channels = int(in_channels)
        self.encoder = nn.Sequential(
            _BoundaryConv(3 if channels > 1 else 2, hidden),
            nn.GroupNorm(gcd(8, hidden), hidden),
            nn.GELU(),
            _BoundaryConv(hidden, hidden),
            nn.GroupNorm(gcd(8, hidden), hidden),
            nn.GELU(),
        )
        self.velocity_head = nn.Sequential(
            _BoundaryConv(hidden, hidden), nn.GELU(), _BoundaryConv(hidden, 2)
        )
        self.energy_head = nn.Sequential(
            _BoundaryConv(hidden, hidden), nn.GELU(), _BoundaryConv(hidden, 1)
        )
        self.corrector = _BoundaryConv(1, 1)
        self.log_diffusivity = nn.Parameter(torch.tensor(-2.0))
        self.log_dt = nn.Parameter(torch.tensor(-1.0))

    @staticmethod
    def _gradient(field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        west, east, north, south = _bounded_neighbors(field)
        dx = 0.5 * (east - west)
        dy = 0.5 * (south - north)
        laplace = west + east + north + south - 4.0 * field
        return dx, dy, laplace

    def forward_static(self, field, support):
        latest = field[:, -1:]
        return self._rollout(latest, (latest, field.mean(1, keepdim=True), support.expand_as(latest)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError("SSTODE adapter expects [B,T,C,H,W]")
        if x.shape[1] != self.history:
            raise ValueError(f"SSTODE adapter expected history={self.history}, got {x.shape[1]}")
        latest = x[:, -1, :1]
        history_mean = x[:, :, :1].mean(dim=1)
        support = x[:, :, 1:2].mean(dim=1) if x.shape[2] > 1 else torch.ones_like(history_mean)
        latent_inputs = (latest, history_mean, support) if x.shape[2] > 1 else (latest, history_mean)
        return self._rollout(latest, latent_inputs)

    def _rollout(self, latest, latent_inputs):
        latent = self.encoder(torch.cat(latent_inputs, dim=1))
        velocity = 0.25 * torch.tanh(self.velocity_head(latent))
        energy = 0.10 * torch.tanh(self.energy_head(latent))
        vx, vy = velocity[:, :1], velocity[:, 1:2]
        diffusivity = F.softplus(self.log_diffusivity) * 0.05
        dt = torch.sigmoid(self.log_dt)
        state = latest[:, :1].clamp(0.0, 1.0)
        predictions: list[torch.Tensor] = []
        # Reuse the periodic halo for both the finite differences and the correction.
        # Velocity, diffusivity and forcing are fixed throughout this rollout.
        dx, dy = .5 * vx.to(state.dtype), .5 * vy.to(state.dtype)
        w, e = dt * (diffusivity + dx), dt * (diffusivity - dx)
        n, s = dt * (diffusivity + dy), dt * (diffusivity - dy)
        center = 1 - 4 * dt * diffusivity
        forcing, step = dt * energy.to(state.dtype), .02 * dt
        for _ in range(self.horizon):
            halo = F.pad(state, (1, 1, 0, 0), mode="circular")
            west, east = halo[..., :-2], halo[..., 2:]
            vertical = F.pad(state, (0, 0, 1, 1))
            north, south = vertical[..., :-2, :], vertical[..., 2:, :]
            rate = torch.addcmul(forcing, state, center)
            rate = torch.addcmul(rate, west, w)
            rate = torch.addcmul(rate, east, e)
            rate = torch.addcmul(rate, north, n)
            rate = torch.addcmul(rate, south, s)
            correction = self.corrector.conv(F.pad(halo, (0, 0, 1, 1), mode="reflect")).tanh()
            state = torch.addcmul(rate, step, correction.to(state.dtype)).clamp_(0, 1)
            predictions.append(state[:, 0])
        return torch.stack(predictions, dim=1)


def build_model(
    *,
    in_channels: int,
    horizon: int,
    task: str,
    config: Any,
    history: int,
    spatial_shape: tuple[int, int],
) -> nn.Module:
    if task != "sst":
        raise ValueError("SSTODE adapter is defined only for the SST task")
    hidden = max(16, min(32, int(getattr(config, "latent_dim", 96)) // 4))
    return SSTODEAdapter(
        in_channels=int(in_channels), horizon=int(horizon), history=int(history),
        spatial_shape=spatial_shape, hidden=hidden,
    )
