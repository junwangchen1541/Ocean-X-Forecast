"""Task adapter for the official OpenSTL PredRNNv2 implementation."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

UPSTREAM_REPOSITORY = "https://github.com/chengtan9907/OpenSTL"
UPSTREAM_COMMIT = "eecf8a3078f0a178dbc7b28723da20f94ce36985"
ADAPTER_VERSION = "sst-field-space-rss-v3"
SST_VERSION = "sst-signed-static-rss-v4"


def _import_model():
    from .stl.predrnnv2_model import PredRNNv2_Model
    return PredRNNv2_Model


class _DecouplingOnly(nn.Module):
    """Suppress upstream all-channel MSE; masked field MSE is computed below."""

    def forward(self, generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return generated.new_zeros(())


class OfficialPredRNNv2Adapter(nn.Module):
    """PredRNNv2 with training-only reverse scheduled sampling.

    The benchmark runner enables signed FP32 SST regression. Each forecast
    receives the history and a static mask. Only training may use teacher
    frames. Static support is enforced throughout the recurrent rollout.
    """

    requires_training_targets = True
    supports_amp = True

    def __init__(
        self,
        *,
        in_channels: int,
        horizon: int,
        history: int,
        spatial_shape: tuple[int, int],
        patch_size: int = 8,
        hidden_channels: int = 16,
        num_layers: int = 2,
        decouple_beta: float = 0.1,
    ) -> None:
        super().__init__()
        if min(history, horizon, patch_size, hidden_channels, num_layers) < 1:
            raise ValueError("PredRNNv2 dimensions must be positive")
        if in_channels not in (1, 2):
            raise ValueError("PredRNNv2 supports field or field + validity inputs")
        height, width = map(int, spatial_shape)
        if min(height, width) < 1 or decouple_beta < 0:
            raise ValueError("invalid PredRNNv2 grid or decoupling weight")
        model = _import_model()
        padded_height = math.ceil(height / patch_size) * patch_size
        padded_width = math.ceil(width / patch_size) * patch_size
        self.horizon = int(horizon)
        self.history = int(history)
        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        self.spatial_shape = (height, width)
        self.padded_shape = (padded_height, padded_width)
        self.total_length = self.history + self.horizon
        self.training_step_index = 0
        self.schedule_total_steps = 1
        cfg = SimpleNamespace(
            in_shape=(self.total_length, self.in_channels, padded_height, padded_width),
            pre_seq_length=self.history,
            aft_seq_length=self.horizon,
            total_length=self.total_length,
            patch_size=self.patch_size,
            filter_size=5,
            stride=1,
            layer_norm=0,
            reverse_scheduled_sampling=1,
            decouple_beta=float(decouple_beta),
        )
        self.backbone = model(num_layers, [int(hidden_channels)] * num_layers, cfg)
        self.backbone.MSE_criterion = _DecouplingOnly()
        self.sst = False

    def use_sst_regression(self):
        if self.in_channels != 2:
            raise ValueError('SST requires a static ocean support channel')
        self.sst = self.backbone.static_ocean = True
        self.supports_amp = False

    def configure_training_schedule(self, total_steps: int) -> None:
        self.schedule_total_steps = max(1, int(total_steps))

    def get_extra_state(self) -> dict[str, int | str]:
        return {
            "adapter_version": SST_VERSION if self.sst else ADAPTER_VERSION,
            "training_step_index": self.training_step_index,
            "schedule_total_steps": self.schedule_total_steps,
        }

    def set_extra_state(self, state: dict[str, int | str]) -> None:
        if state.get("adapter_version") != (SST_VERSION if self.sst else ADAPTER_VERSION):
            raise RuntimeError(
                "PredRNNv2 checkpoint uses incompatible output/loss semantics; "
                "keep the legacy run for audit and start a new corrected run"
            )
        self.training_step_index = int(state.get("training_step_index", 0))
        self.schedule_total_steps = max(1, int(state.get("schedule_total_steps", 1)))

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        pad_h = self.padded_shape[0] - x.shape[-2]
        pad_w = self.padded_shape[1] - x.shape[-1]
        return F.pad(x, (0, pad_w, 0, pad_h)) if pad_h or pad_w else x

    def _patchify(self, frames: torch.Tensor) -> torch.Tensor:
        batch, time, channels, height, width = frames.shape
        hp, wp = height // self.patch_size, width // self.patch_size
        return frames.reshape(
            batch, time, channels, hp, self.patch_size, wp, self.patch_size
        ).permute(0, 1, 3, 5, 4, 6, 2).reshape(
            batch, time, hp, wp, self.patch_size * self.patch_size * channels
        ).contiguous()

    def _unpatchify(self, frames: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch, time, hp, wp, _ = frames.shape
        channels = self.in_channels
        decoded = frames.reshape(
            batch, time, hp, wp, self.patch_size, self.patch_size, channels
        ).permute(0, 1, 6, 2, 4, 3, 5).reshape(
            batch, time, channels, self.padded_shape[0], self.padded_shape[1]
        )
        return decoded[:, :, :, :height, :width].contiguous()

    def _sampling_mask(self, frames: torch.Tensor) -> torch.Tensor:
        batch, _, hp, wp, channels = frames.shape
        progress = min(1.0, self.training_step_index / self.schedule_total_steps)
        if progress < 0.4:
            history_eta = 0.5
            future_eta = 0.5
        elif progress < 0.8:
            scaled = (progress - 0.4) / 0.4
            history_eta = 1.0 - 0.5 * math.exp(-5.0 * scaled)
            future_eta = 0.5 * (1.0 - scaled)
        else:
            history_eta = 1.0
            future_eta = 0.0
        history_mask = torch.rand(
            batch, self.history - 1, 1, 1, 1, device=frames.device
        ).lt(history_eta)
        future_mask = torch.rand(
            batch, self.horizon - 1, 1, 1, 1, device=frames.device
        ).lt(future_eta)
        token_mask = torch.cat((history_mask, future_mask), dim=1).to(frames.dtype)
        mask = token_mask.expand(-1, -1, 1, 1, channels).clone()
        return self._known_channel_mask(mask)

    def _known_channel_mask(self, mask: torch.Tensor) -> torch.Tensor:
        # Upstream mixes every output channel back into the recurrent input.
        # Validity is known history / unknown future, never a forecast target.
        if self.in_channels == 2:
            mask[..., 1::2] = 1.0
        return mask

    def _inference_mask(self, frames: torch.Tensor) -> torch.Tensor:
        batch, _, hp, wp, channels = frames.shape
        mask = frames.new_zeros(batch, self.total_length - 2, 1, 1, channels)
        mask[:, : self.history - 1] = 1.0
        return self._known_channel_mask(mask)

    def _frames(self, x: torch.Tensor, targets: torch.Tensor | None) -> torch.Tensor:
        future = x.new_zeros(x.shape[0], self.horizon, self.in_channels, *self.spatial_shape)
        if self.sst:
            future[:, :, 1] = x[:, -1:, 1]
        if targets is not None:
            future[:, :, 0] = targets
        return self._patchify(self._pad(torch.cat((x, future), dim=1)))

    def _field_reconstruction(self, generated, x, targets, target_valid, area):
        decoded = self._unpatchify(generated, *self.spatial_shape)[:, :, 0].float()
        target = torch.cat((x[:, 1:, 0], targets), dim=1).float()
        history_valid = x[:, 1:, 1] > 0.5 if self.in_channels == 2 else torch.ones_like(x[:, 1:, 0], dtype=torch.bool)
        future_valid = torch.ones_like(targets, dtype=torch.bool) if target_valid is None else target_valid.bool()
        valid = torch.cat((history_valid, future_valid), dim=1)
        difference = (decoded - target).masked_fill(~valid, 0.0)
        if area is not None:return (difference.square()*area).sum((-2,-1)).mean()
        return difference.square().sum() / valid.sum().clamp_min(1)

    def forward(
        self,
        x: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        target_valid: torch.Tensor | None = None,
        area=None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if x.ndim != 5:
            raise ValueError("PredRNNv2 expects [B,T,C,H,W]")
        batch, time, channels, height, width = x.shape
        if time != self.history or channels != self.in_channels or (height, width) != self.spatial_shape:
            raise ValueError("PredRNNv2 received an incompatible history/channel shape")
        if target_valid is not None and targets is None:
            raise ValueError("target_valid is training-loss-only and requires targets")
        if targets is not None:
            if not self.training:
                raise ValueError("PredRNNv2 targets are training-only")
            if targets.shape != (batch, self.horizon, height, width):
                raise ValueError("PredRNNv2 received incompatible training targets")
            if target_valid is not None and target_valid.shape != targets.shape:
                raise ValueError("PredRNNv2 target validity must match the target shape")
        frames = self._frames(x, targets)
        if targets is None:
            generated, _ = self.backbone(frames, self._inference_mask(frames), return_loss=False)
            auxiliary = None
        else:
            generated, decouple = self.backbone(frames, self._sampling_mask(frames), return_loss=True)
            auxiliary = {
                "reconstruction": self._field_reconstruction(generated, x, targets, target_valid, area),
                "decouple": decouple,
            }
            self.training_step_index += 1
        decoded = self._unpatchify(generated[:, -self.horizon :], height, width)
        prediction = decoded[:, :, 0] * x[:, -1:, 1] if self.sst else decoded[:, :, 0].clamp(0.0, 1.0)
        if auxiliary is None:
            return prediction
        return prediction, auxiliary


def build_model(
    *,
    in_channels: int,
    horizon: int,
    task: str,
    config: Any,
    history: int,
    spatial_shape: tuple[int, int],
) -> nn.Module:
    del task
    hidden_channels = max(8, min(16, int(getattr(config, "decoder_hidden", 64)) // 4))
    return OfficialPredRNNv2Adapter(
        in_channels=int(in_channels),
        horizon=int(horizon),
        history=int(history),
        spatial_shape=spatial_shape,
        patch_size=int(getattr(config, "patch_size", 8)),
        hidden_channels=hidden_channels,
    )
