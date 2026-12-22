"""Task adapter for the official Earthformer Cuboid Transformer."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

UPSTREAM_REPOSITORY = "https://github.com/amazon-science/earth-forecasting-transformer"
UPSTREAM_COMMIT = "7732b03bdb366110563516c3502315deab4c2026"
ADAPTER_VERSION = "field-interface-v1"


def _import_model():
    from .earth.cuboid_transformer.cuboid_transformer import CuboidTransformerModel
    return CuboidTransformerModel


class OfficialEarthformerAdapter(nn.Module):
    """Use Cuboid attention with a direct multi-horizon field head."""

    def __init__(
        self,
        *,
        in_channels: int,
        horizon: int,
        spatial_shape: tuple[int, int],
        hidden_channels: int,
        history: int,
    ) -> None:
        super().__init__()
        Model = _import_model()
        height, width = int(spatial_shape[0]), int(spatial_shape[1])
        self.horizon = int(horizon)
        self.spatial_shape = (height, width)
        self.backbone = Model(
            input_shape=(int(history), height, width, int(in_channels)),
            target_shape=(self.horizon, height, width, 1),
            base_units=int(hidden_channels),
            num_heads=4,
            downsample=2,
            enc_depth=[2, 2],
            enc_cuboid_size=[(4, 4, 4), (4, 4, 4)],
            dec_depth=[2, 2],
            dec_self_cuboid_size=[(4, 4, 4), (4, 4, 4)],
            dec_cross_cuboid_hw=[(4, 4), (4, 4)],
            num_global_vectors=0,
            initial_downsample_scale=(3, 8, 8),
            final_upsample_conv_layers=0,
            checkpoint_level=1,
        )

        self.backbone.fuse_readout=True

    def use_sst_regression(self, bound: float) -> None:
        """Initialize a linear anomaly head at zero °C, preserving the original backbone."""
        if not 0 < bound < float("inf"):
            raise ValueError("Expected a positive training-only SST anomaly bound")
        # A persistent buffer also prevents a strict load of an old sigmoid checkpoint.
        self.register_buffer("anomaly_scale", torch.tensor(2.0 * float(bound)))
        nn.init.zeros_(self.backbone.dec_final_proj.weight)
        nn.init.zeros_(self.backbone.dec_final_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError("Earthformer adapter expects [B,T,C,H,W]")
        field = x.permute(0, 1, 3, 4, 2).contiguous()
        output = self.backbone(field)
        if output.ndim != 5:
            raise RuntimeError(f"Earthformer returned shape {tuple(output.shape)}")
        output = output[..., 0].permute(0, 1, 2, 3).contiguous()
        if output.shape[-2:] != x.shape[-2:]:
            output = F.interpolate(
                output.reshape(-1, 1, *output.shape[-2:]),
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).reshape(output.shape[0], output.shape[1], *x.shape[-2:])
        if hasattr(self, "anomaly_scale"):
            # The projection predicts signed anomalies in °C. Observer.forward undoes
            # this affine conversion after autocast. Keep the offset in full precision.
            return 0.5 + output.float() / self.anomaly_scale
        return torch.sigmoid(output)  # Replay of the original field-interface-v1 weights.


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
    if spatial_shape is None:
        raise ValueError("Earthformer adapter requires spatial_shape")
    # Use 64 base units at the benchmark width.
    hidden = max(32, min(64, int(getattr(config, "latent_dim", 96))))
    return OfficialEarthformerAdapter(
        in_channels=int(in_channels),
        horizon=int(horizon),
        spatial_shape=spatial_shape,
        hidden_channels=hidden,
        history=int(history),
    )
