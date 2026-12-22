"""Task adapter for the official OpenSTL SimVP implementation."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

UPSTREAM_REPOSITORY = "https://github.com/chengtan9907/OpenSTL"
UPSTREAM_COMMIT = "eecf8a3078f0a178dbc7b28723da20f94ce36985"
ADAPTER_VERSION = "field-interface-v1"


def _import_model():
    from .stl.gsta import SimVP_Model
    return SimVP_Model


class OfficialSimVPAdapter(nn.Module):
    """Run the official SimVP block on a direct field-to-field mapping."""

    def __init__(self, *, in_channels: int, horizon: int, history: int,
                 spatial_shape: tuple[int, int], hidden: int = 8, translator: int = 64, kind="gsta"):
        super().__init__()
        model = _import_model()
        height, width = map(int, spatial_shape)
        padded_height = ((height + 3) // 4) * 4
        padded_width = ((width + 3) // 4) * 4
        self.horizon = int(horizon)
        self.spatial_shape = (height, width)
        self.padded_shape = (padded_height, padded_width)
        self.backbone = model(
            in_shape=(int(history), int(in_channels), padded_height, padded_width),
            hid_S=int(hidden), hid_T=int(translator), N_S=4, N_T=2,
            model_type=kind, mlp_ratio=4.0, drop=0.0, drop_path=0.05,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError("SimVP adapter expects [B,T,C,H,W]")
        pad_h = self.padded_shape[0] - x.shape[-2]
        pad_w = self.padded_shape[1] - x.shape[-1]
        if pad_h or pad_w:
            x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h))
        b,t,c,h,w=x.shape
        y=self.backbone(x)[:,:,0].float().sigmoid()
        if self.horizon>t:
            # OpenSTL block rollout. Use predicted fields and the fixed ocean mask.
            # The decoder uses per-frame GroupNorm so only decode required dates.
            n=self.horizon-t
            if n>t:raise ValueError("at most two blocks")
            water=x[:,:,1]
            nxt=torch.stack((y*water,water),2).flatten(0,1)
            z,skip=self.backbone.enc(nxt)
            hid=self.backbone.hid(z.unflatten(0,(b,t)))
            tail=self.backbone.dec(hid[:,:n].flatten(0,1),skip.unflatten(0,(b,t))[:,:n].flatten(0,1))
            y=torch.cat((y,tail[:,0].unflatten(0,(b,n)).float().sigmoid()),1)
        return y[:,:self.horizon,:self.spatial_shape[0],:self.spatial_shape[1]]


def build_model(*, in_channels: int, horizon: int, task: str, config: Any,
                history: int, spatial_shape: tuple[int, int]) -> nn.Module:
    del task, config
    return OfficialSimVPAdapter(
        in_channels=int(in_channels), horizon=int(horizon), history=int(history),
        spatial_shape=spatial_shape,
    )
