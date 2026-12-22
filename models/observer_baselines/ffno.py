"""Field adapter for the official Factorized Fourier Neural Operator.

The implementation follows the separable-axis spectral block released in
``alasdairtran/fourierflow`` while exposing the common SST field interface.
Observed dates are channel-stacked, as in a standard operator regression
setting with a static ocean mask.
"""

from __future__ import annotations

from typing import Any
from math import gcd

import torch
from torch import nn
from torch.nn import functional as F

UPSTREAM_REPOSITORY = "https://github.com/alasdairtran/fourierflow"
UPSTREAM_COMMIT = "82d1689e02c95f7656a7eaa1d88d0ab407b2483d"
ADAPTER_VERSION = "factorized-fourier-field-v1"


class _FactorizedSpectral2d(nn.Module):
    """Separable Fourier mixing along latitude and longitude axes."""

    def __init__(self, width: int, modes: int) -> None:
        super().__init__()
        self.width = int(width)
        self.modes = int(modes)
        scale = (self.width * self.width) ** -0.5
        self.weight_y = nn.Parameter(scale * torch.randn(width, width, modes, dtype=torch.cfloat))
        self.weight_x = nn.Parameter(scale * torch.randn(width, width, modes, dtype=torch.cfloat))
        self.mix = nn.Conv2d(width, width, 1)

    @torch.inference_mode(False)
    def _cache_basis(self, n, key):
        phase = (-2 * torch.pi / n * torch.arange(n, dtype=torch.float64, device="cpu")[:, None]
                 * torch.arange(self.modes, device="cpu")[None, :])
        basis = torch.stack((phase.cos(), phase.sin()), -1).flatten(1) / n**.5
        # All retained bins except DC have a conjugate partner. Nyquist is omitted.
        inverse = basis.T.contiguous()
        inverse[2:] *= 2
        self.register_buffer(key, basis.float(), persistent=False)
        self.register_buffer(key + "_inv", inverse.float(), persistent=False)

    def _low_modes(self, x, dim, weight):
        """Truncated real DFT for the fixed CPU grid, with the same ortho scaling."""
        key = f"_basis_{x.size(dim)}"
        if not hasattr(self, key):
            self._cache_basis(x.size(dim), key)
        data = x if dim == -1 else x.transpose(-2, -1)
        coeff = data @ getattr(self, key)
        coeff = torch.view_as_complex(coeff.unflatten(-1, (self.modes, 2)))
        mixed = torch.einsum("bchk,cok->bohk", coeff, weight)
        result = torch.view_as_real(mixed).flatten(-2) @ getattr(self, key + "_inv")
        return result if dim == -1 else result.transpose(-2, -1)

    def _axis(self, x: torch.Tensor, dim: int, weight: torch.Tensor) -> torch.Tensor:
        # irfft with explicit n zero-pads omitted high frequencies.
        n = x.shape[dim]
        if x.device.type == "cpu" and x.dtype == torch.float32 and n in (180, 360) and self.modes == 16:
            return self._low_modes(x, dim, weight)
        # cuFFT does not support FP16 for non-power-of-two signal lengths
        # (the global 360-longitude grid is the relevant case). Perform only
        # the FFT/multiply/inverse-FFT in FP32 under AMP, then restore dtype.
        input_dtype = x.dtype
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        xf = torch.fft.rfft(work, dim=dim, norm="ortho")
        keep = min(self.modes, xf.shape[dim])
        coeff = xf.narrow(dim, 0, keep).contiguous()
        w = weight[..., :keep]
        if dim == -1:
            transformed = torch.einsum("bchk,cok->bohk", coeff, w)
        else:
            transformed = torch.einsum("bckw,cok->bokw", coeff, w)
        result = torch.fft.irfft(transformed, n=n, dim=dim, norm="ortho")
        return result.to(dtype=input_dtype) if result.dtype != input_dtype else result

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,C,H,W]; factorized y/x transforms are summed as in FFNO.
        y = self._axis(x, -1, self.weight_y)
        xmix = self._axis(x, -2, self.weight_x)
        return self.mix(x) + y + xmix


class FactorizedFNO2D(nn.Module):
    def __init__(self, in_channels: int, horizon: int, width: int = 32, modes: int = 16, layers: int = 4):
        super().__init__()
        self.horizon = int(horizon)
        self.in_proj = nn.Conv2d(in_channels, width, 1)
        self.blocks = nn.ModuleList([_FactorizedSpectral2d(width, modes) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.GroupNorm(gcd(8, width), width) for _ in range(layers)])
        self.out = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU(), nn.Conv2d(width, horizon, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.from_projection(self.in_proj(x))

    def from_projection(self, z):
        for block, norm in zip(self.blocks, self.norms):
            z = z + F.gelu(norm(block(z)))
        return self.out(z)


class OfficialFFNOAdapter(nn.Module):
    """FFNO field-to-field adapter with date/channel stacking."""

    # PyTorch GradScaler cannot currently unscale native complex-valued
    # Fourier parameters. Keep this adapter in FP32 while leaving AMP enabled
    # for real-valued baselines in the same experiment queue.
    supports_amp = False

    def __init__(self, *, in_channels: int, horizon: int, history: int, spatial_shape: tuple[int, int], hidden: int = 32):
        super().__init__()
        self.horizon = int(horizon)
        self.history = int(history)
        self.spatial_shape = tuple(map(int, spatial_shape))
        self.backbone = FactorizedFNO2D(int(in_channels) * int(history), horizon, width=hidden, modes=16, layers=4)

    def forward_static(self, field, support):
        # All odd input channels are the same mask. Sum their 1x1 weights once.
        proj = self.backbone.in_proj
        kernel = torch.cat((proj.weight[:, ::2], proj.weight[:, 1::2].sum(1, keepdim=True)), 1)
        data = torch.cat((field, support.expand(len(field), 1, -1, -1)), 1)
        z = F.conv2d(data, kernel, proj.bias)
        return torch.sigmoid(self.backbone.from_projection(z))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError("FFNO adapter expects [B,T,C,H,W]")
        b, t, c, h, w = x.shape
        field = x.reshape(b, t * c, h, w)
        return torch.sigmoid(self.backbone(field))


def build_model(*, in_channels: int, horizon: int, task: str, config: Any, history: int, spatial_shape: tuple[int, int]) -> nn.Module:
    del task
    hidden = max(16, min(48, int(getattr(config, "latent_dim", 96)) // 2))
    return OfficialFFNOAdapter(
        in_channels=int(in_channels), horizon=int(horizon), history=int(history),
        spatial_shape=spatial_shape, hidden=hidden,
    )
