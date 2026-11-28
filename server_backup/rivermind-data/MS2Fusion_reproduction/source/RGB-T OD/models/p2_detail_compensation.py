"""P2 detail residual for the existing stride-8 MS2Fusion fusion layer."""

import torch
from torch import nn
from torch.nn import functional as F

from models.common import SSF


class P2DetailFuse(nn.Module):
    def __init__(self, rgb_channels: int, ir_channels: int, out_channels: int,
                 mode: str, width: int = 64):
        super().__init__()
        if mode not in {"fixed", "gate"}:
            raise ValueError(f"Invalid P2 fusion mode: {mode}")
        self.mode = mode
        self.rgb_project = nn.Conv2d(rgb_channels, width, 1, bias=False)
        self.ir_project = nn.Conv2d(ir_channels, width, 1, bias=False)
        self.gate = nn.Conv2d(width * 2, 1, 1) if mode == "gate" else None
        self.downsample = nn.Conv2d(width, width, 3, stride=2, padding=1, bias=False)
        self.output = nn.Conv2d(width, out_channels, 1, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, rgb_p2: torch.Tensor, ir_p2: torch.Tensor) -> torch.Tensor:
        rgb = self.rgb_project(rgb_p2)
        ir = self.ir_project(ir_p2)
        if self.mode == "fixed":
            detail = (rgb + ir) * 0.5
        else:
            weight = self.gate(torch.cat((rgb, ir), dim=1)).sigmoid()
            detail = weight * rgb + (1.0 - weight) * ir
        return self.output(self.downsample(detail))


class P2DetailSSF(SSF):
    """Keep stock SSF at P3 and add an identity-initialized P2 residual."""

    def __init__(self, p2_rgb_channels: int, p2_ir_channels: int,
                 hidden_dim: int, *args, mode: str, **kwargs):
        super().__init__(hidden_dim, *args, **kwargs)
        with torch.random.fork_rng(devices=[]):
            self.p2_detail = P2DetailFuse(
                p2_rgb_channels, p2_ir_channels, hidden_dim, mode
            )

    def forward(self, features):
        if len(features) != 4:
            raise ValueError("Expected [RGB P2, IR P2, RGB P3, IR P3]")
        rgb_p2, ir_p2, rgb_p3, ir_p3 = features
        fused_p3 = super().forward([rgb_p3, ir_p3])
        detail = self.p2_detail(rgb_p2, ir_p2)
        if detail.shape != fused_p3.shape:
            detail = F.interpolate(detail, size=fused_p3.shape[-2:], mode="nearest")
        return fused_p3 + detail
