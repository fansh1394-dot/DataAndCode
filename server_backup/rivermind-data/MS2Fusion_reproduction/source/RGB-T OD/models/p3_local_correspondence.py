"""Local correspondence residual for the P3 fusion layer of MS2Fusion."""

import torch
from torch import nn
from torch.nn import functional as F

from models.common import SSF


class LocalCorrespondence(nn.Module):
    """Fuse RGB-centered responses with co-located or 3x3 thermal features."""

    def __init__(self, channels: int, mode: str):
        super().__init__()
        if mode not in {"center", "spatial", "match"}:
            raise ValueError(f"Invalid P3 residual mode: {mode}")
        self.mode = mode
        width = min(32, channels)
        self.rgb_project = nn.Conv2d(channels, width, 1, bias=False)
        self.ir_project = nn.Conv2d(channels, width, 1, bias=False)
        self.out_project = nn.Conv2d(width, channels, 1, bias=False)
        nn.init.zeros_(self.out_project.weight)

    def _matched_ir(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        batch, width, height, columns = ir.shape
        count = height * columns
        neighbors = F.unfold(ir, kernel_size=3, padding=1).reshape(batch, width, 9, count)
        queries = F.normalize(rgb.float().flatten(2), dim=1, eps=1e-6)
        keys = F.normalize(neighbors.float(), dim=1, eps=1e-6)
        logits = 4.0 * (queries.unsqueeze(2) * keys).sum(dim=1)
        valid = F.unfold(ir.new_ones((1, 1, height, columns)), 3, padding=1).bool()
        weights = logits.masked_fill(~valid, -torch.inf).softmax(dim=1).to(ir.dtype)
        return (weights.unsqueeze(1) * neighbors).sum(dim=2).reshape_as(ir)

    def forward(self, rgb: torch.Tensor, thermal: torch.Tensor) -> torch.Tensor:
        rgb = self.rgb_project(rgb)
        ir = self.ir_project(thermal)
        if self.mode == "spatial":
            ir = F.avg_pool2d(ir, 3, stride=1, padding=1, count_include_pad=False)
        elif self.mode == "match":
            ir = self._matched_ir(rgb, ir)
        return self.out_project(rgb * ir)


class P3LocalSSF(SSF):
    """Preserve the stock SSF pathway and add a zero-initialized P3 residual."""

    def __init__(self, hidden_dim: int, *args, mode: str, **kwargs):
        super().__init__(hidden_dim, *args, **kwargs)
        # Keep the initialization of all later stock layers identical across runs.
        with torch.random.fork_rng(devices=[]):
            self.local = LocalCorrespondence(hidden_dim, mode)

    def forward(self, features):
        return super().forward(features) + self.local(features[0], features[1])
