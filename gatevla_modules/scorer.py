"""M3: Spatial + Global Visual Token Scorer, trained from scratch.

Identical VLA-ACL inference interface: forward(vision_tokens [B, V*H*W, D])
returns patch scores [B, V*H*W]. No transformer, no action-conditioned input.
Spatial and global interactions are strictly per camera view.
"""
from __future__ import annotations

import math
import torch
from torch import nn


class SpatialGlobalMLPScorer(nn.Module):
    def __init__(
        self,
        vision_dim: int,
        hidden_dim: int = 256,
        num_views: int = 2,
        grid_size: tuple[int, int] | None = (16, 16),
    ) -> None:
        super().__init__()
        if vision_dim <= 0 or hidden_dim <= 0 or num_views <= 0:
            raise ValueError("vision_dim, hidden_dim and num_views must be positive")
        self.vision_dim = int(vision_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_views = int(num_views)
        self.grid_size = grid_size

        self.proj = nn.Linear(self.vision_dim, self.hidden_dim)
        # 3x3 depthwise convolution: spatial interactions within each camera view.
        self.spatial = nn.Conv2d(
            self.hidden_dim, self.hidden_dim,
            kernel_size=3, padding=1, groups=self.hidden_dim,
        )
        # SE-like global context for each view. No text or action embedding.
        self.global_gate = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.scorer = nn.Sequential(
            nn.Linear(self.hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, vision_tokens: torch.Tensor) -> torch.Tensor:
        if vision_tokens.ndim != 3:
            raise ValueError(f"expected [B,N,D], got {tuple(vision_tokens.shape)}")
        b, n, d = vision_tokens.shape
        if d != self.vision_dim:
            raise ValueError(f"vision_dim mismatch: expected {self.vision_dim}, got {d}")
        if n % self.num_views:
            raise ValueError(f"N={n} not divisible by num_views={self.num_views}")
        patches_per_view = n // self.num_views
        if self.grid_size is None:
            h = math.isqrt(patches_per_view)
            w = h
        else:
            h, w = self.grid_size
        if h * w != patches_per_view:
            raise ValueError(
                f"Invalid spatial grid: N={n}, views={self.num_views}, "
                f"patches/view={patches_per_view}, grid={h}x{w}. "
                "Do not reshape 512 tokens as one camera image."
            )
        # Scorer is FP32 for stable SoftTopK gradients; OFT remains FP4/BF16.
        x = self.proj(vision_tokens.to(dtype=self.proj.weight.dtype))
        x = x.reshape(b * self.num_views, patches_per_view, self.hidden_dim)

        spatial_grid = x.transpose(1, 2).reshape(b * self.num_views, self.hidden_dim, h, w)
        spatial = self.spatial(spatial_grid).flatten(2).transpose(1, 2)
        gate = self.global_gate(x.mean(dim=1))
        x = (x + spatial) * (1.0 + gate.unsqueeze(1))
        x = self.norm(x)
        scores = self.scorer(x).squeeze(-1)
        return scores.reshape(b, n)
