"""Convolutional predictor for light source and light pollution fields."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


class PollutionNet(nn.Module):
    """Predicts light source field S_hat, pollution field P_hat, and token-aligned condition C."""

    def __init__(self, in_channels: int = 3, feat_dim: int = 256) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.feat_dim = int(feat_dim)

        self.encoder = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
        )
        self.light_head = nn.Conv2d(128, 3, kernel_size=1)
        self.pollution_head = nn.Conv2d(128, 3, kernel_size=1)
        self.condition_proj = nn.Conv2d(6, self.feat_dim, kernel_size=1)
        self.condition_norm = nn.LayerNorm(self.feat_dim)

    def forward(
        self,
        image: torch.Tensor,
        source_grid_shape: Optional[tuple[int, int]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if image.ndim != 4 or image.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected image of shape [B, {self.in_channels}, H, W], got {tuple(image.shape)}."
            )
        if image.shape[-2] % 16 != 0 or image.shape[-1] % 16 != 0:
            raise ValueError("Input height and width must be divisible by 16.")

        if source_grid_shape is None:
            source_grid_shape = (image.shape[-2] // 16, image.shape[-1] // 16)

        features = self.encoder(image)
        light_low = torch.sigmoid(self.light_head(features))
        pollution_low = torch.sigmoid(self.pollution_head(features))

        light_hat = F.interpolate(
            light_low, size=image.shape[-2:], mode="bilinear", align_corners=False
        )
        pollution_hat = F.interpolate(
            pollution_low, size=image.shape[-2:], mode="bilinear", align_corners=False
        )

        condition = F.adaptive_avg_pool2d(
            torch.cat([light_low, pollution_low], dim=1), source_grid_shape
        )
        condition = self.condition_proj(condition).flatten(2).transpose(1, 2)
        condition = self.condition_norm(condition)
        return light_hat, pollution_hat, condition
