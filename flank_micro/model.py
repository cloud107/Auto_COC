"""Lightweight temporal 1D-CNN (~16.5K params, <0.2ms/frame) for Ice Block (14) & Queen Ability (8) timing."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import FLANK_FEAT_DIM, FLANK_WINDOW_LEN


class FlankHeroMicroNet(nn.Module):
    """Causal-padded temporal 1D-CNN with latest-frame skip and dual binary timing heads.

    Input:  x of shape (B, FLANK_FEAT_DIM=25, FLANK_WINDOW_LEN=20)
    Output: dict with 'ice_logit' (B,) and 'queen_logit' (B,)
    """

    def __init__(
        self,
        in_features: int = FLANK_FEAT_DIM,
        window_len: int = FLANK_WINDOW_LEN,
        hidden_ch: int = 32,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.window_len = int(window_len)
        self.hidden_ch = int(hidden_ch)

        c1 = hidden_ch         # 32
        c2 = hidden_ch         # 32
        self.conv1 = nn.Conv1d(in_features, c1, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(4, c1)
        self.conv2 = nn.Conv1d(c1, c2, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(4, c2)
        self.conv3 = nn.Conv1d(c2, c2, kernel_size=3, padding=2, dilation=2, bias=False)
        self.gn3 = nn.GroupNorm(4, c2)

        # Fused: last-step temporal + max-pool + mean-pool + raw latest-frame skip
        fused_dim = c2 * 3 + in_features  # 96 + 25 = 121
        self.trunk = nn.Sequential(
            nn.Linear(fused_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.ice_head = nn.Linear(64, 1)
        self.queen_head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # x: (B, F, W)
        h1 = F.silu(self.gn1(self.conv1(x)))
        h2 = F.silu(self.gn2(self.conv2(h1)) + h1)
        h3 = F.silu(self.gn3(self.conv3(h2)) + h2)

        last_h = h3[:, :, -1]
        max_h = h3.max(dim=-1).values
        mean_h = h3.mean(dim=-1)
        raw_last = x[:, :, -1]

        z = self.trunk(torch.cat([last_h, max_h, mean_h, raw_last], dim=-1))
        return {
            "ice_logit": self.ice_head(z).squeeze(-1),
            "queen_logit": self.queen_head(z).squeeze(-1),
        }
