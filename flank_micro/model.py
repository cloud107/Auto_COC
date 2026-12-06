"""Lightweight temporal 1D-CNN (~18K params, <0.25ms/frame) for Ice Block (14) & Queen Ability (8) timing.

Supports two architectures (selected via `decoupled_heads` in `model_cfg`):
  - `decoupled_heads=False` (legacy v1/v2 checkpoints): single shared 1D-CNN trunk.
  - `decoupled_heads=True`  (v3b+): two strictly isolated combat-only temporal branches so the Ice Block
    branch has ZERO access to wall-clock time (`t_battle`, `t_since_main`, `queen_deployed_dur`, or
    continuous `t_since_ice`), mathematically preventing "8s / 15s alarm-clock" overfitting!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import FLANK_FEAT_DIM, FLANK_WINDOW_LEN

# Combat-only feature indices for Ice Block (slot 14):
# Excludes 0 (t_battle), 1 (is_stage2), 2 (t_since_main), 17..24 (Queen), 27 (Queen DPS).
# Index 12 (t_since_ice_norm) is binarized inside forward() into `ice_cd_ready = (t_since_ice >= 6.0s)`.
ICE_COMBAT_IDX = (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 25, 26, 28, 29, 30)

# Combat-only feature indices for Queen Ability (slot 8):
# Excludes 0 (t_battle), 2 (t_since_main), Dragon-only features.
# Index 22 (queen_deployed_dur_norm) is binarized into `queen_past_15s = (q_dur >= 1.5s)`.
QUEEN_COMBAT_IDX = (17, 18, 19, 20, 21, 22, 23, 24, 27, 28, 29, 30)


class _TemporalBranch(nn.Module):
    """Compact causal-like 1D-CNN + latest-frame skip producing a single timing logit."""

    def __init__(self, in_ch: int, hidden_ch: int = 24, dropout: float = 0.20):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, hidden_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(4, hidden_ch)
        self.conv2 = nn.Conv1d(hidden_ch, hidden_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(4, hidden_ch)
        self.conv3 = nn.Conv1d(hidden_ch, hidden_ch, kernel_size=3, padding=2, dilation=2, bias=False)
        self.gn3 = nn.GroupNorm(4, hidden_ch)

        fused_dim = hidden_ch * 3 + in_ch
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(48, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = F.silu(self.gn1(self.conv1(x)))
        h2 = F.silu(self.gn2(self.conv2(h1)) + h1)
        h3 = F.silu(self.gn3(self.conv3(h2)) + h2)
        fused = torch.cat([h3[:, :, -1], h3.max(dim=-1).values, h3.mean(dim=-1), x[:, :, -1]], dim=-1)
        return self.head(fused).squeeze(-1)


class FlankHeroMicroNet(nn.Module):
    """Dual-head temporal 1D-CNN for Ice Block (14) and Queen Ability (8).

    Input:  x of shape (B, FLANK_FEAT_DIM=31, FLANK_WINDOW_LEN=20)
    Output: dict with 'ice_logit' (B,) and 'queen_logit' (B,)
    """

    def __init__(
        self,
        in_features: int = FLANK_FEAT_DIM,
        window_len: int = FLANK_WINDOW_LEN,
        hidden_ch: int = 32,
        dropout: float = 0.15,
        decoupled_heads: bool = False,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.window_len = int(window_len)
        self.hidden_ch = int(hidden_ch)
        self.decoupled_heads = bool(decoupled_heads)

        if self.decoupled_heads:
            ice_idx = [i for i in ICE_COMBAT_IDX if i < self.in_features]
            q_idx = [i for i in QUEEN_COMBAT_IDX if i < self.in_features]
            self.register_buffer("_ice_idx", torch.tensor(ice_idx, dtype=torch.long), persistent=False)
            self.register_buffer("_q_idx", torch.tensor(q_idx, dtype=torch.long), persistent=False)
            self._ice_cd_pos = ice_idx.index(12) if 12 in ice_idx else -1
            self._q_dur_pos = q_idx.index(22) if 22 in q_idx else -1
            b_ch = max(16, (int(hidden_ch) // 4) * 4)
            self.ice_branch = _TemporalBranch(len(ice_idx), hidden_ch=b_ch, dropout=dropout)
            self.queen_branch = _TemporalBranch(len(q_idx), hidden_ch=b_ch, dropout=dropout)
        else:
            c1 = hidden_ch
            c2 = hidden_ch
            self.conv1 = nn.Conv1d(in_features, c1, kernel_size=3, padding=1, bias=False)
            self.gn1 = nn.GroupNorm(4, c1)
            self.conv2 = nn.Conv1d(c1, c2, kernel_size=3, padding=1, bias=False)
            self.gn2 = nn.GroupNorm(4, c2)
            self.conv3 = nn.Conv1d(c2, c2, kernel_size=3, padding=2, dilation=2, bias=False)
            self.gn3 = nn.GroupNorm(4, c2)

            fused_dim = c2 * 3 + in_features
            self.trunk = nn.Sequential(
                nn.Linear(fused_dim, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.ice_head = nn.Linear(64, 1)
            self.queen_head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.decoupled_heads:
            x_ice = x.index_select(1, self._ice_idx).clone()
            if self._ice_cd_pos >= 0:
                # Replace continuous t_since_ice_norm with binary cooldown-ready flag (>= 6.0s / 30.0s = 0.20)
                x_ice[:, self._ice_cd_pos, :] = (x_ice[:, self._ice_cd_pos, :] >= 0.20).float()
            x_q = x.index_select(1, self._q_idx).clone()
            if self._q_dur_pos >= 0:
                # Replace continuous queen_deployed_dur_norm with binary warm-up flag (>= 1.5s / 60.0s = 0.025)
                x_q[:, self._q_dur_pos, :] = (x_q[:, self._q_dur_pos, :] >= 0.025).float()
            return {
                "ice_logit": self.ice_branch(x_ice),
                "queen_logit": self.queen_branch(x_q),
            }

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
