"""Multi-task ResNet Opening Planner v2 evaluating canonicalized (40, 44, 44) + (21,) opening plans."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import OPENING_NUM_CHANNELS, OPENING_SCALAR_DIM


class _ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(min(groups, out_ch), out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class OpeningPlannerNet(nn.Module):
    """Canonical-frame opening evaluator with explicit 2x2 quadrant pooling (Dragon SW / Queen SE / Core NW+NE).

    Predicts 7 multi-task heads for any candidate opening plan:
      - destruction:      predicted final destruction in [0, 1]
      - two_star_logit:   logit for >=2 stars (Town Hall secured — prevents far-TH 1-star blunders!)
      - three_star_logit: logit for 3-star probability
      - dragon_surv:      predicted Dragon Duke full-battle survival score in [0, 1]
      - funnel_quality:   predicted funnel quality (clean edge clear + intact center + army compactness) in [0, 1]
      - dragon_clear:     predicted Dragon flank clear ratio in [0, 1]
      - queen_surv:       predicted Queen survival & funnel score in [0, 1]
    """

    def __init__(
        self,
        in_channels: int = OPENING_NUM_CHANNELS,
        scalar_dim: int = OPENING_SCALAR_DIM,
        base_ch: int = 24,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.scalar_dim = scalar_dim
        self.base_ch = base_ch

        c1 = base_ch          # 24
        c2 = base_ch * 2      # 48
        c3 = base_ch * 3      # 72
        c4 = base_ch * 4      # 96

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(min(8, c1), c1),
            nn.SiLU(),
        )
        self.stage1 = _ResBlock(c1, c1, stride=1)  # 44x44
        self.stage2 = _ResBlock(c1, c2, stride=2)  # 22x22
        self.stage3 = _ResBlock(c2, c3, stride=2)  # 11x11
        self.stage4 = _ResBlock(c3, c4, stride=2)  # 6x6

        # Explicit 2x2 Quadrant Pool keeps SW (Dragon), SE (Queen), NW, NE features separate!
        self.quad_proj = nn.Sequential(
            nn.Conv2d(c4, 32, kernel_size=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )

        self.scalar_mlp = nn.Sequential(
            nn.Linear(scalar_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 64),
            nn.SiLU(),
        )

        fused_dim = c4 + 128 + 64
        self.head_trunk = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )

        self.head_dest = nn.Linear(64, 1)
        self.head_2star = nn.Linear(64, 1)
        self.head_3star = nn.Linear(64, 1)
        self.head_dragon_surv = nn.Linear(64, 1)
        self.head_funnel = nn.Linear(64, 1)
        self.head_dragon_clear = nn.Linear(64, 1)
        self.head_queen_surv = nn.Linear(64, 1)

    def forward(self, spatial: torch.Tensor, scalars: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.stem(spatial)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        g_avg = x.mean(dim=(-2, -1))
        q_feat = F.adaptive_avg_pool2d(self.quad_proj(x), (2, 2)).flatten(1)
        s_feat = self.scalar_mlp(scalars)

        h = self.head_trunk(torch.cat([g_avg, q_feat, s_feat], dim=-1))
        return {
            "destruction": torch.sigmoid(self.head_dest(h)).squeeze(-1),
            "two_star_logit": self.head_2star(h).squeeze(-1),
            "three_star_logit": self.head_3star(h).squeeze(-1),
            "dragon_surv": torch.sigmoid(self.head_dragon_surv(h)).squeeze(-1),
            "funnel_quality": torch.sigmoid(self.head_funnel(h)).squeeze(-1),
            "dragon_clear": torch.sigmoid(self.head_dragon_clear(h)).squeeze(-1),
            "queen_surv": torch.sigmoid(self.head_queen_surv(h)).squeeze(-1),
        }

    @staticmethod
    def composite_score(
        preds: dict[str, torch.Tensor],
        *,
        w_dest: float = 1.0,
        w_2star: float = 0.35,
        w_3star: float = 0.30,
        w_dragon_surv: float = 0.18,
        w_funnel: float = 0.12,
        w_queen_surv: float = 0.05,
    ) -> torch.Tensor:
        p2 = torch.sigmoid(preds["two_star_logit"])
        p3 = torch.sigmoid(preds["three_star_logit"])
        return (
            w_dest * preds["destruction"]
            + w_2star * p2
            + w_3star * p3
            + w_dragon_surv * preds["dragon_surv"]
            + w_funnel * preds["funnel_quality"]
            + w_queen_surv * preds["queen_surv"]
        )
