"""Factorized Spatial-Global Actor-Critic network (AlphaStar-style) for 44x44 CoC battle micro.

Input:
  - s_map: (B, 13, 44, 44) = 8 S_spatial + 5 S_extra channels (+2 internal CoordConv channels -> 15)
  - s_vec: (B, 26)         = 22 S_global + 4 hero_hps floats
Output:
  - slot_logits: (B, 17)         masked strictly by slot_mask (0=No-Op, 1..16=cards/hero abilities)
  - grid_logits: (B, 44*44)      conditioned on selected slot via FiLM, masked strictly by grid_mask
  - value:       (B,)            Critic estimate V(s) of expected episode return
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import GRID_SIZE, NUM_SLOTS, SPATIAL_ACTION_SLOTS


class FiLMResBlock(nn.Module):
    """Residual 2D conv block modulated by a global conditioning vector via FiLM (gamma * x + beta)."""

    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, channels)
        self.film = nn.Linear(cond_dim, channels * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return F.silu(x + h)


class FactorizedBattlePolicy(nn.Module):
    """Lightweight (~1.8M params, <3ms GPU) UNet-Lite + FiLM Factorized Actor-Critic."""

    def __init__(
        self,
        in_map_channels: int = 13,
        in_vec_dim: int = 28,
        hidden_ch: int = 64,
        global_dim: int = 128,
        num_slots: int = NUM_SLOTS,
        dropout: float = 0.0,
        critic_use_svec: bool = False,
        has_prob_head: bool = False,
        policy_vec_dim: int | None = None,
    ):
        super().__init__()
        self.in_map_channels = in_map_channels
        self.in_vec_dim = in_vec_dim
        self.policy_vec_dim = int(policy_vec_dim) if policy_vec_dim is not None else int(in_vec_dim)
        self.hidden_ch = hidden_ch
        self.global_dim = global_dim
        self.num_slots = num_slots
        self.dropout_p = float(dropout)
        self.critic_use_svec = bool(critic_use_svec)
        self.has_prob_head = bool(has_prob_head)
        self.spatial_drop = nn.Dropout2d(p=min(0.25, self.dropout_p * 0.7)) if self.dropout_p > 0.0 else nn.Identity()
        self.feat_drop = nn.Dropout(p=self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()

        # Fixed CoordConv (x, y in [-1, 1]) registered as buffer so it moves automatically with .to(device)
        ys = torch.linspace(-1.0, 1.0, GRID_SIZE).view(1, 1, GRID_SIZE, 1).expand(1, 1, GRID_SIZE, GRID_SIZE)
        xs = torch.linspace(-1.0, 1.0, GRID_SIZE).view(1, 1, 1, GRID_SIZE).expand(1, 1, GRID_SIZE, GRID_SIZE)
        self.register_buffer("coord_grid", torch.cat([xs, ys], dim=1), persistent=False)

        self.global_mlp = nn.Sequential(
            nn.Linear(self.policy_vec_dim, global_dim),
            nn.LayerNorm(global_dim),
            nn.SiLU(),
            nn.Linear(global_dim, global_dim),
            nn.LayerNorm(global_dim),
            nn.SiLU(),
        )

        # Multi-scale UNet-Lite encoder (44x44 -> 22x22 -> 11x11 -> 22x22 -> 44x44) for full-map receptive field
        self.stem = nn.Sequential(
            nn.Conv2d(in_map_channels + 2, hidden_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden_ch),
            nn.SiLU(),
        )
        self.enc1 = FiLMResBlock(hidden_ch, global_dim)
        self.down1 = nn.Conv2d(hidden_ch, hidden_ch * 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc2 = FiLMResBlock(hidden_ch * 2, global_dim)
        self.down2 = nn.Conv2d(hidden_ch * 2, hidden_ch * 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.bottleneck = FiLMResBlock(hidden_ch * 2, global_dim)

        self.up2 = nn.Conv2d(hidden_ch * 4, hidden_ch * 2, kernel_size=1, bias=False)
        self.dec2 = FiLMResBlock(hidden_ch * 2, global_dim)
        self.up1 = nn.Conv2d(hidden_ch * 3, hidden_ch, kernel_size=1, bias=False)
        self.dec1 = FiLMResBlock(hidden_ch, global_dim)

        # Joint latent combining global vector + multi-scale pooled spatial features
        joint_dim = global_dim + hidden_ch * 2 + hidden_ch * 2
        self.joint_mlp = nn.Sequential(
            nn.Linear(joint_dim, global_dim),
            nn.LayerNorm(global_dim),
            nn.SiLU(),
        )

        # Head 1: Slot selection (17 actions: 0=No-Op, 1..16=cards/hero abilities)
        self.slot_head = nn.Linear(global_dim, num_slots + 1)

        # Head 2: Slot-conditioned spatial grid pointer (44x44)
        self.slot_embed = nn.Embedding(num_slots + 1, global_dim)
        self.grid_cond = FiLMResBlock(hidden_ch, global_dim)
        self.grid_head = nn.Sequential(
            nn.Conv2d(hidden_ch, hidden_ch // 2, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_ch // 2, 1, kernel_size=1),
        )

        # Head 3: Critic V(s) predicting expected episode outcome return (+ optional direct s_vec skip & win-prob head)
        critic_in = (global_dim + in_vec_dim) if self.critic_use_svec else global_dim
        if self.critic_use_svec:
            self.value_head = nn.Sequential(
                nn.Linear(critic_in, 96),
                nn.LayerNorm(96),
                nn.SiLU(),
                nn.Dropout(p=0.15) if self.dropout_p > 0.0 else nn.Identity(),
                nn.Linear(96, 1),
            )
        else:
            self.value_head = nn.Sequential(
                nn.Linear(global_dim, global_dim // 2),
                nn.SiLU(),
                nn.Linear(global_dim // 2, 1),
            )
        if self.has_prob_head:
            # Pure s_vec calibrated win-probability Critic [logit_3star, logit_th_taken] (avoids 128-dim joint_z episode memorization!)
            self.prob_head = nn.Sequential(
                nn.Linear(in_vec_dim, 48),
                nn.LayerNorm(48),
                nn.SiLU(),
                nn.Dropout(p=0.25) if self.dropout_p > 0.0 else nn.Identity(),
                nn.Linear(48, 2),
            )
        else:
            self.prob_head = None

    def critic_input(self, joint_z: torch.Tensor, s_vec: torch.Tensor) -> torch.Tensor:
        return torch.cat([joint_z, s_vec], dim=-1) if self.critic_use_svec else joint_z

    def predict_win_logits(self, joint_z: torch.Tensor, s_vec: torch.Tensor) -> torch.Tensor | None:
        if self.prob_head is None:
            return None
        return self.prob_head(s_vec)

    def predict_win_probs(self, joint_z: torch.Tensor, s_vec: torch.Tensor) -> torch.Tensor | None:
        logits = self.predict_win_logits(joint_z, s_vec)
        return torch.sigmoid(logits) if logits is not None else None

    def encode(self, s_map: torch.Tensor, s_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode (s_map, s_vec) -> (f_map [B,C,44,44], joint_z [B,D], g_emb [B,D])."""
        b = s_map.shape[0]
        g_emb = self.global_mlp(s_vec[:, : self.policy_vec_dim])
        x = torch.cat([s_map, self.coord_grid.expand(b, -1, -1, -1)], dim=1)

        f1 = self.enc1(self.stem(x), g_emb)                       # (B, C, 44, 44)
        f2 = self.enc2(F.silu(self.down1(f1)), g_emb)             # (B, 2C, 22, 22)
        fb = self.spatial_drop(self.bottleneck(F.silu(self.down2(f2)), g_emb))  # (B, 2C, 11, 11)

        u2 = F.interpolate(fb, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(F.silu(self.up2(torch.cat([u2, f2], dim=1))), g_emb)
        u1 = F.interpolate(d2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        f_map = self.dec1(F.silu(self.up1(torch.cat([u1, f1], dim=1))), g_emb)

        pool_avg = fb.mean(dim=(2, 3))                            # (B, 2C)
        pool_max = fb.amax(dim=(2, 3))                            # (B, 2C)
        joint_z = self.feat_drop(self.joint_mlp(torch.cat([g_emb, pool_avg, pool_max], dim=-1)))
        return f_map, joint_z, g_emb

    def forward(
        self,
        s_map: torch.Tensor,
        s_vec: torch.Tensor,
        slot_mask: torch.Tensor | None = None,
        grid_mask: torch.Tensor | None = None,
        cond_slot: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f_map, joint_z, g_emb = self.encode(s_map, s_vec)
        slot_logits = self.slot_head(joint_z)
        if slot_mask is not None:
            slot_logits = slot_logits.masked_fill(~slot_mask, -1e4)

        if cond_slot is None:
            cond_slot = slot_logits.argmax(dim=-1)
        slot_ctx = g_emb + self.slot_embed(cond_slot)
        g_feat = self.grid_cond(f_map, slot_ctx)
        grid_logits = self.grid_head(g_feat).flatten(1)  # (B, 44*44)
        if grid_mask is not None:
            grid_logits = grid_logits.masked_fill(~grid_mask.flatten(1), -1e4)

        value = self.value_head(self.critic_input(joint_z, s_vec)).squeeze(-1)
        return slot_logits, grid_logits, value

    @torch.no_grad()
    def act(
        self,
        s_map: torch.Tensor,
        s_vec: torch.Tensor,
        slot_mask: torch.Tensor,
        grid_mask_fn,
        *,
        temperature: float = 0.0,
        min_action_prob: float = 0.35,
    ) -> tuple[int, tuple[int, int] | None, float, float]:
        """Single-tick inference returning (slot, (col, row)|None, chosen_slot_prob, value_est)."""
        self.eval()
        f_map, joint_z, g_emb = self.encode(s_map, s_vec)
        slot_logits = self.slot_head(joint_z).masked_fill(~slot_mask, -1e4)
        c_in = self.critic_input(joint_z, s_vec)
        value = float(self.value_head(c_in).item())
        if self.prob_head is not None:
            wp = torch.sigmoid(self.prob_head(s_vec)[0])
            self.last_win_probs = (float(wp[0].item()), float(wp[1].item()))
        else:
            self.last_win_probs = None

        probs = F.softmax(slot_logits / max(temperature, 1e-4), dim=-1) if temperature > 1e-4 else F.softmax(slot_logits, dim=-1)
        if temperature > 1e-4:
            slot = int(torch.multinomial(probs[0], num_samples=1).item())
        else:
            slot = int(slot_logits[0].argmax().item())
        slot_prob = float(probs[0, slot].item())

        # Confidence threshold prevents low-probability jitter from firing accidental spells
        if slot != 0 and slot_prob < min_action_prob:
            return 0, None, float(probs[0, 0].item()), value

        if slot not in SPATIAL_ACTION_SLOTS:
            return slot, None, slot_prob, value

        gmask = grid_mask_fn(slot)  # (1, 44, 44) bool tensor on same device
        slot_t = torch.tensor([slot], dtype=torch.long, device=s_map.device)
        g_feat = self.grid_cond(f_map, g_emb + self.slot_embed(slot_t))
        grid_logits = self.grid_head(g_feat).flatten(1).masked_fill(~gmask.flatten(1), -1e4)
        if temperature > 1e-4:
            g_probs = F.softmax(grid_logits / temperature, dim=-1)
            g_idx = int(torch.multinomial(g_probs[0], num_samples=1).item())
        else:
            g_idx = int(grid_logits[0].argmax().item())
        row, col = divmod(g_idx, GRID_SIZE)
        return slot, (int(col), int(row)), slot_prob, value
