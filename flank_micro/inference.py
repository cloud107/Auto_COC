"""Unified live controller for Ice Block (slot 14) & Archer Queen Ability (slot 8) across Stage 1 + Stage 2.

Supports two modes:
  1. Neural mode (`ckpt_path` provided): evaluates `FlankHeroMicroNet` on the 20-step sliding temporal window
     with strict physical safety gates (Stage 2 Dragon dist >= 7.0t from main army; Ice Block >= 6.0s spacing;
     Queen deployed >= 1.5s & ability unused).
  2. Rule + training-only exploration mode (`ckpt_path` is None): runs calibrated heuristic rules with optional
     training-only bucket thresholds (`explore_bucket_ice`, `explore_bucket_queen` in {0: early, 1: standard, 2: low_hp})
     to collect diverse positive/negative contrast trajectories for offline RL.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .features import FLANK_FEAT_DIM, FLANK_WINDOW_LEN, FlankFeatureTracker
from .model import FlankHeroMicroNet

# Training-only exploration threshold presets (strictly disabled at inference/val when bucket < 0)
ICE_EXPLORE_PRESETS = {
    # (hud_drop, hud_drop_cur_max, low_hp_thresh, low_hp_peak_min, cooldown_s, tag)
    0: (0.13, 0.80, 0.60, 0.64, 6.2, "ice_exp_early"),
    1: (0.18, 0.72, 0.50, 0.55, 7.5, "ice_exp_std"),
    2: (0.25, 0.60, 0.36, 0.42, 9.5, "ice_exp_greedy"),
}
QUEEN_EXPLORE_PRESETS = {
    # (drop_thresh, drop_cur_max, low_hp_thresh, low_hp_peak_min, tag)
    0: (0.14, 0.84, 0.52, 0.56, "queen_exp_early"),
    1: (0.20, 0.78, 0.38, 0.45, "queen_exp_std"),
    2: (0.28, 0.66, 0.26, 0.32, "queen_exp_greedy"),
}


class FlankHeroController:
    """Decoupled Stage 1 + Stage 2 controller for Dragon Ice Block (14) and Queen Ability (8)."""

    def __init__(
        self,
        ckpt_path: Path | None = None,
        *,
        device: str = "cpu",
        ice_threshold: float | None = None,
        queen_threshold: float | None = None,
        explore_bucket_ice: int = -1,
        explore_bucket_queen: int = -1,
        min_ice_spacing_s: float = 6.0,
    ):
        self.ckpt_path = Path(ckpt_path) if ckpt_path is not None else None
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.explore_bucket_ice = int(explore_bucket_ice)
        self.explore_bucket_queen = int(explore_bucket_queen)
        self.min_ice_spacing_s = float(min_ice_spacing_s)

        self.model: FlankHeroMicroNet | None = None
        self.ice_threshold = 0.50 if ice_threshold is None else float(ice_threshold)
        self.queen_threshold = 0.50 if queen_threshold is None else float(queen_threshold)
        self._ice_consec = 0
        self._queen_consec = 0

        if self.ckpt_path is not None:
            ck = torch.load(str(self.ckpt_path), map_location=self.device, weights_only=False)
            cfg = ck.get("model_cfg") or {}
            self.model = FlankHeroMicroNet(
                in_features=int(cfg.get("in_features", FLANK_FEAT_DIM)),
                window_len=int(cfg.get("window_len", FLANK_WINDOW_LEN)),
                hidden_ch=int(cfg.get("hidden_ch", 32)),
                dropout=0.0,
                decoupled_heads=bool(cfg.get("decoupled_heads", False)),
            ).to(self.device)
            self.model.load_state_dict(ck["model_state"])
            self.model.eval()
            if ice_threshold is None and "ice_threshold" in ck:
                self.ice_threshold = float(ck["ice_threshold"])
            if queen_threshold is None and "queen_threshold" in ck:
                self.queen_threshold = float(ck["queen_threshold"])
            print(
                f"[FLANK-NN] Loaded {self.ckpt_path.name} on {self.device} "
                f"(ice_th={self.ice_threshold:.2f}, queen_th={self.queen_threshold:.2f})",
                flush=True,
            )

    @property
    def is_neural(self) -> bool:
        return self.model is not None

    @torch.no_grad()
    def predict_probs(self, tracker: FlankFeatureTracker) -> tuple[float, float]:
        if self.model is None:
            return 0.0, 0.0
        win = tracker.get_window_tensor()  # (F, W)
        # Seamlessly support both 25-dim v1 checkpoints and 31-dim threat-aware v2 checkpoints
        if win.shape[0] > self.model.in_features:
            win = win[: self.model.in_features]
        elif win.shape[0] < self.model.in_features:
            pad = np.zeros((self.model.in_features - win.shape[0], win.shape[1]), dtype=np.float32)
            win = np.concatenate([win, pad], axis=0)
        x = torch.from_numpy(win[None, ...]).to(self.device)
        out = self.model(x)
        p_ice = float(torch.sigmoid(out["ice_logit"])[0].item())
        p_queen = float(torch.sigmoid(out["queen_logit"])[0].item())
        return p_ice, p_queen

    def evaluate_ice_block(
        self,
        *,
        tracker: FlankFeatureTracker,
        t_battle: float,
        now_mono: float,
        ice_policy,
        health_width: float | None,
        confirmed_defenses: list[dict],
        dragon_hud_hp: float,
        ice_remaining: int,
        dragon_alive: bool,
        dragon_safe_for_ice: bool,
        p_ice_precomputed: float | None = None,
    ) -> tuple[bool, float, str]:
        """Return (should_cast, air_fire_score, reason)."""
        score = float(sum(2 if item["class"] in {"air_defense", "monolith", "inferno_tower", "firespitter", "scattershot", "spiky_tower", "revenge_tower", "guardian_longshot", "guardian_log_thrower"} else 1 for item in confirmed_defenses))
        if (not dragon_alive) or ice_remaining <= 0 or (not dragon_safe_for_ice):
            self._ice_consec = 0
            return False, score, "masked"
        t_since_last = (t_battle - tracker.last_ice_t) if tracker.last_ice_t is not None else 99.0
        if t_since_last < self.min_ice_spacing_s:
            self._ice_consec = 0
            return False, score, "spacing"

        # 1. Neural mode (with restrained critical HUD-HP survival backstop so Dragon never dies holding unused Ice Blocks!)
        if self.model is not None:
            p_ice = self.predict_probs(tracker)[0] if p_ice_precomputed is None else float(p_ice_precomputed)
            if p_ice >= self.ice_threshold:
                self._ice_consec += 1
            else:
                self._ice_consec = 0
            # Fire immediately on high confidence (>= th + 0.12) or 2 consecutive frames above threshold
            if p_ice >= (self.ice_threshold + 0.12) or self._ice_consec >= 2:
                self._ice_consec = 0
                return True, score, f"flank_nn_ice_p={p_ice:.2f}"
            # Critical HUD-HP burst survival backstop (e.g. 2 defending heroes + AD + X-Bow melting Dragon fast)
            if dragon_hud_hp > 0.0 and len(tracker.dragon_hp_hist) >= 2:
                vals = [v for t, v in tracker.dragon_hp_hist if (t_battle - t) <= 1.8 and v > 0.0]
                if len(vals) >= 2:
                    pk = max(vals)
                    cur = max(vals[-1], vals[-2])
                    drop = pk - cur
                    if (cur <= 0.48 and drop >= 0.18) or (cur <= 0.36 and drop >= 0.08):
                        self._ice_consec = 0
                        return True, max(score, 2.0), f"flank_nn_emerg_hp={int(round(cur*100))}pct_drop={int(round(drop*100))}pct_p={p_ice:.2f}"
            return False, score, f"flank_nn_hold_p={p_ice:.2f}"

        # 2. Training-only exploration bucket mode (overrides rule thresholds cleanly)
        if self.explore_bucket_ice in ICE_EXPLORE_PRESETS:
            drop_th, drop_cur_max, low_hp_th, low_pk_min, cd_s, tag = ICE_EXPLORE_PRESETS[self.explore_bucket_ice]
            if t_since_last < cd_s:
                return False, score, f"{tag}_cd"
            # Compute HUD HP peak/cur from tracker history
            if dragon_hud_hp > 0.0 and len(tracker.dragon_hp_hist) >= 2:
                vals = [v for t, v in tracker.dragon_hp_hist if (t_battle - t) <= 1.8 and v > 0.0]
                if len(vals) >= 2:
                    pk = max(vals)
                    cur = max(vals[-1], vals[-2])
                    if (pk - cur >= drop_th and cur <= drop_cur_max) or (cur <= low_hp_th and pk >= low_pk_min):
                        return True, max(score, 2.0), f"{tag}_hud_{int(round(cur*100))}pct"
            if self.explore_bucket_ice == 0 and score >= 3.0 and dragon_hud_hp <= 0.85 and len(confirmed_defenses) >= 2:
                return True, score, f"{tag}_fire_{int(score)}"
            if self.explore_bucket_ice == 1:
                ok, sc = ice_policy.evaluate(now_mono, health_width, confirmed_defenses, hud_hp_frac=dragon_hud_hp)
                return ok, float(sc), f"{tag}_rule"
            # Greedy bucket (2): only trigger on deeper drop/low HP above, or very low battlefield bar under heavy fire
            if self.explore_bucket_ice == 2 and health_width is not None and health_width <= 16 and dragon_hud_hp <= 0.52 and score >= 2.0:
                return True, score, f"{tag}_bar_{int(health_width)}"
            return False, score, f"{tag}_wait"

        # 3. Default standard rule fallback
        ok, sc = ice_policy.evaluate(now_mono, health_width, confirmed_defenses, hud_hp_frac=dragon_hud_hp)
        return ok, float(sc), "rule_ice_block"

    def evaluate_queen_ability(
        self,
        *,
        tracker: FlankFeatureTracker,
        t_battle: float,
        queen_deployed: bool,
        queen_deployed_at: float | None,
        queen_ability_ready: bool,
        queen_hud_hp: float,
        queen_hp_hist: list[tuple[float, float]],
        p_queen_precomputed: float | None = None,
    ) -> tuple[bool, str | None]:
        """Return (should_cast, reason)."""
        if (not queen_deployed) or (not queen_ability_ready) or queen_deployed_at is None:
            self._queen_consec = 0
            return False, None
        if (t_battle - queen_deployed_at) < 1.5 or queen_hud_hp <= 0.0:
            self._queen_consec = 0
            return False, None

        # 1. Neural mode
        if self.model is not None:
            p_q = self.predict_probs(tracker)[1] if p_queen_precomputed is None else float(p_queen_precomputed)
            if p_q >= self.queen_threshold:
                self._queen_consec += 1
            else:
                self._queen_consec = 0
            if p_q >= (self.queen_threshold + 0.12) or self._queen_consec >= 2:
                self._queen_consec = 0
                return True, f"flank_nn_queen_p={p_q:.2f}"
            return False, None

        # 2. Rule / Training-only exploration bucket mode
        if len(queen_hp_hist) < 2:
            return False, None
        peak_hp = max(v for _, v in queen_hp_hist)
        cur_hp = max(queen_hp_hist[-1][1], queen_hp_hist[-2][1])
        drop = peak_hp - cur_hp

        bkt = self.explore_bucket_queen if self.explore_bucket_queen in QUEEN_EXPLORE_PRESETS else 1
        drop_th, drop_cur_max, low_hp_th, low_pk_min, tag = QUEEN_EXPLORE_PRESETS[bkt]
        prefix = tag if self.explore_bucket_queen in QUEEN_EXPLORE_PRESETS else "queen"

        if len(queen_hp_hist) >= 3 and drop >= drop_th and cur_hp <= drop_cur_max:
            return True, f"{prefix}_rapid_drop_{int(round(drop * 100))}pct"
        if cur_hp <= low_hp_th and peak_hp >= low_pk_min:
            return True, f"{prefix}_low_hp_{int(round(cur_hp * 100))}pct"
        return False, None
