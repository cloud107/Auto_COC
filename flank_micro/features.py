"""10Hz temporal feature builder and trajectory recorder (`flank_micro.npz`) for Ice Block (14) & Queen Ability (8).

Spans BOTH Stage 1 (funnel) and Stage 2 (main push) seamlessly with a fixed 25-dim feature vector
and 20-frame (~2.0s at 10Hz) sliding temporal window.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from th19_threat_model import guardian_one_hot

FLANK_FEAT_DIM = 31
FLANK_WINDOW_LEN = 20  # ~2.0 seconds at 10Hz

FLANK_FEAT_NAMES = (
    "t_battle_norm",
    "is_stage2",
    "t_since_main_norm",
    "dragon_alive",
    "dragon_hud_hp",
    "dragon_hp_drop_05s",
    "dragon_hp_drop_15s",
    "dragon_bar_w_norm",
    "dragon_bar_valid",
    "air_fire_score_norm",
    "air_fire_count_norm",
    "ice_remaining_norm",
    "t_since_ice_norm",
    "dragon_dist_main_norm",
    "dragon_safe_for_ice",
    "dragon_dist_guard_norm",
    "dragon_dist_ehero_norm",
    "queen_deployed",
    "queen_ability_ready",
    "queen_hud_hp",
    "queen_hp_drop_05s",
    "queen_hp_drop_15s",
    "queen_deployed_dur_norm",
    "queen_dist_guard_norm",
    "queen_dist_ehero_norm",
    # Verified TH19 3-axis live threat + Guardian identity features (indices 25..30)
    "dragon_air_dps_norm",
    "dragon_lethal_cnt_norm",
    "queen_ground_dps_norm",
    "guardian_is_smasher",
    "guardian_is_log_thrower",
    "guardian_is_longshot",
)
assert len(FLANK_FEAT_NAMES) == FLANK_FEAT_DIM


def _hp_drop_over_window(hist: deque[tuple[float, float]], now: float, window_s: float, cur_hp: float) -> float:
    if cur_hp <= 0.0 or not hist:
        return 0.0
    vals = [v for t, v in hist if (now - t) <= window_s and v > 0.0]
    if not vals:
        return 0.0
    return float(np.clip(max(vals) - cur_hp, 0.0, 1.0))


class FlankFeatureTracker:
    """Maintains rolling 2.0s HP histories & 20-step temporal window for both live inference and recording."""

    def __init__(self, window_len: int = FLANK_WINDOW_LEN):
        self.window_len = int(window_len)
        self.dragon_hp_hist: deque[tuple[float, float]] = deque()
        self.queen_hp_hist: deque[tuple[float, float]] = deque()
        self.feat_window: deque[np.ndarray] = deque(maxlen=self.window_len)
        self.last_ice_t: float | None = None
        self.last_record_t: float = -1.0

    def reset_ice_history(self, now_battle: float) -> None:
        self.last_ice_t = float(now_battle)
        self.dragon_hp_hist.clear()

    def build_step(
        self,
        *,
        t_battle: float,
        is_stage2: bool,
        t_since_main: float,
        dragon_alive: bool,
        dragon_hud_hp: float,
        dragon_bar_w: float | None,
        air_fire_score: float,
        air_fire_count: int,
        ice_remaining: int,
        dragon_dist_main: float | None,
        dragon_safe_for_ice: bool,
        dragon_dist_guard: float | None,
        dragon_dist_ehero: float | None,
        queen_deployed: bool,
        queen_ability_ready: bool,
        queen_hud_hp: float,
        queen_deployed_at: float | None,
        queen_dist_guard: float | None,
        queen_dist_ehero: float | None,
        dragon_air_dps: float = 0.0,
        dragon_lethal_cnt: int = 0,
        queen_ground_dps: float = 0.0,
        guardian_name: str | None = None,
    ) -> np.ndarray:
        tb = float(max(0.0, t_battle))
        dhp = float(np.clip(dragon_hud_hp, 0.0, 1.0)) if dragon_alive else 0.0
        qhp = float(np.clip(queen_hud_hp, 0.0, 1.0)) if queen_deployed else 0.0

        if dragon_alive and dhp > 0.0:
            self.dragon_hp_hist.append((tb, dhp))
            while self.dragon_hp_hist and (tb - self.dragon_hp_hist[0][0]) > 2.2:
                self.dragon_hp_hist.popleft()
        if queen_deployed and qhp > 0.0:
            self.queen_hp_hist.append((tb, qhp))
            while self.queen_hp_hist and (tb - self.queen_hp_hist[0][0]) > 2.2:
                self.queen_hp_hist.popleft()

        d_drop_05 = _hp_drop_over_window(self.dragon_hp_hist, tb, 0.55, dhp)
        d_drop_15 = _hp_drop_over_window(self.dragon_hp_hist, tb, 1.60, dhp)
        q_drop_05 = _hp_drop_over_window(self.queen_hp_hist, tb, 0.55, qhp)
        q_drop_15 = _hp_drop_over_window(self.queen_hp_hist, tb, 1.60, qhp)

        bar_valid = 1.0 if (dragon_bar_w is not None and dragon_bar_w > 0.0) else 0.0
        bar_norm = float(np.clip(float(dragon_bar_w) / 40.0, 0.0, 1.0)) if bar_valid > 0.5 else 0.0

        t_since_ice = (tb - self.last_ice_t) if self.last_ice_t is not None else 30.0
        q_dur = max(0.0, tb - float(queen_deployed_at)) if (queen_deployed and queen_deployed_at is not None) else 0.0
        g_sm, g_lg, g_ls = guardian_one_hot(guardian_name)

        vec = np.array(
            [
                min(1.0, tb / 180.0),
                1.0 if is_stage2 else 0.0,
                min(1.0, max(0.0, float(t_since_main)) / 120.0) if is_stage2 else 0.0,
                1.0 if dragon_alive else 0.0,
                dhp,
                d_drop_05,
                d_drop_15,
                bar_norm,
                bar_valid,
                min(1.0, max(0.0, float(air_fire_score)) / 6.0),
                min(1.0, max(0.0, float(air_fire_count)) / 4.0),
                min(1.0, max(0.0, float(ice_remaining)) / 2.0),
                min(1.0, max(0.0, t_since_ice) / 30.0),
                min(1.0, float(dragon_dist_main) / 25.0) if (dragon_dist_main is not None) else 1.0,
                1.0 if dragon_safe_for_ice else 0.0,
                min(1.0, float(dragon_dist_guard) / 20.0) if (dragon_dist_guard is not None) else 1.0,
                min(1.0, float(dragon_dist_ehero) / 20.0) if (dragon_dist_ehero is not None) else 1.0,
                1.0 if queen_deployed else 0.0,
                1.0 if queen_ability_ready else 0.0,
                qhp,
                q_drop_05,
                q_drop_15,
                min(1.0, q_dur / 60.0),
                min(1.0, float(queen_dist_guard) / 20.0) if (queen_dist_guard is not None) else 1.0,
                min(1.0, float(queen_dist_ehero) / 20.0) if (queen_dist_ehero is not None) else 1.0,
                min(1.0, max(0.0, float(dragon_air_dps)) / 1200.0),
                min(1.0, max(0.0, float(dragon_lethal_cnt)) / 4.0),
                min(1.0, max(0.0, float(queen_ground_dps)) / 1000.0),
                g_sm,
                g_lg,
                g_ls,
            ],
            dtype=np.float32,
        )
        self.feat_window.append(vec)
        return vec

    def get_window_tensor(self) -> np.ndarray:
        """Return (FLANK_FEAT_DIM, FLANK_WINDOW_LEN) float32 temporal window, left-padded with oldest frame."""
        if not self.feat_window:
            return np.zeros((FLANK_FEAT_DIM, self.window_len), dtype=np.float32)
        arr = np.stack(list(self.feat_window), axis=0)  # (K, F)
        if len(arr) < self.window_len:
            pad = np.repeat(arr[:1], self.window_len - len(arr), axis=0)
            arr = np.concatenate([pad, arr], axis=0)
        return arr.T.astype(np.float32, copy=False)  # (F, W)


class FlankMicroRecorder:
    """Records 10Hz Stage 1 + Stage 2 flank-hero trajectories into `flank_micro.npz`."""

    def __init__(self, explore_bucket_ice: int = -1, explore_bucket_queen: int = -1):
        self.explore_bucket_ice = int(explore_bucket_ice)
        self.explore_bucket_queen = int(explore_bucket_queen)
        self.times: list[float] = []
        self.feats: list[np.ndarray] = []
        self.act_ice: list[int] = []
        self.act_queen: list[int] = []
        self.mask_ice: list[bool] = []
        self.mask_queen: list[bool] = []
        self.dragon_alive: list[bool] = []
        self.queen_alive: list[bool] = []

    def record(
        self,
        t_battle: float,
        feat: np.ndarray,
        *,
        act_ice: bool,
        act_queen: bool,
        mask_ice: bool,
        mask_queen: bool,
        dragon_alive: bool,
        queen_alive: bool,
    ) -> None:
        self.times.append(float(t_battle))
        self.feats.append(feat.astype(np.float32, copy=True))
        self.act_ice.append(1 if act_ice else 0)
        self.act_queen.append(1 if act_queen else 0)
        self.mask_ice.append(bool(mask_ice))
        self.mask_queen.append(bool(mask_queen))
        self.dragon_alive.append(bool(dragon_alive))
        self.queen_alive.append(bool(queen_alive))

    def mark_last_action(self, *, ice: bool = False, queen: bool = False) -> None:
        if not self.times:
            return
        if ice:
            self.act_ice[-1] = 1
        if queen:
            self.act_queen[-1] = 1

    def save(
        self,
        out_path: Path,
        *,
        final_destruction: int | None,
        final_stars: int | None,
        dragon_final_alive: bool,
        queen_final_alive: bool,
    ) -> int:
        n = len(self.times)
        if n == 0:
            return 0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(out_path),
            times=np.asarray(self.times, dtype=np.float32),
            feats=np.stack(self.feats, axis=0).astype(np.float32),
            act_ice=np.asarray(self.act_ice, dtype=np.int8),
            act_queen=np.asarray(self.act_queen, dtype=np.int8),
            mask_ice=np.asarray(self.mask_ice, dtype=bool),
            mask_queen=np.asarray(self.mask_queen, dtype=bool),
            dragon_alive=np.asarray(self.dragon_alive, dtype=bool),
            queen_alive=np.asarray(self.queen_alive, dtype=bool),
            final_destruction=np.int32(-1 if final_destruction is None else int(final_destruction)),
            final_stars=np.int32(-1 if final_stars is None else int(final_stars)),
            dragon_final_alive=np.bool_(dragon_final_alive),
            queen_final_alive=np.bool_(queen_final_alive),
            explore_bucket_ice=np.int32(self.explore_bucket_ice),
            explore_bucket_queen=np.int32(self.explore_bucket_queen),
        )
        return n
