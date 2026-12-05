"""Short-Horizon Greedy Credit-Assignment RL Fine-Tuning (Dense Rewards + Warmed Critic GAE + Slot-Weighted AWR + Frozen BC KL).

Solves the single-episode credit-assignment problem instead of grading every action with one flat final score:
  1. Per-Step Dense Environment Reward r_env[t] (10Hz):
       - Live destruction gain:       +0.80 * max(0, dest[t+1] - dest[t])
       - Town Hall demolition event:  +0.25 when s_map[t, 0] (TH) drops from alive -> dead
       - Core defense demolition:     +0.25 * normalized drop in s_map[:, 1] (core defense mass)
       - Terminal star & dest bonus:  +0.65 (3*), +0.15 (2*), -0.25 (0*) + 0.20 * (final_dest / 100)
  2. Action-Window Local Credit r_act[t] (measured over the 5-8s window immediately after each action):
       - Heal (slot 11):        +0.28 * (hurt_before - hurt_after) if it genuinely heals hurt troops & army lives;
                                -0.15 if wasted on healthy troops (<0.15) or fails to lower hurt_ratio
       - Warden Tome (slot 9):  Dedicated counterfactual death-risk proxy (`_score_warden_tome`):
                                  (a) Risk gate: requires real core fire density (s_map[:,1]), TH proximity/demolition
                                      (s_map[:,0]), or rapid pre-cast hurt_ratio spike (s_map[:,8]); outer low-fire
                                      early casts are penalized even if outer buildings fall.
                                  (b) Army survival & HP stabilization 5-8s post-cast (s_map[:,4] army_ratio & hurt);
                                      heavy core attrition is penalized even if Warden himself survives.
                                  (c) Core Tome + CC Rage (slot 17 within +-2.5s) burst synergy bonus.
       - CC Rage (slot 17):     Dedicated core burst reward (dest gain + core wipe + TH kill in 6s); -0.10 if low impact.
       - Freeze (slot 12):      Checks surviving core defense density (s_map[t, 1] / TH) within 4 tiles of cast grid
                                (empty freeze -> -0.22), penalizes <=6.5s overlap with RC Frost Flake (-0.20), and
                                rewards >7.0s staggered core control chain.
       - Overgrowth (slot 18):  +0.24 if army stays alive and advances; -0.18 if army stalls or gets wiped.
       - RC (10) / Revive (16): Rewards survival, stagger (>7s for RC), and progress; penalizes instant KO / overlap.
  3. Short-Horizon GAE(gamma=0.975, lam=0.90) with Critic Warm-Up:
       - Before computing GAE, freeze encoder + policy heads and warm up `value_head` for 2 epochs on the new
         gamma=0.975 discounted returns G_t to eliminate opening 0-10s GAE scale inflation.
       - Slot-specific AWR advantage blending:
           * Short-horizon micro slots (9, 10, 11, 12, 13, 15, 17): 50% r_act_norm + 30% gae_norm + 20% ep_norm
           * Medium-horizon planning slots (16, 18):                45% r_act_norm + 20% gae_norm + 35% ep_norm
       - Hard safety cap: any action with r_act < 0 has final AWR_w strictly capped at <= 0.70.
  4. Frozen BC Reference KL Anchor KL(pi_ref || pi_theta) prevents catastrophic forgetting on small rollout batches.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset import BattleTrajectoryDataset, GRID_SIZE, apply_d4_batch_gpu, discover_trajectories
from .eval_offline import SLOT_NAMES
from .policy_net import FactorizedBattlePolicy
from .train_bc import evaluate, gaussian_grid_loss, masked_slot_loss

# Slot-group advantage weights: (r_act_norm, gae_norm, ep_norm)
SHORT_HORIZON_SLOTS = frozenset({9, 10, 11, 12, 13, 15, 17})
MED_HORIZON_SLOTS = frozenset({16, 18})
SHORT_HORIZON_WEIGHTS = (0.50, 0.30, 0.20)
MED_HORIZON_WEIGHTS = (0.45, 0.20, 0.35)
NOOP_GAE_WEIGHT = 0.60
BAD_ACT_MAX_WEIGHT = 0.70


def rl_terminal_bonus(dest: float, stars: int) -> float:
    """Terminal star + final destruction reward added at the final tick t = T-1."""
    r = 0.20 * (float(dest) / 100.0)
    if stars >= 3:
        r += 0.65
    elif stars == 2:
        r += 0.15
    elif stars == 0:
        r -= 0.25
    return r


def rl_episode_return(dest: float, stars: int) -> float:
    """Scalar episode outcome return for per-layout baseline centering."""
    r = float(dest) / 100.0
    if stars >= 3:
        r += 0.65
    elif stars == 2:
        r += 0.15
    elif stars == 0:
        r -= 0.25
    return r


def _layout_key(path_str: str) -> str | None:
    norm = path_str.replace("\\", "/")
    m = re.search(r"((?:acc[AB]-)?layout-\d+)", norm)
    if not m:
        return None
    key = m.group(1)
    # Distinguish legacy dev2 (Account A) vs dev3 (Account B) folders when no accA-/accB- prefix is present
    if not key.startswith("acc"):
        if "dev2" in norm:
            key = f"accA-{key}"
        elif "dev3" in norm:
            key = f"accB-{key}"
    return key


_GRID_YY, _GRID_XX = np.mgrid[:GRID_SIZE, :GRID_SIZE]


def _idx_at_dt(times: np.ndarray, t: int, dt_s: float) -> int:
    """Return index in [0, len(times)-1] corresponding to exact real wall-clock offset `times[t] + dt_s`."""
    target = float(times[t]) + float(dt_s)
    idx = int(np.searchsorted(times, target, side="left"))
    return max(0, min(len(times) - 1, idx))


def _score_warden_tome(
    t: int,
    t_len: int,
    times: np.ndarray,
    s_map: np.ndarray,
    a_slot: np.ndarray,
    dest_mono: np.ndarray,
    th_alive: np.ndarray,
    core_mass_mono: np.ndarray,
    core_init: float,
    army_mass: np.ndarray,
    hero_hps: np.ndarray,
    *,
    incoming_dps: np.ndarray | None = None,
) -> float:
    """Counterfactual burst-risk proxy for Grand Warden Eternal Tome (slot == 9).

    Completely removes noisy single-frame HP-bar `hurt_ratio`; evaluates:
      1. Pre-cast unfrozen incoming DPS peak (`total_dps` / `splash_dps`) + live core fire + TH proximity
         (outer low-DPS early casts are penalized regardless of outer building destruction).
      2. Post-cast 5-8s main-army survival & Warden survival + 6s core demolition burst.
      3. Core "Warden Tome + CC Rage (slot 17)" (+-2.5 real seconds) synergy bonus.
    """
    am = s_map[t, 4]
    asum = float(am.sum())
    if asum > 1e-4:
        ac = float((am * _GRID_XX).sum() / asum)
        ar = float((am * _GRID_YY).sum() / asum)
    else:
        ac, ar = GRID_SIZE * 0.5, GRID_SIZE * 0.5

    r0, r1 = max(0, int(round(ar)) - 7), min(GRID_SIZE, int(round(ar)) + 8)
    c0, c1 = max(0, int(round(ac)) - 7), min(GRID_SIZE, int(round(ac)) + 8)
    local_core = float(s_map[t, 1, r0:r1, c0:c1].sum())
    core_fire = float(np.clip((local_core - 30.0) / 110.0, 0.0, 1.0))

    t_end5 = _idx_at_dt(times, t, 5.0)
    t_end6 = _idx_at_dt(times, t, 6.0)
    t_end8 = _idx_at_dt(times, t, 8.0)
    dest_gain_6s = float(dest_mono[t_end6] - dest_mono[t])
    core_drop_6s = float(max(0.0, core_mass_mono[t] - core_mass_mono[t_end6])) / core_init
    th_fell_8s = bool(th_alive[t] and (not th_alive[t_end8]))

    if th_alive[t]:
        th_r, th_c = np.unravel_index(int(np.argmax(s_map[t, 0])), (GRID_SIZE, GRID_SIZE))
        dist_th = float(np.hypot(ac - th_c, ar - th_r))
    else:
        dist_th = 99.0

    if (th_alive[t] and dist_th <= 9.5) or th_fell_8s:
        th_threat = 1.0
    elif th_alive[t] and dist_th <= 14.0:
        th_threat = 0.5
    else:
        th_threat = 0.0

    # Live Enemy Guardian (Ch 9) & Defending Enemy Heroes (Ch 10) threat around main army centroid
    # Guardian (Smasher/Longshot/Log Thrower) is one of the deadliest burst threats to our army!
    g_alive_t = float(s_map[t, 9].max()) >= 0.25 if s_map.shape[1] > 9 else False
    guardian_fell_8s = bool(g_alive_t and (float(s_map[t_end8, 9].max()) < 0.25)) if s_map.shape[1] > 9 else False
    dist_g = 99.0
    if g_alive_t:
        g_r, g_c = np.unravel_index(int(np.argmax(s_map[t, 9])), (GRID_SIZE, GRID_SIZE))
        dist_g = float(np.hypot(ac - g_c, ar - g_r))
    guardian_close = bool(g_alive_t and dist_g <= 6.5)
    guardian_near = bool(g_alive_t and dist_g <= 9.5)
    if guardian_close or guardian_fell_8s:
        guardian_threat = 1.0
    elif guardian_near:
        guardian_threat = 0.70
    else:
        guardian_threat = 0.0

    ehero_near_max = 0.0
    ehero_near_sum = 0.0
    if s_map.shape[1] > 10:
        er0, er1 = max(0, int(round(ar)) - 8), min(GRID_SIZE, int(round(ar)) + 9)
        ec0, ec1 = max(0, int(round(ac)) - 8), min(GRID_SIZE, int(round(ac)) + 9)
        eyy = _GRID_YY[er0:er1, ec0:ec1] - ar
        exx = _GRID_XX[er0:er1, ec0:ec1] - ac
        ecirc = (eyy * eyy + exx * exx) <= 64.0  # 8-tile combat radius around main army
        if ecirc.any():
            eh_vals = s_map[t, 10, er0:er1, ec0:ec1][ecirc]
            ehero_near_max = float(eh_vals.max())
            ehero_near_sum = float(eh_vals.sum())
    has_ehero_near = ehero_near_max >= 0.25
    hero_threat = float(np.clip(ehero_near_sum / 14.0, 0.25, 0.75)) if has_ehero_near else 0.0

    has_dps = incoming_dps is not None and len(incoming_dps) == t_len
    if has_dps:
        pk_lo = _idx_at_dt(times, t, -1.0)
        dps_peak_1s = float(incoming_dps[pk_lo : t + 1, 0].max())
        splash_peak_1s = float(incoming_dps[pk_lo : t + 1, 1].max())
        dps_risk = (
            0.55 * float(np.clip((dps_peak_1s - 280.0) / 720.0, 0.0, 1.0))
            + 0.45 * float(np.clip((splash_peak_1s - 160.0) / 500.0, 0.0, 1.0))
        )
        risk = float(np.clip(
            0.45 * dps_risk + 0.20 * core_fire + 0.25 * th_threat + 0.35 * guardian_threat + 0.15 * hero_threat,
            0.0, 1.0,
        ))
        if (
            dps_peak_1s < 340.0
            and local_core < 45.0
            and th_threat < 0.5
            and guardian_threat < 0.5
            and hero_threat < 0.30
        ):
            return float(np.clip(-0.18 + 0.15 * risk, -0.18, -0.06))
    else:
        risk = float(np.clip(
            0.55 * core_fire + 0.35 * th_threat + 0.38 * guardian_threat + 0.16 * hero_threat,
            0.0, 1.0,
        ))
        if local_core < 45.0 and th_threat < 0.5 and guardian_threat < 0.5 and hero_threat < 0.30:
            return float(np.clip(-0.18 + 0.15 * risk, -0.18, -0.06))

    # 2. Main-army survival 5-8s after Tome (not just Warden himself!)
    base_lo = _idx_at_dt(times, t, -0.4)
    army_base = max(float(army_mass[base_lo : t + 1].mean()), 1e-3)
    lo5, hi8 = t_end5, min(t_len, t_end8 + 1)
    army_ratio_58 = float(army_mass[lo5:hi8].mean()) / army_base if hi8 > lo5 else 1.0
    warden_alive_5s = float(hero_hps[t_end5, 2]) > 0.05

    if army_ratio_58 < 0.55:
        attrition_pen = -0.20 + 0.22 * (army_ratio_58 / 0.55)
        if not warden_alive_5s:
            attrition_pen -= 0.06
        return float(np.clip(attrition_pen, -0.24, -0.06))

    surv_term = float(np.clip((army_ratio_58 - 0.55) / 0.55, 0.0, 1.0))
    burst_term = float(np.clip(
        0.9 * dest_gain_6s + 0.9 * core_drop_6s + (0.18 if th_fell_8s else 0.0) + (0.12 if guardian_fell_8s else 0.0),
        0.0, 0.38,
    ))
    score = (0.28 * surv_term + 0.52 * burst_term) * (0.30 + 0.70 * risk) - 0.07 * (1.0 - risk)
    # Explicit high-priority bonus for protecting army through Enemy Guardian & Defending Heroes
    if army_ratio_58 >= 0.65:
        if guardian_fell_8s:
            score += 0.12
        elif guardian_close:
            score += 0.09
        elif guardian_near:
            score += 0.06
        if has_ehero_near:
            score += float(np.clip(0.045 * (ehero_near_sum / 12.0), 0.02, 0.055))
    if not warden_alive_5s:
        score -= 0.08
    if dest_gain_6s < 0.02 and (not th_fell_8s) and (not guardian_fell_8s):
        score -= 0.08

    # 3. Core "Warden Tome + CC Rage (slot 17)" synergy bonus (exact +-3.0 real seconds!)
    # Strictly gated on real high-threat engagement (core/TH/Guardian/Enemy Heroes) so early outer casts cannot game it.
    rage_ticks = np.flatnonzero(a_slot == 17)
    has_rage_synergy = bool(len(rage_ticks) > 0 and np.min(np.abs(times[rage_ticks] - times[t])) <= 3.0)
    if (
        has_rage_synergy
        and (risk >= 0.48 or local_core >= 50.0 or th_threat >= 0.5 or guardian_threat >= 0.65)
        and army_ratio_58 >= 0.65
        and (dest_gain_6s >= 0.06 or core_drop_6s >= 0.08 or th_fell_8s or guardian_threat >= 0.65)
    ):
        score += 0.14

    return float(np.clip(score, -0.24, 0.46))


def compute_dense_step_rewards(ep: dict) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-step dense rewards r_env[t] and action-window local credit r_act[t] using exact wall-clock times.

    Returns (r_env, r_act), each shape (T,) float32.
    """
    s_map = ep["s_map"].astype(np.float32)  # (T, 13, 44, 44)
    s_vec = ep["s_vec"].astype(np.float32)  # (T, 28)
    a_slot = ep["a_slot"]                   # (T,)
    t_len = len(a_slot)
    if "times" in ep and len(ep["times"]) == t_len:
        times = np.asarray(ep["times"], dtype=np.float32)
    else:
        times = (s_vec[:, 0] * 180.0).astype(np.float32)

    r_env = np.zeros(t_len, dtype=np.float32)
    r_act = np.zeros(t_len, dtype=np.float32)
    if t_len == 0:
        return r_env, r_act

    # 1. Per-frame telemetry series
    dest_live = np.clip(s_vec[:, 1], 0.0, 1.0)
    # Enforce monotonic live destruction curve to eliminate single-frame perception jitter
    dest_mono = np.maximum.accumulate(dest_live)
    th_alive = s_map[:, 0].max(axis=(1, 2)) > 0.25
    core_mass = s_map[:, 1].sum(axis=(1, 2))
    core_mass_mono = np.minimum.accumulate(core_mass)
    core_init = max(float(core_mass_mono[0]), 1e-3)
    army_mass = s_map[:, 4].sum(axis=(1, 2))
    hurt_curve = s_map[:, 8].max(axis=(1, 2))
    # Hero HPs in s_vec[:, 24:28] = [Dragon(7), Queen(8), Warden(9), RC(10)]
    hero_hps = s_vec[:, 24:28] if s_vec.shape[1] >= 28 else np.zeros((t_len, 4), dtype=np.float32)

    # 2. Dense environment step rewards
    if t_len > 1:
        d_dest = np.maximum(0.0, dest_mono[1:] - dest_mono[:-1])
        r_env[:-1] += 0.80 * d_dest
        d_core = np.maximum(0.0, core_mass_mono[:-1] - core_mass_mono[1:]) / core_init
        r_env[:-1] += 0.25 * d_core
        th_killed = th_alive[:-1] & (~th_alive[1:])
        if th_killed.any():
            first_kill = int(np.flatnonzero(th_killed)[0])
            r_env[first_kill] += 0.25

    r_env[-1] += rl_terminal_bonus(ep["dest"], ep["stars"])

    # Optional live incoming DPS array (T, 3) = [total_dps, splash_dps, eff_dps] saved by post-Stage-1 trajectories
    inc_dps = ep.get("incoming_dps")
    has_dps = inc_dps is not None and len(inc_dps) == t_len
    damage_load_curve = s_map[:, 8].max(axis=(1, 2))  # Ch 8 = gated damage-load integral [0, 1] on new trajectories

    # Pre-index cast ticks for exact real-second overlap / synergy checks
    tome_ticks = np.flatnonzero(a_slot == 9)
    rc_ticks = np.flatnonzero(a_slot == 10)
    heal_ticks = np.flatnonzero(a_slot == 11)
    frz_ticks = np.flatnonzero(a_slot == 12)
    a_grid = ep.get("a_grid")
    freeze_empty_flags = np.zeros(t_len, dtype=bool)
    og_th_seal_flags = np.zeros(t_len, dtype=bool)
    rage_empty_flags = np.zeros(t_len, dtype=bool)

    # 3. Action-specific local credit over the immediate 5-8s post-action window (exact real wall-clock seconds!)
    for t in range(t_len):
        s = int(a_slot[t])
        if s == 0:
            continue
        t_end5 = _idx_at_dt(times, t, 5.0)
        t_end6 = _idx_at_dt(times, t, 6.0)
        dest_gain_6s = float(dest_mono[t_end6] - dest_mono[t])
        core_drop_6s = float(max(0.0, core_mass_mono[t] - core_mass_mono[t_end6])) / core_init
        th_fell_6s = bool(th_alive[t] and (not th_alive[t_end6]))
        army_t = max(float(army_mass[t]), 1e-3)
        army_ratio_5s = float(army_mass[t_end5]) / army_t
        am_t = s_map[t, 4]
        am_sum = float(am_t.sum())
        if am_sum > 1e-4:
            ac_t = float((am_t * _GRID_XX).sum() / am_sum)
            ar_t = float((am_t * _GRID_YY).sum() / am_sum)
        else:
            ac_t, ar_t = GRID_SIZE * 0.5, GRID_SIZE * 0.5

        if s == 11:  # Healing Spell: DPS + gated damage-load credit + anti-Tome/anti-Heal overlap (NO hurt_ratio!)
            lo_a, hi_a = _idx_at_dt(times, t, 1.5), min(t_len, _idx_at_dt(times, t, 5.5) + 1)
            army_alive_after = float(army_mass[lo_a:hi_a].mean()) > 0.5 if hi_a > lo_a else True
            hc = int(a_grid[t, 0]) if (a_grid is not None and t < len(a_grid)) else -1
            hr = int(a_grid[t, 1]) if (a_grid is not None and t < len(a_grid)) else -1
            if 0 <= hc < GRID_SIZE and 0 <= hr < GRID_SIZE:
                r0, r1 = max(0, hr - 7), min(GRID_SIZE, hr + 8)
                c0, c1 = max(0, hc - 7), min(GRID_SIZE, hc + 8)
                heal_local_core = float(s_map[t, 1, r0:r1, c0:c1].sum())
                active_heal_here = float(s_map[t, 11, hr, hc]) > 0.15
            else:
                heal_local_core = 0.0
                active_heal_here = False
            overlaps_tome = any(0.0 <= float(times[t] - times[wt]) <= 7.5 for wt in tome_ticks)
            overlaps_prev_heal = active_heal_here or any(
                0.0 < float(times[t] - times[ht]) <= 8.5 for ht in heal_ticks if ht < t
            )
            if overlaps_tome or overlaps_prev_heal:
                r_act[t] = -0.14  # Wasted Heal during Tome invulnerability or stacked onto active Heal
            elif has_dps:
                dl_now = float(damage_load_curve[_idx_at_dt(times, t, -0.5) : t + 1].max())
                splash_now = float(inc_dps[_idx_at_dt(times, t, -1.0) : t + 1, 1].max())
                if splash_now < 160.0 and dl_now < 0.28 and heal_local_core < 35.0:
                    r_act[t] = -0.12  # Low incoming splash DPS & low damage load -> wasted Heal
                elif (not army_alive_after) or army_ratio_5s < 0.30:
                    r_act[t] = -0.10  # Missed army or troops wiped under Heal
                elif (dl_now >= 0.38 or splash_now >= 300.0) and army_ratio_5s >= 0.55 and dest_gain_6s >= 0.04:
                    load_term = float(np.clip(0.55 * dl_now + 0.45 * np.clip(splash_now / 600.0, 0.0, 1.0), 0.0, 1.0))
                    r_act[t] = float(np.clip(0.10 + 0.16 * load_term + 0.50 * dest_gain_6s, 0.08, 0.32))
                else:
                    r_act[t] = float(np.clip(0.03 + 0.35 * dest_gain_6s, 0.02, 0.14))
            else:
                # Fallback for older trajectories without `incoming_dps`: use core-fire density + survival (never old hurt_ratio)
                if heal_local_core < 32.0 and dest_gain_6s < 0.04:
                    r_act[t] = -0.12
                elif (not army_alive_after) or army_ratio_5s < 0.30:
                    r_act[t] = -0.10
                elif heal_local_core >= 50.0 and army_ratio_5s >= 0.55 and dest_gain_6s >= 0.04:
                    core_term = float(np.clip((heal_local_core - 30.0) / 110.0, 0.0, 1.0))
                    r_act[t] = float(np.clip(0.08 + 0.14 * core_term + 0.45 * dest_gain_6s, 0.06, 0.28))
                else:
                    r_act[t] = float(np.clip(0.03 + 0.30 * dest_gain_6s, 0.02, 0.12))

        elif s == 9:  # Grand Warden Eternal Tome: live DPS burst peak + TH/core contact + survival + Rage synergy
            r_act[t] = _score_warden_tome(
                t, t_len, times, s_map, a_slot, dest_mono, th_alive,
                core_mass_mono, core_init, army_mass, hero_hps,
                incoming_dps=inc_dps,
            )

        elif s == 17:  # CC Rage Spell: 5.5-tile live TH/core/Guardian/EnemyHero coverage + core_drop_6s + DPS plunge + Tome (±3s) sync (NO d_edge, NO dest_gain_6s!)
            rc_g = int(a_grid[t, 0]) if (a_grid is not None and t < len(a_grid)) else -1
            rr_g = int(a_grid[t, 1]) if (a_grid is not None and t < len(a_grid)) else -1
            if 0 <= rc_g < GRID_SIZE and 0 <= rr_g < GRID_SIZE:
                r0, r1 = max(0, rr_g - 6), min(GRID_SIZE, rr_g + 7)
                c0, c1 = max(0, rc_g - 6), min(GRID_SIZE, rc_g + 7)
                sub_yy = _GRID_YY[r0:r1, c0:c1] - rr_g
                sub_xx = _GRID_XX[r0:r1, c0:c1] - rc_g
                circ5 = (sub_yy * sub_yy + sub_xx * sub_xx) <= 30.25  # 5.5t radius (5t Rage + 0.5t cell center tolerance)
                rage_th_max = float(s_map[t, 0, r0:r1, c0:c1][circ5].max()) if circ5.any() else 0.0
                rage_core_sum = float(s_map[t, 1, r0:r1, c0:c1][circ5].sum()) if circ5.any() else 0.0
                rage_core_max = float(s_map[t, 1, r0:r1, c0:c1][circ5].max()) if circ5.any() else 0.0
                rage_guard_max = (
                    float(s_map[t, 9, r0:r1, c0:c1][circ5].max()) if (circ5.any() and s_map.shape[1] > 9) else 0.0
                )
                rage_ehero_max = (
                    float(s_map[t, 10, r0:r1, c0:c1][circ5].max()) if (circ5.any() and s_map.shape[1] > 10) else 0.0
                )
                rage_ehero_sum = (
                    float(s_map[t, 10, r0:r1, c0:c1][circ5].sum()) if (circ5.any() and s_map.shape[1] > 10) else 0.0
                )
            else:
                rage_th_max, rage_core_sum, rage_core_max = 0.0, 0.0, 0.0
                rage_guard_max, rage_ehero_max, rage_ehero_sum = 0.0, 0.0, 0.0

            has_th5 = rage_th_max >= 0.25
            has_guard5 = rage_guard_max >= 0.25
            has_ehero5 = rage_ehero_max >= 0.25
            guard_fell_6s = bool(
                s_map.shape[1] > 9 and float(s_map[t, 9].max()) >= 0.25 and float(s_map[t_end6, 9].max()) < 0.25
            )
            has_tome_syn = bool(len(tome_ticks) > 0 and np.min(np.abs(times[tome_ticks] - times[t])) <= 3.0)
            dps_t = 0.0
            dps_drop_bonus = 0.0
            if has_dps:
                dps_t = float(inc_dps[_idx_at_dt(times, t, -0.5) : t + 1, 0].max())
                dps_after = float(inc_dps[_idx_at_dt(times, t, 4.5) : min(t_len, t_end6 + 1), 0].mean())
                if dps_t >= 550.0:
                    dps_drop_frac = max(0.0, dps_t - dps_after) / max(350.0, dps_t)
                    dps_drop_bonus = float(np.clip(0.14 * dps_drop_frac, 0.0, 0.12))

            # Unambiguous outer-trash / empty Rage (no live TH, no live Guardian, & sparse core/hero threat; zero d_edge bias!)
            is_empty_rage = (not has_th5) and (not has_guard5) and (
                ((not has_ehero5) and rage_core_sum < 8.0)
                or (
                    (not has_ehero5)
                    and rage_core_sum < 18.0
                    and rage_core_max < 0.65
                    and (not has_tome_syn)
                    and (dps_t < 900.0 or core_drop_6s < 0.16)
                )
                or (has_ehero5 and rage_core_sum < 4.0 and dps_t < 450.0 and (not has_tome_syn))
            )
            is_weak_rage = (not has_th5) and (not th_fell_6s) and (not has_guard5) and (not guard_fell_6s) and (
                ((not has_ehero5) and rage_core_sum < 26.0 and (not has_tome_syn) and core_drop_6s < 0.18)
                or (has_dps and dps_t < 420.0 and rage_core_sum < 32.0 and (not has_ehero5) and (not has_tome_syn))
            )

            if is_empty_rage:
                rage_empty_flags[t] = True
                r_act[t] = -0.18  # Triggers AWR_w=0.0 + Unlikelihood suppression for clear outer-trash / empty Rage
            elif is_weak_rage:
                r_act[t] = -0.09  # Mild negative credit (capped <= 0.70, no Unlikelihood)
            else:
                core_dens_bonus = float(np.clip((rage_core_sum - 24.0) / 150.0, 0.0, 0.08)) if rage_core_sum >= 26.0 else 0.0
                th_bonus = 0.16 if th_fell_6s else (0.07 if has_th5 else 0.0)
                guard_bonus = 0.16 if guard_fell_6s else (0.12 if has_guard5 else 0.0)
                ehero_bonus = float(np.clip(0.06 * (rage_ehero_sum / 12.0), 0.025, 0.07)) if has_ehero5 else 0.0
                # Gate map-wide core_drop_6s by actual local target coverage inside the 5.5t Rage circle
                # so flank Dragon/Queen kills cannot inflate a marginal outer-edge Rage!
                local_cov = (
                    1.0 if (has_th5 or has_guard5 or rage_core_sum >= 38.0)
                    else (0.65 if (has_ehero5 or rage_core_sum >= 22.0) else 0.30)
                )
                # Gate Tome sync bonus on real high-value target (TH / Guardian / Enemy Heroes / dense core)
                has_real_target = has_th5 or has_guard5 or has_ehero5 or (rage_core_sum >= 28.0)
                tome_bonus = 0.10 if (has_tome_syn and has_real_target) else 0.0
                burst = 0.75 * core_drop_6s * local_cov + core_dens_bonus + dps_drop_bonus + th_bonus + guard_bonus + ehero_bonus + tome_bonus
                if burst >= 0.15 or th_fell_6s or has_guard5 or (has_tome_syn and has_real_target):
                    r_act[t] = float(np.clip(burst, 0.06, 0.42))
                else:
                    r_act[t] = float(np.clip(burst - 0.08, -0.09, 0.10))

        elif s == 12:  # Freeze Spell: check live core defense density within 4 tiles + exact real-second stagger vs RC!
            dt_rc = float(np.min(np.abs(times[rc_ticks] - times[t]))) if len(rc_ticks) > 0 else 99.0
            fc = int(a_grid[t, 0]) if (a_grid is not None and t < len(a_grid)) else -1
            fr = int(a_grid[t, 1]) if (a_grid is not None and t < len(a_grid)) else -1
            if 0 <= fc < GRID_SIZE and 0 <= fr < GRID_SIZE:
                r0, r1 = max(0, fr - 4), min(GRID_SIZE, fr + 5)
                c0, c1 = max(0, fc - 4), min(GRID_SIZE, fc + 5)
                sub_yy = _GRID_YY[r0:r1, c0:c1] - fr
                sub_xx = _GRID_XX[r0:r1, c0:c1] - fc
                circ4 = (sub_yy * sub_yy + sub_xx * sub_xx) <= 16.0
                frz_core_sum = float(s_map[t, 1, r0:r1, c0:c1][circ4].sum())
                frz_core_max = float(s_map[t, 1, r0:r1, c0:c1][circ4].max()) if circ4.any() else 0.0
                frz_th_max = float(s_map[t, 0, r0:r1, c0:c1][circ4].max()) if circ4.any() else 0.0
            else:
                frz_core_sum, frz_core_max, frz_th_max = 0.0, 0.0, 0.0
            is_empty_freeze = (frz_core_sum < 1.5) and (frz_core_max < 0.25) and (frz_th_max < 0.25)
            if is_empty_freeze:
                freeze_empty_flags[t] = True
                # Empty Freeze (no surviving core defense or live TH within 4 tiles of cast grid) -> negative credit
                r_act[t] = -0.24 if dt_rc <= 6.5 else -0.22
            elif dt_rc <= 6.5:
                # Overlapping Freeze on top of RC Frost Flake wastes Freeze duration!
                r_act[t] = -0.20
            elif dest_gain_6s < 0.02 or army_ratio_5s < 0.30:
                r_act[t] = -0.12
            else:
                core_cov_bonus = float(np.clip(frz_core_sum / 25.0, 0.0, 0.06))
                base_frz = float(
                    np.clip(0.8 * dest_gain_6s + 0.10 * min(1.0, army_ratio_5s) + core_cov_bonus, 0.04, 0.24)
                )
                stagger_bonus = 0.14 if (dt_rc > 7.0 and (dest_gain_6s >= 0.05 or core_drop_6s >= 0.06)) else 0.0
                r_act[t] = float(np.clip(base_frz + stagger_bonus, -0.24, 0.36))

        elif s == 18:  # CC Overgrowth: hard-penalize sealing live TH (d_th<=8.5t), reward clean flank defense seal!
            oc = int(a_grid[t, 0]) if (a_grid is not None and t < len(a_grid)) else -1
            or_ = int(a_grid[t, 1]) if (a_grid is not None and t < len(a_grid)) else -1
            d_th = 99.0
            d_army = 99.0
            og_core_sum = 0.0
            if 0 <= oc < GRID_SIZE and 0 <= or_ < GRID_SIZE:
                d_army = float(np.hypot(oc + 0.5 - ac_t, or_ + 0.5 - ar_t))
                if th_alive[t]:
                    th_r, th_c = np.unravel_index(int(np.argmax(s_map[t, 0])), (GRID_SIZE, GRID_SIZE))
                    d_th = float(np.hypot(oc - th_c, or_ - th_r))
                r0, r1 = max(0, or_ - 7), min(GRID_SIZE, or_ + 8)
                c0, c1 = max(0, oc - 7), min(GRID_SIZE, oc + 8)
                sub_yy = _GRID_YY[r0:r1, c0:c1] - or_
                sub_xx = _GRID_XX[r0:r1, c0:c1] - oc
                circ7 = (sub_yy * sub_yy + sub_xx * sub_xx) <= 49.0
                og_core_sum = float(s_map[t, 1, r0:r1, c0:c1][circ7].sum())
            if th_alive[t] and d_th <= 8.5:
                # Severe blunder: sealed off live Town Hall for 26s -> causes 1-star bypass -> AWR_w=0 + Unlikelihood!
                og_th_seal_flags[t] = True
                r_act[t] = -0.25
            elif dest_gain_6s < 0.02:
                r_act[t] = -0.18
            elif army_ratio_5s < 0.30:
                r_act[t] = -0.14
            else:
                flank_bonus = (
                    0.08 if ((not th_alive[t] or d_th > 9.0) and d_army >= 7.5 and og_core_sum >= 8.0) else 0.0
                )
                r_act[t] = float(np.clip(0.8 * dest_gain_6s + 0.10 * min(1.0, army_ratio_5s) + flank_bonus, 0.04, 0.30))

        elif s == 10:  # Royal Champion Ability (Frost Flake): reward survival + exact real-second staggered (>7s) freeze chain
            dt_frz = float(np.min(np.abs(times[frz_ticks] - times[t]))) if len(frz_ticks) > 0 else 99.0
            alive_5s = float(hero_hps[t_end5, 3]) > 0.05
            if dt_frz <= 6.5 and float(hero_hps[t, 3]) > 0.35:
                # Non-emergency RC Frost Flake overlapping Freeze Spell within +-6.5s -> double-freeze waste!
                r_act[t] = -0.18
            elif not alive_5s:
                r_act[t] = -0.12
            elif dest_gain_6s >= 0.04:
                base_rc = float(np.clip(0.08 + 0.6 * dest_gain_6s, 0.06, 0.20))
                stagger_bonus = 0.12 if (dt_frz > 7.0 and (dest_gain_6s >= 0.05 or core_drop_6s >= 0.06)) else 0.0
                r_act[t] = float(np.clip(base_rc + stagger_bonus, -0.18, 0.32))
            else:
                r_act[t] = 0.03

        elif s == 16:  # Revive Spell
            alive_5s = float(hero_hps[t_end5, 0]) > 0.05
            if alive_5s and dest_gain_6s >= 0.04:
                r_act[t] = float(np.clip(0.10 + 0.6 * dest_gain_6s, 0.08, 0.22))
            elif not alive_5s:
                r_act[t] = -0.12
            else:
                r_act[t] = 0.03

        elif s in (13, 15):  # Totem (13) / Poison (15): reward army preservation & push past Guardian
            if army_ratio_5s >= 0.45 and dest_gain_6s >= 0.04:
                r_act[t] = float(np.clip(0.06 + 0.6 * dest_gain_6s, 0.05, 0.20))
            elif army_ratio_5s < 0.25:
                r_act[t] = -0.10

    ep["freeze_empty_flags"] = freeze_empty_flags
    ep["og_th_seal_flags"] = og_th_seal_flags
    ep["rage_empty_flags"] = rage_empty_flags
    return r_env, r_act


def precompute_short_horizon_returns(ds: BattleTrajectoryDataset, gamma: float = 0.975) -> None:
    """Precompute dense rewards (r_env, r_act, r_tot) and Monte Carlo discounted returns G_t for Critic warm-up & GAE."""
    for ep in ds.episodes:
        r_env, r_act = compute_dense_step_rewards(ep)
        r_tot = r_env + r_act
        t_len = len(r_tot)
        g_ret = np.zeros(t_len, dtype=np.float32)
        running_g = 0.0
        for t in range(t_len - 1, -1, -1):
            running_g = float(r_tot[t]) + gamma * running_g
            g_ret[t] = running_g
        ep["r_env"] = r_env
        ep["r_act"] = r_act
        ep["r_tot"] = r_tot
        ep["step_returns"] = g_ret


@torch.no_grad()
def _extract_episode_latents(
    model: FactorizedBattlePolicy,
    ds: BattleTrajectoryDataset,
    device: torch.device,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    """Extract frozen encoder `joint_z` latents once in low-VRAM fp16 chunks for fast Critic warm-up & calibration."""
    model.eval()
    use_amp = device.type == "cuda"
    zs: list[torch.Tensor] = []
    gs: list[torch.Tensor] = []
    spans: list[tuple[int, int]] = []
    offset = 0
    for ep in ds.episodes:
        g_ret = ep["step_returns"]
        t_len = len(g_ret)
        if t_len == 0:
            spans.append((offset, offset))
            continue
        s_map_np = ep["s_map"]
        s_vec_np = ep["s_vec"]
        ep_z: list[torch.Tensor] = []
        for start in range(0, t_len, chunk_size):
            end = min(t_len, start + chunk_size)
            sm = torch.from_numpy(s_map_np[start:end].astype(np.float32)).to(device, non_blocking=True)
            sv = torch.from_numpy(s_vec_np[start:end].astype(np.float32)).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                _, joint_z, _ = model.encode(sm, sv)
            ep_z.append(joint_z.float().cpu())
        zs.append(torch.cat(ep_z, dim=0))
        gs.append(torch.from_numpy(g_ret.astype(np.float32)))
        spans.append((offset, offset + t_len))
        offset += t_len
    if not zs:
        return torch.empty((0, model.global_dim)), torch.empty((0,)), spans
    return torch.cat(zs, dim=0), torch.cat(gs, dim=0), spans


@torch.no_grad()
def _critic_calibration_from_latents(
    value_head: torch.nn.Module,
    all_z: torch.Tensor,
    all_g: torch.Tensor,
    spans: list[tuple[int, int]],
    device: torch.device,
) -> dict[str, float]:
    """Measure Critic V(s_t) vs discounted G_t overall MAE and opening 0-10s mean bias using cached latents."""
    value_head.eval()
    if len(all_g) == 0:
        return {"mae": 0.0, "open10s_bias": 0.0, "mid10_30s_bias": 0.0}
    preds = []
    for start in range(0, len(all_g), 1024):
        zb = all_z[start : start + 1024].to(device)
        preds.append(value_head(zb).squeeze(-1).float().cpu().numpy())
    v_all = np.concatenate(preds, axis=0)
    g_all = all_g.numpy()
    abs_errs, open_biases, mid_biases = [], [], []
    for lo, hi in spans:
        t_len = hi - lo
        if t_len <= 0:
            continue
        diff = g_all[lo:hi] - v_all[lo:hi]
        abs_errs.append(float(np.abs(diff).mean()))
        open_biases.append(float(diff[: min(100, t_len)].mean()))
        if t_len > 100:
            mid_biases.append(float(diff[100 : min(300, t_len)].mean()))
    return {
        "mae": round(float(np.mean(abs_errs)) if abs_errs else 0.0, 4),
        "open10s_bias": round(float(np.mean(open_biases)) if open_biases else 0.0, 4),
        "mid10_30s_bias": round(float(np.mean(mid_biases)) if mid_biases else 0.0, 4),
    }


def warmup_critic(
    model: FactorizedBattlePolicy,
    ref_model: FactorizedBattlePolicy,
    train_ds: BattleTrajectoryDataset,
    val_ds: BattleTrajectoryDataset,
    device: torch.device,
    *,
    epochs: int = 2,
    batch_size: int = 256,
    lr: float = 5e-4,
    use_d4: bool = True,
) -> dict[str, dict[str, float]]:
    """Freeze encoder + policy heads and warm up `value_head` to align with short-horizon G_t before computing GAE.

    Pre-extracts frozen encoder `joint_z` latents once in low-VRAM 64-frame fp16 chunks, then trains `value_head`
    for `epochs` full passes in <1s. Copies only `value_head` into `ref_model` so the frozen BC KL policy stays intact.
    """
    tr_z, tr_g, tr_spans = _extract_episode_latents(model, train_ds, device, chunk_size=64)
    va_z, va_g, va_spans = _extract_episode_latents(model, val_ds, device, chunk_size=64)
    before_tr = _critic_calibration_from_latents(model.value_head, tr_z, tr_g, tr_spans, device)
    before_va = _critic_calibration_from_latents(model.value_head, va_z, va_g, va_spans, device)
    if epochs <= 0 or len(tr_g) == 0:
        return {"before_train": before_tr, "after_train": before_tr, "before_val": before_va, "after_val": before_va}

    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("value_head."))

    opt = torch.optim.AdamW(model.value_head.parameters(), lr=lr, weight_decay=1e-4)
    print(
        f"\n[CRITIC-WARMUP] Before ({epochs} ep, value_head only, N={len(tr_g)}): "
        f"train_mae={before_tr['mae']:.4f} open10s_bias={before_tr['open10s_bias']:+.4f} | "
        f"val_mae={before_va['mae']:.4f} open10s_bias={before_va['open10s_bias']:+.4f}",
        flush=True,
    )
    n_tr = len(tr_g)
    for ep in range(1, epochs + 1):
        model.value_head.train()
        perm = torch.randperm(n_tr)
        tot_loss = 0.0
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            zb = tr_z[idx].to(device)
            gb = tr_g[idx].to(device)
            v_pred = model.value_head(zb).squeeze(-1)
            loss = F.mse_loss(v_pred.float(), gb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.value_head.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item()) * len(idx)
        ep_stats = _critic_calibration_from_latents(model.value_head, tr_z, tr_g, tr_spans, device)
        print(
            f"  Warmup Ep {ep}/{epochs} | mse={tot_loss / max(1, n_tr):.4f} | "
            f"train_mae={ep_stats['mae']:.4f} open10s_bias={ep_stats['open10s_bias']:+.4f} "
            f"mid10_30s_bias={ep_stats['mid10_30s_bias']:+.4f}",
            flush=True,
        )

    for p in model.parameters():
        p.requires_grad_(True)
    ref_model.value_head.load_state_dict(model.value_head.state_dict())
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    after_tr = _critic_calibration_from_latents(ref_model.value_head, tr_z, tr_g, tr_spans, device)
    after_va = _critic_calibration_from_latents(ref_model.value_head, va_z, va_g, va_spans, device)
    print(
        f"[CRITIC-WARMUP] After: train_mae={after_tr['mae']:.4f} open10s_bias={after_tr['open10s_bias']:+.4f} | "
        f"val_mae={after_va['mae']:.4f} open10s_bias={after_va['open10s_bias']:+.4f}",
        flush=True,
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"before_train": before_tr, "after_train": after_tr, "before_val": before_va, "after_val": after_va}


@torch.no_grad()
def assign_step_credit_and_gae(
    ds: BattleTrajectoryDataset,
    ref_model: FactorizedBattlePolicy,
    device: torch.device,
    *,
    gamma: float = 0.975,
    gae_lambda: float = 0.90,
    beta: float = 0.80,
    min_weight: float = 0.10,
    max_weight: float = 6.0,
    bad_act_max_weight: float = BAD_ACT_MAX_WEIGHT,
    verbose: bool = True,
) -> dict[str, float]:
    """Compute short-horizon GAE advantages and slot-weighted greedy AWR weights with hard cap on r_act < 0."""
    ref_model.eval()
    by_layout: dict[str, list[float]] = {}
    all_ep_rets: list[float] = []
    for ep in ds.episodes:
        r_ep = rl_episode_return(ep["dest"], ep["stars"])
        ep["ep_outcome_ret"] = r_ep
        all_ep_rets.append(r_ep)
        lk = _layout_key(ep["path"])
        if lk is not None:
            by_layout.setdefault(lk, []).append(r_ep)
    global_mean = float(np.mean(all_ep_rets)) if all_ep_rets else 0.0

    # First pass: ensure dense rewards/G_t exist, evaluate warmed V_ref(s_t), and compute short-horizon GAE
    all_act_gae: list[float] = []
    all_act_ep_adv: list[float] = []
    all_act_r: list[float] = []
    slot_credit_log: dict[int, list[tuple[float, float, float, str]]] = {}
    gae_by_bucket: dict[str, list[float]] = {"0-10s": [], "10-30s": [], ">30s": []}
    n_freeze_total = 0
    n_freeze_empty = 0
    n_og_total = 0
    n_og_th_seal = 0
    n_rage_total = 0
    n_rage_empty = 0

    for ep in ds.episodes:
        if "r_tot" not in ep or "r_act" not in ep or "step_returns" not in ep:
            r_env, r_act = compute_dense_step_rewards(ep)
            r_tot = r_env + r_act
            t_len = len(r_tot)
            g_ret = np.zeros(t_len, dtype=np.float32)
            running_g = 0.0
            for t in range(t_len - 1, -1, -1):
                running_g = float(r_tot[t]) + gamma * running_g
                g_ret[t] = running_g
            ep["r_env"] = r_env
            ep["r_act"] = r_act
            ep["r_tot"] = r_tot
            ep["step_returns"] = g_ret
        else:
            r_tot = ep["r_tot"]
            r_act = ep["r_act"]
            t_len = len(r_tot)

        v_ref = np.zeros(t_len, dtype=np.float32)
        s_map_np = ep["s_map"]
        s_vec_np = ep["s_vec"]
        use_amp = device.type == "cuda"
        for start in range(0, t_len, 64):
            end = min(t_len, start + 64)
            sm = torch.from_numpy(s_map_np[start:end].astype(np.float32)).to(device, non_blocking=True)
            sv = torch.from_numpy(s_vec_np[start:end].astype(np.float32)).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                _, joint_z, _ = ref_model.encode(sm, sv)
                v_chunk = ref_model.value_head(joint_z).squeeze(-1)
            v_ref[start:end] = v_chunk.float().cpu().numpy()

        gae = np.zeros(t_len, dtype=np.float32)
        running_gae = 0.0
        for t in range(t_len - 1, -1, -1):
            next_v = float(v_ref[t + 1]) if t + 1 < t_len else 0.0
            delta = float(r_tot[t]) + gamma * next_v - float(v_ref[t])
            running_gae = delta + gamma * gae_lambda * running_gae
            gae[t] = running_gae

        lk = _layout_key(ep["path"])
        base = float(np.mean(by_layout[lk])) if (lk is not None and len(by_layout.get(lk, [])) >= 2) else global_mean
        ep_adv = ep["ep_outcome_ret"] - base

        ep["raw_gae"] = gae
        ep["ep_adv"] = ep_adv

        ep_times = ep["times"] if ("times" in ep and len(ep["times"]) == t_len) else (ep["s_vec"][:, 0] * 180.0)
        t0_sec = float(ep_times[0]) if t_len > 0 else 0.0
        act_idx = np.flatnonzero(ep["a_slot"] != 0)
        for ti in act_idx:
            g_val = float(gae[ti])
            all_act_gae.append(g_val)
            all_act_ep_adv.append(float(ep_adv))
            all_act_r.append(float(r_act[ti]))
            dt_sec = float(ep_times[ti]) - t0_sec
            if dt_sec < 10.0:
                gae_by_bucket["0-10s"].append(g_val)
            elif dt_sec < 30.0:
                gae_by_bucket["10-30s"].append(g_val)
            else:
                gae_by_bucket[">30s"].append(g_val)
            if int(ep["a_slot"][ti]) == 12:
                n_freeze_total += 1
                if ep.get("freeze_empty_flags") is not None and bool(ep["freeze_empty_flags"][ti]):
                    n_freeze_empty += 1
            elif int(ep["a_slot"][ti]) == 18:
                n_og_total += 1
                if ep.get("og_th_seal_flags") is not None and bool(ep["og_th_seal_flags"][ti]):
                    n_og_th_seal += 1
            elif int(ep["a_slot"][ti]) == 17:
                n_rage_total += 1
                if ep.get("rage_empty_flags") is not None and bool(ep["rage_empty_flags"][ti]):
                    n_rage_empty += 1

    gae_mean = float(np.mean(all_act_gae)) if all_act_gae else 0.0
    gae_std = max(float(np.std(all_act_gae)), 1e-4) if all_act_gae else 1.0
    ep_mean = float(np.mean(all_act_ep_adv)) if all_act_ep_adv else 0.0
    ep_std = max(float(np.std(all_act_ep_adv)), 1e-4) if all_act_ep_adv else 1.0
    # Zero-preserving RMS scale so r_act > 0 stays positive, r_act < 0 stays negative, and unit scale matches GAE/ep
    r_act_scale = max(float(np.sqrt(np.mean(np.square(all_act_r)))), 0.08) if all_act_r else 0.15

    # Second pass: slot-weighted blend (short-horizon micro vs medium-horizon planning) + hard cap on r_act < 0
    max_bad_w_seen = 0.0
    n_bad_capped = 0
    for ep in ds.episodes:
        a_slot = ep["a_slot"]
        r_act = ep["r_act"]
        gae_norm = np.clip((ep["raw_gae"] - gae_mean) / gae_std, -3.0, 3.0)
        ep_norm = float(np.clip((ep["ep_adv"] - ep_mean) / ep_std, -3.0, 3.0))
        r_act_norm = np.clip(r_act / r_act_scale, -3.0, 3.0)

        # Default (No-Op & any uncategorized slot): short-horizon GAE + episode outcome
        blended_adv = (NOOP_GAE_WEIGHT * gae_norm + (1.0 - NOOP_GAE_WEIGHT) * ep_norm).astype(np.float32)
        for ti in np.flatnonzero(a_slot != 0):
            s = int(a_slot[ti])
            if s in SHORT_HORIZON_SLOTS:
                wr, wg, we = SHORT_HORIZON_WEIGHTS  # 50% r_act + 30% GAE + 20% episode
            elif s in MED_HORIZON_SLOTS:
                wr, wg, we = MED_HORIZON_WEIGHTS    # 45% r_act + 20% GAE + 35% episode
            else:
                wr, wg, we = SHORT_HORIZON_WEIGHTS
            blended_adv[ti] = wr * float(r_act_norm[ti]) + wg * float(gae_norm[ti]) + we * ep_norm

        blended_adv = np.clip(blended_adv, -2.5, 3.0)
        w = np.clip(np.exp(blended_adv / max(beta, 1e-3)), min_weight, max_weight).astype(np.float32)

        # Hard constraints on bad actions:
        # 1) Any action with r_act < 0 is strictly capped at <= bad_act_max_weight (0.70);
        # 2) Active Unlikelihood suppression (w = 0.0 + -log(1 - p(a_bad|s))) is restricted STRICTLY to
        #    unambiguous hard tactical blunders: empty Freeze (12), Freeze/RC overlap (10/12), empty outer-trash
        #    Rage (17), or TH-sealing Overgrowth (18). NEVER apply Unlikelihood to Heal (11) or Warden Tome (9)!
        bad_mask = (a_slot != 0) & (r_act < 0.0)
        unlikelihood_slots = np.isin(a_slot, [10, 12, 17, 18])
        severe_bad = unlikelihood_slots & (r_act <= -0.18)
        if bad_mask.any():
            n_bad_capped += int((w[bad_mask] > bad_act_max_weight).sum())
            w[bad_mask] = np.minimum(w[bad_mask], bad_act_max_weight)
            w[severe_bad] = 0.0
            max_bad_w_seen = max(max_bad_w_seen, float(w[bad_mask].max()))

        ep["step_weights"] = w
        ep["bad_act_mask"] = severe_bad

        short_name = "/".join(Path(ep["path"]).parts[-3:-1])
        for ti in np.flatnonzero(a_slot != 0):
            s = int(a_slot[ti])
            slot_credit_log.setdefault(s, []).append(
                (float(w[ti]), float(r_act[ti]), float(ep["dest"]), short_name)
            )

    if verbose and slot_credit_log:
        b_str = " | ".join(
            f"{k}: raw={np.mean(v):+.3f} (n={len(v)})" if v else f"{k}: n=0"
            for k, v in gae_by_bucket.items()
        )
        print(
            f"\n[CREDIT-ASSIGNMENT] Short-Horizon Greedy Credit (gamma={gamma}, lam={gae_lambda}, "
            f"r_act_rms={r_act_scale:.3f}, bad_cap<={bad_act_max_weight:.2f}, "
            f"max_w(r<0)={max_bad_w_seen:.2f}, capped={n_bad_capped}, "
            f"freeze_empty={n_freeze_empty}/{n_freeze_total}, og_th_seal={n_og_th_seal}/{n_og_total}, "
            f"rage_empty={n_rage_empty}/{n_rage_total}):"
        )
        print(f"  [GAE-BY-TIME] {b_str}")
        print(
            f"  {'Slot':<4} {'Name':<17} {'Grp':<5} {'N':>3} | "
            f"{'r_act(min/avg/max)':<21} | {'AWR_w(min/avg/max)':<21} | {'Pos/Neg':>7} | {'r<0 maxW':>8}"
        )
        for s in sorted(slot_credit_log):
            recs = slot_credit_log[s]
            ws = [x[0] for x in recs]
            rs = [x[1] for x in recs]
            bad_ws = [x[0] for x in recs if x[1] < 0.0]
            n_pos = sum(1 for x in ws if x >= 1.15)
            n_neg = sum(1 for x in ws if x <= 0.85)
            grp = "short" if s in SHORT_HORIZON_SLOTS else ("med" if s in MED_HORIZON_SLOTS else "other")
            bad_s = f"{max(bad_ws):.2f}" if bad_ws else "  - "
            print(
                f"  {s:<4} {SLOT_NAMES.get(s, '?'):<17} {grp:<5} {len(recs):>3} | "
                f"{min(rs):+6.2f}/{np.mean(rs):+6.2f}/{max(rs):+6.2f} | "
                f"{min(ws):5.2f} / {np.mean(ws):5.2f} / {max(ws):5.2f} | "
                f"{n_pos:>3}/{n_neg:<3} | {bad_s:>8}"
            )
        print("", flush=True)

    return {
        "mean_return": round(global_mean, 4),
        "gae_std": round(gae_std, 4),
        "r_act_scale": round(r_act_scale, 4),
        "max_bad_w": round(max_bad_w_seen, 4),
        "freeze_empty": n_freeze_empty,
        "freeze_total": n_freeze_total,
        "n_action_frames": len(all_act_gae),
    }


def masked_kl_ref_to_theta(
    ref_logits: torch.Tensor,
    theta_logits: torch.Tensor,
    slot_mask: torch.Tensor,
) -> torch.Tensor:
    """Exact KL(pi_ref || pi_theta) over legal actions only."""
    ref_log_p = F.log_softmax(ref_logits.float(), dim=-1).masked_fill(~slot_mask, 0.0)
    ref_p = F.softmax(ref_logits.float(), dim=-1).masked_fill(~slot_mask, 0.0)
    theta_log_p = F.log_softmax(theta_logits.float(), dim=-1).masked_fill(~slot_mask, 0.0)
    return (ref_p * (ref_log_p - theta_log_p)).sum(dim=-1)


def masked_unlikelihood_loss(
    slot_logits: torch.Tensor,
    a_slot: torch.Tensor,
    slot_mask: torch.Tensor,
    bad_act: torch.Tensor,
) -> torch.Tensor:
    """KL-bounded active suppression -log(1 - p(a_bad | s)) on clearly penalized actions (r_act <= -0.15)."""
    bad_m = bad_act > 0.5
    if not bad_m.any():
        return torch.tensor(0.0, device=slot_logits.device)
    masked = slot_logits[bad_m].float().masked_fill(~slot_mask[bad_m], -1e4)
    probs = F.softmax(masked, dim=-1)
    p_bad = probs.gather(-1, a_slot[bad_m].unsqueeze(-1)).squeeze(-1).clamp(max=0.98)
    return (-torch.log1p(-p_bad)).mean()


@torch.no_grad()
def evaluate_rl(
    model: FactorizedBattlePolicy,
    loader: DataLoader,
    device: torch.device,
    grid_sigma: float = 1.5,
) -> dict[str, float]:
    """Evaluate both overall imitation metrics AND credit-aware RL metrics (positive-credit acc + bad-action suppression)."""
    base = evaluate(model, loader, device, grid_sigma=grid_sigma)
    model.eval()
    pos_act_hit, pos_act_tot = 0, 0
    pos_grid_hit, pos_grid_tot = 0, 0
    bad_p_sum, bad_tot = 0.0, 0
    for batch in loader:
        s_map = batch["s_map"].to(device, non_blocking=True)
        s_vec = batch["s_vec"].to(device, non_blocking=True)
        slot_mask = batch["slot_mask"].to(device, non_blocking=True)
        grid_mask = batch["grid_mask"].to(device, non_blocking=True)
        a_slot = batch["a_slot"].to(device, non_blocking=True)
        a_grid_idx = batch["a_grid_idx"].to(device, non_blocking=True)
        is_spatial = batch["is_spatial"].to(device, non_blocking=True)
        awr_w = batch["awr_weight"].to(device, non_blocking=True)
        bad_act = batch["bad_act"].to(device, non_blocking=True)

        slot_logits, grid_logits, _ = model(s_map, s_vec, slot_mask, grid_mask, cond_slot=a_slot)
        masked_sl = slot_logits.float().masked_fill(~slot_mask, -1e9)
        pred_slot = masked_sl.argmax(dim=-1)

        pos_m = (a_slot != 0) & (bad_act < 0.5) & (awr_w >= 0.85)
        if pos_m.any():
            pos_act_hit += int((pred_slot[pos_m] == a_slot[pos_m]).sum().item())
            pos_act_tot += int(pos_m.sum().item())

        pos_sp = pos_m & (is_spatial > 0.5)
        if pos_sp.any():
            gm_flat = grid_mask[pos_sp].view(int(pos_sp.sum().item()), -1)
            gl_flat = grid_logits[pos_sp].float().view(int(pos_sp.sum().item()), -1).masked_fill(~gm_flat, -1e9)
            pred_idx = gl_flat.argmax(dim=-1)
            gt_idx = a_grid_idx[pos_sp]
            pr, pc = pred_idx // GRID_SIZE, pred_idx % GRID_SIZE
            gr, gc = gt_idx // GRID_SIZE, gt_idx % GRID_SIZE
            dist2 = (pr - gr).float().square() + (pc - gc).float().square()
            pos_grid_hit += int((dist2 <= 9.0).sum().item())
            pos_grid_tot += int(pos_sp.sum().item())

        bad_m = bad_act > 0.5
        if bad_m.any():
            probs = F.softmax(masked_sl[bad_m], dim=-1)
            p_bad = probs.gather(-1, a_slot[bad_m].unsqueeze(-1)).squeeze(-1)
            bad_p_sum += float(p_bad.sum().item())
            bad_tot += int(bad_m.sum().item())

    base["pos_act_acc"] = (pos_act_hit / pos_act_tot) if pos_act_tot > 0 else base["act_acc"]
    base["pos_grid_near3"] = (pos_grid_hit / pos_grid_tot) if pos_grid_tot > 0 else base["grid_near3"]
    base["bad_act_p"] = (bad_p_sum / bad_tot) if bad_tot > 0 else 0.0
    base["bad_act_n"] = float(bad_tot)
    return base


def build_rl_sampler(
    ds: BattleTrajectoryDataset,
    is_rl_ep: list[bool],
    *,
    action_fraction: float = 0.45,
    rl_mix_ratio: float = 0.65,
    epoch_samples: int = 8000,
) -> WeightedRandomSampler:
    """Balance (NoOp vs Action), equalized active slots, and RL-rollout vs BC-replay mix without 30x action overfitting."""
    n = len(ds)
    slots = np.empty(n, dtype=np.int64)
    from_rl = np.empty(n, dtype=bool)
    for idx, (ep_i, st_i) in enumerate(ds.index):
        slots[idx] = int(ds.episodes[ep_i]["a_slot"][st_i])
        from_rl[idx] = is_rl_ep[ep_i]

    has_rl = bool(from_rl.any())
    has_bc = bool((~from_rl).any())
    is_act = slots != 0
    weights = np.ones(n, dtype=np.float64)

    for grp_mask, grp_budget in (
        (from_rl, rl_mix_ratio if (has_rl and has_bc) else (1.0 if has_rl else 0.0)),
        (~from_rl, (1.0 - rl_mix_ratio) if (has_rl and has_bc) else (1.0 if has_bc else 0.0)),
    ):
        if grp_budget <= 0.0 or not grp_mask.any():
            continue
        act_m = grp_mask & is_act
        noop_m = grp_mask & (~is_act)
        n_act = int(act_m.sum())
        n_noop = int(noop_m.sum())
        if n_noop > 0:
            weights[noop_m] = grp_budget * (1.0 - action_fraction) / float(n_noop)
        if n_act > 0:
            uniq, cnts = np.unique(slots[act_m], return_counts=True)
            slot_budget = grp_budget * action_fraction / float(len(uniq))
            for s_val, cnt in zip(uniq, cnts):
                weights[act_m & (slots == s_val)] = slot_budget / float(cnt)

    n_draw = min(n, int(epoch_samples)) if epoch_samples > 0 else n
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=n_draw,
        replacement=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-ckpt", type=Path, required=True, help="Warm-start BC/RL checkpoint (.pt)")
    parser.add_argument("--bc-dirs", type=Path, nargs="*", default=[], help="Anchor BC trajectory dirs")
    parser.add_argument("--rl-dirs", type=Path, nargs="*", default=[], help="Exploratory Stage 2 RL rollout dirs")
    parser.add_argument("--out", type=Path, default=Path("models/stage2-rl-policy.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epoch-samples", type=int, default=8000, help="Samples drawn per epoch (avoids 30x action overfitting)")
    parser.add_argument("--lr", type=float, default=5e-5, help="Smooth RL fine-tuning LR")
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.975, help="Per-tick short-horizon discount at 10Hz (~0.78/s)")
    parser.add_argument("--gae-lambda", type=float, default=0.90, help="Short-horizon GAE trace decay lambda")
    parser.add_argument("--critic-warmup-epochs", type=int, default=2, help="Epochs to warm up value_head before GAE")
    parser.add_argument("--critic-warmup-lr", type=float, default=5e-4, help="LR for frozen-policy Critic warm-up")
    parser.add_argument("--beta", type=float, default=0.80, help="AWR temperature on normalized advantage")
    parser.add_argument("--max-weight", type=float, default=6.0, help="Upper clip on exp(A/beta) advantage weight")
    parser.add_argument("--bad-act-max-weight", type=float, default=BAD_ACT_MAX_WEIGHT, help="Hard AWR_w cap when r_act < 0")
    parser.add_argument("--unlikelihood-coef", type=float, default=0.08, help="Unlikelihood suppression weight on r_act <= -0.15")
    parser.add_argument("--kl-coef", type=float, default=0.18, help="Frozen BC reference KL regularization weight")
    parser.add_argument("--critic-coef", type=float, default=0.50, help="Value head MSE loss weight")
    parser.add_argument("--grid-sigma", type=float, default=1.5)
    parser.add_argument("--action-fraction", type=float, default=0.45)
    parser.add_argument("--rl-mix-ratio", type=float, default=0.60, help="Fraction of batch sampled from --rl-dirs")
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--input-noise", type=float, default=0.03)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--min-destruction", type=int, default=30)
    parser.add_argument("--no-d4", action="store_true")
    parser.add_argument("--min-save-epoch", type=int, default=2, help="Minimum epoch before saving best checkpoint")
    parser.add_argument("--diag-only", action="store_true", help="Run Critic warm-up + credit diagnostic only, skip RL update")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if not args.bc_dirs and not args.rl_dirs:
        raise SystemExit("Provide at least one of --bc-dirs or --rl-dirs!")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else args.device)

    bc_paths = discover_trajectories(args.bc_dirs) if args.bc_dirs else []
    rl_paths = discover_trajectories(args.rl_dirs) if args.rl_dirs else []
    rl_set = {str(p.resolve()) for p in rl_paths}
    all_paths = list(dict.fromkeys(bc_paths + rl_paths))
    if not all_paths:
        raise SystemExit("No bc-trajectory.npz files found!")

    rng = random.Random(args.seed)
    shuffled = list(all_paths)
    rng.shuffle(shuffled)
    if len(shuffled) >= 4 and args.val_ratio > 0:
        n_val = max(1, int(round(len(shuffled) * args.val_ratio)))
        val_paths = shuffled[:n_val]
        train_paths = shuffled[n_val:]
    else:
        train_paths = shuffled
        val_paths = shuffled

    train_ds = BattleTrajectoryDataset(train_paths, awr_beta=0.0, d4_augment=False, min_destruction=args.min_destruction)
    val_ds = BattleTrajectoryDataset(val_paths, awr_beta=0.0, d4_augment=False, min_destruction=args.min_destruction)

    def _drop_ghost_episodes(ds: BattleTrajectoryDataset, tag: str) -> None:
        """Drop Stage-1 broken ghost runs where main_wave never deployed (no Warden 9, no RC 10, no Heal 11, dest < 65%)."""
        kept = []
        dropped = []
        for ep in ds.episodes:
            a = ep["a_slot"]
            if ep["dest"] < 65.0 and (not (a == 9).any()) and (not (a == 10).any()) and (not (a == 11).any()):
                dropped.append("/".join(Path(ep["path"]).parts[-3:-1]) + f"({ep['dest']:.0f}%)")
                continue
            kept.append(ep)
        if dropped:
            ds.episodes = kept
            ds.index = [(ei, si) for ei, ep in enumerate(ds.episodes) for si in range(len(ep["a_slot"]))]
            print(f"[FILTER] Dropped {len(dropped)} undeployed-main-wave ghost eps from {tag}: {', '.join(dropped)}", flush=True)

    _drop_ghost_episodes(train_ds, "train")
    _drop_ghost_episodes(val_ds, "val")
    if len(train_ds) == 0:
        raise SystemExit("Empty RL training dataset after filtering!")

    ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = FactorizedBattlePolicy(
        in_map_channels=cfg.get("in_map_channels", 13),
        in_vec_dim=cfg.get("in_vec_dim", 28),
        hidden_ch=cfg.get("hidden_ch", 64),
        global_dim=cfg.get("global_dim", 128),
        num_slots=cfg.get("num_slots", 18),
        dropout=args.dropout,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])

    # Frozen reference policy + Critic for KL regularization and GAE step-level advantage
    ref_model = copy.deepcopy(model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    use_d4 = not args.no_d4

    # Step 1: Precompute dense rewards & short-horizon discounted returns G_t under gamma=0.975
    precompute_short_horizon_returns(train_ds, gamma=args.gamma)
    precompute_short_horizon_returns(val_ds, gamma=args.gamma)

    # Step 2: Freeze policy heads & warm up Critic (value_head) to align with new short-horizon G_t scale
    warmup_stats = warmup_critic(
        model,
        ref_model,
        train_ds,
        val_ds,
        device,
        epochs=args.critic_warmup_epochs,
        batch_size=max(64, args.batch_size * 2),
        lr=args.critic_warmup_lr,
        use_d4=use_d4,
    )

    # Step 3: Compute short-horizon GAE & slot-weighted greedy AWR weights with hard cap on r_act < 0
    credit_stats = assign_step_credit_and_gae(
        train_ds,
        ref_model,
        device,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        beta=args.beta,
        max_weight=args.max_weight,
        bad_act_max_weight=args.bad_act_max_weight,
        verbose=True,
    )
    assign_step_credit_and_gae(
        val_ds,
        ref_model,
        device,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        beta=args.beta,
        max_weight=args.max_weight,
        bad_act_max_weight=args.bad_act_max_weight,
        verbose=False,
    )
    if args.diag_only:
        print(f"[DIAG-ONLY] Critic warmup={warmup_stats} | Credit={credit_stats}", flush=True)
        return

    is_rl_ep = [str(Path(ep["path"]).resolve()) in rl_set for ep in train_ds.episodes]
    sampler = build_rl_sampler(
        train_ds,
        is_rl_ep,
        action_fraction=args.action_fraction,
        rl_mix_ratio=args.rl_mix_ratio,
        epoch_samples=args.epoch_samples,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    n_rl_eps = sum(is_rl_ep)
    n_bc_eps = len(is_rl_ep) - n_rl_eps
    print(
        f"[STAGE2-RL-GAE] Device={device} | Init={args.init_ckpt.name} | "
        f"Train={len(train_ds.episodes)} eps (BC={n_bc_eps}, RL={n_rl_eps}, {len(train_ds)} steps) | "
        f"Val={len(val_ds.episodes)} eps | Credit={credit_stats} | gamma={args.gamma} lam={args.gae_lambda} kl={args.kl_coef}",
        flush=True,
    )

    init_val = evaluate_rl(model, val_loader, device, grid_sigma=args.grid_sigma)
    print(
        f"Init  (0/{args.epochs}) | val_loss={init_val['loss']:.4f} slot={init_val['slot_acc']:.3f} "
        f"pos_act={init_val['pos_act_acc']:.3f} pos_g@3t={init_val['pos_grid_near3']:.3f} "
        f"bad_p={init_val['bad_act_p']:.3f}(n={int(init_val['bad_act_n'])}) val_mae={init_val['val_mae']:.3f}",
        flush=True,
    )

    best_score = -1e9
    args.out.parent.mkdir(parents=True, exist_ok=True)
    history = []

    for ep in range(1, args.epochs + 1):
        t0 = time.monotonic()
        model.train()
        tr_loss = 0.0
        tr_kl = 0.0
        tr_n = 0

        for batch in train_loader:
            s_map = batch["s_map"].to(device, non_blocking=True)
            s_vec = batch["s_vec"].to(device, non_blocking=True)
            slot_mask = batch["slot_mask"].to(device, non_blocking=True)
            grid_mask = batch["grid_mask"].to(device, non_blocking=True)
            a_slot = batch["a_slot"].to(device, non_blocking=True)
            a_grid_idx = batch["a_grid_idx"].to(device, non_blocking=True)
            is_spatial = batch["is_spatial"].to(device, non_blocking=True)
            step_return = batch["ep_return"].to(device, non_blocking=True)
            awr_w = batch["awr_weight"].to(device, non_blocking=True)
            bad_act = batch["bad_act"].to(device, non_blocking=True)
            # Normalize batch AWR weights over positive-weight frames so zeroed bad actions don't distort LR
            awr_w = awr_w / awr_w.mean().clamp_min(1e-6)

            if use_d4:
                s_map, grid_mask, a_grid_idx = apply_d4_batch_gpu(s_map, grid_mask, a_grid_idx, is_spatial)
            if args.input_noise > 0.0:
                s_map_in = (s_map + torch.randn_like(s_map) * args.input_noise).clamp_min(0.0)
            else:
                s_map_in = s_map

            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                ref_slot_logits, _, _ = ref_model(s_map, s_vec, slot_mask, grid_mask, cond_slot=a_slot)

            with torch.amp.autocast("cuda", enabled=use_amp):
                slot_logits, grid_logits, value = model(s_map_in, s_vec, slot_mask, grid_mask, cond_slot=a_slot)
                l_slot = (masked_slot_loss(slot_logits, a_slot, slot_mask, smoothing=0.02) * awr_w).mean()

                sp_mask = (is_spatial > 0.5) & (awr_w > 0.0)
                if sp_mask.any():
                    l_grid = (
                        gaussian_grid_loss(
                            grid_logits[sp_mask], a_grid_idx[sp_mask], grid_mask[sp_mask], sigma=args.grid_sigma
                        )
                        * awr_w[sp_mask]
                    ).mean()
                else:
                    l_grid = torch.tensor(0.0, device=device)

                l_ul = (
                    masked_unlikelihood_loss(slot_logits, a_slot, slot_mask, bad_act)
                    if args.unlikelihood_coef > 0.0 else torch.tensor(0.0, device=device)
                )
                # Do NOT anchor KL to ref_model on confirmed bad_act frames (prevents KL from fighting Unlikelihood!)
                kl_per = masked_kl_ref_to_theta(ref_slot_logits, slot_logits, slot_mask)
                kl_keep = (1.0 - bad_act.float()).clamp(0.0, 1.0)
                l_kl = (kl_per * kl_keep).sum() / kl_keep.sum().clamp_min(1.0)
                l_val = F.mse_loss(value.float(), step_return)
                loss = l_slot + 1.2 * l_grid + args.unlikelihood_coef * l_ul + args.kl_coef * l_kl + args.critic_coef * l_val

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(opt)
            scaler.update()

            bs = len(a_slot)
            tr_loss += float(loss.item()) * bs
            tr_kl += float(l_kl.item()) * bs
            tr_n += bs

        sched.step()
        val_m = evaluate_rl(model, val_loader, device, grid_sigma=args.grid_sigma)
        dt = time.monotonic() - t0
        # Credit-aware RL validation score: reward accuracy on POSITIVE-credit actions & active suppression of bad actions!
        score = (
            0.45 * val_m["pos_act_acc"]
            + 0.35 * val_m["pos_grid_near3"]
            + 0.20 * val_m["slot_acc"]
            - 0.35 * val_m["bad_act_p"]
            - 0.10 * val_m["loss"]
        )
        row = {
            "epoch": ep,
            "train_loss": round(tr_loss / max(1, tr_n), 4),
            "kl": round(tr_kl / max(1, tr_n), 4),
            "rl_score": round(score, 4),
            **{k: round(v, 4) for k, v in val_m.items()},
        }
        history.append(row)
        marker = ""
        can_save = (ep >= args.min_save_epoch) or (ep == args.epochs)
        if can_save and score > best_score:
            best_score = score
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": {
                        "in_map_channels": model.in_map_channels,
                        "in_vec_dim": model.in_vec_dim,
                        "hidden_ch": model.hidden_ch,
                        "global_dim": model.global_dim,
                        "num_slots": model.num_slots,
                    },
                    "metrics": val_m,
                    "epoch": ep,
                    "init_ckpt": str(args.init_ckpt),
                    "rl_params": {
                        "mode": "short_horizon_greedy_gae_awr",
                        "gamma": args.gamma,
                        "gae_lambda": args.gae_lambda,
                        "critic_warmup_epochs": args.critic_warmup_epochs,
                        "short_horizon_weights": list(SHORT_HORIZON_WEIGHTS),
                        "med_horizon_weights": list(MED_HORIZON_WEIGHTS),
                        "bad_act_max_weight": args.bad_act_max_weight,
                        "beta": args.beta,
                        "kl_coef": args.kl_coef,
                        "max_weight": args.max_weight,
                    },
                },
                args.out,
            )
            marker = " *BEST*"
        print(
            f"Ep {ep:02d}/{args.epochs} ({dt:.1f}s) | tr={row['train_loss']:.4f} kl={row['kl']:.4f} | "
            f"slot={val_m['slot_acc']:.3f} pos_act={val_m['pos_act_acc']:.3f} pos_g@3t={val_m['pos_grid_near3']:.3f} "
            f"bad_p={val_m['bad_act_p']:.3f} val_mae={val_m['val_mae']:.3f} sc={score:.3f}{marker}",
            flush=True,
        )

    hist_path = args.out.with_suffix(".metrics.json")
    hist_path.write_text(json.dumps({"best_score": best_score, "history": history}, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE2-RL-GAE] Saved step-credit RL policy -> {args.out} (metrics -> {hist_path})", flush=True)


if __name__ == "__main__":
    main()
