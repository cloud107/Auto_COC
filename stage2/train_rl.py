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
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset import BattleTrajectoryDataset, GRID_SIZE, apply_d4_batch_gpu, discover_trajectories, outcome_flags
from .eval_offline import SLOT_NAMES
from .policy_net import FactorizedBattlePolicy
from .train_bc import evaluate, gaussian_grid_loss, masked_slot_loss

# Slot-group advantage weights: (r_act_norm, dv_prob_norm, gae_norm, ep_norm)
SHORT_HORIZON_SLOTS = frozenset({9, 10, 11, 12, 13, 15, 17})
MED_HORIZON_SLOTS = frozenset({16, 18})
SHORT_HORIZON_WEIGHTS = (0.35, 0.35, 0.15, 0.15)
MED_HORIZON_WEIGHTS = (0.30, 0.35, 0.15, 0.20)
NOOP_GAE_WEIGHT = 0.60
BAD_ACT_MAX_WEIGHT = 0.70


def rl_terminal_bonus(dest: float, stars: int) -> float:
    """TH-separated terminal bonus added at final tick t = T-1 (widens 2*/3* TH-taken vs high-dest 1* TH-miss)."""
    y_3, y_th = outcome_flags(dest, stars)
    r = 0.15 * (float(dest) / 100.0) + 0.45 * y_th + 0.60 * y_3
    if stars == 0:
        r -= 0.25
    return r


def rl_episode_return(dest: float, stars: int) -> float:
    """TH-separated scalar episode outcome return for layout + opening-baseline centering.

    Cleanly separates TH-taken 2* (79% 2* -> 0.845) from TH-missed high-dest 1* (92% 1* -> 0.460) and 3* (1.550).
    """
    y_3, y_th = outcome_flags(dest, stars)
    r = 0.50 * (float(dest) / 100.0) + 0.45 * y_th + 0.60 * y_3
    if stars == 0:
        r -= 0.25
    return r


def _layout_key(path_str: str) -> str | None:
    norm = path_str.replace("\\", "/")
    m = re.search(r"((?:acc[A-Za-z0-9]+-)?layout-\d+)", norm)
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


def _extract_og_casts(times: np.ndarray, a_slot: np.ndarray, a_grid: np.ndarray | None) -> list[tuple[int, float, float, float]]:
    """Extract all valid Overgrowth (slot 18) cast events as `(tick, t_sec, col+0.5, row+0.5)`."""
    if a_grid is None:
        return []
    casts: list[tuple[int, float, float, float]] = []
    for ti in np.flatnonzero(a_slot == 18):
        ti_i = int(ti)
        if ti_i >= len(a_grid):
            continue
        oc, or_ = int(a_grid[ti_i, 0]), int(a_grid[ti_i, 1])
        if 0 <= oc < GRID_SIZE and 0 <= or_ < GRID_SIZE:
            casts.append((ti_i, float(times[ti_i]), oc + 0.5, or_ + 0.5))
    return casts


def _active_og_centers(
    t: int,
    times: np.ndarray,
    og_casts: list[tuple[int, float, float, float]],
    *,
    duration_s: float = 26.0,
) -> list[tuple[float, float]]:
    """Return active Overgrowth centers `(cx, cy)` suppressing buildings at tick `t` (strictly after cast, <=26s)."""
    if not og_casts:
        return []
    t_now = float(times[t])
    out: list[tuple[float, float]] = []
    for og_ti, og_t, cx, cy in og_casts:
        if t > og_ti and 0.0 < (t_now - og_t) <= duration_s:
            out.append((cx, cy))
    return out


def _og_suppress_mask(og_centers: list[tuple[float, float]] | None, radius: float = 7.2) -> np.ndarray | None:
    """Return (44, 44) boolean mask where True indicates pixels silenced/invisible inside active Overgrowth."""
    if not og_centers:
        return None
    r2 = float(radius * radius)
    mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    xx = _GRID_XX.astype(np.float32) + 0.5
    yy = _GRID_YY.astype(np.float32) + 0.5
    for cx, cy in og_centers:
        mask |= ((xx - cx) ** 2 + (yy - cy) ** 2) <= r2
    return mask


def apply_overgrowth_mask_to_dataset(
    ds: BattleTrajectoryDataset,
    *,
    radius: float = 7.0,
    duration_s: float = 26.0,
) -> int:
    """Zero out Ch 0..3 inside active 26s Overgrowth circles on historical episodes to match live encoder."""
    n_masked_frames = 0
    for ep in ds.episodes:
        a_slot = ep["a_slot"]
        a_grid = ep.get("a_grid")
        t_len = len(a_slot)
        times = ep["times"] if ("times" in ep and len(ep["times"]) == t_len) else (ep["s_vec"][:, 0] * 180.0)
        og_casts = _extract_og_casts(times, a_slot, a_grid)
        if not og_casts:
            continue
        s_map = ep["s_map"]
        # Ensure writable array
        if not s_map.flags.writeable:
            s_map = s_map.copy()
            ep["s_map"] = s_map
        for t in range(t_len):
            og_c = _active_og_centers(t, times, og_casts, duration_s=duration_s)
            if not og_c:
                continue
            m = _og_suppress_mask(og_c, radius=radius)
            if m is not None and m.any():
                s_map[t, 0:4, m] = 0.0
                n_masked_frames += 1
    return n_masked_frames


def _extract_core_footprint_peaks_with_vals(
    ch1: np.ndarray,
    *,
    og_centers: list[tuple[float, float]] | None = None,
    og_radius: float = 7.2,
    lap2_thresh: float = 0.42,
    drop1_thresh: float = 0.14,
    min_drop2: float = 0.02,
    min_val: float = 0.55,
    min_dist: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract true live core-defense building footprint centers `(col+0.5, row+0.5)` and peak intensities from Ch 1.

    Strips out the flat +0.22..+0.25 attack-range disk bleed painted by `battle_grid_state.py`
    and filters out any building footprints currently silenced inside active Overgrowth circles.
    """
    ch = ch1.astype(np.float32, copy=False)
    if float(ch.max()) < min_val:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    p = np.pad(ch, 2, mode="edge")
    c = p[2:-2, 2:-2]
    n1_up, n1_dn, n1_lt, n1_rt = p[1:-3, 2:-2], p[3:-1, 2:-2], p[2:-2, 1:-3], p[2:-2, 3:-1]
    n1_max = np.maximum(np.maximum(n1_up, n1_dn), np.maximum(n1_lt, n1_rt))
    n1_diag = np.maximum(
        np.maximum(p[1:-3, 1:-3], p[1:-3, 3:-1]),
        np.maximum(p[3:-1, 1:-3], p[3:-1, 3:-1]),
    )
    ring2 = (
        p[0:-4, 2:-2] + p[4:, 2:-2] + p[2:-2, 0:-4] + p[2:-2, 4:]
        + p[0:-4, 0:-4] + p[0:-4, 4:] + p[4:, 0:-4] + p[4:, 4:]
    ) * 0.125
    lap2 = c - ring2
    drop1 = c - 0.25 * (n1_up + n1_dn + n1_lt + n1_rt)
    md2 = np.minimum(
        np.minimum(c - p[0:-4, 2:-2], c - p[4:, 2:-2]),
        np.minimum(c - p[2:-2, 0:-4], c - p[2:-2, 4:]),
    )
    mask = (c >= n1_max) & (c >= n1_diag) & (lap2 >= lap2_thresh) & (drop1 >= drop1_thresh) & (md2 >= min_drop2) & (c >= min_val)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    order = np.argsort(-lap2[ys, xs])
    kept_xy: list[tuple[float, float]] = []
    kept_v: list[float] = []
    md_sq = float(min_dist * min_dist)
    og_r2 = float(og_radius * og_radius)
    for idx in order:
        y, x = int(ys[idx]), int(xs[idx])
        px, py = x + 0.5, y + 0.5
        if og_centers and any((px - ox) ** 2 + (py - oy) ** 2 <= og_r2 for ox, oy in og_centers):
            continue
        if all((py - ky) ** 2 + (px - kx) ** 2 >= md_sq for kx, ky in kept_xy):
            kept_xy.append((px, py))
            kept_v.append(float(lap2[y, x]))
    if not kept_xy:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.asarray(kept_xy, dtype=np.float32), np.asarray(kept_v, dtype=np.float32)


def _extract_core_footprint_peaks(
    ch1: np.ndarray,
    *,
    og_centers: list[tuple[float, float]] | None = None,
    og_radius: float = 7.2,
    lap2_thresh: float = 0.42,
    drop1_thresh: float = 0.14,
    min_drop2: float = 0.02,
    min_val: float = 0.55,
    min_dist: int = 2,
) -> np.ndarray:
    coords, _ = _extract_core_footprint_peaks_with_vals(
        ch1,
        og_centers=og_centers,
        og_radius=og_radius,
        lap2_thresh=lap2_thresh,
        drop1_thresh=drop1_thresh,
        min_drop2=min_drop2,
        min_val=min_val,
        min_dist=min_dist,
    )
    return coords


def _count_blob_peaks(ch: np.ndarray, cx: float, cy: float, radius: float, min_val: float = 0.25) -> int:
    """Count distinct Gaussian peaks (e.g. defending enemy heroes in Ch 10) within `radius` of (cx, cy)."""
    if float(ch.max()) < min_val:
        return 0
    p = np.pad(ch.astype(np.float32, copy=False), 1, mode="constant", constant_values=0.0)
    c = p[1:-1, 1:-1]
    lmax = (
        (c >= p[:-2, 1:-1]) & (c >= p[2:, 1:-1]) & (c >= p[1:-1, :-2]) & (c >= p[1:-1, 2:])
        & (c >= p[:-2, :-2]) & (c >= p[:-2, 2:]) & (c >= p[2:, :-2]) & (c >= p[2:, 2:])
        & (c >= min_val)
    )
    ys, xs = np.nonzero(lmax)
    if len(ys) == 0:
        return 0
    r2 = float(radius * radius)
    order = np.argsort(-c[ys, xs])
    kept: list[tuple[float, float]] = []
    for idx in order:
        y, x = float(ys[idx]) + 0.5, float(xs[idx]) + 0.5
        if (x - cx) ** 2 + (y - cy) ** 2 > r2:
            continue
        if all((x - kx) ** 2 + (y - ky) ** 2 >= 4.0 for kx, ky in kept):
            kept.append((x, y))
    return len(kept)


def _friendly_presence_in_circle(
    t: int,
    times: np.ndarray,
    s_map: np.ndarray,
    gc: int,
    gr: int,
    *,
    radius: float = 5.5,
    dt_window: float = 1.5,
) -> float:
    """Max friendly density (Ch4 + 0.5*Ch5) inside `radius` of (gc, gr) over [t - dt_window, t + dt_window].

    The +/-1.5s window cleanly accommodates brief Miner burrows AND smart 1s forward pre-casts directly
    in front of advancing troops, while 100% rejecting empty-core buff dumps where troops aren't there!
    """
    if not (0 <= gc < GRID_SIZE and 0 <= gr < GRID_SIZE):
        return 0.0
    ri = int(math.ceil(radius))
    r0, r1 = max(0, gr - ri), min(GRID_SIZE, gr + ri + 1)
    c0, c1 = max(0, gc - ri), min(GRID_SIZE, gc + ri + 1)
    sub_yy = _GRID_YY[r0:r1, c0:c1] - gr
    sub_xx = _GRID_XX[r0:r1, c0:c1] - gc
    circ = (sub_yy * sub_yy + sub_xx * sub_xx) <= (radius * radius)
    if not circ.any():
        return 0.0
    lo = _idx_at_dt(times, t, -dt_window)
    hi = _idx_at_dt(times, t, +dt_window)
    best_pk = 0.0
    for k in range(lo, hi + 1):
        fr = s_map[k, 4, r0:r1, c0:c1] + 0.5 * s_map[k, 5, r0:r1, c0:c1]
        pk = float(fr[circ].max())
        if pk > best_pk:
            best_pk = pk
    return best_pk


def _friendly_min_dist(
    t: int,
    times: np.ndarray,
    s_map: np.ndarray,
    gc: int,
    gr: int,
    *,
    dt_window: float = 1.5,
) -> float:
    """Minimum distance (tiles) from (gc, gr) to any friendly troop/hero (Ch4 + 0.5*Ch5 >= 0.25) over +/-dt_window."""
    if not (0 <= gc < GRID_SIZE and 0 <= gr < GRID_SIZE):
        return 99.0
    cx, cy = gc + 0.5, gr + 0.5
    lo = _idx_at_dt(times, t, -dt_window)
    hi = _idx_at_dt(times, t, +dt_window)
    best_d = 99.0
    for k in range(lo, hi + 1):
        fr = s_map[k, 4] + 0.5 * s_map[k, 5]
        ys, xs = np.where(fr >= 0.25)
        if len(xs) > 0:
            d = float(np.sqrt(((xs.astype(np.float32) + 0.5 - cx) ** 2 + (ys.astype(np.float32) + 0.5 - cy) ** 2).min()))
            if d < best_d:
                best_d = d
    return best_d


def _eval_rage_cast_state(
    t: int,
    times: np.ndarray,
    s_map: np.ndarray,
    a_grid: np.ndarray | None,
    incoming_dps: np.ndarray | None,
    *,
    og_centers: list[tuple[float, float]] | None = None,
) -> dict:
    """Pure cast-time state assessment for CC Rage (slot 17) inside its 5.5-tile circle (NO post-cast window, NO d_edge!).

    Requires friendly troops (Ch4 + 0.5*Ch5 >= 0.35 over +/-1.5s) inside the 5.5t Rage circle AND
    meaningful non-overgrown enemy targets/DPS!
    """
    rc_g = int(a_grid[t, 0]) if (a_grid is not None and t < len(a_grid)) else -1
    rr_g = int(a_grid[t, 1]) if (a_grid is not None and t < len(a_grid)) else -1
    if not (0 <= rc_g < GRID_SIZE and 0 <= rr_g < GRID_SIZE):
        return {"valid": False, "no_troops": True, "friendly_pk": 0.0, "n_core5": 0, "has_th5": False, "has_guard5": False, "n_ehero5": 0, "dps_t": 0.0, "has_dps": False}

    friendly_pk = _friendly_presence_in_circle(t, times, s_map, rc_g, rr_g, radius=5.5, dt_window=1.5)
    no_troops = friendly_pk < 0.35

    cx, cy = rc_g + 0.5, rr_g + 0.5
    r0, r1 = max(0, rr_g - 6), min(GRID_SIZE, rr_g + 7)
    c0, c1 = max(0, rc_g - 6), min(GRID_SIZE, rc_g + 7)
    sub_yy = _GRID_YY[r0:r1, c0:c1] - rr_g
    sub_xx = _GRID_XX[r0:r1, c0:c1] - rc_g
    circ5 = (sub_yy * sub_yy + sub_xx * sub_xx) <= 30.25  # 5.5t radius

    peaks = _extract_core_footprint_peaks(s_map[t, 1], og_centers=og_centers)
    if len(peaks) > 0:
        d2 = (peaks[:, 0] - cx) ** 2 + (peaks[:, 1] - cy) ** 2
        n_core5 = int((d2 <= 30.25).sum())
    else:
        n_core5 = 0

    ch0 = s_map[t, 0]
    og_m = _og_suppress_mask(og_centers, radius=7.2)
    if og_m is not None:
        ch0 = np.where(og_m, 0.0, ch0)
    has_th5 = bool(circ5.any() and float(ch0[r0:r1, c0:c1][circ5].max()) >= 0.25)
    has_guard5 = bool(circ5.any() and s_map.shape[1] > 9 and float(s_map[t, 9, r0:r1, c0:c1][circ5].max()) >= 0.25)
    n_ehero5 = _count_blob_peaks(s_map[t, 10], cx, cy, 5.5) if s_map.shape[1] > 10 else 0

    has_dps = incoming_dps is not None and len(incoming_dps) == len(times)
    dps_t = float(incoming_dps[_idx_at_dt(times, t, -0.5) : t + 1, 0].max()) if has_dps else 0.0
    # Valid ONLY when friendly troops are present inside the Rage circle AND hitting core/TH/Guardian/DPS
    has_targets = (
        has_th5
        or has_guard5
        or (n_core5 >= 2)
        or (dps_t >= 750.0)
        or (n_core5 >= 1 and dps_t >= 450.0)
        or (n_ehero5 >= 1 and dps_t >= 450.0)
    )
    valid = (not no_troops) and has_targets
    return {
        "valid": valid,
        "no_troops": no_troops,
        "friendly_pk": friendly_pk,
        "n_core5": n_core5,
        "has_th5": has_th5,
        "has_guard5": has_guard5,
        "n_ehero5": n_ehero5,
        "dps_t": dps_t,
        "has_dps": has_dps,
    }


def _eval_tome_cast_state(
    t: int,
    times: np.ndarray,
    s_map: np.ndarray,
    incoming_dps: np.ndarray | None,
    *,
    hero_hps_t: np.ndarray | None = None,
    has_heal_left: bool = True,
    og_centers: list[tuple[float, float]] | None = None,
) -> dict:
    """Pure cast-time state assessment for Grand Warden Tome (slot 9) around main army (NO post-cast window, NO d_edge!).

    Respects active 26s Overgrowth suppression AND Guardian opportunity-cost:
    if the Guardian is still alive far ahead (`dist_g > 9.5`) and Town Hall is not beside the army,
    burning Eternal Tome on ordinary non-lethal defenses (while Warden is healthy / Heal is available)
    is flagged as an early-Tome blunder (`early_far_guardian=True`, `valid=False`).
    """
    am = s_map[t, 4]
    asum = float(am.sum())
    if asum > 1e-4:
        ac = float((am * _GRID_XX).sum() / asum) + 0.5
        ar = float((am * _GRID_YY).sum() / asum) + 0.5
    else:
        ac, ar = GRID_SIZE * 0.5, GRID_SIZE * 0.5

    # Real surviving, non-overgrown core defense footprints within 6.5 tiles of main army
    peaks = _extract_core_footprint_peaks(s_map[t, 1], og_centers=og_centers)
    if len(peaks) > 0:
        d2 = (peaks[:, 0] - ac) ** 2 + (peaks[:, 1] - ar) ** 2
        n_core7 = int((d2 <= 42.25).sum())  # 6.5t close-combat radius (matches Warden aura & real melee contact)
    else:
        n_core7 = 0

    ch0 = s_map[t, 0]
    og_m = _og_suppress_mask(og_centers, radius=7.2)
    if og_m is not None:
        ch0 = np.where(og_m, 0.0, ch0)
    th_alive_t = float(ch0.max()) >= 0.25
    if th_alive_t:
        th_r, th_c = np.unravel_index(int(np.argmax(ch0)), (GRID_SIZE, GRID_SIZE))
        dist_th = float(np.hypot(ac - (th_c + 0.5), ar - (th_r + 0.5)))
    else:
        dist_th = 99.0
    has_th7 = bool(th_alive_t and dist_th <= 8.0)

    g_alive_t = bool(s_map.shape[1] > 9 and float(s_map[t, 9].max()) >= 0.25)
    if g_alive_t:
        g_r, g_c = np.unravel_index(int(np.argmax(s_map[t, 9])), (GRID_SIZE, GRID_SIZE))
        dist_g = float(np.hypot(ac - (g_c + 0.5), ar - (g_r + 0.5)))
    else:
        dist_g = 99.0
    guard_close = bool(g_alive_t and dist_g <= 7.5)
    guard_near = bool(g_alive_t and dist_g <= 9.5)

    n_ehero7 = _count_blob_peaks(s_map[t, 10], ac, ar, 7.0) if s_map.shape[1] > 10 else 0

    has_dps = incoming_dps is not None and len(incoming_dps) == len(times)
    if has_dps:
        pk_lo = _idx_at_dt(times, t, -1.0)
        dps_peak_1s = float(incoming_dps[pk_lo : t + 1, 0].max())
        splash_peak_1s = float(incoming_dps[pk_lo : t + 1, 1].max())
    else:
        dps_peak_1s, splash_peak_1s = 0.0, 0.0

    gw_hp = float(hero_hps_t[2]) if (hero_hps_t is not None and len(hero_hps_t) >= 3) else 0.85

    # Guardian opportunity-cost check: TH19 Town Hall deals ZERO damage — Guardians (Smasher / Log Thrower /
    # Longshot) ARE TH19's boss threats! If any Guardian is still alive >9.5t away, require genuine extreme
    # lethal fire (not TH proximity or 2 ordinary defenses while Warden is healthy & Heal is in hand!).
    extreme_emergency = (
        (dps_peak_1s >= 1100.0 and splash_peak_1s >= 500.0)
        or (n_core7 >= 3 and splash_peak_1s >= 380.0)
        or (gw_hp < 0.45 and dps_peak_1s >= 600.0)
        or ((not has_heal_left) and n_core7 >= 2 and splash_peak_1s >= 350.0)
    )
    early_far_guardian = bool(g_alive_t and (dist_g > 9.5) and (not extreme_emergency))

    # High-threat gate: live Guardian contact OR intense core AoE fire (TH19 itself deals 0 damage!)
    base_valid = (
        guard_close
        or (guard_near and (n_core7 >= 1 or n_ehero7 >= 1 or splash_peak_1s >= 280.0))
        or (n_core7 >= 2)
        or (dps_peak_1s >= 800.0 and splash_peak_1s >= 300.0)
        or (n_core7 >= 1 and n_ehero7 >= 1 and splash_peak_1s >= 650.0)
    )
    valid = base_valid and (not early_far_guardian)
    return {
        "valid": valid,
        "early_far_guardian": early_far_guardian,
        "g_alive_t": g_alive_t,
        "dist_g": dist_g,
        "dist_th": dist_th,
        "n_core7": n_core7,
        "has_th7": has_th7,
        "guard_close": guard_close,
        "guard_near": guard_near,
        "n_ehero7": n_ehero7,
        "dps_peak_1s": dps_peak_1s,
        "splash_peak_1s": splash_peak_1s,
        "has_dps": has_dps,
    }


def _score_warden_tome(
    t: int,
    times: np.ndarray,
    tome_info: dict,
    rage_ticks: np.ndarray,
    rage_valid_map: dict[int, bool],
) -> float:
    """Pure instantaneous cast-time threat score for Grand Warden Eternal Tome (slot == 9).

    Prioritizes covering live Guardian contact (Smasher / Log Thrower / Longshot) & Core AoE bursts
    (TH19 Town Hall itself deals ZERO damage!), and penalizes burning Tome early while any Guardian
    is still alive >9.5t away (`r_act <= -0.20` -> UL!).
    """
    if tome_info.get("early_far_guardian", False):
        # Burned Eternal Tome while Guardian is still alive >9.5t away (non-lethal fire) -> triggers bad_act=1!
        return -0.20
    if not tome_info["valid"]:
        # Outer-wall / low close-threat cast
        return -0.18 if (tome_info["n_core7"] == 0) else -0.15

    core_term = 0.05 * min(int(tome_info["n_core7"]), 4)
    # Elevated boss-tier reward for covering live Guardian contact (Smasher / Log Thrower / Longshot!)
    guard_term = 0.30 if tome_info["guard_close"] else (0.20 if tome_info["guard_near"] else 0.0)
    ehero_term = 0.04 * min(int(tome_info["n_ehero7"]), 2)
    if tome_info["has_dps"]:
        dps_term = (
            0.07 * float(np.clip((tome_info["dps_peak_1s"] - 350.0) / 650.0, 0.0, 1.0))
            + 0.09 * float(np.clip((tome_info["splash_peak_1s"] - 180.0) / 480.0, 0.0, 1.0))
        )
    else:
        dps_term = 0.04

    has_valid_rage_syn = any(
        abs(float(times[rt] - times[t])) <= 3.0 and rage_valid_map.get(int(rt), False)
        for rt in rage_ticks
    )
    sync_bonus = 0.10 if has_valid_rage_syn else 0.0
    guard_burst_bonus = 0.08 if (tome_info["guard_near"] and (has_valid_rage_syn or tome_info["n_core7"] >= 1)) else 0.0
    return float(np.clip(core_term + guard_term + ehero_term + dps_term + sync_bonus + guard_burst_bonus, 0.06, 0.55))


def _eval_overgrowth_cast_state(
    t: int,
    s_map: np.ndarray,
    a_grid: np.ndarray | None,
    ac_t: float,
    ar_t: float,
) -> dict:
    """Evaluate Overgrowth (slot 18, r=7.0t, 26s) placement quality using real Ch 1 footprint peaks & push corridor."""
    oc = int(a_grid[t, 0]) if (a_grid is not None and t < len(a_grid)) else -1
    or_ = int(a_grid[t, 1]) if (a_grid is not None and t < len(a_grid)) else -1
    if not (0 <= oc < GRID_SIZE and 0 <= or_ < GRID_SIZE):
        return {
            "category": "empty_flank",
            "n_core7": 0,
            "peak_val7": 0.0,
            "d_th": 99.0,
            "d_army": 99.0,
            "seals_th": False,
            "blocks_corridor": False,
            "is_empty": True,
        }
    ox, oy = oc + 0.5, or_ + 0.5
    d_army = float(np.hypot(ox - ac_t, oy - ar_t))

    th_alive_t = float(s_map[t, 0].max()) >= 0.25
    d_th = 99.0
    blocks_corridor = False
    if th_alive_t:
        th_r, th_c = np.unravel_index(int(np.argmax(s_map[t, 0])), (GRID_SIZE, GRID_SIZE))
        thx, thy = float(th_c) + 0.5, float(th_r) + 0.5
        d_th = float(np.hypot(ox - thx, oy - thy))
        # Check if Overgrowth drops directly onto the main army -> TH push corridor
        vx, vy = thx - ac_t, thy - ar_t
        seg_len = float(np.hypot(vx, vy))
        if seg_len >= 6.0:
            proj = ((ox - ac_t) * vx + (oy - ar_t) * vy) / (seg_len * seg_len)
            if 0.05 <= proj <= 0.90:
                px = ac_t + proj * vx
                py = ar_t + proj * vy
                d_perp = float(np.hypot(ox - px, oy - py))
                if d_perp <= 5.5:
                    blocks_corridor = True
    if d_army <= 5.5:
        blocks_corridor = True

    peaks, vals = _extract_core_footprint_peaks_with_vals(s_map[t, 1])
    if len(peaks) > 0:
        d2 = (peaks[:, 0] - ox) ** 2 + (peaks[:, 1] - oy) ** 2
        in7 = d2 <= 49.0  # 7.0t Overgrowth radius
        n_core7 = int(in7.sum())
        peak_val7 = float(vals[in7].sum()) if n_core7 > 0 else 0.0
    else:
        n_core7 = 0
        peak_val7 = 0.0

    # Also measure Ch 2 normal-defense density inside 7t (TH19 Ricochet Cannon / Multi-Archer / X-Bow flanks!)
    circ7_m = ((_GRID_XX + 0.5 - ox) ** 2 + (_GRID_YY + 0.5 - oy) ** 2) <= 49.0
    ch2_mass7 = float(s_map[t, 2][circ7_m].sum())

    seals_th = bool(th_alive_t and d_th <= 8.5)
    has_dense_ch2_flank = (ch2_mass7 >= 16.0) or (n_core7 >= 1 and ch2_mass7 >= 9.0)
    is_empty = (n_core7 <= 1) and (peak_val7 < 1.85) and (not has_dense_ch2_flank)
    if seals_th:
        cat = "th_seal"
    elif blocks_corridor:
        cat = "corridor_block"
    elif is_empty:
        cat = "empty_flank"
    else:
        cat = "good_flank"
    return {
        "category": cat,
        "n_core7": n_core7,
        "peak_val7": peak_val7,
        "ch2_mass7": ch2_mass7,
        "d_th": d_th,
        "d_army": d_army,
        "seals_th": seals_th,
        "blocks_corridor": blocks_corridor,
        "is_empty": is_empty,
    }


def compute_dense_step_rewards(ep: dict, *, apply_og_mask: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-step dense rewards r_env[t] and action-window local credit r_act[t] using exact wall-clock times.

    Returns (r_env, r_act), each shape (T,) float32.
    """
    s_map = ep["s_map"].astype(np.float32)  # (T, 13, 44, 44)
    s_vec = ep["s_vec"].astype(np.float32)  # (T, 28 or 34)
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

    # Pre-index cast ticks for exact real-second overlap / synergy checks & active 26s Overgrowth masking
    tome_ticks = np.flatnonzero(a_slot == 9)
    rc_ticks = np.flatnonzero(a_slot == 10)
    heal_ticks = np.flatnonzero(a_slot == 11)
    frz_ticks = np.flatnonzero(a_slot == 12)
    rage_ticks = np.flatnonzero(a_slot == 17)
    a_grid = ep.get("a_grid")
    og_casts = _extract_og_casts(times, a_slot, a_grid) if apply_og_mask else []
    freeze_empty_flags = np.zeros(t_len, dtype=bool)
    og_th_seal_flags = np.zeros(t_len, dtype=bool)
    og_corridor_flags = np.zeros(t_len, dtype=bool)
    og_empty_flags = np.zeros(t_len, dtype=bool)
    rage_empty_flags = np.zeros(t_len, dtype=bool)
    heal_no_troop_flags = np.zeros(t_len, dtype=bool)
    far_unengaged_flags = np.zeros(t_len, dtype=bool)
    tome_early_guard_flags = np.zeros(t_len, dtype=bool)

    # Pre-evaluate pure instantaneous cast-time states for Tome (9) & Rage (17) WITH active 26s Overgrowth masking
    # so their +-3.0s sync bonus is STRICTLY mutually gated (prevents edge/overgrown casts from gaming sync!).
    rage_infos = {
        int(rt): _eval_rage_cast_state(
            int(rt), times, s_map, a_grid, inc_dps,
            og_centers=_active_og_centers(int(rt), times, og_casts),
        )
        for rt in rage_ticks
    }
    tome_infos = {
        int(wt): _eval_tome_cast_state(
            int(wt), times, s_map, inc_dps,
            hero_hps_t=hero_hps[int(wt)] if len(hero_hps) > int(wt) else None,
            has_heal_left=(float(s_vec[int(wt), 12]) > 0.05) if s_vec.shape[1] > 12 else True,
            og_centers=_active_og_centers(int(wt), times, og_casts),
        )
        for wt in tome_ticks
    }
    rage_valid_map = {rt: bool(info["valid"]) for rt, info in rage_infos.items()}
    tome_valid_map = {wt: bool(info["valid"]) for wt, info in tome_infos.items()}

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
            ac_t = float((am_t * _GRID_XX).sum() / am_sum) + 0.5
            ar_t = float((am_t * _GRID_YY).sum() / am_sum) + 0.5
        else:
            ac_t, ar_t = GRID_SIZE * 0.5, GRID_SIZE * 0.5
        og_c_t = _active_og_centers(t, times, og_casts)
        og_m_t = _og_suppress_mask(og_c_t, radius=7.2)

        if s == 11:  # Healing Spell: friendly troop presence hard gate + DPS/load credit + anti-Tome/anti-Heal overlap
            lo_a, hi_a = _idx_at_dt(times, t, 1.5), min(t_len, _idx_at_dt(times, t, 5.5) + 1)
            army_alive_after = float(army_mass[lo_a:hi_a].mean()) > 0.5 if hi_a > lo_a else True
            hc = int(a_grid[t, 0]) if (a_grid is not None and t < len(a_grid)) else -1
            hr = int(a_grid[t, 1]) if (a_grid is not None and t < len(a_grid)) else -1
            heal_friendly_pk = _friendly_presence_in_circle(t, times, s_map, hc, hr, radius=5.5, dt_window=1.5)
            if 0 <= hc < GRID_SIZE and 0 <= hr < GRID_SIZE:
                r0, r1 = max(0, hr - 7), min(GRID_SIZE, hr + 8)
                c0, c1 = max(0, hc - 7), min(GRID_SIZE, hc + 8)
                ch1_h = s_map[t, 1, r0:r1, c0:c1]
                if og_m_t is not None:
                    ch1_h = np.where(og_m_t[r0:r1, c0:c1], 0.0, ch1_h)
                heal_local_core = float(ch1_h.sum())
                active_heal_here = float(s_map[t, 11, hr, hc]) > 0.15
            else:
                heal_local_core = 0.0
                active_heal_here = False
            overlaps_tome = any(0.0 <= float(times[t] - times[wt]) <= 6.0 for wt in tome_ticks)
            overlaps_prev_heal = active_heal_here or any(
                0.0 < float(times[t] - times[ht]) <= 8.5 for ht in heal_ticks if ht < t
            )
            if heal_friendly_pk < 0.35:
                # Hard gate: ZERO friendly troops inside Heal circle over +/-1.5s -> empty-ground dump!
                heal_no_troop_flags[t] = True
                r_act[t] = -0.22  # Triggers AWR_w=0 + slot UL + grid UL (NO hardcoded Heal cooldown!)
            elif overlaps_tome or overlaps_prev_heal:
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
                if heal_local_core < 32.0 and dest_gain_6s < 0.04:
                    r_act[t] = -0.12
                elif (not army_alive_after) or army_ratio_5s < 0.30:
                    r_act[t] = -0.10
                elif heal_local_core >= 50.0 and army_ratio_5s >= 0.55 and dest_gain_6s >= 0.04:
                    core_term = float(np.clip((heal_local_core - 30.0) / 110.0, 0.0, 1.0))
                    r_act[t] = float(np.clip(0.08 + 0.14 * core_term + 0.45 * dest_gain_6s, 0.06, 0.28))
                else:
                    r_act[t] = float(np.clip(0.03 + 0.30 * dest_gain_6s, 0.02, 0.12))

        elif s == 9:  # Grand Warden Eternal Tome: Guardian-priority + opportunity-cost judge (NO d_edge!)
            if tome_infos[t].get("early_far_guardian", False):
                tome_early_guard_flags[t] = True
            r_act[t] = _score_warden_tome(t, times, tome_infos[t], rage_ticks, rage_valid_map)

        elif s == 17:  # CC Rage Spell: friendly presence hard gate + 5.5t real-footprint target + DPS + Tome sync (NO d_edge!)
            rinfo = rage_infos[t]
            if not rinfo["valid"]:
                rage_empty_flags[t] = True
                r_act[t] = -0.22 if rinfo.get("no_troops", False) else -0.18  # Triggers AWR_w=0.0 + slot & grid UL
            else:
                core_term = 0.065 * min(int(rinfo["n_core5"]), 4)
                th_term = 0.14 if rinfo["has_th5"] else 0.0
                guard_term = 0.15 if rinfo["has_guard5"] else 0.0
                ehero_term = 0.04 * min(int(rinfo["n_ehero5"]), 2)
                dps_term = (
                    0.08 * float(np.clip((rinfo["dps_t"] - 350.0) / 650.0, 0.0, 1.0))
                    if rinfo["has_dps"] else 0.03
                )
                has_valid_tome_syn = any(
                    abs(float(times[wt] - times[t])) <= 3.0 and tome_valid_map.get(int(wt), False)
                    for wt in tome_ticks
                )
                tome_bonus = 0.10 if has_valid_tome_syn else 0.0
                r_act[t] = float(np.clip(core_term + th_term + guard_term + ehero_term + dps_term + tome_bonus, 0.08, 0.44))

        elif s == 12:  # Freeze Spell: engagement range (<=11t) + live non-overgrown core density within 4t + stagger vs RC!
            dt_rc = float(np.min(np.abs(times[rc_ticks] - times[t]))) if len(rc_ticks) > 0 else 99.0
            fc = int(a_grid[t, 0]) if (a_grid is not None and t < len(a_grid)) else -1
            fr = int(a_grid[t, 1]) if (a_grid is not None and t < len(a_grid)) else -1
            frz_min_d = _friendly_min_dist(t, times, s_map, fc, fr, dt_window=1.5)
            if 0 <= fc < GRID_SIZE and 0 <= fr < GRID_SIZE:
                r0, r1 = max(0, fr - 4), min(GRID_SIZE, fr + 5)
                c0, c1 = max(0, fc - 4), min(GRID_SIZE, fc + 5)
                sub_yy = _GRID_YY[r0:r1, c0:c1] - fr
                sub_xx = _GRID_XX[r0:r1, c0:c1] - fc
                circ4 = (sub_yy * sub_yy + sub_xx * sub_xx) <= 16.0
                ch1_f = s_map[t, 1, r0:r1, c0:c1]
                ch0_f = s_map[t, 0, r0:r1, c0:c1]
                ch2_f = s_map[t, 2, r0:r1, c0:c1]
                if og_m_t is not None:
                    sub_og = og_m_t[r0:r1, c0:c1]
                    ch1_f = np.where(sub_og, 0.0, ch1_f)
                    ch0_f = np.where(sub_og, 0.0, ch0_f)
                    ch2_f = np.where(sub_og, 0.0, ch2_f)
                frz_core_sum = float(ch1_f[circ4].sum())
                frz_core_max = float(ch1_f[circ4].max()) if circ4.any() else 0.0
                frz_th_max = float(ch0_f[circ4].max()) if circ4.any() else 0.0
                frz_ch2_max = float(ch2_f[circ4].max()) if circ4.any() else 0.0
                frz_ehero_max = (
                    float(s_map[t, 10, r0:r1, c0:c1][circ4].max())
                    if (s_map.shape[1] > 10 and circ4.any()) else 0.0
                )
            else:
                frz_core_sum, frz_core_max, frz_th_max, frz_ch2_max, frz_ehero_max = 0.0, 0.0, 0.0, 0.0, 0.0
            is_empty_freeze = (
                (frz_core_sum < 1.5)
                and (frz_core_max < 0.25)
                and (frz_th_max < 0.25)
                and (frz_ch2_max < 0.45)
                and (frz_ehero_max < 0.30)
            )
            if frz_min_d > 11.0:
                # Cast > 11 tiles away from any friendly troop/hero -> unengaged distant empty-core Freeze!
                far_unengaged_flags[t] = True
                r_act[t] = -0.22
            elif is_empty_freeze:
                freeze_empty_flags[t] = True
                r_act[t] = -0.24 if dt_rc <= 6.5 else -0.22
            elif dt_rc <= 6.5:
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

        elif s == 18:  # CC Overgrowth: real Ch 1 flank core peaks + hard anti-TH-seal + anti-corridor-block + anti-empty!
            og_info = _eval_overgrowth_cast_state(t, s_map, a_grid, ac_t, ar_t)
            if og_info["seals_th"]:
                og_th_seal_flags[t] = True
                r_act[t] = -0.25  # Triggers AWR_w=0 + slot UL + grid UL
            elif og_info["blocks_corridor"]:
                og_corridor_flags[t] = True
                r_act[t] = -0.22  # Triggers AWR_w=0 + grid UL (pushes heatmap off main push corridor!)
            elif og_info["is_empty"]:
                og_empty_flags[t] = True
                r_act[t] = -0.19  # Triggers AWR_w=0 + grid UL (pushes heatmap off empty outer grass!)
            else:
                flank_val = (
                    0.075 * min(int(og_info["n_core7"]), 4)
                    + 0.04 * float(np.clip((og_info["peak_val7"] - 1.5) / 3.0, 0.0, 1.0))
                )
                compact_bonus = 0.06 if (army_ratio_5s >= 0.55 and dest_gain_6s >= 0.03) else 0.0
                dense_bonus = 0.04 if (int(og_info["n_core7"]) >= 3 or og_info["peak_val7"] >= 2.8) else 0.0
                r_act[t] = float(np.clip(flank_val + compact_bonus + dense_bonus, 0.08, 0.38))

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

        elif s in (13, 15):  # Totem (13) / Poison (15): engagement range (<=11t) + army preservation & push
            tc = int(a_grid[t, 0]) if (a_grid is not None and t < len(a_grid)) else -1
            tr = int(a_grid[t, 1]) if (a_grid is not None and t < len(a_grid)) else -1
            tp_min_d = _friendly_min_dist(t, times, s_map, tc, tr, dt_window=1.5)
            if tp_min_d > 11.0:
                # Far unengaged cast > 11 tiles from friendly army/heroes -> negative + UL!
                far_unengaged_flags[t] = True
                r_act[t] = -0.20
            elif army_ratio_5s >= 0.45 and dest_gain_6s >= 0.04:
                r_act[t] = float(np.clip(0.06 + 0.6 * dest_gain_6s, 0.05, 0.20))
            elif army_ratio_5s < 0.25:
                r_act[t] = -0.10

    ep["freeze_empty_flags"] = freeze_empty_flags
    ep["og_th_seal_flags"] = og_th_seal_flags
    ep["og_corridor_flags"] = og_corridor_flags
    ep["og_empty_flags"] = og_empty_flags
    ep["rage_empty_flags"] = rage_empty_flags
    ep["heal_no_troop_flags"] = heal_no_troop_flags
    ep["far_unengaged_flags"] = far_unengaged_flags
    ep["tome_early_guard_flags"] = tome_early_guard_flags
    return r_env, r_act


def _canonicalize_expert_svec(ep: dict) -> None:
    """Align offline-extracted human replay `s_vec` conventions strictly to live `run_stage1_fsm.py` inputs.

    Eliminates trivial domain-classifier shortcuts that otherwise let `--expert-slot-anchor` memorize
    replay-only constants instead of transferring human patience timing to live battles:
      - dims 2, 3, 6 (Miner/Hog/Druid counts): 0.0 (always deployed in Stage 1 live)
      - dims 8..11 (Hero card_counts[7..10]/5): 0.20 (live runner keeps hero counts at 1, tracks state in dims 20..23)
      - dim 20 (Dragon Duke hero_state/2): 0.50 (Dragon Duke has no active ability in live Stage 2)
      - dims 24..27 (hero_hps): replace constant replay proxy 0.85 with realistic live-matched smooth trajectories
    """
    sv = ep["s_vec"]
    if sv.shape[1] < 28:
        return
    sv = sv.copy()
    sv[:, 2] = 0.0
    sv[:, 3] = 0.0
    sv[:, 6] = 0.0
    sv[:, 8:12] = 0.20
    sv[:, 20] = 0.50

    t_len = len(sv)
    times = np.asarray(ep["times"], dtype=np.float32) if "times" in ep else (sv[:, 0] * 180.0)
    a_slot = ep["a_slot"]
    rev_ticks = np.flatnonzero(a_slot == 16)
    tome_ticks = np.flatnonzero(a_slot == 9)
    rc_ticks = np.flatnonzero(a_slot == 10)

    # Dragon HP (dim 24): decays early, jumps back to 0.75 upon Revive (slot 16)
    d_hp = np.clip(0.85 - 0.03 * times, 0.0, 1.0)
    if len(rev_ticks) > 0:
        rt = int(rev_ticks[0])
        t_rev = float(times[rt])
        d_hp[rt:] = np.clip(0.75 - 0.015 * np.maximum(0.0, times[rt:] - t_rev), 0.0, 1.0)
    sv[:, 24] = d_hp

    # Queen HP (dim 25): usually low/dead by mid Stage 2 (matches live mean ~0.05..0.15)
    q_alive_mask = sv[:, 21] < 0.75
    sv[:, 25] = np.where(q_alive_mask, np.clip(0.65 - 0.025 * times, 0.0, 1.0), 0.0)

    # Warden HP (dim 26): high before Tome, gradually decays after
    if len(tome_ticks) > 0:
        t_w = float(times[int(tome_ticks[0])])
        w_hp = np.where(times <= t_w, np.clip(1.0 - 0.008 * times, 0.55, 1.0), np.clip(0.85 - 0.015 * np.maximum(0.0, times - t_w), 0.0, 1.0))
    else:
        w_hp = np.clip(0.95 - 0.012 * times, 0.0, 1.0)
    sv[:, 26] = w_hp

    # RC HP (dim 27): high before RC ability, gradually decays after
    if len(rc_ticks) > 0:
        t_rc = float(times[int(rc_ticks[0])])
        rc_hp = np.where(times <= t_rc, np.clip(1.0 - 0.008 * times, 0.45, 1.0), np.clip(0.75 - 0.018 * np.maximum(0.0, times - t_rc), 0.0, 1.0))
    else:
        rc_hp = np.clip(0.90 - 0.014 * times, 0.0, 1.0)
    sv[:, 27] = rc_hp

    ep["s_vec"] = sv.astype(np.float32)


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


def _roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based binary ROC-AUC without external sklearn dependency."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = y > 0.5
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[pos].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


@torch.no_grad()
def _extract_episode_latents(
    model: FactorizedBattlePolicy,
    ds: BattleTrajectoryDataset,
    device: torch.device,
    chunk_size: int = 64,
) -> dict:
    """Extract frozen encoder critic inputs (`joint_z` + optional raw `s_vec`), G_t, and binary outcome labels."""
    model.eval()
    use_amp = device.type == "cuda"
    zs: list[torch.Tensor] = []
    svs: list[torch.Tensor] = []
    gs: list[torch.Tensor] = []
    y3s: list[torch.Tensor] = []
    yths: list[torch.Tensor] = []
    is_exps: list[torch.Tensor] = []
    spans: list[tuple[int, int]] = []
    anchors: list[dict[str, int]] = []
    offset = 0
    for ep in ds.episodes:
        g_ret = ep["step_returns"]
        t_len = len(g_ret)
        if t_len == 0:
            spans.append((offset, offset))
            anchors.append({})
            continue
        s_map_np = ep["s_map"]
        s_vec_np = ep["s_vec"]
        ep_z: list[torch.Tensor] = []
        for start in range(0, t_len, chunk_size):
            end = min(t_len, start + chunk_size)
            sm = torch.from_numpy(s_map_np[start:end].astype(np.float32)).to(device, non_blocking=True)
            sv = torch.from_numpy(s_vec_np[start:end, : model.in_vec_dim].astype(np.float32)).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                _, joint_z, _ = model.encode(sm, sv)
                c_in = model.critic_input(joint_z, sv)
            ep_z.append(c_in.float().cpu())
        zs.append(torch.cat(ep_z, dim=0))
        svs.append(torch.from_numpy(s_vec_np[:, : model.in_vec_dim].astype(np.float32)))
        gs.append(torch.from_numpy(g_ret.astype(np.float32)))
        y3s.append(torch.full((t_len,), float(ep.get("y_3star", 0.0)), dtype=torch.float32))
        yths.append(torch.full((t_len,), float(ep.get("y_th", 0.0)), dtype=torch.float32))
        is_exps.append(torch.full((t_len,), 1.0 if ep.get("is_expert", False) else 0.0, dtype=torch.float32))
        times = ep["times"] if ("times" in ep and len(ep["times"]) == t_len) else (s_vec_np[:, 0] * 180.0)
        ep_anc = {"start": offset}
        for dt_s in (15, 30, 45):
            idx_local = int(np.searchsorted(times, float(times[0]) + dt_s, side="left"))
            if idx_local < t_len:
                ep_anc[f"t{dt_s}"] = offset + idx_local
        # core_entry: first frame where army_th_dist (dim 41 on 46d, dim 39 on 44d) <= 9/44
        th_dist_col = 41 if s_vec_np.shape[1] >= 46 else 39
        if s_vec_np.shape[1] > th_dist_col:
            ce_hits = np.flatnonzero(s_vec_np[:, th_dist_col] <= (9.0 / 44.0))
            if len(ce_hits) > 0:
                ep_anc["core_entry"] = offset + int(ce_hits[0])
        anchors.append(ep_anc)
        spans.append((offset, offset + t_len))
        offset += t_len
    c_dim = (model.global_dim + model.in_vec_dim) if model.critic_use_svec else model.global_dim
    if not zs:
        return {
            "z": torch.empty((0, c_dim)),
            "sv": torch.empty((0, model.in_vec_dim)),
            "g": torch.empty((0,)),
            "y3": torch.empty((0,)),
            "yth": torch.empty((0,)),
            "is_exp": torch.empty((0,)),
            "spans": spans,
            "anchors": anchors,
        }
    return {
        "z": torch.cat(zs, dim=0),
        "sv": torch.cat(svs, dim=0),
        "g": torch.cat(gs, dim=0),
        "y3": torch.cat(y3s, dim=0),
        "yth": torch.cat(yths, dim=0),
        "is_exp": torch.cat(is_exps, dim=0),
        "spans": spans,
        "anchors": anchors,
    }


@torch.no_grad()
def _critic_calibration_from_latents(
    model: FactorizedBattlePolicy,
    cache: dict,
    device: torch.device,
) -> dict[str, float]:
    """Measure Critic V(s_t) MAE/bias AND calibrated (P(3*), P(TH)) ROC-AUC + Brier score at battle anchors."""
    model.value_head.eval()
    if model.prob_head is not None:
        model.prob_head.eval()
    all_z = cache["z"]
    all_sv = cache["sv"]
    all_g = cache["g"]
    spans = cache["spans"]
    if len(all_g) == 0:
        return {"mae": 0.0, "open10s_bias": 0.0, "mid10_30s_bias": 0.0}
    preds_v, preds_p = [], []
    for start in range(0, len(all_g), 1024):
        zb = all_z[start : start + 1024].to(device)
        preds_v.append(model.value_head(zb).squeeze(-1).float().cpu().numpy())
        if model.prob_head is not None:
            svb = all_sv[start : start + 1024].to(device)
            preds_p.append(torch.sigmoid(model.prob_head(svb)).float().cpu().numpy())
    v_all = np.concatenate(preds_v, axis=0)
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
    out: dict[str, float] = {
        "mae": round(float(np.mean(abs_errs)) if abs_errs else 0.0, 4),
        "open10s_bias": round(float(np.mean(open_biases)) if open_biases else 0.0, 4),
        "mid10_30s_bias": round(float(np.mean(mid_biases)) if mid_biases else 0.0, 4),
    }
    if preds_p:
        p_all = np.concatenate(preds_p, axis=0)  # (N, 2) = [p3, pth]
        y3_all = cache["y3"].numpy()
        yth_all = cache["yth"].numpy()
        is_exp = cache["is_exp"].numpy() > 0.5
        ai_m = ~is_exp
        if ai_m.any():
            out["brier_3s"] = round(float(np.mean((p_all[ai_m, 0] - y3_all[ai_m]) ** 2)), 4)
            out["brier_th"] = round(float(np.mean((p_all[ai_m, 1] - yth_all[ai_m]) ** 2)), 4)
        for anc_name in ("start", "t15", "t30", "t45", "core_entry"):
            idxs = [a[anc_name] for a in cache["anchors"] if anc_name in a and not is_exp[a[anc_name]]]
            if len(idxs) >= 8:
                a3 = _roc_auc_binary(y3_all[idxs], p_all[idxs, 0])
                ath = _roc_auc_binary(yth_all[idxs], p_all[idxs, 1])
                if not np.isnan(a3):
                    out[f"auc3_{anc_name}"] = round(a3, 3)
                if not np.isnan(ath):
                    out[f"aucth_{anc_name}"] = round(ath, 3)
    return out


def warmup_critic(
    model: FactorizedBattlePolicy,
    ref_model: FactorizedBattlePolicy,
    train_ds: BattleTrajectoryDataset,
    val_ds: BattleTrajectoryDataset,
    device: torch.device,
    *,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 1e-3,
    use_d4: bool = True,
) -> dict[str, dict[str, float]]:
    """Freeze encoder + policy heads and warm up `value_head` + calibrated `prob_head` (P(3*), P(TH)) before credit assignment.

    Trains `prob_head` strictly on non-expert live AI episodes so calibration reflects real AI win/TH rates without
    human-replay prior skew. Copies warmed Critic heads into `ref_model` while keeping the frozen BC KL policy intact.
    """
    tr_cache = _extract_episode_latents(model, train_ds, device, chunk_size=64)
    va_cache = _extract_episode_latents(model, val_ds, device, chunk_size=64)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    before_tr = _critic_calibration_from_latents(model, tr_cache, device)
    before_va = _critic_calibration_from_latents(model, va_cache, device)
    if epochs <= 0 or len(tr_cache["g"]) == 0:
        return {"before_train": before_tr, "after_train": before_tr, "before_val": before_va, "after_val": before_va}

    critic_params = []
    for name, p in model.named_parameters():
        is_c = name.startswith("value_head.") or name.startswith("prob_head.")
        p.requires_grad_(is_c)
        if is_c:
            critic_params.append(p)

    opt = torch.optim.AdamW(critic_params, lr=lr, weight_decay=3e-2, foreach=False)
    wb = max(256, int(batch_size))
    tr_z, tr_sv, tr_g = tr_cache["z"], tr_cache["sv"], tr_cache["g"]
    tr_y3, tr_yth, tr_exp = tr_cache["y3"], tr_cache["yth"], tr_cache["is_exp"]
    n_tr = len(tr_g)
    print(
        f"\n[CRITIC-WARMUP] Before ({epochs} ep, critic_use_svec={model.critic_use_svec}, prob_head=pure_svec({model.has_prob_head}), N={n_tr}): "
        f"train_mae={before_tr['mae']:.4f} | val_mae={before_va['mae']:.4f}",
        flush=True,
    )
    best_prob_state = None
    best_val_brier = 1e9
    for ep in range(1, epochs + 1):
        model.value_head.train()
        if model.prob_head is not None:
            model.prob_head.train()
        perm = torch.randperm(n_tr)
        tot_v_loss = 0.0
        tot_p_loss = 0.0
        n_p_batches = 0
        for start in range(0, n_tr, wb):
            idx = perm[start : start + wb]
            zb = tr_z[idx].to(device)
            gb = tr_g[idx].to(device)
            v_pred = model.value_head(zb).squeeze(-1)
            loss_v = F.mse_loss(v_pred.float(), gb)
            loss = loss_v
            if model.prob_head is not None:
                ai_m = tr_exp[idx] < 0.5
                if ai_m.any():
                    sv_ai = tr_sv[idx][ai_m].to(device)
                    logits_p = model.prob_head(sv_ai)
                    targets_p = torch.stack([tr_y3[idx][ai_m], tr_yth[idx][ai_m]], dim=-1).to(device)
                    loss_p = F.binary_cross_entropy_with_logits(logits_p.float(), targets_p)
                    loss = loss + loss_p
                    tot_p_loss += float(loss_p.item())
                    n_p_batches += 1
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic_params, 2.0, foreach=False)
            opt.step()
            tot_v_loss += float(loss_v.item()) * len(idx)
        va_s = _critic_calibration_from_latents(model, va_cache, device)
        if model.prob_head is not None and "brier_3s" in va_s and "brier_th" in va_s:
            vb = 0.60 * va_s["brier_3s"] + 0.40 * va_s["brier_th"]
            if vb < best_val_brier:
                best_val_brier = vb
                best_prob_state = copy.deepcopy(model.prob_head.state_dict())
        if ep in (1, max(1, epochs // 2), epochs):
            auc_str = " ".join(
                f"{k}={v:.3f}"
                for k, v in va_s.items()
                if k.startswith("auc3_") or k.startswith("aucth_") or k.startswith("brier_")
            )
            print(
                f"  Warmup Ep {ep:02d}/{epochs} | v_mse={tot_v_loss / max(1, n_tr):.4f} "
                f"p_bce={tot_p_loss / max(1, n_p_batches):.4f} | val_mae={va_s['mae']:.4f} | {auc_str}",
                flush=True,
            )

    if best_prob_state is not None and model.prob_head is not None:
        model.prob_head.load_state_dict(best_prob_state)

    for p in model.parameters():
        p.requires_grad_(True)
    ref_model.value_head.load_state_dict(model.value_head.state_dict())
    if model.prob_head is not None and ref_model.prob_head is not None:
        ref_model.prob_head.load_state_dict(model.prob_head.state_dict())
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    after_tr = _critic_calibration_from_latents(ref_model, tr_cache, device)
    after_va = _critic_calibration_from_latents(ref_model, va_cache, device)
    va_auc_str = " ".join(f"{k}={v:.3f}" for k, v in after_va.items() if k.startswith("auc") or k.startswith("brier"))
    print(
        f"[CRITIC-WARMUP] After: train_mae={after_tr['mae']:.4f} | val_mae={after_va['mae']:.4f} | VAL: {va_auc_str}",
        flush=True,
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"before_train": before_tr, "after_train": after_tr, "before_val": before_va, "after_val": after_va}


_OOF_CRITIC_COLS = [
    0, 1,
    12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23,
    24, 25, 26, 27,
    28, 29, 30, 31, 32, 33,
    34, 35,
    36, 37, 38, 39, 40, 41, 42, 43, 44, 45,
]


def _compute_oof_win_probs(
    ds: BattleTrajectoryDataset,
    device: torch.device,
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
    """Fit 5-fold Base-Grouped Out-of-Fold (50% L2-Linear + 50% Regularized MLP) win-prob Critics on pure s_vec.

    Strictly eliminates in-sample episode memorization when computing multi-step Delta-V_prob for training credit!
    """
    ai_indices = [i for i, ep in enumerate(ds.episodes) if not ep.get("is_expert", False) and ep["s_vec"].shape[1] >= 46]
    if len(ai_indices) < 25:
        return None
    bases = [(_layout_key(ds.episodes[i]["path"]) or f"ep{i}") for i in ai_indices]
    uniq_bases = sorted(set(bases))
    if len(uniq_bases) < 3:
        return None
    k = min(n_folds, len(uniq_bases))
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq_bases)
    b2f = {b: idx % k for idx, b in enumerate(uniq_bases)}

    oof_p3 = [np.full(len(ep["a_slot"]), 0.5, dtype=np.float32) for ep in ds.episodes]
    oof_pth = [np.full(len(ep["a_slot"]), 0.85, dtype=np.float32) for ep in ds.episodes]
    fold_models = []

    for f in range(k):
        tr_idx = [i for i, b in zip(ai_indices, bases) if b2f[b] != f]
        te_idx = [i for i, b in zip(ai_indices, bases) if b2f[b] == f]
        if not tr_idx or not te_idx:
            continue
        x_tr = np.concatenate([ds.episodes[i]["s_vec"][::10][:, _OOF_CRITIC_COLS] for i in tr_idx], axis=0)
        y_tr = np.concatenate(
            [
                np.repeat([[float(ds.episodes[i]["y_3star"]), float(ds.episodes[i]["y_th"])]], len(ds.episodes[i]["s_vec"][::10]), axis=0)
                for i in tr_idx
            ],
            axis=0,
        ).astype(np.float32)
        mu = x_tr.mean(axis=0)
        sd = np.maximum(x_tr.std(axis=0), 1e-3)
        xt = torch.from_numpy((x_tr - mu) / sd).to(device)
        yt = torch.from_numpy(y_tr).to(device)

        # Model A: Strong L2 Linear LogisticRegression (smooth, rock-solid t15/t30 TH calibration)
        with torch.enable_grad():
            lin = torch.nn.Linear(len(_OOF_CRITIC_COLS), 2).to(device)
            opt_l = torch.optim.LBFGS(lin.parameters(), lr=0.8, max_iter=60)

            def _closure():
                opt_l.zero_grad()
                loss_l = F.binary_cross_entropy_with_logits(lin(xt), yt) + 0.05 * (lin.weight ** 2).mean()
                loss_l.backward()
                return loss_l

            opt_l.step(_closure)
            lin.eval()

            # Model B: Compact Regularized MLP (captures non-linear time x spell x core_rem interactions, t45 TH=0.914)
            torch.manual_seed(seed + f)
            mlp = torch.nn.Sequential(
                torch.nn.Linear(len(_OOF_CRITIC_COLS), 48),
                torch.nn.LayerNorm(48),
                torch.nn.SiLU(),
                torch.nn.Dropout(0.30),
                torch.nn.Linear(48, 2),
            ).to(device)
            opt_m = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=0.05)
            for _ in range(30):
                mlp.train()
                perm = torch.randperm(len(xt), device=device)
                for st_i in range(0, len(xt), 256):
                    bi = perm[st_i : st_i + 256]
                    lm = F.binary_cross_entropy_with_logits(mlp(xt[bi]), yt[bi])
                    opt_m.zero_grad()
                    lm.backward()
                    opt_m.step()
            mlp.eval()
        fold_models.append((lin, mlp, mu, sd))

        with torch.no_grad():
            for i in te_idx:
                xi = torch.from_numpy((ds.episodes[i]["s_vec"][:, _OOF_CRITIC_COLS] - mu) / sd).to(device)
                pr = 0.50 * torch.sigmoid(lin(xi)) + 0.50 * torch.sigmoid(mlp(xi))
                pr_np = pr.cpu().numpy()
                oof_p3[i] = pr_np[:, 0].astype(np.float32)
                oof_pth[i] = pr_np[:, 1].astype(np.float32)

    # For human expert replays, evaluate fold-ensemble average (strictly out-of-domain from AI folds)
    if fold_models:
        with torch.no_grad():
            for i, ep in enumerate(ds.episodes):
                if not ep.get("is_expert", False) or ep["s_vec"].shape[1] < 46:
                    continue
                p_acc = np.zeros((len(ep["a_slot"]), 2), dtype=np.float32)
                for lin, mlp, mu, sd in fold_models:
                    xi = torch.from_numpy((ep["s_vec"][:, _OOF_CRITIC_COLS] - mu) / sd).to(device)
                    p_acc += (0.50 * torch.sigmoid(lin(xi)) + 0.50 * torch.sigmoid(mlp(xi))).cpu().numpy()
                p_acc /= float(len(fold_models))
                oof_p3[i] = p_acc[:, 0]
                oof_pth[i] = p_acc[:, 1]
    return oof_p3, oof_pth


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
    expert_act_weight: float = 3.5,
    expert_noop_weight: float = 1.5,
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

    # First pass: ensure dense rewards/G_t exist, evaluate warmed V_ref(s_t) & calibrated V_prob(s_t), compute GAE & delta-V
    all_act_gae: list[float] = []
    all_act_dv: list[float] = []
    all_act_ep_adv: list[float] = []
    all_act_r: list[float] = []
    slot_credit_log: dict[int, list[tuple[float, float, float, float, str]]] = {}
    gae_by_bucket: dict[str, list[float]] = {"0-10s": [], "10-30s": [], ">30s": []}
    rage_dv_valid: list[float] = []
    rage_dv_empty: list[float] = []
    n_freeze_total = 0
    n_freeze_empty = 0
    n_og_total = 0
    n_og_th_seal = 0
    n_og_corridor = 0
    n_og_empty = 0
    n_rage_total = 0
    n_rage_empty = 0
    n_heal_total = 0
    n_heal_no_troop = 0
    n_far_unengaged = 0
    n_tome_total = 0
    n_tome_early_guard = 0
    noop_dv_by_bkt: dict[int, list[float]] = {}

    # Compute strictly Out-of-Fold 5-fold Base-Grouped win-prob Critics for zero-memorization Delta-V credit!
    oof_res = _compute_oof_win_probs(ds, device) if ref_model.prob_head is not None else None

    for ep_idx_i, ep in enumerate(ds.episodes):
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
        p3_ref = np.zeros(t_len, dtype=np.float32)
        pth_ref = np.zeros(t_len, dtype=np.float32)
        s_map_np = ep["s_map"]
        s_vec_np = ep["s_vec"]
        use_amp = device.type == "cuda"
        for start in range(0, t_len, 64):
            end = min(t_len, start + 64)
            sm = torch.from_numpy(s_map_np[start:end].astype(np.float32)).to(device, non_blocking=True)
            sv = torch.from_numpy(s_vec_np[start:end, : ref_model.in_vec_dim].astype(np.float32)).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                _, joint_z, _ = ref_model.encode(sm, sv)
                c_in = ref_model.critic_input(joint_z, sv)
                v_chunk = ref_model.value_head(c_in).squeeze(-1)
                p_chunk = torch.sigmoid(ref_model.prob_head(sv)) if (oof_res is None and ref_model.prob_head is not None) else None
            v_ref[start:end] = v_chunk.float().cpu().numpy()
            if p_chunk is not None:
                p_np = p_chunk.float().cpu().numpy()
                p3_ref[start:end] = p_np[:, 0]
                pth_ref[start:end] = p_np[:, 1]

        if oof_res is not None:
            p3_ref = oof_res[0][ep_idx_i]
            pth_ref = oof_res[1][ep_idx_i]

        v_prob = (0.60 * p3_ref + 0.40 * pth_ref) if (oof_res is not None or ref_model.prob_head is not None) else v_ref

        gae = np.zeros(t_len, dtype=np.float32)
        running_gae = 0.0
        for t in range(t_len - 1, -1, -1):
            next_v = float(v_ref[t + 1]) if t + 1 < t_len else 0.0
            delta = float(r_tot[t]) + gamma * next_v - float(v_ref[t])
            running_gae = delta + gamma * gae_lambda * running_gae
            gae[t] = running_gae

        ep_times = ep["times"] if ("times" in ep and len(ep["times"]) == t_len) else (ep["s_vec"][:, 0] * 180.0)
        t0_sec = float(ep_times[0]) if t_len > 0 else 0.0
        # Collect time-bucketed No-Op natural drift E[Delta-V | t_bucket, noop] on non-expert AI episodes
        # so early 4-10s casts do NOT free-ride on natural outer-row destruction progress!
        if not ep.get("is_expert", False):
            a_arr = ep["a_slot"]
            for ti in range(0, t_len, 5):
                if int(a_arr[ti]) != 0:
                    continue
                lo_n = max(0, ti - 5)
                hi_n = min(t_len, ti + 6)
                if (a_arr[lo_n:hi_n] != 0).any():
                    continue
                v_after_n = float(np.mean([v_prob[_idx_at_dt(ep_times, ti, dt_k)] for dt_k in (4.0, 6.0, 8.0)]))
                bkt = min(14, int(max(0.0, float(ep_times[ti]) - t0_sec) // 5.0))
                noop_dv_by_bkt.setdefault(bkt, []).append(v_after_n - float(v_prob[ti]))
        # Multi-step win-probability shift raw Delta-V = mean_{k in {4,6,8}s} V_prob(s_{t+k}) - V_prob(s_t)
        dv_prob = np.zeros(t_len, dtype=np.float32)
        act_idx = np.flatnonzero(ep["a_slot"] != 0)
        for ti in act_idx:
            t_i = int(ti)
            v_after = float(np.mean([v_prob[_idx_at_dt(ep_times, t_i, dt_k)] for dt_k in (4.0, 6.0, 8.0)]))
            dv_prob[t_i] = v_after - float(v_prob[t_i])

        # Opening-Planner + Stage-2-entry Critic + per-layout baseline subtraction (isolates Stage 2 from Stage 1!)
        lk = _layout_key(ep["path"])
        has_lk = lk is not None and len(by_layout.get(lk, [])) >= 2
        base_lk = float(np.mean(by_layout[lk])) if has_lk else global_mean
        op_pred = ep.get("opening_pred")
        op_ret = (
            0.50 * float(op_pred["pred_dest"]) + 0.45 * float(op_pred["pred_2star"]) + 0.60 * float(op_pred["pred_3star"])
            if isinstance(op_pred, dict) else None
        )
        if ref_model.prob_head is not None and t_len > 0:
            v0_ret = 0.50 * float(np.clip(s_vec_np[0, 1], 0.0, 1.0)) + 0.45 * float(pth_ref[0]) + 0.60 * float(p3_ref[0])
        else:
            v0_ret = base_lk
        if has_lk and op_ret is not None:
            base = 0.45 * base_lk + 0.35 * v0_ret + 0.20 * op_ret
        elif has_lk:
            base = 0.55 * base_lk + 0.45 * v0_ret
        elif op_ret is not None:
            base = 0.40 * global_mean + 0.35 * v0_ret + 0.25 * op_ret
        else:
            base = 0.50 * global_mean + 0.50 * v0_ret
        ep_adv = ep["ep_outcome_ret"] - base

        ep["raw_gae"] = gae
        ep["dv_prob"] = dv_prob
        ep["ep_adv"] = ep_adv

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
            sl_ti = int(ep["a_slot"][ti])
            if sl_ti == 9:
                n_tome_total += 1
                if ep.get("tome_early_guard_flags") is not None and bool(ep["tome_early_guard_flags"][ti]):
                    n_tome_early_guard += 1
            elif sl_ti == 11:
                n_heal_total += 1
                if ep.get("heal_no_troop_flags") is not None and bool(ep["heal_no_troop_flags"][ti]):
                    n_heal_no_troop += 1
            elif sl_ti == 12:
                n_freeze_total += 1
                if ep.get("freeze_empty_flags") is not None and bool(ep["freeze_empty_flags"][ti]):
                    n_freeze_empty += 1
            elif sl_ti == 18:
                n_og_total += 1
                if ep.get("og_th_seal_flags") is not None and bool(ep["og_th_seal_flags"][ti]):
                    n_og_th_seal += 1
                if ep.get("og_corridor_flags") is not None and bool(ep["og_corridor_flags"][ti]):
                    n_og_corridor += 1
                if ep.get("og_empty_flags") is not None and bool(ep["og_empty_flags"][ti]):
                    n_og_empty += 1
            elif sl_ti == 17:
                n_rage_total += 1
                is_empty_r = ep.get("rage_empty_flags") is not None and bool(ep["rage_empty_flags"][ti])
                if is_empty_r:
                    n_rage_empty += 1
            if ep.get("far_unengaged_flags") is not None and bool(ep["far_unengaged_flags"][ti]):
                n_far_unengaged += 1

    # Subtract time-bucketed No-Op baseline drift E[Delta-V | t_bucket, noop] from every action's dv_prob!
    all_noop_dvs = [v for vs in noop_dv_by_bkt.values() for v in vs]
    global_noop_drift = float(np.mean(all_noop_dvs)) if all_noop_dvs else 0.0
    noop_drift_map: dict[int, float] = {
        b: (float(np.mean(vs)) if len(vs) >= 10 else global_noop_drift)
        for b, vs in noop_dv_by_bkt.items()
    }
    for ep in ds.episodes:
        t_len_e = len(ep["a_slot"])
        ep_ts = ep["times"] if ("times" in ep and len(ep["times"]) == t_len_e) else (ep["s_vec"][:, 0] * 180.0)
        t0_e = float(ep_ts[0]) if t_len_e > 0 else 0.0
        dv_arr = ep["dv_prob"]
        for ti in np.flatnonzero(ep["a_slot"] != 0):
            bkt = min(14, int(max(0.0, float(ep_ts[ti]) - t0_e) // 5.0))
            dv_arr[ti] = float(dv_arr[ti]) - noop_drift_map.get(bkt, global_noop_drift)
            all_act_dv.append(float(dv_arr[ti]))
            if int(ep["a_slot"][ti]) == 17 and (not ep.get("is_expert", False)):
                is_empty_r = ep.get("rage_empty_flags") is not None and bool(ep["rage_empty_flags"][ti])
                if is_empty_r:
                    rage_dv_empty.append(float(dv_arr[ti]))
                else:
                    rage_dv_valid.append(float(dv_arr[ti]))

    gae_mean = float(np.mean(all_act_gae)) if all_act_gae else 0.0
    gae_std = max(float(np.std(all_act_gae)), 1e-4) if all_act_gae else 1.0
    ep_mean = float(np.mean(all_act_ep_adv)) if all_act_ep_adv else 0.0
    ep_std = max(float(np.std(all_act_ep_adv)), 1e-4) if all_act_ep_adv else 1.0
    # Zero-preserving RMS scales so r_act > 0 / Delta-V > 0 stay positive and negative stays negative!
    r_act_scale = max(float(np.sqrt(np.mean(np.square(all_act_r)))), 0.08) if all_act_r else 0.15
    dv_scale = max(float(np.sqrt(np.mean(np.square(all_act_dv)))), 0.03) if all_act_dv else 0.08

    # Per-slot centering for Delta-V_prob eliminates cast-time core-danger selection bias (so Tome & Core Rage
    # are compared fairly against other casts of the same spell, while global RMS serves as fallback for rare slots!)
    dv_by_slot: dict[int, list[float]] = {}
    for ep in ds.episodes:
        for ti in np.flatnonzero(ep["a_slot"] != 0):
            dv_by_slot.setdefault(int(ep["a_slot"][ti]), []).append(float(ep["dv_prob"][ti]))
    dv_slot_stats: dict[int, tuple[float, float]] = {
        s: (float(np.mean(vs)), max(float(np.std(vs)), 0.04))
        for s, vs in dv_by_slot.items()
        if len(vs) >= 8
    }

    # Second pass: slot-weighted blend (r_act + per-slot OOF Delta-V_prob + GAE + opening-adjusted ep_adv)
    max_bad_w_seen = 0.0
    n_bad_capped = 0
    for ep in ds.episodes:
        a_slot = ep["a_slot"]
        r_act = ep["r_act"]
        dv_prob = ep["dv_prob"]
        gae_norm = np.clip((ep["raw_gae"] - gae_mean) / gae_std, -3.0, 3.0)
        ep_norm = float(np.clip((ep["ep_adv"] - ep_mean) / ep_std, -3.0, 3.0))
        r_act_norm = np.clip(r_act / r_act_scale, -3.0, 3.0)

        # Default (No-Op & any uncategorized slot): short-horizon GAE + opening-adjusted episode outcome
        blended_adv = (NOOP_GAE_WEIGHT * gae_norm + (1.0 - NOOP_GAE_WEIGHT) * ep_norm).astype(np.float32)
        for ti in np.flatnonzero(a_slot != 0):
            s = int(a_slot[ti])
            if s in dv_slot_stats:
                s_mu, s_sd = dv_slot_stats[s]
                dv_n = float(np.clip((float(dv_prob[ti]) - s_mu) / s_sd, -3.0, 3.0))
            else:
                dv_n = float(np.clip(float(dv_prob[ti]) / dv_scale, -3.0, 3.0))
            if s in SHORT_HORIZON_SLOTS:
                wr, wdv, wg, we = SHORT_HORIZON_WEIGHTS  # 35% r_act + 35% Delta-V + 15% GAE + 15% ep
            elif s in MED_HORIZON_SLOTS:
                wr, wdv, wg, we = MED_HORIZON_WEIGHTS    # 30% r_act + 35% Delta-V + 15% GAE + 20% ep
            else:
                wr, wdv, wg, we = SHORT_HORIZON_WEIGHTS
            blended_adv[ti] = (
                wr * float(r_act_norm[ti])
                + wdv * dv_n
                + wg * float(gae_norm[ti])
                + we * ep_norm
            )

        blended_adv = np.clip(blended_adv, -2.5, 3.0)
        w = np.clip(np.exp(blended_adv / max(beta, 1e-3)), min_weight, max_weight).astype(np.float32)

        # Hard constraints on bad actions:
        # 1) Any action with r_act < 0 is strictly capped at <= bad_act_max_weight (0.70);
        # 2) Slot-level Unlikelihood (`bad_act_mask`) suppresses unambiguous slot-timing blunders:
        #    empty Freeze (12), Freeze/RC overlap (10/12), empty/outer Rage (17), and TH-sealing Overgrowth (18).
        # 3) Spatial grid-level Unlikelihood (`bad_grid_mask`) repels bad placement tiles for Freeze (12),
        #    Rage (17), and ALL bad Overgrowth placements (th_seal, corridor_block, empty_flank) WITHOUT
        #    suppressing slot_head from casting Overgrowth altogether!
        if ep.get("is_expert", False):
            # Verified human 3-star master trajectories: ZERO Unlikelihood suppression,
            # strong positive anchor on BOTH human action decisions AND human patience/no-op holds!
            severe_slot_bad = np.zeros(len(a_slot), dtype=bool)
            severe_grid_bad = np.zeros(len(a_slot), dtype=bool)
            act_m_exp = a_slot != 0
            noop_m_exp = ~act_m_exp
            w[act_m_exp] = np.clip(np.maximum(w[act_m_exp], float(expert_act_weight)), min_weight, max_weight)
            w[noop_m_exp] = np.clip(np.maximum(w[noop_m_exp], float(expert_noop_weight)), min_weight, max_weight)
        else:
            bad_mask = (a_slot != 0) & (r_act < 0.0)
            # Include Grand Warden Tome (slot 9) so early-far Guardian blunders (r_act <= -0.18) trigger UL + AWR_w=0!
            slot_ul_slots = np.isin(a_slot, [9, 10, 11, 12, 13, 15, 17])
            severe_slot_bad = (slot_ul_slots & (r_act <= -0.18)) | ((a_slot == 18) & (r_act <= -0.24))
            spatial_ul_slots = np.isin(a_slot, [11, 12, 13, 15, 17, 18])
            severe_grid_bad = spatial_ul_slots & (r_act <= -0.18)
            zero_awr = severe_slot_bad | severe_grid_bad
            if bad_mask.any():
                n_bad_capped += int((w[bad_mask] > bad_act_max_weight).sum())
                w[bad_mask] = np.minimum(w[bad_mask], bad_act_max_weight)
                w[zero_awr] = 0.0
                max_bad_w_seen = max(max_bad_w_seen, float(w[bad_mask].max()))

        ep["step_weights"] = w
        ep["bad_act_mask"] = severe_slot_bad
        ep["bad_grid_mask"] = severe_grid_bad

        short_name = "/".join(Path(ep["path"]).parts[-3:-1])
        for ti in np.flatnonzero(a_slot != 0):
            s = int(a_slot[ti])
            slot_credit_log.setdefault(s, []).append(
                (float(w[ti]), float(r_act[ti]), float(dv_prob[ti]), float(ep["dest"]), short_name)
            )

    if verbose and slot_credit_log:
        b_str = " | ".join(
            f"{k}: raw={np.mean(v):+.3f} (n={len(v)})" if v else f"{k}: n=0"
            for k, v in gae_by_bucket.items()
        )
        rv_str = f"{np.mean(rage_dv_valid):+.4f}(n={len(rage_dv_valid)})" if rage_dv_valid else "n=0"
        re_str = f"{np.mean(rage_dv_empty):+.4f}(n={len(rage_dv_empty)})" if rage_dv_empty else "n=0"
        nd_str = " ".join(
            f"{b*5}-{(b+1)*5}s:{noop_drift_map.get(b, global_noop_drift):+.4f}" for b in (0, 1, 2, 3, 4)
        )
        print(
            f"\n[CREDIT-ASSIGNMENT] Drift-Subtracted OOF Delta-V + Troop-Gated Credit (gamma={gamma}, lam={gae_lambda}, "
            f"r_act_rms={r_act_scale:.3f}, dv_rms={dv_scale:.4f}, bad_cap<={bad_act_max_weight:.2f}, "
            f"max_w(r<0)={max_bad_w_seen:.2f}, capped={n_bad_capped}, "
            f"tome_early_g={n_tome_early_guard}/{n_tome_total}, "
            f"heal_notroop={n_heal_no_troop}/{n_heal_total}, far_uneng={n_far_unengaged}, "
            f"freeze_empty={n_freeze_empty}/{n_freeze_total}, "
            f"og(th={n_og_th_seal},corr={n_og_corridor},empty={n_og_empty})/{n_og_total}, "
            f"rage_empty={n_rage_empty}/{n_rage_total}):"
        )
        print(f"  [NOOP-DRIFT BASELINE] {nd_str} (global={global_noop_drift:+.4f})")
        print(f"  [DELTA-V RAGE CHECK] valid_core_rage dV={rv_str} vs empty_perim_rage dV={re_str}")
        print(f"  [GAE-BY-TIME] {b_str}")
        print(
            f"  {'Slot':<4} {'Name':<17} {'Grp':<5} {'N':>3} | "
            f"{'r_act(min/avg/max)':<21} | {'dV_prob(min/avg/max)':<21} | {'AWR_w(min/avg/max)':<19} | {'Pos/Neg':>7}"
        )
        for s in sorted(slot_credit_log):
            recs = slot_credit_log[s]
            ws = [x[0] for x in recs]
            rs = [x[1] for x in recs]
            dvs = [x[2] for x in recs]
            n_pos = sum(1 for x in ws if x >= 1.15)
            n_neg = sum(1 for x in ws if x <= 0.85)
            grp = "short" if s in SHORT_HORIZON_SLOTS else ("med" if s in MED_HORIZON_SLOTS else "other")
            print(
                f"  {s:<4} {SLOT_NAMES.get(s, '?'):<17} {grp:<5} {len(recs):>3} | "
                f"{min(rs):+6.2f}/{np.mean(rs):+6.2f}/{max(rs):+6.2f} | "
                f"{min(dvs):+6.3f}/{np.mean(dvs):+6.3f}/{max(dvs):+6.3f} | "
                f"{min(ws):5.2f}/{np.mean(ws):5.2f}/{max(ws):5.2f} | "
                f"{n_pos:>3}/{n_neg:<3}"
            )
        print("", flush=True)

    return {
        "mean_return": round(global_mean, 4),
        "gae_std": round(gae_std, 4),
        "r_act_scale": round(r_act_scale, 4),
        "dv_scale": round(dv_scale, 4),
        "rage_dv_valid": round(float(np.mean(rage_dv_valid)), 4) if rage_dv_valid else None,
        "rage_dv_empty": round(float(np.mean(rage_dv_empty)), 4) if rage_dv_empty else None,
        "max_bad_w": round(max_bad_w_seen, 4),
        "freeze_empty": n_freeze_empty,
        "freeze_total": n_freeze_total,
        "og_th_seal": n_og_th_seal,
        "og_corridor": n_og_corridor,
        "og_empty": n_og_empty,
        "og_total": n_og_total,
        "rage_empty": n_rage_empty,
        "rage_total": n_rage_total,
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


def masked_grid_unlikelihood_loss(
    grid_logits: torch.Tensor,
    a_grid_idx: torch.Tensor,
    grid_mask: torch.Tensor,
    bad_grid: torch.Tensor,
    *,
    sigma: float = 2.5,
) -> torch.Tensor:
    """Spatial Unlikelihood -log(1 - sum_{g in N(g_bad)} p(g | s, slot)) pushing grid_head mass off bad tiles."""
    bad_m = (bad_grid > 0.5) & (a_grid_idx >= 0)
    if not bad_m.any():
        return torch.tensor(0.0, device=grid_logits.device)
    gl = grid_logits[bad_m].float()
    gm = grid_mask[bad_m].view(gl.shape[0], -1)
    idx = a_grid_idx[bad_m]
    probs = F.softmax(gl.masked_fill(~gm, -1e4), dim=-1)

    dev = grid_logits.device
    coords = torch.arange(GRID_SIZE, device=dev, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    yy_f = yy.reshape(1, -1)
    xx_f = xx.reshape(1, -1)
    gr = (idx // GRID_SIZE).float().unsqueeze(1)
    gc = (idx % GRID_SIZE).float().unsqueeze(1)
    d2 = (yy_f - gr).square() + (xx_f - gc).square()
    # Local spatial Gaussian penalty weight (peak 1.0 at bad tile, truncated smoothly at 2*sigma)
    r_cut2 = float((2.0 * sigma) ** 2)
    g_bad = torch.exp(-0.5 * d2 / (sigma * sigma)) * (d2 <= r_cut2).float() * gm.float()
    p_bad_region = (probs * g_bad).sum(dim=-1).clamp(max=0.98)
    return (-torch.log1p(-p_bad_region)).mean()


@torch.no_grad()
def evaluate_rl(
    model: FactorizedBattlePolicy,
    loader: DataLoader,
    device: torch.device,
    grid_sigma: float = 1.5,
) -> dict[str, float]:
    """Evaluate both overall imitation metrics AND credit-aware RL metrics (positive-credit acc + bad-action/grid suppression)."""
    base = evaluate(model, loader, device, grid_sigma=grid_sigma)
    model.eval()
    pos_act_hit, pos_act_tot = 0, 0
    pos_grid_hit, pos_grid_tot = 0, 0
    bad_p_sum, bad_tot = 0.0, 0
    bad_gp_sum, bad_gtot = 0.0, 0
    coords = torch.arange(GRID_SIZE, device=device, dtype=torch.float32)
    yy_g, xx_g = torch.meshgrid(coords, coords, indexing="ij")
    yy_gf, xx_gf = yy_g.reshape(1, -1), xx_g.reshape(1, -1)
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
        bad_grid = batch["bad_grid"].to(device, non_blocking=True)

        slot_logits, grid_logits, _ = model(s_map, s_vec, slot_mask, grid_mask, cond_slot=a_slot)
        masked_sl = slot_logits.float().masked_fill(~slot_mask, -1e9)
        pred_slot = masked_sl.argmax(dim=-1)

        pos_m = (a_slot != 0) & (bad_act < 0.5) & (bad_grid < 0.5) & (awr_w >= 0.85)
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

        bad_gm = (bad_grid > 0.5) & (a_grid_idx >= 0)
        if bad_gm.any():
            gm_b = grid_mask[bad_gm].view(int(bad_gm.sum().item()), -1)
            gl_b = grid_logits[bad_gm].float().view(int(bad_gm.sum().item()), -1).masked_fill(~gm_b, -1e9)
            gp = F.softmax(gl_b, dim=-1)
            idx_b = a_grid_idx[bad_gm]
            d2 = (yy_gf - (idx_b // GRID_SIZE).float().unsqueeze(1)).square() + (xx_gf - (idx_b % GRID_SIZE).float().unsqueeze(1)).square()
            g_bad = torch.exp(-0.5 * d2 / 6.25) * (d2 <= 25.0).float() * gm_b.float()
            bad_gp_sum += float((gp * g_bad).sum(dim=-1).sum().item())
            bad_gtot += int(bad_gm.sum().item())

    base["pos_act_acc"] = (pos_act_hit / pos_act_tot) if pos_act_tot > 0 else base["act_acc"]
    base["pos_grid_near3"] = (pos_grid_hit / pos_grid_tot) if pos_grid_tot > 0 else base["grid_near3"]
    base["bad_act_p"] = (bad_p_sum / bad_tot) if bad_tot > 0 else 0.0
    base["bad_act_n"] = float(bad_tot)
    base["bad_grid_p"] = (bad_gp_sum / bad_gtot) if bad_gtot > 0 else 0.0
    base["bad_grid_n"] = float(bad_gtot)
    return base


def build_rl_sampler(
    ds: BattleTrajectoryDataset,
    is_rl_ep: list[bool],
    *,
    is_expert_ep: list[bool] | None = None,
    action_fraction: float = 0.45,
    rl_mix_ratio: float = 0.65,
    expert_mix_ratio: float = 0.30,
    epoch_samples: int = 8000,
) -> WeightedRandomSampler:
    """Balance (NoOp vs Action), equalized active slots, and Expert / RL / BC group budgets."""
    n = len(ds)
    slots = np.empty(n, dtype=np.int64)
    from_rl = np.empty(n, dtype=bool)
    from_exp = np.empty(n, dtype=bool)
    exp_flags = is_expert_ep if is_expert_ep is not None else [False] * len(ds.episodes)
    for idx, (ep_i, st_i) in enumerate(ds.index):
        slots[idx] = int(ds.episodes[ep_i]["a_slot"][st_i])
        from_exp[idx] = bool(exp_flags[ep_i])
        from_rl[idx] = bool(is_rl_ep[ep_i]) and (not from_exp[idx])
    from_bc = (~from_rl) & (~from_exp)

    has_exp = bool(from_exp.any())
    has_rl = bool(from_rl.any())
    has_bc = bool(from_bc.any())
    is_act = slots != 0
    weights = np.ones(n, dtype=np.float64)

    exp_b = float(expert_mix_ratio) if has_exp else 0.0
    rem = max(0.0, 1.0 - exp_b)
    if has_rl and has_bc:
        rl_b = rem * float(rl_mix_ratio)
        bc_b = rem * (1.0 - float(rl_mix_ratio))
    elif has_rl:
        rl_b, bc_b = rem, 0.0
    elif has_bc:
        rl_b, bc_b = 0.0, rem
    else:
        rl_b, bc_b = 0.0, 0.0

    for grp_mask, grp_budget in ((from_exp, exp_b), (from_rl, rl_b), (from_bc, bc_b)):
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
    parser.add_argument("--expert-dirs", type=Path, nargs="*", default=[], help="Verified human 3-star master replay dirs (strictly train, protected from UL)")
    parser.add_argument("--expert-mix-ratio", type=float, default=0.30, help="Fraction of training samples drawn from --expert-dirs")
    parser.add_argument("--expert-act-weight", type=float, default=3.5, help="Minimum AWR weight on human expert action steps")
    parser.add_argument("--expert-noop-weight", type=float, default=1.5, help="Minimum AWR weight on human expert patience/no-op steps")
    parser.add_argument(
        "--expert-slot-anchor",
        action="store_true",
        help="Anchor slot_head timing on --expert-dirs; pair with --ai-pos-slot-coef > 0 to also learn from positive-Delta-V AI actions",
    )
    parser.add_argument(
        "--ai-pos-slot-coef",
        type=float,
        default=0.0,
        help="Under --expert-slot-anchor, weight on AI steps with strong positive credit (awr_w>=1.15 & non-bad) so Delta-V AI wins also refine slot_head",
    )
    parser.add_argument(
        "--tome-guard-pos-coef",
        type=float,
        default=0.40,
        help="Under --expert-slot-anchor, targeted positive slot_head reinforcement STRICTLY for confirmed high-value Guardian/TH Warden Tome (slot 9, awr_w>=2.0 & non-bad) so slot 9 learns sharp contrast against early-far Guardian UL without polluting any spells",
    )
    parser.add_argument(
        "--expert-val-count",
        type=int,
        default=0,
        help="Optional number of --expert-dirs episodes held out to measure human timing accuracy",
    )
    parser.add_argument("--out", type=Path, default=Path("models/stage2-rl-policy.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epoch-samples", type=int, default=8000, help="Samples drawn per epoch (avoids 30x action overfitting)")
    parser.add_argument("--lr", type=float, default=5e-5, help="Smooth RL fine-tuning LR")
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.975, help="Per-tick short-horizon discount at 10Hz (~0.78/s)")
    parser.add_argument("--gae-lambda", type=float, default=0.90, help="Short-horizon GAE trace decay lambda")
    parser.add_argument("--critic-warmup-epochs", type=int, default=12, help="Epochs to warm up Critic value_head + prob_head before Delta-V/GAE")
    parser.add_argument("--critic-warmup-lr", type=float, default=1e-3, help="LR for frozen-policy Critic warm-up")
    parser.add_argument("--prob-coef", type=float, default=0.35, help="BCE loss weight for calibrated (P(3*), P(TH)) prob_head")
    parser.add_argument("--no-win-prob-critic", action="store_true", help="Disable direct s_vec critic skip & dual win-prob head")
    parser.add_argument(
        "--policy-vec-dim",
        type=int,
        default=0,
        help="s_vec dims fed to policy global_mlp (0=auto: 34 when 44-dim ledger Critic is active, blocking replay-vs-live shortcut in dims 34..43)",
    )
    parser.add_argument("--beta", type=float, default=0.80, help="AWR temperature on normalized advantage")
    parser.add_argument("--max-weight", type=float, default=6.0, help="Upper clip on exp(A/beta) advantage weight")
    parser.add_argument("--bad-act-max-weight", type=float, default=BAD_ACT_MAX_WEIGHT, help="Hard AWR_w cap when r_act < 0")
    parser.add_argument("--unlikelihood-coef", type=float, default=0.08, help="Slot-head Unlikelihood suppression weight")
    parser.add_argument("--grid-ul-coef", type=float, default=0.15, help="Spatial grid-head Unlikelihood repulsion weight on bad placements")
    parser.add_argument("--grid-ul-sigma", type=float, default=2.5, help="Spatial Gaussian radius (tiles) for grid-head Unlikelihood")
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

    if not args.bc_dirs and not args.rl_dirs and not args.expert_dirs:
        raise SystemExit("Provide at least one of --bc-dirs, --rl-dirs, or --expert-dirs!")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else args.device)

    bc_paths = discover_trajectories(args.bc_dirs) if args.bc_dirs else []
    rl_paths = discover_trajectories(args.rl_dirs) if args.rl_dirs else []
    exp_paths = discover_trajectories(args.expert_dirs) if args.expert_dirs else []
    rl_set = {str(p.resolve()) for p in rl_paths}
    exp_set = {str(p.resolve()) for p in exp_paths}
    non_exp_paths = [p for p in dict.fromkeys(bc_paths + rl_paths) if str(p.resolve()) not in exp_set]
    if not non_exp_paths and not exp_paths:
        raise SystemExit("No bc-trajectory.npz files found!")

    rng = random.Random(args.seed)
    shuffled = list(non_exp_paths)
    rng.shuffle(shuffled)
    exp_shuffled = list(exp_paths)
    rng.shuffle(exp_shuffled)
    n_exp_val = min(max(0, int(args.expert_val_count)), max(0, len(exp_shuffled) - 2))
    exp_val_paths = exp_shuffled[:n_exp_val]
    exp_train_paths = exp_shuffled[n_exp_val:]

    if len(shuffled) >= 4 and args.val_ratio > 0:
        n_val = max(1, int(round(len(shuffled) * args.val_ratio)))
        val_paths = shuffled[:n_val]
        train_paths = shuffled[n_val:] + exp_train_paths
    else:
        train_paths = shuffled + exp_train_paths
        val_paths = shuffled if shuffled else exp_train_paths

    train_ds = BattleTrajectoryDataset(train_paths, awr_beta=0.0, d4_augment=False, min_destruction=args.min_destruction)
    val_ds = BattleTrajectoryDataset(val_paths, awr_beta=0.0, d4_augment=False, min_destruction=args.min_destruction)
    exp_val_ds = (
        BattleTrajectoryDataset(exp_val_paths, awr_beta=0.0, d4_augment=False, min_destruction=0)
        if exp_val_paths else None
    )
    for ep in train_ds.episodes:
        ep["is_expert"] = str(Path(ep["path"]).resolve()) in exp_set
        if ep["is_expert"]:
            _canonicalize_expert_svec(ep)
    for ep in val_ds.episodes:
        ep["is_expert"] = str(Path(ep["path"]).resolve()) in exp_set
        if ep["is_expert"]:
            _canonicalize_expert_svec(ep)
    if exp_val_ds is not None:
        for ep in exp_val_ds.episodes:
            ep["is_expert"] = True
            _canonicalize_expert_svec(ep)
    n_exp_loaded = sum(1 for ep in train_ds.episodes if ep["is_expert"])
    if n_exp_loaded:
        print(
            f"[EXPERT-ANCHOR] Loaded {n_exp_loaded} verified human 3-star episodes into train "
            f"(val_human={len(exp_val_paths)}, slot_anchor={args.expert_slot_anchor}, "
            f"mix={args.expert_mix_ratio:.0%}, act_w>={args.expert_act_weight:.1f}, noop_w>={args.expert_noop_weight:.1f}, UL=OFF)",
            flush=True,
        )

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
    data_vec_dim = int(train_ds.episodes[0]["s_vec"].shape[1])
    ckpt_vec_dim = int(cfg.get("in_vec_dim", 28))
    target_vec_dim = max(ckpt_vec_dim, data_vec_dim)
    use_win_prob_critic = not args.no_win_prob_critic
    if args.policy_vec_dim > 0:
        policy_vec_dim = min(target_vec_dim, int(args.policy_vec_dim))
    elif use_win_prob_critic and target_vec_dim >= 46:
        # Policy global_mlp uses strictly aligned 36 dims (34 base + 2 Guardian alive/dist);
        # Critic/prob_head use full 46 dims (including 10d Remaining-Building Ledger)!
        policy_vec_dim = 36
    elif use_win_prob_critic and target_vec_dim >= 44:
        policy_vec_dim = 34
    else:
        policy_vec_dim = target_vec_dim
    model = FactorizedBattlePolicy(
        in_map_channels=cfg.get("in_map_channels", 13),
        in_vec_dim=target_vec_dim,
        hidden_ch=cfg.get("hidden_ch", 64),
        global_dim=cfg.get("global_dim", 128),
        num_slots=cfg.get("num_slots", 18),
        dropout=args.dropout,
        critic_use_svec=use_win_prob_critic,
        has_prob_head=use_win_prob_critic,
        policy_vec_dim=policy_vec_dim,
    ).to(device)
    st = dict(ckpt["model_state"])
    if "global_mlp.0.weight" in st:
        old_w = st["global_mlp.0.weight"]
        if policy_vec_dim > old_w.shape[1]:
            new_w = torch.zeros((old_w.shape[0], policy_vec_dim), dtype=old_w.dtype, device=old_w.device)
            new_w[:, : old_w.shape[1]] = old_w
            st["global_mlp.0.weight"] = new_w
            print(
                f"[STAGE2-RL-GAE] Expanded global_mlp.0.weight {old_w.shape[1]} -> {policy_vec_dim} "
                f"(+{policy_vec_dim - old_w.shape[1]} dims, zero-initialized for exact policy warm-start)",
                flush=True,
            )
        elif policy_vec_dim < old_w.shape[1]:
            st["global_mlp.0.weight"] = old_w[:, :policy_vec_dim].clone()
            print(
                f"[STAGE2-RL-GAE] Sliced global_mlp.0.weight {old_w.shape[1]} -> {policy_vec_dim} "
                f"(policy strictly on aligned dims, Critic uses full {target_vec_dim} dims)",
                flush=True,
            )
    print(
        f"[STAGE2-RL-GAE] Feature routing: policy global_mlp={policy_vec_dim}d (shortcut-free) | "
        f"Critic/prob_head={target_vec_dim}d (full 44d ledger)",
        flush=True,
    )
    # Drop mismatched value_head / prob_head shapes when upgrading from legacy critic -> s_vec-connected dual Critic
    cur_sd = model.state_dict()
    dropped_keys = [k for k, v in list(st.items()) if k not in cur_sd or cur_sd[k].shape != v.shape]
    for k in dropped_keys:
        st.pop(k, None)
    if dropped_keys:
        print(f"[STAGE2-RL-GAE] Freshly initialized upgraded Critic heads (dropped {len(dropped_keys)} legacy keys)", flush=True)
    model.load_state_dict(st, strict=False)

    # Frozen reference policy + Critic for KL regularization and GAE step-level advantage
    ref_model = copy.deepcopy(model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    use_d4 = not args.no_d4

    # Optional before/after 26s Overgrowth masking diagnostic when --diag-only is requested
    if args.diag_only:
        all_eps = list(train_ds.episodes) + list(val_ds.episodes)
        by_slot_diff: dict[int, list[tuple[float, float]]] = {}
        for ep in all_eps:
            _, r_unmasked = compute_dense_step_rewards(ep, apply_og_mask=False)
            _, r_masked = compute_dense_step_rewards(ep, apply_og_mask=True)
            for ti in np.flatnonzero(ep["a_slot"] != 0):
                s = int(ep["a_slot"][ti])
                if s in (9, 11, 12, 17, 18):
                    by_slot_diff.setdefault(s, []).append((float(r_unmasked[ti]), float(r_masked[ti])))
        print("\n[DIAG-OG-MASK] Before vs After 26s Overgrowth Suppression (All Episodes):", flush=True)
        for s in (9, 11, 12, 17, 18):
            recs = by_slot_diff.get(s) or []
            if not recs:
                continue
            n_chg = sum(1 for a, b in recs if abs(a - b) > 1e-4)
            n_neg_old = sum(1 for a, _ in recs if a < 0.0)
            n_neg_new = sum(1 for _, b in recs if b < 0.0)
            print(
                f"  Slot {s:<2d} ({SLOT_NAMES.get(s, '?'):<16}): N={len(recs):3d} | "
                f"changed={n_chg:3d} | r_act avg: {np.mean([a for a, _ in recs]):+.3f} -> {np.mean([b for _, b in recs]):+.3f} "
                f"| neg: {n_neg_old} -> {n_neg_new}",
                flush=True,
            )
        print("", flush=True)

    # Step 1: Precompute dense rewards & short-horizon discounted returns G_t under gamma=0.975
    precompute_short_horizon_returns(train_ds, gamma=args.gamma)
    precompute_short_horizon_returns(val_ds, gamma=args.gamma)
    if exp_val_ds is not None:
        precompute_short_horizon_returns(exp_val_ds, gamma=args.gamma)

    # Step 1b: Mask Ch 0..3 inside active 26s Overgrowth circles on historical trajectories so neural inputs match live encoder
    n_og_tr = apply_overgrowth_mask_to_dataset(train_ds)
    n_og_va = apply_overgrowth_mask_to_dataset(val_ds)
    if exp_val_ds is not None:
        apply_overgrowth_mask_to_dataset(exp_val_ds)
    print(f"[OG-MASK] Masked Ch 0..3 inside active 26s Overgrowth circles: train={n_og_tr} frames, val={n_og_va} frames", flush=True)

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
        expert_act_weight=args.expert_act_weight,
        expert_noop_weight=args.expert_noop_weight,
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
        expert_act_weight=args.expert_act_weight,
        expert_noop_weight=args.expert_noop_weight,
        verbose=False,
    )
    if exp_val_ds is not None:
        assign_step_credit_and_gae(
            exp_val_ds,
            ref_model,
            device,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            beta=args.beta,
            max_weight=args.max_weight,
            bad_act_max_weight=args.bad_act_max_weight,
            expert_act_weight=args.expert_act_weight,
            expert_noop_weight=args.expert_noop_weight,
            verbose=False,
        )
    if args.diag_only:
        print(f"[DIAG-ONLY] Critic warmup={warmup_stats} | Credit={credit_stats}", flush=True)
        return

    is_rl_ep = [str(Path(ep["path"]).resolve()) in rl_set for ep in train_ds.episodes]
    is_exp_ep = [bool(ep.get("is_expert", False)) for ep in train_ds.episodes]
    sampler = build_rl_sampler(
        train_ds,
        is_rl_ep,
        is_expert_ep=is_exp_ep,
        action_fraction=args.action_fraction,
        rl_mix_ratio=args.rl_mix_ratio,
        expert_mix_ratio=args.expert_mix_ratio,
        epoch_samples=args.epoch_samples,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    exp_val_loader = DataLoader(exp_val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0) if exp_val_ds is not None else None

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
        f"bad_p={init_val['bad_act_p']:.3f}(n={int(init_val['bad_act_n'])}) "
        f"bad_gp={init_val['bad_grid_p']:.3f}(n={int(init_val['bad_grid_n'])}) val_mae={init_val['val_mae']:.3f}",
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
            raw_awr_w = batch["awr_weight"].to(device, non_blocking=True)
            bad_act = batch["bad_act"].to(device, non_blocking=True)
            bad_grid = batch["bad_grid"].to(device, non_blocking=True)
            is_exp = batch["is_expert"].to(device, non_blocking=True)
            y_3star = batch["y_3star"].to(device, non_blocking=True)
            y_th = batch["y_th"].to(device, non_blocking=True)
            # Normalize batch AWR weights over positive-weight frames so zeroed bad actions don't distort LR
            awr_w = raw_awr_w / raw_awr_w.mean().clamp_min(1e-6)

            if use_d4:
                s_map, grid_mask, a_grid_idx = apply_d4_batch_gpu(s_map, grid_mask, a_grid_idx, is_spatial)
            if args.input_noise > 0.0:
                s_map_in = (s_map + torch.randn_like(s_map) * args.input_noise).clamp_min(0.0)
                s_vec_in = s_vec.clone()
                if args.expert_slot_anchor and s_vec_in.shape[1] >= 28:
                    # Jitter hero HP proxy dims & ledger dims so slot_head never memorizes replay-vs-live numeric quirks
                    s_vec_in[:, 24:28] = (s_vec_in[:, 24:28] + torch.randn_like(s_vec_in[:, 24:28]) * 0.10).clamp(0.0, 1.0)
                    if s_vec_in.shape[1] >= 46:
                        s_vec_in[:, 36:46] = (s_vec_in[:, 36:46] + torch.randn_like(s_vec_in[:, 36:46]) * 0.05).clamp_min(0.0)
                    elif s_vec_in.shape[1] >= 44:
                        s_vec_in[:, 34:44] = (s_vec_in[:, 34:44] + torch.randn_like(s_vec_in[:, 34:44]) * 0.05).clamp_min(0.0)
            else:
                s_map_in = s_map
                s_vec_in = s_vec

            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                ref_slot_logits, _, _ = ref_model(s_map, s_vec, slot_mask, grid_mask, cond_slot=a_slot)

            with torch.amp.autocast("cuda", enabled=use_amp):
                f_map, joint_z, g_emb = model.encode(s_map_in, s_vec_in)
                slot_logits = model.slot_head(joint_z).masked_fill(~slot_mask, -1e4)
                slot_ctx = g_emb + model.slot_embed(a_slot)
                g_feat = model.grid_cond(f_map, slot_ctx)
                grid_logits = model.grid_head(g_feat).flatten(1).masked_fill(~grid_mask.flatten(1), -1e4)
                c_in = model.critic_input(joint_z, s_vec_in)
                value = model.value_head(c_in).squeeze(-1)
                win_logits = model.prob_head(s_vec_in) if model.prob_head is not None else None
                if args.expert_slot_anchor:
                    # Slot timing (`l_slot`) is anchored on verified Human Master trajectories, PLUS optional
                    # positive-Delta-V AI actions (`--ai-pos-slot-coef > 0`) so calibrated OOF Delta-V wins
                    # directly refine slot timing without early-dump pollution!
                    exp_slot_m = is_exp > 0.5
                    if exp_slot_m.any():
                        w_sl = awr_w[exp_slot_m]
                        w_sl = w_sl / w_sl.mean().clamp_min(1e-6)
                        l_slot_exp = (masked_slot_loss(slot_logits[exp_slot_m], a_slot[exp_slot_m], slot_mask[exp_slot_m], smoothing=0.02) * w_sl).mean()
                    else:
                        l_slot_exp = torch.tensor(0.0, device=device)
                    if args.ai_pos_slot_coef > 0.0:
                        ai_pos_m = (~exp_slot_m) & (bad_act < 0.5) & (bad_grid < 0.5) & (raw_awr_w >= 1.15)
                        if ai_pos_m.any():
                            w_ai = raw_awr_w[ai_pos_m]
                            w_ai = w_ai / w_ai.mean().clamp_min(1e-6)
                            l_slot_ai = (masked_slot_loss(slot_logits[ai_pos_m], a_slot[ai_pos_m], slot_mask[ai_pos_m], smoothing=0.02) * w_ai).mean()
                        else:
                            l_slot_ai = torch.tensor(0.0, device=device)
                        l_slot = l_slot_exp + float(args.ai_pos_slot_coef) * l_slot_ai
                    else:
                        l_slot = l_slot_exp
                    if args.tome_guard_pos_coef > 0.0:
                        # Strictly reinforce ONLY Tome casts that actually hit close Guardian (dim 35 <= 9.5/44)
                        # OR close Town Hall (dim 41 <= 8.0/44) so slot 9 learns a sharp distance boundary!
                        if s_vec.shape[1] >= 46:
                            g_close_t = (s_vec[:, 34] > 0.5) & (s_vec[:, 35] <= (9.5 / 44.0))
                            th_close_t = s_vec[:, 41] <= (8.0 / 44.0)
                            tome_hit_m = g_close_t | th_close_t
                        else:
                            tome_hit_m = torch.ones_like(a_slot, dtype=torch.bool)
                        tome_pos_m = (~exp_slot_m) & (a_slot == 9) & (bad_act < 0.5) & (raw_awr_w >= 2.0) & tome_hit_m
                        if tome_pos_m.any():
                            w_tm = raw_awr_w[tome_pos_m]
                            w_tm = w_tm / w_tm.mean().clamp_min(1e-6)
                            l_slot_tome = (masked_slot_loss(slot_logits[tome_pos_m], a_slot[tome_pos_m], slot_mask[tome_pos_m], smoothing=0.02) * w_tm).mean()
                            l_slot = l_slot + float(args.tome_guard_pos_coef) * l_slot_tome
                else:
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
                l_grid_ul = (
                    masked_grid_unlikelihood_loss(
                        grid_logits, a_grid_idx, grid_mask, bad_grid, sigma=args.grid_ul_sigma
                    )
                    if args.grid_ul_coef > 0.0 else torch.tensor(0.0, device=device)
                )
                # Do NOT anchor KL to ref_model on confirmed bad_act frames (nor on human expert frames under --expert-slot-anchor!)
                kl_per = masked_kl_ref_to_theta(ref_slot_logits, slot_logits, slot_mask)
                if args.expert_slot_anchor:
                    kl_keep = ((1.0 - bad_act.float()) * (1.0 - is_exp.float())).clamp(0.0, 1.0)
                else:
                    kl_keep = (1.0 - bad_act.float()).clamp(0.0, 1.0)
                l_kl = (kl_per * kl_keep).sum() / kl_keep.sum().clamp_min(1.0)
                l_val = F.mse_loss(value.float(), step_return)
                if win_logits is not None and args.prob_coef > 0.0:
                    ai_prob_m = is_exp < 0.5
                    if ai_prob_m.any():
                        prob_targets = torch.stack([y_3star[ai_prob_m], y_th[ai_prob_m]], dim=-1)
                        l_prob = F.binary_cross_entropy_with_logits(win_logits[ai_prob_m].float(), prob_targets)
                    else:
                        l_prob = torch.tensor(0.0, device=device)
                else:
                    l_prob = torch.tensor(0.0, device=device)
                loss = (
                    l_slot
                    + 1.2 * l_grid
                    + args.unlikelihood_coef * l_ul
                    + args.grid_ul_coef * l_grid_ul
                    + args.kl_coef * l_kl
                    + args.critic_coef * l_val
                    + args.prob_coef * l_prob
                )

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
        exp_val_m = evaluate_rl(model, exp_val_loader, device, grid_sigma=args.grid_sigma) if exp_val_loader is not None else None
        dt = time.monotonic() - t0
        if args.expert_slot_anchor and exp_val_m is not None:
            # Under --expert-slot-anchor, score slot timing on HELD-OUT HUMAN episodes and spatial/blunder metrics on AI val!
            score = (
                0.40 * exp_val_m["pos_act_acc"]
                + 0.20 * exp_val_m["slot_acc"]
                + 0.25 * val_m["pos_grid_near3"]
                + 0.15 * exp_val_m["pos_grid_near3"]
                - 0.25 * val_m["bad_act_p"]
                - 0.20 * val_m["bad_grid_p"]
                - 0.08 * exp_val_m["loss"]
            )
            val_m["h_slot_acc"] = exp_val_m["slot_acc"]
            val_m["h_pos_act"] = exp_val_m["pos_act_acc"]
            val_m["h_pos_g3"] = exp_val_m["pos_grid_near3"]
        else:
            # Credit-aware RL validation score: reward accuracy on POSITIVE-credit actions & active suppression of bad actions!
            score = (
                0.45 * val_m["pos_act_acc"]
                + 0.35 * val_m["pos_grid_near3"]
                + 0.20 * val_m["slot_acc"]
                - 0.30 * val_m["bad_act_p"]
                - 0.25 * val_m["bad_grid_p"]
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
                        "policy_vec_dim": model.policy_vec_dim,
                        "hidden_ch": model.hidden_ch,
                        "global_dim": model.global_dim,
                        "num_slots": model.num_slots,
                        "critic_use_svec": model.critic_use_svec,
                        "has_prob_head": model.has_prob_head,
                    },
                    "metrics": val_m,
                    "epoch": ep,
                    "init_ckpt": str(args.init_ckpt),
                    "rl_params": {
                        "mode": "calibrated_delta_v_ledger_gae_awr",
                        "gamma": args.gamma,
                        "gae_lambda": args.gae_lambda,
                        "critic_warmup_epochs": args.critic_warmup_epochs,
                        "short_horizon_weights": list(SHORT_HORIZON_WEIGHTS),
                        "med_horizon_weights": list(MED_HORIZON_WEIGHTS),
                        "bad_act_max_weight": args.bad_act_max_weight,
                        "beta": args.beta,
                        "kl_coef": args.kl_coef,
                        "prob_coef": args.prob_coef,
                        "max_weight": args.max_weight,
                    },
                },
                args.out,
            )
            marker = " *BEST*"
        h_str = (
            f" | H_val(slot={val_m['h_slot_acc']:.3f} act={val_m['h_pos_act']:.3f} g3={val_m['h_pos_g3']:.3f})"
            if "h_slot_acc" in val_m else ""
        )
        print(
            f"Ep {ep:02d}/{args.epochs} ({dt:.1f}s) | tr={row['train_loss']:.4f} kl={row['kl']:.4f} | "
            f"slot={val_m['slot_acc']:.3f} pos_act={val_m['pos_act_acc']:.3f} pos_g@3t={val_m['pos_grid_near3']:.3f} "
            f"bad_p={val_m['bad_act_p']:.3f} bad_gp={val_m['bad_grid_p']:.3f} val_mae={val_m['val_mae']:.3f}{h_str} sc={score:.3f}{marker}",
            flush=True,
        )

    hist_path = args.out.with_suffix(".metrics.json")
    hist_path.write_text(json.dumps({"best_score": best_score, "history": history}, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE2-RL-GAE] Saved step-credit RL policy -> {args.out} (metrics -> {hist_path})", flush=True)


if __name__ == "__main__":
    main()
