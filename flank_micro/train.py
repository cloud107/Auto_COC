"""Two-stage BC warm-start + Local-Credit AWR & Unlikelihood offline RL trainer for FlankHeroMicroNet.

Strictly enforces:
  1. Device 4 holdout: refuses any `val-dev4*` directory unless `--allow-val-dirs` is explicitly set.
  2. Result-screen audit: skips any episode whose `run.json` failed `result_audit`.
  3. Separate head-specific local credits `r_act` for Ice Block (slot 14) and Queen Ability (slot 8),
     plus `--diag-only` to verify Pos/Neg separation before training.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .features import FLANK_FEAT_DIM, FLANK_WINDOW_LEN
from .model import FlankHeroMicroNet

# Feature column indices (must match FLANK_FEAT_NAMES in features.py)
IDX_IS_STAGE2 = 1
IDX_D_ALIVE = 3
IDX_D_HP = 4
IDX_D_DROP05 = 5
IDX_D_DROP15 = 6
IDX_AIR_SCORE = 9
IDX_ICE_REM = 11
IDX_T_SINCE_ICE = 12
IDX_D_SAFE_ICE = 14
IDX_D_DIST_G = 15
IDX_D_DIST_EH = 16
IDX_Q_DEP = 17
IDX_Q_READY = 18
IDX_Q_HP = 19
IDX_Q_DROP05 = 20
IDX_Q_DROP15 = 21
IDX_Q_DUR = 22
IDX_Q_DIST_G = 23
IDX_Q_DIST_EH = 24
IDX_D_AIR_DPS = 25
IDX_D_LETHAL_CNT = 26
IDX_Q_GND_DPS = 27


def _idx_at_dt(times: np.ndarray, t: int, dt: float) -> int:
    target = float(times[t]) + float(dt)
    idx = int(np.searchsorted(times, target, side="left"))
    return max(0, min(len(times) - 1, idx))


def load_flank_episodes(data_dirs: list[Path], *, allow_val_dirs: bool = False) -> list[dict]:
    episodes: list[dict] = []
    skipped = 0
    for d in data_dirs:
        if not d.exists():
            continue
        if (not allow_val_dirs) and ("val-dev4" in d.name.lower() or "val_dev4" in d.name.lower()):
            raise RuntimeError(f"Refusing to load strictly held-out Device 4 dir into training: {d}")
        for npz_p in sorted(d.rglob("flank_micro.npz")):
            rj = npz_p.parent / "run.json"
            if rj.exists():
                try:
                    rd = json.loads(rj.read_text(encoding="utf-8"))
                    ra = rd.get("result_audit")
                    if isinstance(ra, dict) and not ra.get("all_core_deployed", True):
                        skipped += 1
                        continue
                except Exception:
                    pass
            try:
                z = np.load(npz_p, allow_pickle=True)
                feats = z["feats"].astype(np.float32)
                if len(feats) < 10 or feats.shape[1] < 25:
                    continue
                if feats.shape[1] < FLANK_FEAT_DIM:
                    pad = np.zeros((len(feats), FLANK_FEAT_DIM - feats.shape[1]), dtype=np.float32)
                    feats = np.concatenate([feats, pad], axis=1)
                elif feats.shape[1] > FLANK_FEAT_DIM:
                    feats = feats[:, :FLANK_FEAT_DIM]
                q_alive_arr = z["queen_alive"].astype(bool)
                # Include ALL deployed+alive+ability-ready frames (>=1.5s post-deploy) in mask_queen,
                # including full-HP frames (where CoC hides the HUD HP bar so q_hp==0), so Queen learns
                # p_queen ~ 0.01 when healthy/holding and p_queen >> 0.5 ONLY on real damage bursts!
                q_mask_full = (
                    (feats[:, IDX_Q_DEP] > 0.5)
                    & (feats[:, IDX_Q_READY] > 0.5)
                    & q_alive_arr
                    & ((feats[:, IDX_Q_DUR] * 60.0) >= 1.5)
                ) | (z["act_queen"].astype(np.int64) > 0)
                episodes.append({
                    "path": str(npz_p),
                    "times": z["times"].astype(np.float32),
                    "feats": feats,
                    "act_ice": z["act_ice"].astype(np.int64),
                    "act_queen": z["act_queen"].astype(np.int64),
                    "mask_ice": z["mask_ice"].astype(bool),
                    "mask_queen": q_mask_full,
                    "dragon_alive": z["dragon_alive"].astype(bool),
                    "queen_alive": q_alive_arr,
                    "dest": float(int(z["final_destruction"])) if int(z["final_destruction"]) >= 0 else 0.0,
                    "stars": int(z["final_stars"]) if int(z["final_stars"]) >= 0 else 0,
                    "dragon_final_alive": bool(z["dragon_final_alive"]),
                    "queen_final_alive": bool(z["queen_final_alive"]),
                    "bkt_ice": int(z["explore_bucket_ice"]) if "explore_bucket_ice" in z else -1,
                    "bkt_queen": int(z["explore_bucket_queen"]) if "explore_bucket_queen" in z else -1,
                })
            except Exception:
                continue
    print(f"[FLANK-DATA] Loaded {len(episodes)} valid flank_micro.npz episodes (skipped_audit_fail={skipped})", flush=True)
    return episodes


def compute_flank_credits(episodes: list[dict], *, verbose: bool = True) -> dict:
    """Compute per-step local credits `r_ice`, `r_queen`, AWR weights `w_ice`, `w_queen`, and bad-act UL masks."""
    ice_recs = []
    queen_recs = []
    n_missed_dragon_ko = 0
    n_missed_queen_ko = 0
    n_ice_prebuf_masked = 0
    n_q_prebuf_masked = 0

    for ep in episodes:
        times = ep["times"]
        feats = ep["feats"]
        t_len = len(times)
        act_ice = ep["act_ice"]
        act_queen = ep["act_queen"]
        mask_ice = ep["mask_ice"].copy()
        mask_queen = ep["mask_queen"].copy()
        d_alive = ep["dragon_alive"]
        q_alive = ep["queen_alive"]
        ep_ret = (ep["dest"] / 100.0) + (0.35 if ep["stars"] >= 3 else (0.15 if ep["stars"] == 2 else 0.0))

        # --- 1. Ice Block (slot 14) credit with 3-axis TH19 Dragon threat + 0.8s pre-cast ignore buffer ---
        r_ice = np.zeros(t_len, dtype=np.float32)
        w_ice = np.ones(t_len, dtype=np.float32)
        bad_ice = np.zeros(t_len, dtype=bool)
        tgt_ice = act_ice.astype(np.float32).copy()

        ice_ticks = np.flatnonzero(act_ice > 0)
        for ci, t in enumerate(ice_ticks):
            t_i = int(t)
            # Pre-cast 0.8s ignore buffer: frames right before casting are ALREADY under lethal fire;
            # do NOT label them y=0 and fight the positive cast gradient!
            buf_lo = _idx_at_dt(times, t_i, -0.85)
            for bi in range(buf_lo, t_i):
                if act_ice[bi] == 0 and mask_ice[bi]:
                    mask_ice[bi] = False
                    n_ice_prebuf_masked += 1

            dhp = float(feats[t_i, IDX_D_HP])
            d_drop15 = float(feats[t_i, IDX_D_DROP15])
            air_sc = float(feats[t_i, IDX_AIR_SCORE]) * 6.0
            d_air_dps = float(feats[t_i, IDX_D_AIR_DPS]) * 1200.0 if feats.shape[1] > IDX_D_AIR_DPS else 0.0
            d_lethal = float(feats[t_i, IDX_D_LETHAL_CNT]) * 4.0 if feats.shape[1] > IDX_D_LETHAL_CNT else 0.0
            t_since_prev = float(times[t_i] - times[ice_ticks[ci - 1]]) if ci > 0 else 99.0
            is_s2 = float(feats[t_i, IDX_IS_STAGE2]) > 0.5

            t3 = _idx_at_dt(times, t_i, 3.0)
            t6 = _idx_at_dt(times, t_i, 6.0)
            t10 = _idx_at_dt(times, t_i, 10.0)
            alive_3s = bool(d_alive[t3])
            alive_10s = bool(d_alive[t10])
            hp_after_6s = float(feats[t6, IDX_D_HP]) if d_alive[t6] else 0.0

            # Clear negative blunders:
            # (a) Full HP & no real HP drop yet -> premature Ice Block (even near high air_dps, let Dragon tank
            #     with its huge HP pool first instead of freezing at 92-100% HP at t=2s!)
            if dhp >= 0.85 and d_drop15 < 0.08:
                r_ice[t_i] = -0.22
                bad_ice[t_i] = True
                w_ice[t_i] = 0.0
            # (b) 2nd Ice Block stacked too tightly (<7.5s) while Dragon is still high-HP & not dropping hard
            elif ci >= 1 and t_since_prev < 7.5 and dhp >= 0.74 and d_drop15 < 0.14:
                r_ice[t_i] = -0.18
                bad_ice[t_i] = True
                w_ice[t_i] = 0.0
            # (c) Cast too late — Dragon died within <=3.0s despite Ice Block
            elif not alive_3s:
                r_ice[t_i] = -0.16
                bad_ice[t_i] = True
                w_ice[t_i] = 0.0
            else:
                # Positive: absorbed real HP drop + 3-axis lethal Dragon threat & kept Dragon alive!
                hp_drop_term = 0.0
                if dhp <= 0.76:
                    hp_drop_term += 0.13 * float(np.clip((0.82 - dhp) / 0.50, 0.0, 1.0))
                if d_drop15 >= 0.09:
                    hp_drop_term += 0.11 * float(np.clip(d_drop15 / 0.28, 0.0, 1.0))
                dps_term = 0.0
                if d_air_dps >= 220.0 or d_lethal >= 1.0:
                    dps_term += (
                        0.09 * float(np.clip((d_air_dps - 220.0) / 600.0, 0.0, 1.0))
                        + 0.05 * float(np.clip(d_lethal / 2.0, 0.0, 1.0))
                    )
                if air_sc >= 2.0:
                    dps_term += 0.04 * float(np.clip(air_sc / 5.0, 0.0, 1.0))
                surv_term = (0.10 if alive_10s else 0.0) + (0.06 if hp_after_6s >= 0.38 else 0.0) + (0.08 if ep["dragon_final_alive"] else 0.0)
                pacing_term = 0.05 if (ci >= 1 and (is_s2 or t_since_prev >= 9.0)) else 0.0
                score = hp_drop_term + dps_term + surv_term + pacing_term
                if hp_drop_term < 0.05 and dhp >= 0.80:
                    r_ice[t_i] = -0.12
                    w_ice[t_i] = 0.25
                else:
                    r_ice[t_i] = float(np.clip(score, 0.06, 0.45))
                    w_ice[t_i] = float(np.clip(np.exp((r_ice[t_i] * 3.5 + 0.4 * (ep_ret - 1.1)) / 0.8), 0.7, 5.5))
            ice_recs.append((float(r_ice[t_i]), float(w_ice[t_i]), bool(bad_ice[t_i]), dhp, d_drop15, d_air_dps, d_lethal, float(times[t_i])))

        # Check missed Dragon death while Ice Block was still available & safe!
        # Find first frame where Dragon transitions alive -> dead
        d_dead_idx = np.flatnonzero((~d_alive) & (np.arange(t_len) > 5))
        if len(d_dead_idx) > 0:
            first_dead = int(d_dead_idx[0])
            t_win_lo = _idx_at_dt(times, first_dead, -2.0)
            # If Ice Block was available & safe right before Dragon died and wasn't cast in last 4s:
            recent_cast = any(0.0 <= float(times[first_dead] - times[ct]) <= 4.5 for ct in ice_ticks)
            if (not recent_cast) and mask_ice[t_win_lo:first_dead].any():
                # Downweight the bad "hold" frames right before KO; if Dragon HP was <=0.48, give gentle positive rescue target
                for ti in range(t_win_lo, first_dead):
                    if mask_ice[ti] and feats[ti, IDX_D_HP] <= 0.48 and feats[ti, IDX_D_HP] > 0.0:
                        w_ice[ti] = 0.25  # don't strongly reinforce holding right before death!
                n_missed_dragon_ko += 1

        # --- 2. Queen Ability (slot 8) credit ---
        r_queen = np.zeros(t_len, dtype=np.float32)
        w_queen = np.ones(t_len, dtype=np.float32)
        bad_queen = np.zeros(t_len, dtype=bool)
        tgt_queen = act_queen.astype(np.float32).copy()

        q_ticks = np.flatnonzero(act_queen > 0)
        for t in q_ticks:
            t_i = int(t)
            # Pre-cast 0.6s ignore buffer for Queen Ability
            q_buf_lo = _idx_at_dt(times, t_i, -0.65)
            for bi in range(q_buf_lo, t_i):
                if act_queen[bi] == 0 and mask_queen[bi]:
                    mask_queen[bi] = False
                    n_q_prebuf_masked += 1

            qhp = float(feats[t_i, IDX_Q_HP])
            q_drop15 = float(feats[t, IDX_Q_DROP15])
            q_near_threat = (float(feats[t, IDX_Q_DIST_G]) <= 0.50) or (float(feats[t, IDX_Q_DIST_EH]) <= 0.45)

            t5 = _idx_at_dt(times, int(t), 5.0)
            t15 = _idx_at_dt(times, int(t), 15.0)
            alive_5s = bool(q_alive[t5])
            alive_15s = bool(q_alive[t15]) or (float(times[-1] - times[t]) < 15.0 and ep["queen_final_alive"])

            # Clear negative blunders:
            # (a) Full HP & no rapid drop -> wasted Queen ability
            if qhp >= 0.85 and q_drop15 < 0.10:
                r_queen[t] = -0.22
                bad_queen[t] = True
                w_queen[t] = 0.0
            # (b) Cast too late — Queen died within <=5.0s
            elif not alive_5s:
                r_queen[t] = -0.18
                bad_queen[t] = True
                w_queen[t] = 0.0
            else:
                pressure = (
                    0.14 * float(np.clip((0.78 - qhp) / 0.48, 0.0, 1.0))
                    + 0.12 * float(np.clip(q_drop15 / 0.30, 0.0, 1.0))
                    + (0.05 if q_near_threat else 0.0)
                )
                surv = (0.12 if alive_15s else 0.0) + (0.10 if ep["queen_final_alive"] else 0.0)
                score = pressure + surv
                if pressure < 0.06 and qhp >= 0.78:
                    r_queen[t] = -0.10
                    w_queen[t] = 0.45
                else:
                    r_queen[t] = float(np.clip(score, 0.08, 0.44))
                    w_queen[t] = float(np.clip(np.exp((r_queen[t] * 3.5 + 0.4 * (ep_ret - 1.1)) / 0.8), 0.7, 5.5))
            queen_recs.append((float(r_queen[t]), float(w_queen[t]), bool(bad_queen[t]), qhp, q_drop15, alive_15s, ep["bkt_queen"], ep["queen_final_alive"]))

        # Check missed Queen death (died while ability was STILL ready!)
        q_dep_idx = np.flatnonzero(feats[:, IDX_Q_DEP] > 0.5)
        if len(q_dep_idx) > 0 and len(q_ticks) == 0:
            q_start = int(q_dep_idx[0])
            q_dead = np.flatnonzero((~q_alive[q_start:]) & (np.arange(t_len - q_start) > 15))
            if len(q_dead) > 0:
                first_qd = q_start + int(q_dead[0])
                lo_qd = _idx_at_dt(times, first_qd, -2.0)
                if mask_queen[lo_qd:first_qd].any():
                    for ti in range(lo_qd, first_qd):
                        if mask_queen[ti] and 0.0 < feats[ti, IDX_Q_HP] <= 0.48:
                            w_queen[ti] = 0.25  # suppress reinforcing "hold until KO"
                    n_missed_queen_ko += 1

        ep["mask_ice"] = mask_ice
        ep["mask_queen"] = mask_queen
        ep["r_ice"] = r_ice
        ep["w_ice"] = w_ice
        ep["bad_ice"] = bad_ice
        ep["tgt_ice"] = tgt_ice
        ep["r_queen"] = r_queen
        ep["w_queen"] = w_queen
        ep["bad_queen"] = bad_queen
        ep["tgt_queen"] = tgt_queen

    if verbose:
        def _pstat(name, recs):
            if not recs:
                print(f"  {name}: N=0")
                return
            rs = [x[0] for x in recs]
            ws = [x[1] for x in recs]
            n_pos = sum(1 for r in rs if r > 0.0)
            n_neg = sum(1 for r in rs if r < 0.0)
            n_ul = sum(1 for x in recs if x[2])
            print(
                f"  {name:<16} N={len(recs):3d} | r_act(min/avg/max)={min(rs):+.2f}/{np.mean(rs):+.2f}/{max(rs):+.2f} "
                f"| AWR_w(min/avg/max)={min(ws):.2f}/{np.mean(ws):.2f}/{max(ws):.2f} | Pos/Neg={n_pos}/{n_neg} (UL={n_ul})"
            )
        print(
            f"\n[FLANK-CREDIT] Summary (missed_dragon_ko={n_missed_dragon_ko}, missed_queen_ko={n_missed_queen_ko}, "
            f"prebuf_masked: ice={n_ice_prebuf_masked}, queen={n_q_prebuf_masked}):",
            flush=True,
        )
        _pstat("IceBlock (14)", ice_recs)
        if ice_recs:
            for lo, hi, lbl in [(0.0, 260.0, "air_dps<260"), (260.0, 600.0, "260-600"), (600.0, 9999.0, ">=600")]:
                sub = [x for x in ice_recs if lo <= x[5] < hi]
                if sub:
                    print(
                        f"    Ice[{lbl:<11}] N={len(sub):3d} | r_avg={np.mean([x[0] for x in sub]):+.3f} "
                        f"| w_avg={np.mean([x[1] for x in sub]):.2f} | Pos/Neg={sum(x[0]>0 for x in sub)}/{sum(x[0]<0 for x in sub)} "
                        f"| avg_hp={np.mean([x[3] for x in sub]):.2f}"
                    )
        _pstat("QueenAbil (8)", queen_recs)
        print("", flush=True)

    return {
        "ice_casts": len(ice_recs),
        "queen_casts": len(queen_recs),
        "ice_pos": sum(1 for x in ice_recs if x[0] > 0),
        "ice_neg": sum(1 for x in ice_recs if x[0] < 0),
        "queen_pos": sum(1 for x in queen_recs if x[0] > 0),
        "queen_neg": sum(1 for x in queen_recs if x[0] < 0),
        "missed_dragon_ko": n_missed_dragon_ko,
        "missed_queen_ko": n_missed_queen_ko,
    }


class FlankWindowDataset(Dataset):
    """Extracts 20-step sliding temporal windows (F, W) for every valid frame across episodes."""

    def __init__(self, episodes: list[dict], window_len: int = FLANK_WINDOW_LEN, augment: bool = False):
        self.episodes = episodes
        self.window_len = int(window_len)
        self.augment = bool(augment)
        self.index: list[tuple[int, int]] = []
        for ei, ep in enumerate(episodes):
            m = ep["mask_ice"] | ep["mask_queen"]
            for ti in np.flatnonzero(m):
                self.index.append((ei, int(ti)))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict:
        ei, ti = self.index[idx]
        ep = self.episodes[ei]
        feats = ep["feats"]
        w = self.window_len
        start = ti - w + 1
        if start >= 0:
            win = feats[start : ti + 1]
        else:
            pad = np.repeat(feats[:1], -start, axis=0)
            win = np.concatenate([pad, feats[: ti + 1]], axis=0)
        x = win.T.astype(np.float32, copy=True)  # (F, W)
        if self.augment:
            x += np.random.normal(0.0, 0.015, size=x.shape).astype(np.float32)
            np.clip(x, 0.0, 1.0, out=x)
        return {
            "x": torch.from_numpy(x),
            "m_ice": torch.tensor(1.0 if ep["mask_ice"][ti] else 0.0, dtype=torch.float32),
            "m_queen": torch.tensor(1.0 if ep["mask_queen"][ti] else 0.0, dtype=torch.float32),
            "y_ice": torch.tensor(float(ep["tgt_ice"][ti]), dtype=torch.float32),
            "y_queen": torch.tensor(float(ep["tgt_queen"][ti]), dtype=torch.float32),
            "w_ice": torch.tensor(float(ep["w_ice"][ti]), dtype=torch.float32),
            "w_queen": torch.tensor(float(ep["w_queen"][ti]), dtype=torch.float32),
            "bad_ice": torch.tensor(1.0 if ep["bad_ice"][ti] else 0.0, dtype=torch.float32),
            "bad_queen": torch.tensor(1.0 if ep["bad_queen"][ti] else 0.0, dtype=torch.float32),
        }


def _build_balanced_sampler(ds: FlankWindowDataset, *, action_frac: float = 0.35, epoch_samples: int = 4000) -> WeightedRandomSampler:
    n = len(ds)
    weights = np.ones(n, dtype=np.float64)
    is_ice = np.zeros(n, dtype=bool)
    is_q = np.zeros(n, dtype=bool)
    for i, (ei, ti) in enumerate(ds.index):
        ep = ds.episodes[ei]
        if ep["tgt_ice"][ti] > 0.5:
            is_ice[i] = True
        if ep["tgt_queen"][ti] > 0.5:
            is_q[i] = True
    is_act = is_ice | is_q
    n_ice = int(is_ice.sum())
    n_q = int(is_q.sum())
    n_noop = int((~is_act).sum())
    if n_noop > 0:
        weights[~is_act] = (1.0 - action_frac) / float(n_noop)
    half_act = action_frac * 0.5
    if n_ice > 0:
        weights[is_ice] = half_act / float(n_ice)
    if n_q > 0:
        weights[is_q] = np.maximum(weights[is_q], half_act / float(n_q))
    return WeightedRandomSampler(weights=torch.from_numpy(weights), num_samples=min(max(n, 512), epoch_samples), replacement=True)


@torch.no_grad()
def _eval_flank(model: FlankHeroMicroNet, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    ice_pos_p, ice_neg_p, ice_bad_p = [], [], []
    q_pos_p, q_neg_p, q_bad_p = [], [], []
    for b in loader:
        x = b["x"].to(device)
        out = model(x)
        pi = torch.sigmoid(out["ice_logit"]).cpu().numpy()
        pq = torch.sigmoid(out["queen_logit"]).cpu().numpy()
        mi = b["m_ice"].numpy() > 0.5
        mq = b["m_queen"].numpy() > 0.5
        yi = b["y_ice"].numpy() > 0.5
        yq = b["y_queen"].numpy() > 0.5
        bi = b["bad_ice"].numpy() > 0.5
        bq = b["bad_queen"].numpy() > 0.5
        wi = b["w_ice"].numpy()
        wq = b["w_queen"].numpy()

        ice_pos_p.extend(pi[mi & yi & (~bi) & (wi >= 0.7)].tolist())
        ice_bad_p.extend(pi[mi & bi].tolist())
        ice_neg_p.extend(pi[mi & (~yi)].tolist())
        q_pos_p.extend(pq[mq & yq & (~bq) & (wq >= 0.7)].tolist())
        q_bad_p.extend(pq[mq & bq].tolist())
        q_neg_p.extend(pq[mq & (~yq)].tolist())

    def _f(arr, d=0.0):
        return float(np.mean(arr)) if arr else d

    def _calibrate_th(pos_arr: list[float], hold_arr: list[float], bad_arr: list[float], lo: float, hi: float) -> tuple[float, float, float]:
        if not pos_arr:
            return round(0.5 * (lo + hi), 3), 0.0, 0.0
        pos_np = np.asarray(pos_arr, dtype=np.float32)
        hold_np = np.asarray(hold_arr, dtype=np.float32) if hold_arr else np.zeros((1,), dtype=np.float32)
        bad_np = np.asarray(bad_arr, dtype=np.float32) if bad_arr else np.zeros((0,), dtype=np.float32)
        best_th, best_val, best_rec, best_fp = 0.5 * (lo + hi), -1e9, 0.0, 0.0
        for th in np.linspace(lo, hi, 25):
            rec = float((pos_np >= th).mean())
            fp = float((hold_np >= th).mean())
            bad_fp = float((bad_np >= th).mean()) if len(bad_np) >= 3 else 0.0
            # Strongly favor high positive recall & low false-positive hold rate; keep bad_fp capped so small val bad set cannot blow up th!
            val = 1.25 * rec - 2.6 * fp - 0.25 * bad_fp
            if val > best_val:
                best_val = val
                best_th = float(th)
                best_rec = rec
                best_fp = fp
        return round(best_th, 3), round(best_rec, 3), round(best_fp, 4)

    ice_th, ice_rec, ice_fp = _calibrate_th(ice_pos_p, ice_neg_p, ice_bad_p, 0.38, 0.56)
    q_th, q_rec, q_fp = _calibrate_th(q_pos_p, q_neg_p, q_bad_p, 0.38, 0.58)
    return {
        "ice_pos_p": round(_f(ice_pos_p), 4),
        "ice_bad_p": round(_f(ice_bad_p), 4),
        "ice_hold_p": round(_f(ice_neg_p), 4),
        "ice_rec": ice_rec,
        "ice_fp": ice_fp,
        "q_pos_p": round(_f(q_pos_p), 4),
        "q_bad_p": round(_f(q_bad_p), 4),
        "q_hold_p": round(_f(q_neg_p), 4),
        "q_rec": q_rec,
        "q_fp": q_fp,
        "ice_th": ice_th,
        "q_th": q_th,
        "n_ice_pos": len(ice_pos_p),
        "n_ice_bad": len(ice_bad_p),
        "n_q_pos": len(q_pos_p),
    }


@torch.no_grad()
def _simulate_val_ice_rollout(model: FlankHeroMicroNet, val_eps: list[dict], ice_th: float, device: torch.device) -> dict:
    """Simulate live FlankHeroController Ice Block firing across held-out val episodes to verify NO alarm-clock & NO 0/2 misses."""
    model.eval()
    w = model.window_len
    n_0, n_1, n_2 = 0, 0, 0
    t1_list, t2_list, trig_hps, trig_dps, hold_hps, hold_dps = [], [], [], [], [], []
    for ep in val_eps:
        feats = ep["feats"]
        times = ep["times"]
        t_len = len(times)
        # Build all windows for frames where Dragon is alive & safe
        valid_idx = [ti for ti in range(t_len) if ep["dragon_alive"][ti] and feats[ti, IDX_D_SAFE_ICE] > 0.5]
        if not valid_idx:
            n_0 += 1
            continue
        wins = []
        for ti in valid_idx:
            start = ti - w + 1
            if start >= 0:
                win = feats[start : ti + 1]
            else:
                pad = np.repeat(feats[:1], -start, axis=0)
                win = np.concatenate([pad, feats[: ti + 1]], axis=0)
            wins.append(win.T)
        xb = torch.from_numpy(np.stack(wins, axis=0).astype(np.float32)).to(device)
        probs = torch.sigmoid(model(xb)["ice_logit"]).cpu().numpy()

        rem = 2
        last_t = -99.0
        consec = 0
        casts_t: list[float] = []
        for ti, p in zip(valid_idx, probs):
            tb = float(times[ti])
            dhp = float(feats[ti, IDX_D_HP])
            ddps = float(feats[ti, IDX_D_AIR_DPS]) * 1200.0 if feats.shape[1] > IDX_D_AIR_DPS else 0.0
            if rem <= 0 or (tb - last_t) < 6.0:
                consec = 0
                continue
            if p >= ice_th:
                consec += 1
            else:
                consec = 0
            if p >= (ice_th + 0.12) or consec >= 2:
                casts_t.append(tb)
                trig_hps.append(dhp)
                trig_dps.append(ddps)
                rem -= 1
                last_t = tb
                consec = 0
            else:
                if dhp > 0.0:
                    hold_hps.append(dhp)
                    hold_dps.append(ddps)
        if len(casts_t) == 0:
            n_0 += 1
        elif len(casts_t) == 1:
            n_1 += 1
            t1_list.append(casts_t[0])
        else:
            n_2 += 1
            t1_list.append(casts_t[0])
            t2_list.append(casts_t[1])
    return {
        "n_val_eps": len(val_eps),
        "casts_0_1_2": [n_0, n_1, n_2],
        "t1_mean_std_range": (
            [round(float(np.mean(t1_list)), 1), round(float(np.std(t1_list)), 1), round(float(min(t1_list)), 1), round(float(max(t1_list)), 1)]
            if t1_list else []
        ),
        "t2_mean_std_range": (
            [round(float(np.mean(t2_list)), 1), round(float(np.std(t2_list)), 1), round(float(min(t2_list)), 1), round(float(max(t2_list)), 1)]
            if t2_list else []
        ),
        "trig_hp_avg": round(float(np.mean(trig_hps)), 3) if trig_hps else 0.0,
        "hold_hp_avg": round(float(np.mean(hold_hps)), 3) if hold_hps else 0.0,
        "trig_air_dps_avg": round(float(np.mean(trig_dps)), 1) if trig_dps else 0.0,
        "hold_air_dps_avg": round(float(np.mean(hold_dps)), 1) if hold_dps else 0.0,
    }


def _bernoulli_kl(ref_logit: torch.Tensor, theta_logit: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(ref_logit).clamp(1e-5, 1.0 - 1e-5)
    q = torch.sigmoid(theta_logit).clamp(1e-5, 1.0 - 1e-5)
    return p * (torch.log(p) - torch.log(q)) + (1.0 - p) * (torch.log1p(-p) - torch.log1p(-q))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("models/flank-hero-micro-v1.pt"))
    parser.add_argument("--bc-epochs", type=int, default=20)
    parser.add_argument("--rl-epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr-bc", type=float, default=1e-3)
    parser.add_argument("--lr-rl", type=float, default=2e-4)
    parser.add_argument("--ul-coef", type=float, default=0.35)
    parser.add_argument("--kl-coef", type=float, default=0.15)
    parser.add_argument("--hidden-ch", type=int, default=24)
    parser.add_argument("--legacy-shared", action="store_true", help="Use legacy shared-trunk model instead of clock-free decoupled heads")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--diag-only", action="store_true")
    parser.add_argument("--allow-val-dirs", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    episodes = load_flank_episodes(args.data_dirs, allow_val_dirs=args.allow_val_dirs)
    if not episodes:
        raise SystemExit("No flank_micro.npz episodes found!")
    credit_stats = compute_flank_credits(episodes, verbose=True)
    if args.diag_only:
        print(f"[DIAG-ONLY] Credit={credit_stats}", flush=True)
        return

    rng = random.Random(args.seed)
    ep_shuf = list(episodes)
    rng.shuffle(ep_shuf)
    n_val = max(2, int(round(len(ep_shuf) * 0.20))) if len(ep_shuf) >= 6 else 1
    val_eps = ep_shuf[:n_val]
    tr_eps = ep_shuf[n_val:] if len(ep_shuf) > n_val else ep_shuf

    tr_ds = FlankWindowDataset(tr_eps, augment=True)
    va_ds = FlankWindowDataset(val_eps, augment=False)
    sampler = _build_balanced_sampler(tr_ds, action_frac=0.10, epoch_samples=4096)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=128, shuffle=False, num_workers=0)

    model_cfg = {
        "in_features": FLANK_FEAT_DIM,
        "window_len": FLANK_WINDOW_LEN,
        "hidden_ch": args.hidden_ch,
        "dropout": 0.20,
        "decoupled_heads": not args.legacy_shared,
    }
    model = FlankHeroMicroNet(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[FLANK-TRAIN] Device={device} | Params={n_params:,} | Train={len(tr_eps)} eps ({len(tr_ds)} frames) | Val={len(val_eps)} eps ({len(va_ds)} frames)", flush=True)

    # --- Stage A: BC warm-start (positive/normal frames only, ignoring clearly bad_act casts) ---
    opt_bc = torch.optim.AdamW(model.parameters(), lr=args.lr_bc, weight_decay=1e-3)
    sched_bc = torch.optim.lr_scheduler.CosineAnnealingLR(opt_bc, T_max=max(1, args.bc_epochs))
    for ep in range(1, args.bc_epochs + 1):
        model.train()
        loss_sum, nb = 0.0, 0
        for b in tr_loader:
            x = b["x"].to(device)
            mi, mq = b["m_ice"].to(device), b["m_queen"].to(device)
            yi, yq = b["y_ice"].to(device), b["y_queen"].to(device)
            bi, bq = b["bad_ice"].to(device), b["bad_queen"].to(device)
            out = model(x)
            # BC warm-start: ignore clearly bad casts so warm-start starts clean!
            keep_i = mi * (1.0 - bi)
            keep_q = mq * (1.0 - bq)
            li = (F.binary_cross_entropy_with_logits(out["ice_logit"], yi, reduction="none") * keep_i).sum() / keep_i.sum().clamp_min(1.0)
            lq = (F.binary_cross_entropy_with_logits(out["queen_logit"], yq, reduction="none") * keep_q).sum() / keep_q.sum().clamp_min(1.0)
            loss = li + lq
            opt_bc.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_bc.step()
            loss_sum += float(loss.item())
            nb += 1
        sched_bc.step()
        if ep in (1, 5, 10, 15, args.bc_epochs):
            vm = _eval_flank(model, va_loader, device)
            print(
                f"  [BC {ep:02d}/{args.bc_epochs}] loss={loss_sum/max(1,nb):.4f} | "
                f"ice(pos={vm['ice_pos_p']:.3f}, bad={vm['ice_bad_p']:.3f}, hold={vm['ice_hold_p']:.3f}) | "
                f"queen(pos={vm['q_pos_p']:.3f}, bad={vm['q_bad_p']:.3f}, hold={vm['q_hold_p']:.3f})",
                flush=True,
            )

    # --- Stage B: Offline RL (AWR + Unlikelihood on bad casts + masked KL to BC anchor) ---
    ref_model = copy.deepcopy(model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt_rl = torch.optim.AdamW(model.parameters(), lr=args.lr_rl, weight_decay=1e-3)
    sched_rl = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rl, T_max=max(1, args.rl_epochs))
    best_sc = -1e9
    best_state = None
    best_vm = {}

    for ep in range(1, args.rl_epochs + 1):
        model.train()
        loss_sum, nb = 0.0, 0
        for b in tr_loader:
            x = b["x"].to(device)
            mi, mq = b["m_ice"].to(device), b["m_queen"].to(device)
            yi, yq = b["y_ice"].to(device), b["y_queen"].to(device)
            wi, wq = b["w_ice"].to(device), b["w_queen"].to(device)
            bi, bq = b["bad_ice"].to(device), b["bad_queen"].to(device)

            with torch.no_grad():
                ref_out = ref_model(x)
            out = model(x)

            # AWR weighted BCE (bad casts have w=0.0)
            li_awr = (F.binary_cross_entropy_with_logits(out["ice_logit"], yi, reduction="none") * mi * wi).sum() / (mi * wi).sum().clamp_min(1.0)
            lq_awr = (F.binary_cross_entropy_with_logits(out["queen_logit"], yq, reduction="none") * mq * wq).sum() / (mq * wq).sum().clamp_min(1.0)

            # Active Unlikelihood suppression -log(1 - p(cast | s_bad)) on bad casts
            p_i = torch.sigmoid(out["ice_logit"]).clamp(max=0.98)
            p_q = torch.sigmoid(out["queen_logit"]).clamp(max=0.98)
            ul_i = ((-torch.log1p(-p_i)) * mi * bi).sum() / (mi * bi).sum().clamp_min(1.0) if (mi * bi).sum() > 0 else torch.tensor(0.0, device=device)
            ul_q = ((-torch.log1p(-p_q)) * mq * bq).sum() / (mq * bq).sum().clamp_min(1.0) if (mq * bq).sum() > 0 else torch.tensor(0.0, device=device)

            # Masked KL (never pull bad_act frames back to ref!)
            kl_i = (_bernoulli_kl(ref_out["ice_logit"], out["ice_logit"]) * mi * (1.0 - bi)).sum() / (mi * (1.0 - bi)).sum().clamp_min(1.0)
            kl_q = (_bernoulli_kl(ref_out["queen_logit"], out["queen_logit"]) * mq * (1.0 - bq)).sum() / (mq * (1.0 - bq)).sum().clamp_min(1.0)

            loss = li_awr + lq_awr + args.ul_coef * (ul_i + ul_q) + args.kl_coef * (kl_i + kl_q)
            opt_rl.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt_rl.step()
            loss_sum += float(loss.item())
            nb += 1
        sched_rl.step()

        vm = _eval_flank(model, va_loader, device)
        # Separation score: high positive recall & probability, low hold FP rate, mild bad_p penalty (capped by n_bad)
        bad_i_pen = 0.45 * vm["ice_bad_p"] if vm["n_ice_bad"] >= 3 else 0.15 * vm["ice_bad_p"]
        sc = (
            (0.65 * vm["ice_pos_p"] + 0.55 * vm["ice_rec"] - bad_i_pen - 1.8 * vm["ice_hold_p"] - 1.2 * vm["ice_fp"])
            + (0.65 * vm["q_pos_p"] + 0.55 * vm["q_rec"] - 0.35 * vm["q_bad_p"] - 1.8 * vm["q_hold_p"] - 1.2 * vm["q_fp"])
        )
        star = ""
        if ep >= 2 and sc > best_sc:
            best_sc = sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_vm = dict(vm, best_epoch=ep, rl_score=round(sc, 4))
            star = " *BEST*"
        if ep in (1, 4, 8, 12, args.rl_epochs) or star:
            print(
                f"  [RL {ep:02d}/{args.rl_epochs}] loss={loss_sum/max(1,nb):.4f} | "
                f"ice(pos={vm['ice_pos_p']:.3f}, rec={vm['ice_rec']:.2f}, bad={vm['ice_bad_p']:.3f}, hold={vm['ice_hold_p']:.3f}, fp={vm['ice_fp']:.3f}, th={vm['ice_th']:.2f}) | "
                f"queen(pos={vm['q_pos_p']:.3f}, rec={vm['q_rec']:.2f}, hold={vm['q_hold_p']:.3f}, th={vm['q_th']:.2f}) sc={sc:.3f}{star}",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Calibrate Ice Block threshold safely into [0.38, 0.54] to prevent both full-HP premature casts & 0/2 misses
    ice_th_save = float(np.clip(best_vm.get("ice_th", 0.46), 0.38, 0.54))
    q_th_save = float(np.clip(best_vm.get("q_th", 0.48), 0.38, 0.58))
    if best_state is not None:
        model.load_state_dict(best_state)
    val_sim = _simulate_val_ice_rollout(model, val_eps, ice_th_save, device)
    print(f"[FLANK-VAL-SIM] Held-out Ice Block rollout sim: {val_sim}", flush=True)
    torch.save(
        {
            "model_state": best_state or model.state_dict(),
            "model_cfg": model_cfg,
            "ice_threshold": ice_th_save,
            "queen_threshold": q_th_save,
            "metrics": best_vm,
            "val_ice_sim": val_sim,
            "credit_stats": credit_stats,
        },
        str(args.out),
    )
    meta_p = args.out.with_suffix(".metrics.json")
    meta_p.write_text(
        json.dumps(
            {
                "metrics": best_vm,
                "val_ice_sim": val_sim,
                "credit_stats": credit_stats,
                "ice_threshold": ice_th_save,
                "queen_threshold": q_th_save,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[FLANK-TRAIN] Saved {args.out} (ice_th={ice_th_save:.2f}, queen_th={q_th_save:.2f}, metrics={best_vm})", flush=True)


if __name__ == "__main__":
    main()
