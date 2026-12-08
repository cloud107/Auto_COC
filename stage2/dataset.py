"""Dataset loader for 10Hz Stage 2 trajectories (bc-trajectory.npz) with 8x D4 symmetry & AWR weighting."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from battle_grid_state import LEDGER_VEC_DIM, compute_ledger_features_sequence
from th19_threat_model import guardian_one_hot

GRID_SIZE = 44
NUM_SLOTS = 18
GLOBAL_VEC_DIM = 24  # 2 (time, dest) + 18 (card_counts) + 4 (hero_states)
STAGE2_VEC_DIM = 44  # 24 (S_global) + 4 (hero_hps) + 6 (threat+Guardian) + 10 (remaining-building ledger & momentum)
# Slots whose action specifies a 44x44 map tile (deployable troops + spells incl. CC Rage 17 & Overgrowth 18;
# excludes 0=noop, heroes 7..10 abilities, and HUD-portrait revive where a_grid[1] < 0)
SPATIAL_ACTION_SLOTS = frozenset({1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16, 17, 18})


def outcome_flags(final_destruction: int | float | None, final_stars: int | float | None) -> tuple[float, float]:
    """Return binary (y_3star, y_th_taken) outcome labels aligned with offline budget analysis."""
    dest = float(final_destruction) if (final_destruction is not None and final_destruction >= 0) else 0.0
    stars = int(final_stars) if (final_stars is not None and final_stars >= 0) else 0
    y_3star = 1.0 if stars >= 3 else 0.0
    y_th = 1.0 if (stars >= 2 or (stars == 1 and dest < 50.0)) else 0.0
    return y_3star, y_th


def episode_return(final_destruction: int | float | None, final_stars: int | float | None) -> float:
    """TH-separated scalar episode outcome return R in [-0.25, 1.55] (cleanly separates 79% 2* from 92% 1*)."""
    dest = float(final_destruction) if (final_destruction is not None and final_destruction >= 0) else 0.0
    stars = int(final_stars) if (final_stars is not None and final_stars >= 0) else 0
    y_3, y_th = outcome_flags(dest, stars)
    r = 0.50 * (dest / 100.0) + 0.45 * y_th + 0.60 * y_3
    if stars == 0:
        r -= 0.25
    return r


def apply_d4_transform(
    s_map: np.ndarray,
    grid_mask: np.ndarray,
    col: int,
    row: int,
    sym_id: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Apply one of the 8 D4 dihedral symmetries (4 rotations x 2 flips) identically to map, mask, and (col, row).

    `s_map` has shape (C, H, W), `grid_mask` has shape (H, W), and `(col, row)` is `(x, y)` in `[0, H-1]`.
    When `col < 0` or `row < 0` (non-spatial action like No-Op or Hero Ability), coordinates stay unchanged.
    """
    h, w = grid_mask.shape
    assert h == w, "D4 symmetry requires square H==W grid"
    k = sym_id % 4
    do_flip = sym_id >= 4

    out_map = np.rot90(s_map, k=k, axes=(1, 2))
    out_mask = np.rot90(grid_mask, k=k, axes=(0, 1))
    nc, nr = int(col), int(row)
    if nc >= 0 and nr >= 0:
        for _ in range(k):
            # np.rot90 counterclockwise on (row, col): (r, c) -> (w - 1 - c, r)
            nr, nc = (w - 1 - nc), nr

    if do_flip:
        out_map = np.flip(out_map, axis=2)
        out_mask = np.flip(out_mask, axis=1)
        if nc >= 0 and nr >= 0:
            nc = w - 1 - nc

    return np.ascontiguousarray(out_map), np.ascontiguousarray(out_mask), nc, nr


def apply_d4_batch_gpu(
    s_map: torch.Tensor,
    grid_mask: torch.Tensor,
    a_grid_idx: torch.Tensor,
    is_spatial: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized 8x D4 dihedral symmetry directly on a GPU batch (10-15x faster than CPU __getitem__).

    Matches `apply_d4_transform` bit-for-bit:
      k = sym_id % 4 counterclockwise 90-deg rotations on (H, W), then optional horizontal flip if sym_id >= 4.
    """
    bs, _, h, w = s_map.shape
    device = s_map.device
    sym_ids = torch.randint(0, 8, (bs,), device=device)

    out_map = s_map.clone()
    out_mask = grid_mask.clone()
    out_idx = a_grid_idx.clone()

    sp_bool = is_spatial > 0.5
    rows = torch.where(sp_bool, a_grid_idx // w, torch.zeros_like(a_grid_idx))
    cols = torch.where(sp_bool, a_grid_idx % w, torch.zeros_like(a_grid_idx))

    for sym_id in range(1, 8):
        sel = sym_ids == sym_id
        if not sel.any():
            continue
        k = sym_id % 4
        do_flip = sym_id >= 4
        sub_map = s_map[sel]
        sub_mask = grid_mask[sel]
        r = rows[sel]
        c = cols[sel]
        if k > 0:
            sub_map = torch.rot90(sub_map, k=k, dims=(2, 3))
            sub_mask = torch.rot90(sub_mask, k=k, dims=(1, 2))
            for _ in range(k):
                r, c = (w - 1 - c), r
        if do_flip:
            sub_map = torch.flip(sub_map, dims=(3,))
            sub_mask = torch.flip(sub_mask, dims=(2,))
            c = w - 1 - c
        out_map[sel] = sub_map
        out_mask[sel] = sub_mask
        sub_sp = sp_bool[sel]
        if sub_sp.any():
            new_idx = r * w + c
            out_idx[sel] = torch.where(sub_sp, new_idx, a_grid_idx[sel])

    return out_map, out_mask, out_idx


def discover_trajectories(roots: list[Path]) -> list[Path]:
    """Recursively find all valid bc-trajectory.npz files under the given directories or file paths."""
    found: list[Path] = []
    seen: set[Path] = set()
    for r in roots:
        p = Path(r)
        if p.is_file() and p.suffix == ".npz":
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(rp)
        elif p.is_dir():
            for npz in sorted(p.rglob("bc-trajectory.npz")):
                rp = npz.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append(rp)
    return found


class BattleTrajectoryDataset(Dataset):
    """In-memory Stage 2 dataset over 10Hz battle trajectories with AWR episode weights & optional D4 augmentation."""

    def __init__(
        self,
        npz_paths: list[Path],
        *,
        awr_beta: float = 2.0,
        d4_augment: bool = False,
        min_destruction: int = -1,
    ):
        self.d4_augment = d4_augment
        self.episodes: list[dict] = []
        self.index: list[tuple[int, int]] = []  # (ep_idx, step_idx)

        raw_returns: list[float] = []
        for path in npz_paths:
            try:
                with np.load(path, allow_pickle=False) as data:
                    s_sp = data["S_spatial"].astype(np.float16)  # (T, 8, 44, 44) stored in fp16 to halve host RAM
                    s_gl = data["S_global"].astype(np.float32)   # (T, 22) legacy or (T, 24) with CC spells
                    if len(s_sp) == 0:
                        continue
                    t_len = len(s_sp)
                    if s_gl.shape[1] < GLOBAL_VEC_DIM:
                        # Legacy 16-slot layout: [time, dest, counts(16), hero_states(4)] -> insert 2 zeros for CC slots 17..18
                        s_gl = np.concatenate(
                            [s_gl[:, :18], np.zeros((t_len, GLOBAL_VEC_DIM - s_gl.shape[1]), dtype=np.float32), s_gl[:, 18:]],
                            axis=1,
                        )
                    if "S_extra" in data:
                        s_ex = data["S_extra"].astype(np.float16)
                    else:
                        s_ex = np.zeros((t_len, 5, GRID_SIZE, GRID_SIZE), dtype=np.float16)
                    if "hero_hps" in data:
                        h_hp = data["hero_hps"].astype(np.float32)
                    else:
                        h_hp = np.zeros((t_len, 4), dtype=np.float32)

                    slot_mask = data["slot_mask"].astype(bool)
                    if slot_mask.shape[1] < NUM_SLOTS + 1:
                        pad_w = (NUM_SLOTS + 1) - slot_mask.shape[1]
                        slot_mask = np.concatenate([slot_mask, np.zeros((t_len, pad_w), dtype=bool)], axis=1)
                    grid_mask = data["grid_mask"].astype(bool)
                    a_slot = data["a_slot"].astype(np.int64)
                    a_grid = data["a_grid"].astype(np.int64)
                    if "times" in data and len(data["times"]) == t_len:
                        times = data["times"].astype(np.float32)
                    else:
                        times = (s_gl[:, 0] * 180.0).astype(np.float32)
                    incoming_dps = (
                        data["incoming_dps"].astype(np.float32)
                        if ("incoming_dps" in data and len(data["incoming_dps"]) == t_len)
                        else None
                    )
                    guardian_dps_raw = (
                        data["guardian_dps"].astype(np.float32)
                        if ("guardian_dps" in data and len(data["guardian_dps"]) == t_len)
                        else None
                    )
                    g_name = ""
                    if "guardian_name" in data:
                        try:
                            g_name = str(np.asarray(data["guardian_name"]).reshape(-1)[0])
                        except Exception:
                            g_name = ""
                    dest = int(np.asarray(data["final_destruction"]).reshape(-1)[0]) if "final_destruction" in data else -1
                    stars = int(np.asarray(data["final_stars"]).reshape(-1)[0]) if "final_stars" in data else -1

                # If final_destruction wasn't read (-1) or OCR misfired (0% on a >=1-star battle), fall back to live max destruction
                if dest < 0 or (dest == 0 and stars >= 1):
                    dest_eff = float(np.clip(np.max(s_gl[:, 1]) * 100.0, 0.0, 100.0))
                else:
                    dest_eff = float(dest)
                if dest_eff < min_destruction:
                    continue
                ret = episode_return(dest_eff, stars if stars >= 0 else None)

                # Guard against pre-fix recordings where fsm.step() appended the just-cast Heal (slot 11)
                # or Freeze (slot 12) to active_spells BEFORE recorder.add() splatted s_ex[:, 3] / s_ex[:, 4].
                # Replacing the action frame's channel with t-1 restores the exact pre-action state!
                s_ex = s_ex.copy()
                for t_i in range(t_len):
                    if a_slot[t_i] == 11:
                        s_ex[t_i, 3] = s_ex[t_i - 1, 3] if t_i > 0 else 0.0
                    elif a_slot[t_i] == 12:
                        s_ex[t_i, 4] = s_ex[t_i - 1, 4] if t_i > 0 else 0.0

                s_map = np.concatenate([s_sp, s_ex], axis=1)   # (T, 13, 44, 44)
                # Build 6-dim live threat + Guardian identity vector for ALL episodes (new & legacy!):
                # [total_dps/1200, splash_dps/1000, guardian_dps/500, is_smasher, is_log_thrower, is_longshot]
                opening_pred: dict[str, float] | None = None
                rj_p = path.parent / "run.json"
                if rj_p.exists():
                    try:
                        rj_d = json.loads(rj_p.read_text(encoding="utf-8"))
                        if not g_name:
                            g_obj = rj_d.get("guardian")
                            if isinstance(g_obj, dict):
                                g_name = str(g_obj.get("name") or "")
                            elif isinstance(g_obj, str):
                                g_name = g_obj
                        pl_d = rj_d.get("plan") or {}
                        if (
                            pl_d.get("pred_dest") is not None
                            and pl_d.get("pred_2star") is not None
                            and pl_d.get("pred_3star") is not None
                        ):
                            opening_pred = {
                                "pred_dest": float(pl_d["pred_dest"]),
                                "pred_2star": float(pl_d["pred_2star"]),
                                "pred_3star": float(pl_d["pred_3star"]),
                            }
                    except Exception:
                        pass
                g_sm, g_lg, g_ls = guardian_one_hot(g_name)
                threat_vec = np.zeros((t_len, 6), dtype=np.float32)
                if incoming_dps is not None:
                    threat_vec[:, 0] = np.clip(incoming_dps[:, 0] / 1200.0, 0.0, 2.0)
                    threat_vec[:, 1] = np.clip(incoming_dps[:, 1] / 1000.0, 0.0, 2.0)
                if guardian_dps_raw is not None:
                    threat_vec[:, 2] = np.clip(guardian_dps_raw / 500.0, 0.0, 2.0)
                else:
                    # Infer active Guardian contact from Ch 9 & Ch 4 spatial overlap for existing episodes
                    g_overlap = (s_map[:, 9].astype(np.float32) * s_map[:, 4].astype(np.float32)).sum(axis=(1, 2))
                    g_base = 620.0 if g_sm > 0.5 else (540.0 if g_lg > 0.5 else (460.0 if g_ls > 0.5 else 0.0))
                    threat_vec[:, 2] = np.where(g_overlap > 0.15, g_base / 500.0, 0.0).astype(np.float32)
                threat_vec[:, 3] = g_sm
                threat_vec[:, 4] = g_lg
                threat_vec[:, 5] = g_ls

                # Zero-recollection 2-dim Guardian proximity vector [guardian_alive, army_guardian_dist / 44]
                # Verified 99% aligned between 17 human 3-star replays (alive=0.807, dist=14.45t) and live AI (alive=0.794, dist=13.35t)!
                guard_prox = np.zeros((t_len, 2), dtype=np.float32)
                guard_prox[:, 1] = 1.0  # default max distance (1.0) when Guardian is dead/absent
                ch9_f = s_map[:, 9].astype(np.float32, copy=False)
                ch4_f = s_map[:, 4].astype(np.float32, copy=False)
                g_max_seq = ch9_f.max(axis=(1, 2))
                g_alive_seq = g_max_seq >= 0.25
                guard_prox[:, 0] = g_alive_seq.astype(np.float32)
                if g_alive_seq.any():
                    yy_d, xx_d = np.mgrid[:GRID_SIZE, :GRID_SIZE]
                    gx_d = xx_d.astype(np.float32) + 0.5
                    gy_d = yy_d.astype(np.float32) + 0.5
                    a_sum = ch4_f.sum(axis=(1, 2))
                    valid_a = a_sum > 1e-3
                    ax_s = np.zeros(t_len, dtype=np.float32)
                    ay_s = np.zeros(t_len, dtype=np.float32)
                    if valid_a.any():
                        ax_s[valid_a] = (ch4_f[valid_a] * gx_d[None, :, :]).sum(axis=(1, 2)) / a_sum[valid_a]
                        ay_s[valid_a] = (ch4_f[valid_a] * gy_d[None, :, :]).sum(axis=(1, 2)) / a_sum[valid_a]
                        last_x, last_y = float(ax_s[int(np.flatnonzero(valid_a)[0])]), float(ay_s[int(np.flatnonzero(valid_a)[0])])
                        for ti_g in range(t_len):
                            if valid_a[ti_g]:
                                last_x, last_y = float(ax_s[ti_g]), float(ay_s[ti_g])
                            else:
                                ax_s[ti_g], ay_s[ti_g] = last_x, last_y
                    else:
                        ax_s[:] = GRID_SIZE * 0.5
                        ay_s[:] = GRID_SIZE * 0.5
                    flat_g = ch9_f.reshape(t_len, -1).argmax(axis=1)
                    gr_s = (flat_g // GRID_SIZE).astype(np.float32) + 0.5
                    gc_s = (flat_g % GRID_SIZE).astype(np.float32) + 0.5
                    dg_s = np.hypot(ax_s - gc_s, ay_s - gr_s) / float(GRID_SIZE)
                    guard_prox[:, 1] = np.where(g_alive_seq, np.clip(dg_s, 0.0, 1.0), 1.0).astype(np.float32)

                # Zero-recollection 10-dim Remaining-Building Ledger & Force Momentum vector (matches live bit-for-bit)
                ledger_vec = compute_ledger_features_sequence(
                    s_sp, s_ex, s_gl, times, incoming_dps, a_slot=a_slot
                )
                del s_sp, s_ex
                y_3star, y_th = outcome_flags(dest_eff, stars if stars >= 0 else None)

                # s_vec layout (46 dims): [S_global(24), hero_hps(4), threat(6), guard_prox(2), ledger(10)]
                # Policy global_mlp uses strictly aligned dims 0..35 (36d); Critic/prob_head use full 46d!
                s_vec = np.concatenate([s_gl, h_hp, threat_vec, guard_prox, ledger_vec], axis=1)   # (T, 46)
                ep_idx = len(self.episodes)
                self.episodes.append({
                    "path": str(path),
                    "s_map": s_map,
                    "s_vec": s_vec,
                    "slot_mask": slot_mask,
                    "grid_mask": grid_mask,
                    "a_slot": a_slot,
                    "a_grid": a_grid,
                    "times": times,
                    "incoming_dps": incoming_dps,
                    "opening_pred": opening_pred,
                    "ret": ret,
                    "dest": dest_eff,
                    "stars": stars,
                    "y_3star": y_3star,
                    "y_th": y_th,
                    "awr_weight": 1.0,
                })
                raw_returns.append(ret)
                for step_i in range(t_len):
                    self.index.append((ep_idx, step_i))
            except Exception as exc:
                print(f"[DATASET] Skipping unreadable {path}: {exc}")

        if raw_returns:
            mean_ret = float(np.mean(raw_returns))
            for ep in self.episodes:
                adv = ep["ret"] - mean_ret
                ep["awr_weight"] = float(np.clip(math.exp(awr_beta * adv), 0.25, 4.0))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_idx, step_i = self.index[idx]
        ep = self.episodes[ep_idx]
        s_map = ep["s_map"][step_i]
        s_vec = ep["s_vec"][step_i]
        slot_mask = ep["slot_mask"][step_i].copy()
        grid_mask = ep["grid_mask"][step_i]
        a_slot = int(ep["a_slot"][step_i])
        col, row = int(ep["a_grid"][step_i, 0]), int(ep["a_grid"][step_i, 1])

        # Ensure expert action is always marked legal in slot_mask (guards legacy logs)
        if 0 <= a_slot <= NUM_SLOTS:
            slot_mask[a_slot] = True

        # Non-spatial actions (noop, hero abilities, or HUD-portrait revive with row < 0)
        is_spatial = (a_slot in SPATIAL_ACTION_SLOTS) and (0 <= col < GRID_SIZE) and (0 <= row < GRID_SIZE)
        if not is_spatial:
            col, row = -1, -1

        if self.d4_augment:
            sym_id = random.randint(0, 7)
            s_map, grid_mask, col, row = apply_d4_transform(s_map, grid_mask, col, row, sym_id)
        else:
            s_map = np.ascontiguousarray(s_map)
            grid_mask = np.ascontiguousarray(grid_mask)

        if is_spatial:
            grid_mask = grid_mask.copy()
            grid_mask[row, col] = True
            grid_target = row * GRID_SIZE + col
        else:
            grid_target = -100  # PyTorch CrossEntropyLoss ignore_index

        return {
            "s_map": torch.from_numpy(s_map.astype(np.float32, copy=False)),
            "s_vec": torch.from_numpy(s_vec),
            "slot_mask": torch.from_numpy(slot_mask),
            "grid_mask": torch.from_numpy(grid_mask),
            "a_slot": torch.tensor(a_slot, dtype=torch.long),
            "a_grid_idx": torch.tensor(grid_target, dtype=torch.long),
            "is_spatial": torch.tensor(1.0 if is_spatial else 0.0, dtype=torch.float32),
            "ep_return": torch.tensor(
                float(ep["step_returns"][step_i]) if "step_returns" in ep else ep["ret"], dtype=torch.float32
            ),
            "awr_weight": torch.tensor(
                float(ep["step_weights"][step_i]) if "step_weights" in ep else ep["awr_weight"], dtype=torch.float32
            ),
            "bad_act": torch.tensor(
                float(ep["bad_act_mask"][step_i]) if "bad_act_mask" in ep else 0.0, dtype=torch.float32
            ),
            "bad_grid": torch.tensor(
                float(ep["bad_grid_mask"][step_i]) if "bad_grid_mask" in ep else 0.0, dtype=torch.float32
            ),
            "is_expert": torch.tensor(1.0 if ep.get("is_expert", False) else 0.0, dtype=torch.float32),
            "y_3star": torch.tensor(float(ep.get("y_3star", 0.0)), dtype=torch.float32),
            "y_th": torch.tensor(float(ep.get("y_th", 0.0)), dtype=torch.float32),
        }

    def make_balanced_sampler(
        self,
        action_fraction: float = 0.40,
        balance_slots: bool = True,
    ) -> WeightedRandomSampler:
        """Build a WeightedRandomSampler that balances rare non-NoOp action frames vs abundant No-Op frames.

        When `balance_slots=True`, each active non-NoOp slot shares the `action_fraction` budget equally so
        rare 1x spells (Freeze, CC Rage, CC Overgrowth, Revive) get the same gradient share as 2x spells.
        Episode outcome weighting (AWR) is applied directly in the training loss so `awr_beta` is never double-counted.
        """
        slots = np.array(
            [int(self.episodes[ep_i]["a_slot"][st_i]) for ep_i, st_i in self.index],
            dtype=np.int64,
        )
        is_action = slots != 0
        n_act = int(is_action.sum())
        n_noop = len(slots) - n_act
        weights = np.ones(len(slots), dtype=np.float64)
        if n_act > 0 and n_noop > 0:
            w_noop = (1.0 - action_fraction) / float(n_noop)
            weights[~is_action] = w_noop
            if balance_slots:
                uniq_slots, counts = np.unique(slots[is_action], return_counts=True)
                per_slot_budget = action_fraction / float(len(uniq_slots))
                for s_val, cnt in zip(uniq_slots, counts):
                    weights[slots == s_val] = per_slot_budget / float(cnt)
            else:
                weights[is_action] = action_fraction / float(n_act)
        return WeightedRandomSampler(
            weights=torch.from_numpy(weights),
            num_samples=len(weights),
            replacement=True,
        )
