"""Head-to-head offline counterfactual & trigger-health audit: iter15 vs iter16."""
from __future__ import annotations

import pathlib
import random
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage2.dataset import BattleTrajectoryDataset, GRID_SIZE, discover_trajectories
from stage2.eval_offline import SLOT_NAMES
from stage2.policy_net import FactorizedBattlePolicy
from stage2.train_rl import _roc_auc_binary


def load_model(ckpt_path: pathlib.Path, device: torch.device) -> FactorizedBattlePolicy:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck.get("config", {})
    m = FactorizedBattlePolicy(
        in_map_channels=cfg.get("in_map_channels", 13),
        in_vec_dim=cfg.get("in_vec_dim", 28),
        hidden_ch=cfg.get("hidden_ch", 64),
        global_dim=cfg.get("global_dim", 128),
        num_slots=cfg.get("num_slots", 18),
        critic_use_svec=bool(cfg.get("critic_use_svec", False)),
        has_prob_head=bool(cfg.get("has_prob_head", False)),
    ).to(device)
    m.load_state_dict(ck["model_state"])
    m.eval()
    return m


@torch.no_grad()
def audit_model(name: str, model: FactorizedBattlePolicy, ds: BattleTrajectoryDataset, device: torch.device) -> None:
    print(f"\n================ OFFLINE AUDIT: {name} (in_vec={model.in_vec_dim}, prob_head={model.has_prob_head}) ================")
    n_eps = len(ds.episodes)
    # Track per-episode trigger counts (max P(slot) >= 0.40 at least once during battle), mean first-trigger time, and spatial L2
    key_slots = [9, 10, 11, 12, 13, 15, 17, 18]
    ep_fired = {s: 0 for s in key_slots}
    ep_first_t = {s: [] for s in key_slots}
    ep_max_p = {s: [] for s in key_slots}
    gt_hit = {s: [] for s in key_slots}
    gt_l2 = {s: [] for s in key_slots}

    # Critic prob calibration at anchors
    anc_p3 = {k: [] for k in ("start", "t15", "t30", "t45", "core_entry")}
    anc_pth = {k: [] for k in anc_p3}
    anc_y3 = {k: [] for k in anc_p3}
    anc_yth = {k: [] for k in anc_p3}

    # Counterfactual Rage check on frames where Rage (17) is legal
    rage_p_core, rage_p_perim = [], []

    for ep in ds.episodes:
        s_map = ep["s_map"]
        s_vec = ep["s_vec"][:, : model.in_vec_dim]
        slot_mask = ep["slot_mask"]
        grid_mask = ep["grid_mask"]
        a_slot = ep["a_slot"]
        a_grid = ep["a_grid"]
        times = ep["times"]
        t_len = len(a_slot)
        if t_len == 0:
            continue

        all_probs = np.zeros((t_len, model.num_slots + 1), dtype=np.float32)
        all_p3 = np.zeros(t_len, dtype=np.float32)
        all_pth = np.zeros(t_len, dtype=np.float32)

        for st in range(0, t_len, 64):
            en = min(t_len, st + 64)
            sm = torch.from_numpy(s_map[st:en].astype(np.float32)).to(device)
            sv = torch.from_numpy(s_vec[st:en].astype(np.float32)).to(device)
            msk = torch.from_numpy(slot_mask[st:en, : model.num_slots + 1]).to(device)
            f_map, joint_z, g_emb = model.encode(sm, sv)
            sl = model.slot_head(joint_z).masked_fill(~msk, -1e4)
            pr = torch.softmax(sl.float(), dim=-1).cpu().numpy()
            all_probs[st:en] = pr
            if model.prob_head is not None:
                wp = torch.sigmoid(model.prob_head(sv)).cpu().numpy()
                all_p3[st:en] = wp[:, 0]
                all_pth[st:en] = wp[:, 1]

            # Spatial L2 on GT action steps in this chunk
            for k_local in range(en - st):
                ti = st + k_local
                s = int(a_slot[ti])
                if s in key_slots:
                    gt_hit[s].append(int(int(pr[k_local].argmax()) == s))
                    if s in (11, 12, 13, 15, 17, 18) and a_grid[ti, 0] >= 0 and a_grid[ti, 1] >= 0:
                        sl_t = torch.tensor([s], dtype=torch.long, device=device)
                        gf = model.grid_cond(f_map[k_local : k_local + 1], g_emb[k_local : k_local + 1] + model.slot_embed(sl_t))
                        gm = torch.from_numpy(grid_mask[ti : ti + 1]).to(device).flatten(1)
                        gl = model.grid_head(gf).flatten(1).masked_fill(~gm, -1e4)
                        pg = int(gl[0].argmax().item())
                        pr_r, pr_c = divmod(pg, GRID_SIZE)
                        gt_l2[s].append(float(np.hypot(pr_r - int(a_grid[ti, 1]), pr_c - int(a_grid[ti, 0]))))

        for s in key_slots:
            leg = slot_mask[:, s]
            if not leg.any():
                continue
            ps = all_probs[leg, s]
            ts = times[leg] - times[0]
            ep_max_p[s].append(float(ps.max()))
            hits = np.flatnonzero(ps >= 0.40)
            if len(hits) > 0:
                ep_fired[s] += 1
                ep_first_t[s].append(float(ts[int(hits[0])]))

        # Core vs Perimeter Rage probability check (using army_th_dist dim 39 & total_dps dim 28)
        if ep["s_vec"].shape[1] >= 44:
            leg_r = slot_mask[:, 17]
            if leg_r.any():
                d_th = ep["s_vec"][:, 39] * 44.0
                dps = ep["s_vec"][:, 28] * 1200.0
                core_m = leg_r & ((d_th <= 9.0) | (dps >= 750.0))
                perim_m = leg_r & (d_th >= 14.0) & (dps <= 350.0)
                if core_m.any():
                    rage_p_core.append(float(all_probs[core_m, 17].mean()))
                if perim_m.any():
                    rage_p_perim.append(float(all_probs[perim_m, 17].mean()))

        if model.prob_head is not None:
            for aname, dt in [("start", 0), ("t15", 15), ("t30", 30), ("t45", 45), ("core_entry", None)]:
                if dt is not None:
                    idx = int(np.searchsorted(times, times[0] + dt))
                    if idx >= t_len:
                        continue
                else:
                    hits = np.flatnonzero(ep["s_vec"][:, 39] <= 9.0 / 44.0)
                    if len(hits) == 0:
                        continue
                    idx = int(hits[0])
                anc_p3[aname].append(float(all_p3[idx]))
                anc_pth[aname].append(float(all_pth[idx]))
                anc_y3[aname].append(float(ep["y_3star"]))
                anc_yth[aname].append(float(ep["y_th"]))

    print(f"  {'Slot':<4} {'Name':<17} | {'Fire>=0.40':>10} | {'1stTrig(s)':>10} | {'MeanMaxP':>8} | {'GT_Hit':>6} | {'MeanL2(t)':>9}")
    for s in key_slots:
        ft = f"{np.mean(ep_first_t[s]):5.1f}s" if ep_first_t[s] else "   -  "
        mp = f"{np.mean(ep_max_p[s]):.3f}" if ep_max_p[s] else "  -  "
        gh = f"{np.mean(gt_hit[s]):.2f}" if gt_hit[s] else "  - "
        l2 = f"{np.mean(gt_l2[s]):.2f}t" if gt_l2[s] else "    -   "
        print(f"  {s:<4} {SLOT_NAMES.get(s, '?'):<17} | {ep_fired[s]:>3}/{n_eps:<3} ({100*ep_fired[s]/max(1,n_eps):4.0f}%) | {ft:>10} | {mp:>8} | {gh:>6} | {l2:>9}")
    if rage_p_core and rage_p_perim:
        print(f"  [RAGE DISCIPLINE] Core/HighDPS P(17)={np.mean(rage_p_core):.3f} vs Perim/LowDPS P(17)={np.mean(rage_p_perim):.3f} (ratio={np.mean(rage_p_core)/max(1e-4, np.mean(rage_p_perim)):.2f}x)")
    if model.prob_head is not None:
        print("  [LIVE CRITIC CALIBRATION ON HELD-OUT VAL EPS]")
        for aname in ("start", "t15", "t30", "t45", "core_entry"):
            if len(anc_y3[aname]) >= 8:
                a3 = _roc_auc_binary(anc_y3[aname], anc_p3[aname])
                ath = _roc_auc_binary(anc_yth[aname], anc_pth[aname])
                b3 = float(np.mean((np.array(anc_p3[aname]) - np.array(anc_y3[aname])) ** 2))
                bth = float(np.mean((np.array(anc_pth[aname]) - np.array(anc_yth[aname])) ** 2))
                print(f"    {aname:10s} (n={len(anc_y3[aname]):2d}) | AUC3*={a3:.3f} (Brier={b3:.3f}) | AUCTH={ath:.3f} (Brier={bth:.3f})")


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Reconstruct exact held-out 15% val split (seed=42) of the 5 modern TH19 + paid pro dirs (ZERO train overlap for iter15/16b/16c!)
    rl_dirs = [
        ROOT / "runs" / d
        for d in [
            "grp-th19-threat-r1-ab36", "grp-th19-threat-r2-ab36",
            "grp-cloud1-pro-r1-c18", "grp-cloud1-pro-r2-c18",
            "grp-ab-iter14c-r1-ab18",
        ]
    ]
    paths = discover_trajectories(rl_dirs)
    rng = random.Random(42)
    rng.shuffle(paths)
    n_val = max(1, int(round(len(paths) * 0.15)))
    val_paths = paths[:n_val]
    val_ds = BattleTrajectoryDataset(val_paths, awr_beta=0.0, d4_augment=False, min_destruction=30)
    print(f"Loaded {len(val_ds.episodes)} strictly held-out AI validation episodes (seed=42, ZERO train overlap)")

    for label, ckpt in [
        ("iter15 (34-dim baseline)", ROOT / "models" / "stage2-rl-iter15.pt"),
        ("iter16b (44-dim ai-pos=0.55)", ROOT / "models" / "stage2-rl-iter16b.pt"),
        ("iter16c (44-dim balanced ai-pos=0.12)", ROOT / "models" / "stage2-rl-iter16c.pt"),
    ]:
        if ckpt.exists():
            m = load_model(ckpt, device)
            audit_model(label, m, val_ds, device)


if __name__ == "__main__":
    main()
