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

from potential_fsm import SLOTS, compute_action_masks
from stage2.dataset import BattleTrajectoryDataset, GRID_SIZE, discover_trajectories
from stage2.eval_offline import SLOT_NAMES
from stage2.policy_adapter import Stage2PolicyAgent
from stage2.policy_net import FactorizedBattlePolicy
from stage2.train_rl import _friendly_min_dist, _friendly_presence_in_circle, _roc_auc_binary


def _slice_svec_for_model(sv_full: np.ndarray, in_vec_dim: int) -> np.ndarray:
    """Route 46-dim dataset s_vec cleanly to 34d (base), 44d (legacy 34+10 ledger), or 46d (34+2 guard+10 ledger)."""
    if sv_full.shape[1] >= 46 and in_vec_dim == 44:
        return np.concatenate([sv_full[:, :34], sv_full[:, 36:46]], axis=1)
    return sv_full[:, :in_vec_dim]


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
        policy_vec_dim=cfg.get("policy_vec_dim", None),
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
    # Gate 2 checks: early <8s empty-core Heal/Rage casts & friendly troop coverage inside predicted circles (raw vs live-masked)
    early_empty_raw = 0
    early_empty_masked = 0
    cov_raw = {s: [0, 0] for s in (11, 17, 12, 13, 15)}      # [covered, total]
    cov_masked = {s: [0, 0] for s in (11, 17, 12, 13, 15)}
    yy_g, xx_g = np.mgrid[:GRID_SIZE, :GRID_SIZE]
    gx_g = xx_g.astype(np.float32) + 0.5
    gy_g = yy_g.astype(np.float32) + 0.5

    for ep in ds.episodes:
        s_map = ep["s_map"]
        s_vec = _slice_svec_for_model(ep["s_vec"], model.in_vec_dim)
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

            # Spatial L2 on GT action steps + predicted spell troop-coverage & early empty-core dump check
            for k_local in range(en - st):
                ti = st + k_local
                s = int(a_slot[ti])
                t_rel = float(times[ti] - times[0])
                pred_s = int(pr[k_local].argmax())
                pred_p = float(pr[k_local, pred_s])
                if pred_s in (11, 17, 12, 13, 15) and pred_p >= 0.40:
                    sl_t = torch.tensor([pred_s], dtype=torch.long, device=device)
                    gf_p = model.grid_cond(f_map[k_local : k_local + 1], g_emb[k_local : k_local + 1] + model.slot_embed(sl_t))
                    gl_raw = model.grid_head(gf_p).flatten(1)
                    # Raw prediction (old unmasked grid)
                    gm_raw = torch.from_numpy(grid_mask[ti : ti + 1]).to(device).flatten(1)
                    pg_r = int(gl_raw.masked_fill(~gm_raw, -1e4)[0].argmax().item())
                    rr_r, rc_r = divmod(pg_r, GRID_SIZE)
                    # Live-masked prediction (new Stage 2 troop-presence spatial + combat slot guardrail)
                    fr_map = s_map[ti, 4] + 0.5 * s_map[ti, 5]
                    has_fr = bool(float(fr_map.max()) >= 0.25)
                    tot_dps_i = float(ep["s_vec"][ti, 28] * 1200.0) if ep["s_vec"].shape[1] >= 34 else 0.0
                    dl_i = float(s_map[ti, 8].max())
                    in_comb = (tot_dps_i >= 120.0) or (dl_i >= 0.12)
                    if (not in_comb) and has_fr:
                        fr_rr, fr_cc = np.unravel_index(int(np.argmax(fr_map)), fr_map.shape)
                        d2_def = (gx_g - (fr_cc + 0.5)) ** 2 + (gy_g - (fr_rr + 0.5)) ** 2
                        def_m = s_map[ti, 0] + s_map[ti, 1] + s_map[ti, 2]
                        in_comb = bool((d2_def <= 72.25).any() and float(def_m[d2_def <= 72.25].max()) >= 0.25)
                    masked_blocked = (not has_fr) or (pred_s in (11, 17) and (not in_comb))
                    if pred_s in (11, 17):
                        pk_raw = _friendly_presence_in_circle(ti, times, s_map, rc_r, rr_r, radius=5.5, dt_window=1.5)
                        cov_raw[pred_s][1] += 1
                        if pk_raw >= 0.35:
                            cov_raw[pred_s][0] += 1
                        elif t_rel < 8.0:
                            early_empty_raw += 1
                        if not masked_blocked:
                            _, gm_live = compute_action_masks(
                                {pred_s: 1}, [1, 1, 1, 1], s_map[ti, 7], pred_s,
                                th_channel=s_map[ti, 0], army_channel=s_map[ti, 4], hero_channel=s_map[ti, 5],
                            )
                            gm_t = torch.from_numpy(gm_live[None, ...]).to(device).flatten(1)
                            pg_m = int(gl_raw.masked_fill(~gm_t, -1e4)[0].argmax().item())
                            rr_m, rc_m = divmod(pg_m, GRID_SIZE)
                            pk_m = _friendly_presence_in_circle(ti, times, s_map, rc_m, rr_m, radius=5.5, dt_window=1.5)
                            cov_masked[pred_s][1] += 1
                            if pk_m >= 0.35:
                                cov_masked[pred_s][0] += 1
                            elif t_rel < 8.0:
                                early_empty_masked += 1
                    else:
                        d_raw = _friendly_min_dist(ti, times, s_map, rc_r, rr_r, dt_window=1.5)
                        cov_raw[pred_s][1] += 1
                        if d_raw <= 11.0:
                            cov_raw[pred_s][0] += 1
                        if not masked_blocked:
                            _, gm_live = compute_action_masks(
                                {pred_s: 1}, [1, 1, 1, 1], s_map[ti, 7], pred_s,
                                th_channel=s_map[ti, 0], army_channel=s_map[ti, 4], hero_channel=s_map[ti, 5],
                            )
                            gm_t = torch.from_numpy(gm_live[None, ...]).to(device).flatten(1)
                            pg_m = int(gl_raw.masked_fill(~gm_t, -1e4)[0].argmax().item())
                            rr_m, rc_m = divmod(pg_m, GRID_SIZE)
                            d_m = _friendly_min_dist(ti, times, s_map, rc_m, rr_m, dt_window=1.5)
                            cov_masked[pred_s][1] += 1
                            if d_m <= 11.0:
                                cov_masked[pred_s][0] += 1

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

        # Core vs Perimeter Rage probability check (using army_th_dist & total_dps dim 28)
        th_dist_col = 41 if ep["s_vec"].shape[1] >= 46 else 39
        if ep["s_vec"].shape[1] > th_dist_col:
            leg_r = slot_mask[:, 17]
            if leg_r.any():
                d_th = ep["s_vec"][:, th_dist_col] * 44.0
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
                    hits = np.flatnonzero(ep["s_vec"][:, th_dist_col] <= 9.0 / 44.0)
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
    # Gate 2 troop-presence & early-dump summary
    raw_tot = sum(v[1] for v in cov_raw.values())
    raw_ok = sum(v[0] for v in cov_raw.values())
    msk_tot = sum(v[1] for v in cov_masked.values())
    msk_ok = sum(v[0] for v in cov_masked.values())
    raw_buff_tot = cov_raw[11][1] + cov_raw[17][1]
    raw_buff_ok = cov_raw[11][0] + cov_raw[17][0]
    msk_buff_tot = cov_masked[11][1] + cov_masked[17][1]
    msk_buff_ok = cov_masked[11][0] + cov_masked[17][0]
    print(
        f"  [GATE 2 TROOP-COVERAGE] <8s empty Heal/Rage: raw={early_empty_raw}, live_masked={early_empty_masked} | "
        f"Buff(11/17) cov: raw={raw_buff_ok}/{raw_buff_tot} ({100*raw_buff_ok/max(1,raw_buff_tot):.1f}%), "
        f"live_masked={msk_buff_ok}/{msk_buff_tot} ({100*msk_buff_ok/max(1,msk_buff_tot):.1f}%) | "
        f"All(11/12/13/15/17) cov: raw={raw_ok}/{raw_tot} ({100*raw_ok/max(1,raw_tot):.1f}%), "
        f"live_masked={msk_ok}/{msk_tot} ({100*msk_ok/max(1,msk_tot):.1f}%)"
    )
    if model.prob_head is not None:
        print("  [LIVE CRITIC CALIBRATION ON HELD-OUT VAL EPS]")
        for aname in ("start", "t15", "t30", "t45", "core_entry"):
            if len(anc_y3[aname]) >= 8:
                a3 = _roc_auc_binary(anc_y3[aname], anc_p3[aname])
                ath = _roc_auc_binary(anc_yth[aname], anc_pth[aname])
                b3 = float(np.mean((np.array(anc_p3[aname]) - np.array(anc_y3[aname])) ** 2))
                bth = float(np.mean((np.array(anc_pth[aname]) - np.array(anc_yth[aname])) ** 2))
                print(f"    {aname:10s} (n={len(anc_y3[aname]):2d}) | AUC3*={a3:.3f} (Brier={b3:.3f}) | AUCTH={ath:.3f} (Brier={bth:.3f})")


@torch.no_grad()
def audit_tome_guardian_closed_loop(label: str, ckpt_path: pathlib.Path, ds: BattleTrajectoryDataset, device: torch.device) -> None:
    """Dedicated Gate-3 Closed-Loop Tome-Guardian & Troop-Coverage audit across held-out validation episodes."""
    agent = Stage2PolicyAgent(ckpt_path, device=str(device), temperature=0.0, min_action_prob=0.40)
    yy, xx = np.mgrid[:GRID_SIZE, :GRID_SIZE]
    gx = xx.astype(np.float32) + 0.5
    gy = yy.astype(np.float32) + 0.5

    n_eps = len(ds.episodes)
    tome_fired = 0
    tome_dgs_alive: list[float] = []
    tome_hit_g_or_th = 0
    tome_early_far = 0
    tome_times: list[float] = []
    early_empty_buff = 0
    tot_casts, tot_cov = 0, 0
    buff_casts, buff_cov = 0, 0

    for ep in ds.episodes:
        sm = ep["s_map"]
        sv = ep["s_vec"]
        ts = ep["times"]
        t0 = float(ts[0])
        agent.last_action_at = -99.0
        agent.last_rc_ability_at = -99.0
        agent.last_freeze_at = -99.0
        agent.last_tome_at = -99.0
        agent._last_army_tile = None
        agent._last_army_tile_t = -99.0
        card_counts = {11: 2, 12: 1, 13: 1, 15: 1, 16: 1, 17: 1, 18: 1}
        hero_states = [1, 2, 1, 1]
        for ti in range(len(ts)):
            t_rel = float(ts[ti] - t0)
            ch4 = sm[ti, 4]
            asum = float(ch4.sum())
            at = None
            if asum > 1e-3:
                at = np.array([float((ch4 * gx).sum() / asum), float((ch4 * gy).sum() / asum)], dtype=np.float32)
            # Live Guardian tile from Ch 9 (extra[1])
            g_tile = None
            if float(sm[ti, 9].max()) >= 0.25:
                gr, gc = np.unravel_index(int(np.argmax(sm[ti, 9])), (GRID_SIZE, GRID_SIZE))
                g_tile = np.array([float(gc) + 0.5, float(gr) + 0.5], dtype=np.float32)
            l_start = 36 if sv.shape[1] >= 46 else 34
            state = {
                "time": t_rel,
                "spatial": sm[ti, :8],
                "global": sv[ti, :24],
                "army_tile": at,
                "army_vel_tile": np.zeros(2, dtype=np.float32),
                "incoming_dps": {
                    "total_dps": float(sv[ti, 28] * 1200.0),
                    "splash_dps": float(sv[ti, 29] * 1000.0),
                    "guardian_dps": float(sv[ti, 30] * 500.0),
                },
                "damage_load": float(sm[ti, 8].max()),
                "ledger_vec": sv[ti, l_start : l_start + 10],
            }
            hps = {7: float(sv[ti, 24]), 8: float(sv[ti, 25]), 9: float(sv[ti, 26]), 10: float(sv[ti, 27])}
            act = agent.step(state, card_counts, hero_states, live_guardian_tile=g_tile, hero_hps=hps)
            if act.slot == 0:
                continue
            if act.slot in card_counts:
                card_counts[act.slot] = max(0, card_counts[act.slot] - 1)
            elif act.slot in (9, 10):
                hero_states[act.slot - 7] = 2

            if act.slot == 9:
                tome_fired += 1
                tome_times.append(t_rel)
                ac_x = float(at[0]) if at is not None else 22.0
                ac_y = float(at[1]) if at is not None else 22.0
                g_al = g_tile is not None
                dg = float(np.hypot(ac_x - float(g_tile[0]), ac_y - float(g_tile[1]))) if g_al else 99.0
                th_al = float(sm[ti, 0].max()) >= 0.25
                if th_al:
                    tr, tc = np.unravel_index(int(np.argmax(sm[ti, 0])), (GRID_SIZE, GRID_SIZE))
                    dth = float(np.hypot(ac_x - (tc + 0.5), ac_y - (tr + 0.5)))
                else:
                    dth = 99.0
                if g_al:
                    tome_dgs_alive.append(dg)
                if (g_al and dg <= 9.0) or (th_al and dth <= 8.0):
                    tome_hit_g_or_th += 1
                if g_al and dg > 11.0 and dth > 8.0:
                    tome_early_far += 1
            elif act.slot in (11, 17) and act.grid is not None:
                pk = _friendly_presence_in_circle(ti, ts, sm, act.grid[0], act.grid[1], radius=5.5, dt_window=1.5)
                tot_casts += 1; buff_casts += 1
                if pk >= 0.35: tot_cov += 1; buff_cov += 1
                elif t_rel < 8.0: early_empty_buff += 1
            elif act.slot in (12, 13, 15) and act.grid is not None:
                md = _friendly_min_dist(ti, ts, sm, act.grid[0], act.grid[1], dt_window=1.5)
                tot_casts += 1
                if md <= 11.0: tot_cov += 1

    med_dg = float(np.median(tome_dgs_alive)) if tome_dgs_alive else 99.0
    med_t = float(np.median(tome_times)) if tome_times else -1.0
    print(
        f"  [GATE 3 TOME-GUARDIAN CLOSED-LOOP] {label}\n"
        f"    Tome fired={tome_fired}/{n_eps} (med_t={med_t:.1f}s) | med_dist_g(alive)={med_dg:.1f}t | "
        f"Hit(G<=9t or TH<=8t)={tome_hit_g_or_th}/{max(1,tome_fired)} ({100*tome_hit_g_or_th/max(1,tome_fired):.1f}%) | "
        f"EarlyFar(G_alive & dg>11 & noTH)={tome_early_far}/{max(1,tome_fired)}\n"
        f"    <8s_empty_buff={early_empty_buff} | BuffCov={buff_cov}/{buff_casts} ({100*buff_cov/max(1,buff_casts):.1f}%) | "
        f"AllCov={tot_cov}/{tot_casts} ({100*tot_cov/max(1,tot_casts):.1f}%)"
    )


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Reconstruct exact held-out 15% val split (seed=42) of the 5 modern TH19 + paid pro dirs (ZERO train overlap!)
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
        ("iter15 (34-dim Dev4 7/9)", ROOT / "models" / "stage2-rl-iter15.pt"),
        ("iter17d (34d-pol+44d-crit)", ROOT / "models" / "stage2-rl-iter17d.pt"),
        ("iter18c (36d-pol+46d-crit Guardian-Contrast)", ROOT / "models" / "stage2-rl-iter18c.pt"),
    ]:
        if ckpt.exists():
            m = load_model(ckpt, device)
            audit_model(label, m, val_ds, device)
            audit_tome_guardian_closed_loop(label, ckpt, val_ds, device)


if __name__ == "__main__":
    main()
