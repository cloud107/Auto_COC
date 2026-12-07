"""Strict 5-fold Base-Grouped Out-of-Fold Calibrated Critic Audit & Counterfactual Rage Test."""
from __future__ import annotations

import pathlib
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from battle_grid_state import compute_ledger_features_sequence
from stage2.dataset import GLOBAL_VEC_DIM, outcome_flags
from stage2.train_rl import _roc_auc_binary
from th19_threat_model import guardian_one_hot

# Clean non-constant s_vec dims:
# time(0), dest(1), spell counts(12..19), hero_states(20..23), hero_hps(24..27),
# threat+Guardian(28..33), ledger+momentum(34..43) -> 34 clean dims
CRITIC_SVEC_COLS = [
    0, 1,
    12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23,
    24, 25, 26, 27,
    28, 29, 30, 31, 32, 33,
    34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
]


def main() -> None:
    t0 = time.monotonic()
    runs_dir = ROOT / "runs"
    # Strictly AI training accounts ONLY (ZERO CLOUD2, ZERO Dev4, ZERO human replays)
    run_names = [
        "grp-th19-threat-r1-ab36", "grp-th19-threat-r2-ab36",
        "grp-cloud1-pro-r1-c18", "grp-cloud1-pro-r2-c18",
        "grp-ab-iter14c-r1-ab18", "grp-joint-ucb-v3-ab36",
        "grp-v3b-rl9-flank-ab36", "grp-opening-explore-ab36-r1",
        "grp-opening-explore-ab36-r1b", "grp-opening-explore-ab36-r2",
        "grp-opening-v2-ab36-r1", "grp-opening-v2-ab36-r1b", "grp-opening-v2-ab36-r2",
        "grp-stage2-dps-ab18-r1",
    ]
    eps = []
    for rn in run_names:
        d = runs_dir / rn
        if not d.exists():
            continue
        for p in sorted(d.rglob("bc-trajectory.npz")):
            with np.load(p, allow_pickle=False) as z:
                sp = z["S_spatial"]
                sg = z["S_global"].astype(np.float32)
                t_len = len(sp)
                if t_len < 40:
                    continue
                if sg.shape[1] < GLOBAL_VEC_DIM:
                    sg = np.concatenate(
                        [sg[:, :18], np.zeros((t_len, GLOBAL_VEC_DIM - sg.shape[1]), np.float32), sg[:, 18:]],
                        axis=1,
                    )
                hh = z["hero_hps"].astype(np.float32) if "hero_hps" in z else np.zeros((t_len, 4), np.float32)
                se = z["S_extra"] if "S_extra" in z else None
                inc = z["incoming_dps"].astype(np.float32) if "incoming_dps" in z else None
                times = z["times"].astype(np.float32) if "times" in z else sg[:, 0] * 180.0
                a_slot = z["a_slot"].astype(np.int64)
                dest = int(np.asarray(z["final_destruction"]).reshape(-1)[0])
                stars = int(np.asarray(z["final_stars"]).reshape(-1)[0])
                if dest < 30 or stars < 0:
                    continue
                g_name = str(np.asarray(z["guardian_name"]).reshape(-1)[0]) if "guardian_name" in z else ""
                g_sm, g_lg, g_ls = guardian_one_hot(g_name)
                tv = np.zeros((t_len, 6), np.float32)
                if inc is not None:
                    tv[:, 0] = np.clip(inc[:, 0] / 1200.0, 0.0, 2.0)
                    tv[:, 1] = np.clip(inc[:, 1] / 1000.0, 0.0, 2.0)
                if "guardian_dps" in z:
                    tv[:, 2] = np.clip(z["guardian_dps"].astype(np.float32) / 500.0, 0.0, 2.0)
                tv[:, 3], tv[:, 4], tv[:, 5] = g_sm, g_lg, g_ls
                lv = compute_ledger_features_sequence(sp, se, sg, times, inc, a_slot=a_slot)
                sv = np.concatenate([sg, hh, tv, lv], axis=1)
                y3, yth = outcome_flags(dest, stars)
                m = re.search(r"((?:acc[A-Za-z0-9]+-)?layout-\d+)", str(p).replace("\\", "/"))
                bkey = m.group(1) if m else p.parent.name
                eps.append({
                    "sv": sv,
                    "times": times,
                    "a_slot": a_slot,
                    "y3": int(y3),
                    "yth": int(yth),
                    "dest": dest,
                    "stars": stars,
                    "base": bkey,
                })

    print(
        f"Loaded {len(eps)} AI eps ({len(set(e['base'] for e in eps))} bases) in {time.monotonic()-t0:.1f}s | "
        f"3*={np.mean([e['y3'] for e in eps]):.3f} | TH={np.mean([e['yth'] for e in eps]):.3f}",
        flush=True,
    )

    uniq_bases = sorted(set(e["base"] for e in eps))
    rng = np.random.RandomState(42)
    rng.shuffle(uniq_bases)
    base_to_fold = {b: i % 5 for i, b in enumerate(uniq_bases)}
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    oof_p3 = [np.zeros(len(e["sv"]), np.float32) for e in eps]
    oof_pth = [np.zeros(len(e["sv"]), np.float32) for e in eps]
    fold_models = []
    for f in range(5):
        tr = [e for e in eps if base_to_fold[e["base"]] != f]
        te_idx = [i for i, e in enumerate(eps) if base_to_fold[e["base"]] == f]
        x_tr = np.concatenate([e["sv"][::10][:, CRITIC_SVEC_COLS] for e in tr], axis=0)
        y_tr = np.concatenate(
            [np.repeat([[e["y3"], e["yth"]]], len(e["sv"][::10]), axis=0) for e in tr], axis=0
        ).astype(np.float32)
        mu = x_tr.mean(axis=0)
        sd = np.maximum(x_tr.std(axis=0), 1e-3)
        xt = torch.from_numpy((x_tr - mu) / sd).to(device)
        yt = torch.from_numpy(y_tr).to(device)
        lin = nn.Linear(len(CRITIC_SVEC_COLS), 2).to(device)
        opt = torch.optim.LBFGS(lin.parameters(), lr=0.8, max_iter=80)

        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(lin(xt), yt) + 0.05 * (lin.weight ** 2).mean()
            loss.backward()
            return loss

        opt.step(closure)
        fold_models.append((lin, mu, sd))
        with torch.no_grad():
            for i in te_idx:
                xi = torch.from_numpy((eps[i]["sv"][:, CRITIC_SVEC_COLS] - mu) / sd).to(device)
                pr = torch.sigmoid(lin(xi)).cpu().numpy()
                oof_p3[i], oof_pth[i] = pr[:, 0], pr[:, 1]

    print("\n=== STRICT 5-FOLD UNSEEN-BASE GROUP-CV CALIBRATION (44-dim s_vec Ledger, Linear L2) ===")
    for name, dt in [("start", 0), ("t15", 15), ("t30", 30), ("t45", 45), ("core_entry", None)]:
        p3s, pths, y3s, yths = [], [], [], []
        for i, e in enumerate(eps):
            if dt is not None:
                idx = int(np.searchsorted(e["times"], e["times"][0] + dt))
                if idx >= len(e["times"]):
                    continue
            else:
                hits = np.flatnonzero(e["sv"][:, 39] <= 9.0 / 44.0)
                if len(hits) == 0:
                    continue
                idx = int(hits[0])
            p3s.append(oof_p3[i][idx])
            pths.append(oof_pth[i][idx])
            y3s.append(e["y3"])
            yths.append(e["yth"])
        b3 = float(np.mean((np.array(p3s) - np.array(y3s)) ** 2))
        bth = float(np.mean((np.array(pths) - np.array(yths)) ** 2))
        print(
            f"  {name:10s} (n={len(y3s):3d}) | "
            f"AUC 3*={_roc_auc_binary(y3s, p3s):.3f} (Brier={b3:.3f}) | "
            f"AUC TH={_roc_auc_binary(yths, pths):.3f} (Brier={bth:.3f})"
        )

    # Counterfactual Rage audit on all t15 frames with CC Rage ready (dim 18 >= 0.15)
    cf_perim, cf_core = [], []
    with torch.no_grad():
        for i, e in enumerate(eps):
            idx = int(np.searchsorted(e["times"], e["times"][0] + 15))
            if idx >= len(e["times"]) or e["sv"][idx, 18] < 0.15:
                continue
            lin, mu, sd = fold_models[base_to_fold[e["base"]]]  # strictly out-of-fold model!
            x0 = e["sv"][idx : idx + 1, CRITIC_SVEC_COLS].copy()
            xp = x0.copy()
            xp[0, 0] = min(1.0, xp[0, 0] + 6.0 / 180.0)
            xp[0, 1] = min(1.0, xp[0, 1] + 0.08)
            xp[0, 8] = max(0.0, xp[0, 8] - 0.20)  # -1 CC Rage (dim 18 -> col 8)
            xc = xp.copy()
            xc[0, 24] = max(0.0, xc[0, 24] - 0.50)  # th_hp
            xc[0, 25] = max(0.0, xc[0, 25] - 0.20)  # core_rem
            xc[0, 26] = max(0.0, xc[0, 26] - 0.18)  # core_abs
            xc[0, 28] = max(0.0, xc[0, 28] - 0.45)  # core_near_th
            xc[0, 32] = min(2.0, xc[0, 32] + 0.65)  # delta_core_6s
            pr = torch.sigmoid(lin(torch.from_numpy((np.vstack([x0, xp, xc]) - mu) / sd).to(device))).cpu().numpy()
            v = 0.60 * pr[:, 0] + 0.40 * pr[:, 1]
            cf_perim.append(float(v[1] - v[0]))
            cf_core.append(float(v[2] - v[0]))

    print(f"\n=== STRICT OOF COUNTERFACTUAL RAGE AUDIT (n={len(cf_perim)} t15 frames) ===")
    print(f"  Perimeter waste (-1 Rage, +8% trash dest, core unchanged): mean dV = {np.mean(cf_perim):+.4f} (% neg = {100*np.mean(np.array(cf_perim)<0):.1f}%)")
    print(f"  Core burst      (-1 Rage, -20% core, -50% TH, -near_th)  : mean dV = {np.mean(cf_core):+.4f} (% pos = {100*np.mean(np.array(cf_core)>0):.1f}%)")

    # Also check real OOF Delta-V on actual Rage casts (valid vs early/empty)
    dv_by_slot: dict[int, list[float]] = {}
    for i, e in enumerate(eps):
        vp = 0.60 * oof_p3[i] + 0.40 * oof_pth[i]
        times = e["times"]
        for ti in np.flatnonzero(e["a_slot"] != 0):
            s = int(e["a_slot"][ti])
            t_i = int(ti)
            v_after = float(np.mean([vp[min(len(vp) - 1, int(np.searchsorted(times, times[t_i] + dk)))] for dk in (4.0, 6.0, 8.0)]))
            dv_by_slot.setdefault(s, []).append(v_after - float(vp[t_i]))
    print("\n=== REAL OOF DELTA-V (4..8s) BY SLOT ===")
    for s in sorted(dv_by_slot):
        arr = np.array(dv_by_slot[s])
        print(f"  slot {s:2d} (n={len(arr):3d}) | dV min={arr.min():+.3f} avg={arr.mean():+.4f} max={arr.max():+.3f} | std={arr.std():.4f}")


if __name__ == "__main__":
    main()
