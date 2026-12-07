"""Comprehensive offline evaluator for Stage 2 FactorizedBattlePolicy checkpoints.

Reports:
  - Overall slot accuracy, non-NoOp action accuracy, spatial top-1 / within-3-tiles / mean L2 error, Critic MAE
  - Per-slot breakdown (GT count, Top-1 recall, mean P(gt_slot), mean spatial L2 error in tiles)
  - Heal (Slot 11) trigger health check on pre-action hurt frames vs healthy NoOp frames
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from .dataset import BattleTrajectoryDataset, GRID_SIZE, discover_trajectories
from .policy_net import FactorizedBattlePolicy

SLOT_NAMES = {
    0: "noop",
    1: "miner_squad",
    2: "hog_squad",
    3: "ice_golem",
    4: "archer",
    5: "druid",
    6: "siege_barracks",
    7: "dragon_duke",
    8: "archer_queen",
    9: "grand_warden",
    10: "royal_champion",
    11: "healing_spell",
    12: "freeze_spell",
    13: "totem_spell",
    14: "ice_block",
    15: "poison_spell",
    16: "revive_spell",
    17: "rage_spell",
    18: "overgrowth_spell",
}


def evaluate_checkpoint(ckpt_path: Path, val_ds: BattleTrajectoryDataset, device: torch.device) -> dict:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck.get("config", {})
    model = FactorizedBattlePolicy(
        in_map_channels=cfg.get("in_map_channels", 13),
        in_vec_dim=cfg.get("in_vec_dim", 28),
        hidden_ch=cfg.get("hidden_ch", 64),
        global_dim=cfg.get("global_dim", 128),
        num_slots=cfg.get("num_slots", 18),
        critic_use_svec=bool(cfg.get("critic_use_svec", False)),
        has_prob_head=bool(cfg.get("has_prob_head", False)),
    ).to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()

    per_slot: dict[int, dict[str, list]] = {}
    heal_hurt_probs: list[float] = []
    heal_zero_probs: list[float] = []
    val_errs: list[float] = []
    tot_ok = 0
    act_n = 0
    act_ok = 0
    grid_dists: list[float] = []

    with torch.no_grad():
        for i in range(len(val_ds)):
            item = val_ds[i]
            s_map = item["s_map"].unsqueeze(0).to(device)
            s_vec = item["s_vec"][: model.in_vec_dim].unsqueeze(0).to(device)
            s_msk = item["slot_mask"].unsqueeze(0).to(device)
            g_msk = item["grid_mask"].unsqueeze(0).to(device)
            a_slot = int(item["a_slot"])
            a_grid = int(item["a_grid_idx"])
            is_sp = float(item["is_spatial"]) > 0.5
            ep_ret = float(item["ep_return"])

            cond = torch.tensor([a_slot], dtype=torch.long, device=device)
            sl, gl, val = model(s_map, s_vec, s_msk, g_msk, cond_slot=cond)
            probs = torch.softmax(sl.float(), dim=-1)[0]
            pred_slot = int(probs.argmax().item())
            tot_ok += int(pred_slot == a_slot)
            val_errs.append(abs(float(val.item()) - ep_ret))

            hurt_max = float(item["s_map"][8].max().item())
            ch11_pre = float(item["s_map"][11].max().item())
            if bool(item["slot_mask"][11].item()) and ch11_pre < 0.05:
                p11 = float(probs[11].item())
                if hurt_max >= 0.45:
                    heal_hurt_probs.append(p11)
                elif hurt_max < 0.05 and a_slot == 0:
                    heal_zero_probs.append(p11)

            if a_slot != 0:
                act_n += 1
                act_ok += int(pred_slot == a_slot)
                rec = per_slot.setdefault(a_slot, {"hit": [], "p_gt": [], "l2": []})
                rec["hit"].append(int(pred_slot == a_slot))
                rec["p_gt"].append(float(probs[a_slot].item()))
                if is_sp:
                    pg = int(gl[0].argmax().item())
                    pr, pc = divmod(pg, GRID_SIZE)
                    tr, tc = divmod(a_grid, GRID_SIZE)
                    d = float(np.hypot(pr - tr, pc - tc))
                    rec["l2"].append(d)
                    grid_dists.append(d)

    summary = {
        "checkpoint": str(ckpt_path),
        "epoch": ck.get("epoch"),
        "n_steps": len(val_ds),
        "slot_acc": tot_ok / max(1, len(val_ds)),
        "act_acc": act_ok / max(1, act_n),
        "grid_near3": float(np.mean([d <= 3.0 for d in grid_dists])) if grid_dists else 0.0,
        "grid_mean_l2": float(np.mean(grid_dists)) if grid_dists else 0.0,
        "val_mae": float(np.mean(val_errs)) if val_errs else 0.0,
        "heal_hurt_n": len(heal_hurt_probs),
        "heal_hurt_ge40": sum(p >= 0.40 for p in heal_hurt_probs),
        "heal_hurt_max": max(heal_hurt_probs) if heal_hurt_probs else 0.0,
        "heal_zero_ge40": sum(p >= 0.40 for p in heal_zero_probs),
        "per_slot": per_slot,
    }
    return summary


def print_report(summary: dict) -> None:
    print(f"\n=== Offline Eval: {summary['checkpoint']} (ep={summary['epoch']}) ===")
    print(
        f"Overall ({summary['n_steps']} val steps): "
        f"slot_acc={summary['slot_acc']:.3f} | act_acc={summary['act_acc']:.3f} | "
        f"grid@3t={summary['grid_near3']:.3f} (mean L2={summary['grid_mean_l2']:.2f}t) | "
        f"val_mae={summary['val_mae']:.3f}"
    )
    print(
        f"Heal Trigger Check: hurt>=0.45 ({summary['heal_hurt_n']} frames) -> "
        f"max P(11)={summary['heal_hurt_max']:.2f}, >=0.40: {summary['heal_hurt_ge40']} | "
        f"false-pos on hurt==0: {summary['heal_zero_ge40']}"
    )
    print(f"{'Slot':<4} {'Name':<17} {'N':>3} {'Top1':>6} {'MeanP':>6} {'L2(t)':>7}")
    for s in sorted(summary["per_slot"]):
        r = summary["per_slot"][s]
        l2_str = f"{np.mean(r['l2']):.2f}" if r["l2"] else "  -"
        print(
            f"{s:<4} {SLOT_NAMES.get(s, '?'):<17} {len(r['hit']):>3} "
            f"{np.mean(r['hit']):>6.2f} {np.mean(r['p_gt']):>6.2f} {l2_str:>7}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--data-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--min-destruction", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = torch.device("cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    all_npz = discover_trajectories(args.data_dirs)
    rng = random.Random(args.seed)
    shuffled = list(all_npz)
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * args.val_ratio)))
    val_paths = shuffled[:n_val]
    val_ds = BattleTrajectoryDataset(val_paths, awr_beta=0.0, d4_augment=False, min_destruction=args.min_destruction)
    for ckpt in args.checkpoints:
        print_report(evaluate_checkpoint(ckpt, val_ds, device))


if __name__ == "__main__":
    main()
