"""Offline & Iterative Self-Play RL fine-tuning (AWR + Frozen BC KL Anchor) for Stage 2 FactorizedBattlePolicy.

Designed for sample-efficient Clash of Clans self-improvement beyond Stage 1 teacher ceiling:
  1. Warm-starts from a trained BC checkpoint (`--init-ckpt`, e.g. models/stage2-fc18-v3.pt).
  2. Keeps a frozen copy of the BC reference policy (`ref_model`) and penalizes masked slot KL divergence
     KL(pi_ref || pi_theta) so the policy never collapses or forgets rare spells on small rollout batches.
  3. Computes Critic-baselined & per-layout-centered advantage A_t = R_ep - V_ref(s_t) so 3-star breakthroughs
     get up to `max_weight` (e.g. 6.0x) gradient while low-destruction / 0-star mistakes are down-weighted.
  4. Supports mixing original BC teacher trajectories (`--bc-dirs`) with new Stage 2 exploratory rollouts
     (`--rl-dirs`, collected with `--stage2-temp 0.20..0.30 --record-bc`) via `--rl-mix-ratio`.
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

from .dataset import BattleTrajectoryDataset, GRID_SIZE, apply_d4_batch_gpu, discover_trajectories
from .policy_net import FactorizedBattlePolicy
from .train_bc import evaluate, gaussian_grid_loss, masked_slot_loss


def rl_episode_return(dest: float, stars: int) -> float:
    """Sharper outcome reward for RL fine-tuning emphasizing 3-star conversion and penalizing 0-star wipes."""
    r = float(dest) / 100.0
    if stars >= 3:
        r += 0.65
    elif stars == 2:
        r += 0.15
    elif stars == 0:
        r -= 0.25
    return r


def _layout_key(path_str: str) -> str | None:
    """Extract canonical layout id (e.g. 'layout-05') from episode path for per-layout baseline centering."""
    m = re.search(r"(layout-\d+)", path_str.replace("\\", "/"))
    return m.group(1) if m else None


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


def build_rl_sampler(
    ds: BattleTrajectoryDataset,
    is_rl_ep: list[bool],
    *,
    action_fraction: float = 0.45,
    rl_mix_ratio: float = 0.65,
) -> WeightedRandomSampler:
    """Balance (NoOp vs Action), equalized active slots, and RL-rollout vs BC-replay mix."""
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

    return WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=n,
        replacement=True,
    )


def assign_rl_returns(ds: BattleTrajectoryDataset) -> dict[str, float]:
    """Recompute RL episode returns and per-layout baseline stats in-place."""
    by_layout: dict[str, list[float]] = {}
    all_rets: list[float] = []
    for ep in ds.episodes:
        r = rl_episode_return(ep["dest"], ep["stars"])
        ep["ret"] = r
        all_rets.append(r)
        lk = _layout_key(ep["path"])
        if lk is not None:
            by_layout.setdefault(lk, []).append(r)

    global_mean = float(np.mean(all_rets)) if all_rets else 0.0
    for ep in ds.episodes:
        lk = _layout_key(ep["path"])
        if lk is not None and len(by_layout.get(lk, [])) >= 2:
            ep["layout_baseline"] = float(np.mean(by_layout[lk]))
        else:
            ep["layout_baseline"] = global_mean
    return {
        "mean_return": round(global_mean, 4),
        "max_return": round(max(all_rets), 4) if all_rets else 0.0,
        "min_return": round(min(all_rets), 4) if all_rets else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-ckpt", type=Path, required=True, help="Warm-start BC/RL checkpoint (.pt)")
    parser.add_argument("--bc-dirs", type=Path, nargs="*", default=[], help="Anchor BC trajectory dirs")
    parser.add_argument("--rl-dirs", type=Path, nargs="*", default=[], help="Exploratory Stage 2 RL rollout dirs")
    parser.add_argument("--out", type=Path, default=Path("models/stage2-rl-policy.pt"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4, help="Lower LR than BC for stable RL fine-tuning")
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=0.35, help="AWR temperature (smaller = sharper focus on 3-star wins)")
    parser.add_argument("--max-weight", type=float, default=6.0, help="Upper clip on exp(A/beta) advantage weight")
    parser.add_argument("--kl-coef", type=float, default=0.15, help="Frozen BC reference KL regularization weight")
    parser.add_argument("--critic-coef", type=float, default=0.50, help="Value head MSE loss weight")
    parser.add_argument("--grid-sigma", type=float, default=1.5)
    parser.add_argument("--action-fraction", type=float, default=0.45)
    parser.add_argument("--rl-mix-ratio", type=float, default=0.65, help="Fraction of batch sampled from --rl-dirs when both provided")
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--input-noise", type=float, default=0.03)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--min-destruction", type=int, default=30, help="Keep low-dest runs as negative-advantage RL signal")
    parser.add_argument("--no-d4", action="store_true")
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
    if len(train_ds) == 0:
        raise SystemExit("Empty RL training dataset after filtering!")

    ret_stats = assign_rl_returns(train_ds)
    assign_rl_returns(val_ds)
    is_rl_ep = [str(Path(ep["path"]).resolve()) in rl_set for ep in train_ds.episodes]

    sampler = build_rl_sampler(
        train_ds,
        is_rl_ep,
        action_fraction=args.action_fraction,
        rl_mix_ratio=args.rl_mix_ratio,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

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

    # Frozen BC reference anchor for KL regularization and Critic baseline V_ref(s)
    ref_model = copy.deepcopy(model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    use_d4 = not args.no_d4

    n_rl_eps = sum(is_rl_ep)
    n_bc_eps = len(is_rl_ep) - n_rl_eps
    print(
        f"[STAGE2-RL] Device={device} | Init={args.init_ckpt.name} | "
        f"Train={len(train_ds.episodes)} eps (BC={n_bc_eps}, RL={n_rl_eps}, {len(train_ds)} steps) | "
        f"Val={len(val_ds.episodes)} eps | R_stats={ret_stats} | beta={args.beta} kl={args.kl_coef}",
        flush=True,
    )

    init_val = evaluate(model, val_loader, device, grid_sigma=args.grid_sigma)
    print(
        f"Init  (0/{args.epochs}) | val_loss={init_val['loss']:.4f} slot={init_val['slot_acc']:.3f} "
        f"act={init_val['act_acc']:.3f} grid@3t={init_val['grid_near3']:.3f} val_mae={init_val['val_mae']:.3f}",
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
        tr_w = 0.0
        tr_n = 0

        for batch in train_loader:
            s_map = batch["s_map"].to(device, non_blocking=True)
            s_vec = batch["s_vec"].to(device, non_blocking=True)
            slot_mask = batch["slot_mask"].to(device, non_blocking=True)
            grid_mask = batch["grid_mask"].to(device, non_blocking=True)
            a_slot = batch["a_slot"].to(device, non_blocking=True)
            a_grid_idx = batch["a_grid_idx"].to(device, non_blocking=True)
            is_spatial = batch["is_spatial"].to(device, non_blocking=True)
            ep_return = batch["ep_return"].to(device, non_blocking=True)

            if use_d4:
                s_map, grid_mask, a_grid_idx = apply_d4_batch_gpu(s_map, grid_mask, a_grid_idx, is_spatial)
            if args.input_noise > 0.0:
                s_map_in = (s_map + torch.randn_like(s_map) * args.input_noise).clamp_min(0.0)
            else:
                s_map_in = s_map

            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                ref_slot_logits, _, ref_val = ref_model(s_map, s_vec, slot_mask, grid_mask, cond_slot=a_slot)
                adv = (ep_return - ref_val.float()).clamp(-1.0, 1.5)
                awr_w = torch.exp(adv / max(args.beta, 1e-3)).clamp(0.05, args.max_weight)
                # Normalize batch weights so effective LR stays constant across epochs
                awr_w = awr_w / awr_w.mean().clamp_min(1e-6)

            with torch.amp.autocast("cuda", enabled=use_amp):
                slot_logits, grid_logits, value = model(s_map_in, s_vec, slot_mask, grid_mask, cond_slot=a_slot)
                l_slot = (masked_slot_loss(slot_logits, a_slot, slot_mask, smoothing=0.02) * awr_w).mean()

                sp_mask = is_spatial > 0.5
                if sp_mask.any():
                    l_grid = (
                        gaussian_grid_loss(
                            grid_logits[sp_mask], a_grid_idx[sp_mask], grid_mask[sp_mask], sigma=args.grid_sigma
                        )
                        * awr_w[sp_mask]
                    ).mean()
                else:
                    l_grid = torch.tensor(0.0, device=device)

                l_kl = masked_kl_ref_to_theta(ref_slot_logits, slot_logits, slot_mask).mean()
                l_val = F.mse_loss(value.float(), ep_return)
                loss = l_slot + 1.2 * l_grid + args.kl_coef * l_kl + args.critic_coef * l_val

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(opt)
            scaler.update()

            bs = len(a_slot)
            tr_loss += float(loss.item()) * bs
            tr_kl += float(l_kl.item()) * bs
            tr_w += float(awr_w.max().item()) * bs
            tr_n += bs

        sched.step()
        val_m = evaluate(model, val_loader, device, grid_sigma=args.grid_sigma)
        dt = time.monotonic() - t0
        score = 0.45 * val_m["act_acc"] + 0.35 * val_m["grid_near3"] + 0.20 * val_m["slot_acc"] - 0.15 * val_m["loss"]
        row = {
            "epoch": ep,
            "train_loss": round(tr_loss / max(1, tr_n), 4),
            "kl": round(tr_kl / max(1, tr_n), 4),
            **{k: round(v, 4) for k, v in val_m.items()},
        }
        history.append(row)
        marker = ""
        if score > best_score:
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
                    "rl_params": {"beta": args.beta, "kl_coef": args.kl_coef, "max_weight": args.max_weight},
                },
                args.out,
            )
            marker = " *BEST*"
        print(
            f"Ep {ep:02d}/{args.epochs} ({dt:.1f}s) | tr={row['train_loss']:.4f} kl={row['kl']:.4f} | "
            f"val_loss={val_m['loss']:.4f} slot={val_m['slot_acc']:.3f} act={val_m['act_acc']:.3f} "
            f"grid@3t={val_m['grid_near3']:.3f} val_mae={val_m['val_mae']:.3f}{marker}",
            flush=True,
        )

    hist_path = args.out.with_suffix(".metrics.json")
    hist_path.write_text(json.dumps({"best_score": best_score, "history": history}, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE2-RL] Saved RL policy -> {args.out} (metrics -> {hist_path})", flush=True)


if __name__ == "__main__":
    main()
