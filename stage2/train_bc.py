"""Train Stage 2 FactorizedBattlePolicy via Outcome-Weighted Behavior Cloning (AWR-BC) + Critic pretraining."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import BattleTrajectoryDataset, GRID_SIZE, apply_d4_batch_gpu, discover_trajectories
from .policy_net import FactorizedBattlePolicy


def masked_slot_loss(
    slot_logits: torch.Tensor,
    target_slot: torch.Tensor,
    slot_mask: torch.Tensor,
    smoothing: float = 0.03,
) -> torch.Tensor:
    """Legal-slot-only label-smoothed cross-entropy (never puts mass on illegal masked slots)."""
    logits_f = slot_logits.float()
    log_probs = F.log_softmax(logits_f, dim=-1).masked_fill(~slot_mask, 0.0)
    if smoothing <= 0.0:
        return -log_probs.gather(1, target_slot.unsqueeze(1)).squeeze(1)
    legal = slot_mask.float()
    legal_cnt = legal.sum(dim=-1, keepdim=True).clamp_min(1.0)
    smooth_target = legal * (smoothing / legal_cnt)
    smooth_target.scatter_add_(
        1,
        target_slot.unsqueeze(1),
        torch.full((len(target_slot), 1), 1.0 - smoothing, device=logits_f.device),
    )
    return -(smooth_target * log_probs).sum(dim=-1)


def gaussian_grid_loss(
    grid_logits: torch.Tensor,
    target_idx: torch.Tensor,
    grid_mask: torch.Tensor,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Per-sample cross-entropy against a 2D Gaussian soft target centered at target_idx (masked to legal grid_mask)."""
    logits_f = grid_logits.float()
    if sigma <= 0.0:
        return F.cross_entropy(logits_f, target_idx, reduction="none")
    device = logits_f.device
    coords = torch.arange(GRID_SIZE, device=device, dtype=torch.float32)
    tr = (target_idx // GRID_SIZE).float().unsqueeze(1)
    tc = (target_idx % GRID_SIZE).float().unsqueeze(1)
    dist2 = (coords.unsqueeze(0) - tr).square().unsqueeze(2) + (coords.unsqueeze(0) - tc).square().unsqueeze(1)
    soft = (torch.exp(-0.5 * dist2 / (sigma * sigma)) * grid_mask.float()).flatten(1)
    soft = soft / soft.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    log_probs = F.log_softmax(logits_f, dim=-1).masked_fill(~grid_mask.flatten(1), 0.0)
    return -(soft * log_probs).sum(dim=-1)


def evaluate(
    model: FactorizedBattlePolicy,
    loader: DataLoader,
    device: torch.device,
    grid_sigma: float = 1.5,
) -> dict[str, float]:
    model.eval()
    tot_loss = 0.0
    tot_n = 0
    slot_ok = 0
    act_n = 0
    act_ok = 0
    grid_n = 0
    grid_top1 = 0
    grid_near3 = 0
    val_abs_err = 0.0

    with torch.no_grad():
        for batch in loader:
            s_map = batch["s_map"].to(device, non_blocking=True)
            s_vec = batch["s_vec"].to(device, non_blocking=True)
            slot_mask = batch["slot_mask"].to(device, non_blocking=True)
            grid_mask = batch["grid_mask"].to(device, non_blocking=True)
            a_slot = batch["a_slot"].to(device, non_blocking=True)
            a_grid_idx = batch["a_grid_idx"].to(device, non_blocking=True)
            is_spatial = batch["is_spatial"].to(device, non_blocking=True)
            ep_return = batch["ep_return"].to(device, non_blocking=True)

            slot_logits, grid_logits, value = model(s_map, s_vec, slot_mask, grid_mask, cond_slot=a_slot)
            l_slot = masked_slot_loss(slot_logits, a_slot, slot_mask, smoothing=0.0).mean()
            sp_mask = is_spatial > 0.5
            if sp_mask.any():
                l_grid = gaussian_grid_loss(
                    grid_logits[sp_mask], a_grid_idx[sp_mask], grid_mask[sp_mask], sigma=grid_sigma
                ).mean()
            else:
                l_grid = torch.tensor(0.0, device=device)
            l_val = F.mse_loss(value, ep_return)
            loss = l_slot + l_grid + 0.5 * l_val

            bs = len(a_slot)
            tot_loss += float(loss.item()) * bs
            tot_n += bs
            pred_slot = slot_logits.argmax(dim=-1)
            slot_ok += int((pred_slot == a_slot).sum().item())

            non_noop = a_slot != 0
            if non_noop.any():
                act_n += int(non_noop.sum().item())
                act_ok += int((pred_slot[non_noop] == a_slot[non_noop]).sum().item())

            if sp_mask.any():
                pg = grid_logits[sp_mask].argmax(dim=-1)
                tg = a_grid_idx[sp_mask]
                grid_n += int(sp_mask.sum().item())
                grid_top1 += int((pg == tg).sum().item())
                pr, pc = (pg // GRID_SIZE).float(), (pg % GRID_SIZE).float()
                tr, tc = (tg // GRID_SIZE).float(), (tg % GRID_SIZE).float()
                dist = torch.hypot(pr - tr, pc - tc)
                grid_near3 += int((dist <= 3.0).sum().item())

            val_abs_err += float((value - ep_return).abs().sum().item())

    return {
        "loss": tot_loss / max(1, tot_n),
        "slot_acc": slot_ok / max(1, tot_n),
        "act_acc": act_ok / max(1, act_n) if act_n > 0 else 0.0,
        "grid_top1": grid_top1 / max(1, grid_n) if grid_n > 0 else 0.0,
        "grid_near3": grid_near3 / max(1, grid_n) if grid_n > 0 else 0.0,
        "val_mae": val_abs_err / max(1, tot_n),
        "n_steps": tot_n,
        "n_actions": act_n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="Directories containing battle episodes with bc-trajectory.npz files",
    )
    parser.add_argument("--out", type=Path, default=Path("models/stage2-bc-policy.pt"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--awr-beta", type=float, default=2.0, help="AWR outcome weighting temperature (0=uniform BC)")
    parser.add_argument("--action-fraction", type=float, default=0.40, help="Target fraction of non-NoOp frames per batch")
    parser.add_argument("--grid-sigma", type=float, default=1.5, help="2D Gaussian soft-target sigma in tiles (0=hard 1-hot)")
    parser.add_argument("--label-smoothing", type=float, default=0.03, help="Legal-slot-only label smoothing for slot_head")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Fraction of episodes reserved for validation")
    parser.add_argument("--min-destruction", type=int, default=-1, help="Filter out episodes below this destruction %")
    parser.add_argument("--no-d4", action="store_true", help="Disable 8x D4 rotational/flip symmetry augmentation")
    parser.add_argument("--dropout", type=float, default=0.20, help="Dropout rate in bottleneck & joint_mlp")
    parser.add_argument("--input-noise", type=float, default=0.03, help="Gaussian noise std on s_map during training")
    parser.add_argument("--no-balance-slots", action="store_true", help="Disable per-slot equalized action sampling")
    parser.add_argument("--hidden-ch", type=int, default=64)
    parser.add_argument("--global-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    all_npz = discover_trajectories(args.data_dirs)
    if not all_npz:
        raise SystemExit(f"No bc-trajectory.npz files found under {[str(p) for p in args.data_dirs]}")

    rng = random.Random(args.seed)
    shuffled = list(all_npz)
    rng.shuffle(shuffled)
    if len(shuffled) >= 4 and args.val_ratio > 0:
        n_val = max(1, int(round(len(shuffled) * args.val_ratio)))
        val_paths = shuffled[:n_val]
        train_paths = shuffled[n_val:]
    else:
        train_paths = shuffled
        val_paths = shuffled

    # D4 augmentation runs vectorized on GPU/batch in the training loop (10x faster than CPU __getitem__)
    use_d4 = not args.no_d4
    train_ds = BattleTrajectoryDataset(
        train_paths, awr_beta=args.awr_beta, d4_augment=False, min_destruction=args.min_destruction
    )
    val_ds = BattleTrajectoryDataset(
        val_paths, awr_beta=0.0, d4_augment=False, min_destruction=args.min_destruction
    )
    if len(train_ds) == 0:
        raise SystemExit("Training dataset is empty after filtering!")

    sampler = train_ds.make_balanced_sampler(
        action_fraction=args.action_fraction,
        balance_slots=not args.no_balance_slots,
    )
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0, pin_memory=pin, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin)

    model = FactorizedBattlePolicy(
        hidden_ch=args.hidden_ch,
        global_dim=args.global_dim,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[STAGE2] Device={device} | Params={n_params/1e6:.2f}M | "
        f"Train={len(train_ds.episodes)} eps ({len(train_ds)} steps) | "
        f"Val={len(val_ds.episodes)} eps ({len(val_ds)} steps) | "
        f"GPU-D4={use_d4} | drop={args.dropout} | noise={args.input_noise} | bal_slots={not args.no_balance_slots}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1e9
    args.out.parent.mkdir(parents=True, exist_ok=True)
    history = []

    for ep in range(1, args.epochs + 1):
        t0 = time.monotonic()
        model.train()
        tr_loss = 0.0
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
            awr_w = batch["awr_weight"].to(device, non_blocking=True)

            if use_d4:
                s_map, grid_mask, a_grid_idx = apply_d4_batch_gpu(s_map, grid_mask, a_grid_idx, is_spatial)
            if args.input_noise > 0.0:
                s_map = (s_map + torch.randn_like(s_map) * args.input_noise).clamp_min(0.0)

            with torch.amp.autocast("cuda", enabled=use_amp):
                slot_logits, grid_logits, value = model(s_map, s_vec, slot_mask, grid_mask, cond_slot=a_slot)
                l_slot_vec = masked_slot_loss(slot_logits, a_slot, slot_mask, smoothing=args.label_smoothing)
                l_slot = (l_slot_vec * awr_w).mean()

                sp_mask = is_spatial > 0.5
                if sp_mask.any():
                    l_grid_vec = gaussian_grid_loss(
                        grid_logits[sp_mask], a_grid_idx[sp_mask], grid_mask[sp_mask], sigma=args.grid_sigma
                    )
                    l_grid = (l_grid_vec * awr_w[sp_mask]).mean()
                else:
                    l_grid = torch.tensor(0.0, device=device)

                l_val = F.mse_loss(value.float(), ep_return)
                loss = l_slot + 1.2 * l_grid + 0.5 * l_val

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            bs = len(a_slot)
            tr_loss += float(loss.item()) * bs
            tr_n += bs

        sched.step()
        val_m = evaluate(model, val_loader, device, grid_sigma=args.grid_sigma)
        dt = time.monotonic() - t0
        # Composite validation score: prioritize accurate non-NoOp slot selection + accurate spatial targeting
        score = 0.45 * val_m["act_acc"] + 0.35 * val_m["grid_near3"] + 0.20 * val_m["slot_acc"] - 0.15 * val_m["loss"]
        row = {"epoch": ep, "train_loss": round(tr_loss / max(1, tr_n), 4), **{k: round(v, 4) for k, v in val_m.items()}}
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
                    "train_episodes": len(train_ds.episodes),
                },
                args.out,
            )
            marker = " *BEST*"
        if ep == 1 or ep % 5 == 0 or ep == args.epochs or marker:
            print(
                f"Ep {ep:03d}/{args.epochs} ({dt:.1f}s) | tr_loss={row['train_loss']:.4f} | "
                f"val_loss={val_m['loss']:.4f} slot={val_m['slot_acc']:.3f} act={val_m['act_acc']:.3f} "
                f"grid@3t={val_m['grid_near3']:.3f} val_mae={val_m['val_mae']:.3f}{marker}",
                flush=True,
            )

    hist_path = args.out.with_suffix(".metrics.json")
    hist_path.write_text(json.dumps({"best_score": best_score, "history": history}, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE2] Saved best policy -> {args.out} (metrics -> {hist_path})", flush=True)


if __name__ == "__main__":
    main()
