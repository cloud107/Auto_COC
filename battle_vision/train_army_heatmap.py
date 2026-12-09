"""Train Siamese-Diff FPN main_army spatial heatmap net with crop regularization & FrozenBN."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .army_heatmap_net import (
    HUD_BOTTOM_Y_FRAC,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_H,
    INPUT_W,
    OUT_H,
    OUT_W,
    SiameseArmyHeatmapNet,
    heatmap_centroid_and_mass,
    heatmap_to_polygons,
)
from .data_utils import DEFAULT_VAL_BATTLES, BattleFrameSample, load_battle_dataset, rasterize_army_mask, split_by_battle

CROP_SIZE = 384  # divisible by 16; breaks global village memorization during training


def _seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PairedArmyHeatmapDataset(Dataset):
    """Loads (cur_rgb, pre_rgb, army_mask) pairs with crop-based paired augmentations."""

    def __init__(self, samples: List[BattleFrameSample], augment: bool = False, crop_size: int = CROP_SIZE, repeats: int = 1):
        self.samples = samples
        self.augment = augment
        self.crop_size = crop_size
        self.repeats = max(1, int(repeats))
        self.cache: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        hud_px = int(round(INPUT_H * HUD_BOTTOM_Y_FRAC))
        for s in samples:
            cur = cv2.imread(str(s.image_path))
            pre = cv2.imread(str(s.pre_path))
            cur = cv2.cvtColor(cv2.resize(cur, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            pre = cv2.cvtColor(cv2.resize(pre, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            mask = rasterize_army_mask(s.army_polys, INPUT_W, INPUT_H, s.width, s.height)
            mask[hud_px:, :] = 0.0
            self.cache.append((cur, pre, mask))

        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)

    def __len__(self) -> int:
        return len(self.samples) * self.repeats

    def _augment_pair(
        self, cur: np.ndarray, pre: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        hud_px = int(round(INPUT_H * HUD_BOTTOM_Y_FRAC))
        valid_full = np.ones((INPUT_H, INPUT_W), dtype=np.float32)
        valid_full[hud_px:, :] = 0.0

        # 1. Synchronized horizontal flip
        if random.random() < 0.5:
            cur = np.ascontiguousarray(cur[:, ::-1])
            pre = np.ascontiguousarray(pre[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])
            valid_full = np.ascontiguousarray(valid_full[:, ::-1])

        # 2. Synchronized scale jitter (0.82..1.18) around center
        if random.random() < 0.75:
            scale = random.uniform(0.82, 1.18)
            cx, cy = INPUT_W * 0.5, INPUT_H * 0.5
            M = np.array([[scale, 0.0, (1.0 - scale) * cx], [0.0, scale, (1.0 - scale) * cy]], dtype=np.float32)
            cur = cv2.warpAffine(cur, M, (INPUT_W, INPUT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            pre = cv2.warpAffine(pre, M, (INPUT_W, INPUT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            mask = cv2.warpAffine(mask, M, (INPUT_W, INPUT_H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            valid_full = cv2.warpAffine(valid_full, M, (INPUT_W, INPUT_H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        # 3. Random CROP (384x384) to break global village layout memorization!
        cs = self.crop_size
        pos_ys, pos_xs = np.where(mask > 0.5)
        if len(pos_ys) > 0 and random.random() < 0.70:
            # Focus near a random positive army pixel with generous random offset
            k = random.randrange(len(pos_ys))
            cy_c = int(pos_ys[k]) + random.randint(-cs // 3, cs // 3)
            cx_c = int(pos_xs[k]) + random.randint(-cs // 3, cs // 3)
            x0 = int(np.clip(cx_c - cs // 2, 0, INPUT_W - cs))
            y0 = int(np.clip(cy_c - cs // 2, 0, max(0, hud_px - cs + 32)))
            y0 = int(np.clip(y0, 0, INPUT_H - cs))
        else:
            x0 = random.randint(0, INPUT_W - cs)
            y0 = random.randint(0, INPUT_H - cs)

        cur = cur[y0 : y0 + cs, x0 : x0 + cs]
        pre = pre[y0 : y0 + cs, x0 : x0 + cs]
        mask = mask[y0 : y0 + cs, x0 : x0 + cs]
        valid_full = valid_full[y0 : y0 + cs, x0 : x0 + cs]

        # 4. Slight pre-image alignment jitter (+-2 px)
        if random.random() < 0.40:
            dx = random.uniform(-2.0, 2.0)
            dy = random.uniform(-2.0, 2.0)
            Mp = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            pre = cv2.warpAffine(pre, Mp, (cs, cs), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        cur_f = cur.astype(np.float32) / 255.0
        pre_f = pre.astype(np.float32) / 255.0

        # 5. Synchronized brightness/contrast + RGB temperature shift (simulates LAVA <-> GREEN tone)
        if random.random() < 0.75:
            gain = np.array(
                [random.uniform(0.86, 1.14), random.uniform(0.88, 1.12), random.uniform(0.86, 1.14)],
                dtype=np.float32,
            ).reshape(1, 1, 3)
            bias = random.uniform(-0.05, 0.05)
            cur_f = np.clip(cur_f * gain + bias, 0.0, 1.0)
            pre_f = np.clip(pre_f * gain + bias, 0.0, 1.0)

        if random.random() < 0.45:
            cur_f = np.clip(cur_f * random.uniform(0.95, 1.05) + random.uniform(-0.025, 0.025), 0.0, 1.0)

        return cur_f, pre_f, mask, valid_full

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        cur, pre, mask = self.cache[idx % len(self.samples)]
        if self.augment:
            cur_f, pre_f, mask_f, valid_f = self._augment_pair(cur.copy(), pre.copy(), mask.copy())
            oh, ow = self.crop_size // 4, self.crop_size // 4
        else:
            cur_f = cur.astype(np.float32) / 255.0
            pre_f = pre.astype(np.float32) / 255.0
            mask_f = mask.copy()
            valid_f = np.ones((INPUT_H, INPUT_W), dtype=np.float32)
            valid_f[int(round(INPUT_H * HUD_BOTTOM_Y_FRAC)) :, :] = 0.0
            oh, ow = OUT_H, OUT_W

        diff_mag = np.abs(cur_f - pre_f).mean(axis=2)
        diff_small = cv2.resize(diff_mag, (ow, oh), interpolation=cv2.INTER_AREA)
        mask_small = (cv2.resize(mask_f, (ow, oh), interpolation=cv2.INTER_AREA) >= 0.35).astype(np.float32)
        valid_small = (cv2.resize(valid_f, (ow, oh), interpolation=cv2.INTER_NEAREST) >= 0.5).astype(np.float32)
        mask_small *= valid_small

        cur_n = (cur_f - self.mean) / self.std
        pre_n = (pre_f - self.mean) / self.std

        return {
            "cur": torch.from_numpy(cur_n.transpose(2, 0, 1)),
            "pre": torch.from_numpy(pre_n.transpose(2, 0, 1)),
            "mask": torch.from_numpy(mask_small[None, :, :]),
            "diff": torch.from_numpy(diff_small[None, :, :]),
            "valid": torch.from_numpy(valid_small[None, :, :]),
        }


def compute_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    diff: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    hard_neg = (diff > 0.08).float() * (1.0 - target)
    weights = (1.0 + 2.5 * hard_neg + 5.0 * target) * valid
    bce_map = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    wbce = (bce_map * weights).sum() / weights.sum().clamp_min(1.0)

    # Batch-level Tversky (slightly favors recall so small-data masks don't collapse)
    probs = torch.sigmoid(logits) * valid
    tgt = target * valid
    tp = (probs * tgt).sum()
    fp = (probs * (1.0 - tgt)).sum()
    fn = ((1.0 - probs) * tgt).sum()
    tversky = 1.0 - (tp + 1.0) / (tp + 0.42 * fp + 0.58 * fn + 1.0)
    return 0.50 * wbce + 0.50 * tversky


@torch.no_grad()
def evaluate_heatmap(
    model: SiameseArmyHeatmapNet,
    val_samples: List[BattleFrameSample],
    device: str = "cuda",
    thresh: float = 0.45,
    vis_out: Path | None = None,
) -> Dict:
    model.eval()
    ds = PairedArmyHeatmapDataset(val_samples, augment=False)

    tot_inter = 0.0
    tot_union = 0.0
    tot_p = 0.0
    tot_t = 0.0
    pos_centroid_errs_px: List[float] = []
    pos_hits = 0
    pos_total = 0
    neg_max_probs: List[float] = []
    neg_act_fracs: List[float] = []
    latencies_ms: List[float] = []
    vis_tiles: List[np.ndarray] = []

    hud_row = int(round(OUT_H * HUD_BOTTOM_Y_FRAC))

    if len(ds) > 0:
        b0 = ds[0]
        c0 = b0["cur"].unsqueeze(0).to(device)
        p0 = b0["pre"].unsqueeze(0).to(device)
        for _ in range(3):
            with torch.amp.autocast(device_type="cuda", enabled=str(device).startswith("cuda")):
                model(c0, p0)

    for idx, s in enumerate(val_samples):
        item = ds[idx]
        cur_t = item["cur"].unsqueeze(0).to(device)
        pre_t = item["pre"].unsqueeze(0).to(device)
        gt_mask = item["mask"][0].numpy()

        t0 = time.perf_counter()
        with torch.amp.autocast(device_type="cuda", enabled=str(device).startswith("cuda")):
            logits = model(cur_t, pre_t)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        prob = torch.sigmoid(logits)[0, 0].float().cpu().numpy()
        prob[hud_row:, :] = 0.0
        pred_bin = (prob >= thresh).astype(np.float32)

        inter = float((pred_bin * gt_mask).sum())
        union = float(((pred_bin + gt_mask) > 0.5).sum())
        tot_inter += inter
        tot_union += union
        tot_p += float(pred_bin.sum())
        tot_t += float(gt_mask.sum())

        pred_c, act_frac, max_p = heatmap_centroid_and_mass(prob, thresh=thresh, orig_w=s.width, orig_h=s.height)
        gt_c, _, _ = heatmap_centroid_and_mass(gt_mask, thresh=0.5, orig_w=s.width, orig_h=s.height)

        if gt_c is not None:
            pos_total += 1
            if pred_c is not None:
                pos_hits += 1
                err = float(np.hypot(pred_c[0] - gt_c[0], pred_c[1] - gt_c[1]))
                pos_centroid_errs_px.append(err)
        else:
            neg_max_probs.append(max_p)
            neg_act_fracs.append(act_frac)

        if vis_out is not None:
            im = cv2.imread(str(s.image_path))
            prob_full = cv2.resize(prob, (s.width, s.height), interpolation=cv2.INTER_LINEAR)
            hm_u8 = np.clip(prob_full * 255.0, 0, 255).astype(np.uint8)
            hm_col = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
            alpha = np.clip((prob_full - 0.20) / 0.65, 0.0, 0.60)[:, :, None]
            canvas = (im.astype(np.float32) * (1.0 - alpha) + hm_col.astype(np.float32) * alpha).astype(np.uint8)
            for poly in s.army_polys:
                cv2.polylines(canvas, [np.round(poly).astype(np.int32)], True, (255, 255, 255), 3)
            for ppoly in heatmap_to_polygons(prob, thresh=thresh, orig_w=s.width, orig_h=s.height):
                cv2.polylines(canvas, [np.round(ppoly).astype(np.int32)], True, (0, 255, 255), 2)
            if gt_c is not None:
                cv2.circle(canvas, (int(gt_c[0]), int(gt_c[1])), 9, (255, 255, 255), 3)
            if pred_c is not None:
                cv2.drawMarker(canvas, (int(pred_c[0]), int(pred_c[1])), (0, 0, 255), cv2.MARKER_CROSS, 24, 3)

            tile = cv2.resize(canvas, (480, 384))
            tag = f"{s.stem} pmax={max_p:.2f}"
            cv2.rectangle(tile, (2, 2), (310, 30), (0, 0, 0), -1)
            cv2.putText(tile, tag, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
            vis_tiles.append(tile)

    if vis_out is not None and vis_tiles:
        cols = 4
        rows = (len(vis_tiles) + cols - 1) // cols
        while len(vis_tiles) < rows * cols:
            vis_tiles.append(np.zeros_like(vis_tiles[0]))
        grid = np.vstack([np.hstack(vis_tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
        vis_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(vis_out), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])

    dice = (2.0 * tot_inter) / max(1e-6, tot_p + tot_t)
    iou = tot_inter / max(1e-6, tot_union)
    return {
        "thresh": thresh,
        "val_dice": round(float(dice), 4),
        "val_iou": round(float(iou), 4),
        "pos_detected": f"{pos_hits}/{pos_total}",
        "pos_centroid_err_px_median": round(float(np.median(pos_centroid_errs_px)), 1) if pos_centroid_errs_px else None,
        "pos_centroid_err_px_mean": round(float(np.mean(pos_centroid_errs_px)), 1) if pos_centroid_errs_px else None,
        "pos_centroid_err_px_max": round(float(np.max(pos_centroid_errs_px)), 1) if pos_centroid_errs_px else None,
        "neg_frames": len(neg_max_probs),
        "neg_max_prob_max": round(float(np.max(neg_max_probs)), 4) if neg_max_probs else None,
        "neg_active_area_pct_max": round(float(np.max(neg_act_fracs)) * 100.0, 3) if neg_act_fracs else None,
        "latency_ms_median": round(float(np.median(latencies_ms)), 2) if latencies_ms else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=Path("datasets/battle-units-r1"))
    ap.add_argument("--out-weights", type=Path, default=Path("models/main-army-heatmap-r1.pt"))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--fpn-dim", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--val-battles", nargs="+", default=list(DEFAULT_VAL_BATTLES))
    args = ap.parse_args()

    _seed_everything(42)
    samples = load_battle_dataset(args.dataset, require_pre=True)
    train_s, val_s = split_by_battle(samples, args.val_battles)
    print(f"[army-heatmap] Loaded {len(samples)} paired frames -> train={len(train_s)}, val={len(val_s)}")

    train_ds = PairedArmyHeatmapDataset(train_s, augment=True, crop_size=CROP_SIZE, repeats=args.repeats)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=False, pin_memory=True)

    device = args.device if torch.cuda.is_available() else "cpu"
    model = SiameseArmyHeatmapNet(
        fpn_dim=args.fpn_dim,
        pretrained=True,
        dropout=0.20,
        use_layer4=False,
        freeze_bn=True,
    ).to(device)

    # Freeze stem + layer1 (preserve low-level ImageNet edges/colors); gently fine-tune layer2+layer3
    for mod in (model.stem, model.layer1):
        for p in mod.parameters():
            p.requires_grad_(False)

    enc_params = [p for p in list(model.layer2.parameters()) + list(model.layer3.parameters()) if p.requires_grad]
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids]

    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": 8.0e-5, "weight_decay": 1.0e-2},
            {"params": head_params, "lr": 6.0e-4, "weight_decay": 1.0e-3},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler(enabled=str(device).startswith("cuda"))

    best_score = -1.0
    best_state = None
    best_ep = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        n_b = 0
        for batch in train_loader:
            cur = batch["cur"].to(device, non_blocking=True)
            pre = batch["pre"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            diff = batch["diff"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=str(device).startswith("cuda")):
                logits = model(cur, pre)
                loss = compute_loss(logits, mask, diff, valid)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            ep_loss += float(loss.item())
            n_b += 1
        sched.step()

        if ep % 4 == 0 or ep == args.epochs:
            ev = evaluate_heatmap(model, val_s, device=device, thresh=0.45, vis_out=None)
            neg_pen = 0.15 * float(ev["neg_max_prob_max"] or 0.0)
            score = float(ev["val_dice"]) - neg_pen
            if score > best_score:
                best_score = score
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep % 12 == 0 or ep == args.epochs:
                print(
                    f"  ep {ep:3d}/{args.epochs} loss={ep_loss/max(1,n_b):.4f} "
                    f"val_dice={ev['val_dice']:.4f} val_iou={ev['val_iou']:.4f} "
                    f"hit={ev['pos_detected']} ctr_med={ev['pos_centroid_err_px_median']}px "
                    f"neg_pmax={ev['neg_max_prob_max']}"
                )

    assert best_state is not None
    model.load_state_dict(best_state)
    args.out_weights.parent.mkdir(parents=True, exist_ok=True)
    save_dir = Path("runs/battle_vision/army_heatmap_r1")
    save_dir.mkdir(parents=True, exist_ok=True)

    sweep = {}
    best_th_eval = None
    for th in (0.35, 0.45, 0.55):
        vis_p = save_dir / "val_army_preds.jpg" if th == 0.45 else None
        ev = evaluate_heatmap(model, val_s, device=device, thresh=th, vis_out=vis_p)
        sweep[f"th_{th:.2f}"] = ev
        if th == 0.45:
            best_th_eval = ev

    ckpt = {
        "model_state": best_state,
        "best_epoch": best_ep,
        "config": {
            "arch": "SiameseArmyHeatmapNet-ResNet18S3-FrozenBN-FPN",
            "fpn_dim": args.fpn_dim,
            "use_layer4": False,
            "freeze_bn": True,
            "input_w": INPUT_W,
            "input_h": INPUT_H,
            "out_w": OUT_W,
            "out_h": OUT_H,
            "hud_bottom_y_frac": HUD_BOTTOM_Y_FRAC,
            "default_thresh": 0.45,
        },
        "val_battles": list(args.val_battles),
        "val_metrics": best_th_eval,
    }
    torch.save(ckpt, str(args.out_weights))
    out_json = args.out_weights.with_suffix(".metrics.json")
    report = {
        "best_epoch": best_ep,
        "train_frames": len(train_s),
        "val_frames": len(val_s),
        "val_battles": list(args.val_battles),
        "eval_th045": best_th_eval,
        "thresh_sweep": sweep,
    }
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[army-heatmap] Saved best weights (ep {best_ep}) -> {args.out_weights}")
    print("[army-heatmap] REPORT:\n" + json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
