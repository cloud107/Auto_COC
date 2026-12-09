"""Export battle-grouped YOLO dataset and train 4-class friendly hero YOLO26s detector."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .data_utils import (
    DEFAULT_VAL_BATTLES,
    HERO_CLASSES,
    BattleFrameSample,
    is_lava_stem,
    load_battle_datasets,
    split_by_battle,
)

HERO_COLORS = {
    0: (255, 220, 0),    # dragon_duke: cyan-yellow
    1: (255, 60, 220),   # archer_queen: magenta
    2: (60, 255, 80),    # grand_warden: green
    3: (0, 165, 255),    # royal_champion: orange
}


def export_yolo_dataset(
    train_samples: List[BattleFrameSample],
    val_samples: List[BattleFrameSample],
    out_dir: Path,
) -> Path:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split_name, subset in (("train", train_samples), ("val", val_samples)):
        img_out = out_dir / "images" / split_name
        lbl_out = out_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for s in subset:
            dst_img = img_out / f"{s.stem}{s.image_path.suffix}"
            shutil.copy2(s.image_path, dst_img)
            lines: List[str] = []
            for cls_id, x1, y1, x2, y2 in s.heroes:
                cx = ((x1 + x2) * 0.5) / float(s.width)
                cy = ((y1 + y2) * 0.5) / float(s.height)
                bw = (x2 - x1) / float(s.width)
                bh = (y2 - y1) / float(s.height)
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            (lbl_out / f"{s.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    yaml_path = out_dir / "data.yaml"
    yaml_lines = [
        f"path: {out_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ] + [f"  {i}: {nm}" for i, nm in enumerate(HERO_CLASSES)]
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    return yaml_path


def evaluate_hero_detector(
    model_path: Path,
    val_samples: List[BattleFrameSample],
    imgsz: int = 960,
    conf_thresh: float = 0.25,
    device: str = "0",
    vis_out: Path | None = None,
) -> Dict:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    per_cls = {nm: {"tp": 0, "fp": 0, "fn": 0, "center_errs": []} for nm in HERO_CLASSES}
    latencies_ms: List[float] = []
    vis_tiles: List[np.ndarray] = []

    # Warmup
    if val_samples:
        warm = cv2.imread(str(val_samples[0].image_path))
        for _ in range(3):
            model.predict(warm, imgsz=imgsz, conf=conf_thresh, device=device, verbose=False)

    for s in val_samples:
        im = cv2.imread(str(s.image_path))
        t0 = time.perf_counter()
        res = model.predict(im, imgsz=imgsz, conf=conf_thresh, device=device, verbose=False)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # Keep top-1 detection per class (each friendly hero is unique on the battlefield)
        best_pred: Dict[int, Tuple[float, float, float, float, float]] = {}
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, cf, cl in zip(xyxy, confs, clss):
                x1, y1, x2, y2 = [float(v) for v in box]
                if ((y1 + y2) * 0.5) >= 0.875 * s.height:
                    continue  # ignore HUD portrait region
                if cl not in best_pred or float(cf) > best_pred[cl][4]:
                    best_pred[cl] = (x1, y1, x2, y2, float(cf))

        gt_by_cls: Dict[int, Tuple[float, float, float, float]] = {}
        for cl, x1, y1, x2, y2 in s.heroes:
            gt_by_cls[cl] = (x1, y1, x2, y2)

        for cl, nm in enumerate(HERO_CLASSES):
            gt = gt_by_cls.get(cl)
            pr = best_pred.get(cl)
            if gt is not None and pr is not None:
                gcx, gcy = (gt[0] + gt[2]) * 0.5, (gt[1] + gt[3]) * 0.5
                pcx, pcy = (pr[0] + pr[2]) * 0.5, (pr[1] + pr[3]) * 0.5
                err = float(np.hypot(pcx - gcx, pcy - gcy))
                if err <= 45.0:
                    per_cls[nm]["tp"] += 1
                    per_cls[nm]["center_errs"].append(err)
                else:
                    per_cls[nm]["fp"] += 1
                    per_cls[nm]["fn"] += 1
            elif gt is not None:
                per_cls[nm]["fn"] += 1
            elif pr is not None:
                per_cls[nm]["fp"] += 1

        if vis_out is not None:
            canvas = im.copy()
            for cl, (x1, y1, x2, y2) in gt_by_cls.items():
                cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), 2)
            for cl, (x1, y1, x2, y2, cf) in best_pred.items():
                col = HERO_COLORS[cl]
                cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), col, 3)
                cv2.putText(
                    canvas,
                    f"{HERO_CLASSES[cl][:4]} {cf:.2f}",
                    (int(x1), max(22, int(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    col,
                    2,
                )
            tile = cv2.resize(canvas, (480, 384))
            cv2.rectangle(tile, (2, 2), (250, 30), (0, 0, 0), -1)
            cv2.putText(tile, s.stem, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
            vis_tiles.append(tile)

    if vis_out is not None and vis_tiles:
        cols = 4
        rows = (len(vis_tiles) + cols - 1) // cols
        while len(vis_tiles) < rows * cols:
            vis_tiles.append(np.zeros_like(vis_tiles[0]))
        grid = np.vstack([np.hstack(vis_tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
        vis_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(vis_out), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])

    summary: Dict[str, Dict] = {}
    tot_tp = tot_fp = tot_fn = 0
    all_errs: List[float] = []
    for nm in HERO_CLASSES:
        d = per_cls[nm]
        tp, fp, fn = d["tp"], d["fp"], d["fn"]
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        all_errs.extend(d["center_errs"])
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-6, prec + rec)
        summary[nm] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "median_err_px": round(float(np.median(d["center_errs"])), 2) if d["center_errs"] else None,
        }
    ov_p = tot_tp / max(1, tot_tp + tot_fp)
    ov_r = tot_tp / max(1, tot_tp + tot_fn)
    ov_f1 = 2 * ov_p * ov_r / max(1e-6, ov_p + ov_r)
    return {
        "conf_thresh": conf_thresh,
        "overall": {
            "tp": tot_tp,
            "fp": tot_fp,
            "fn": tot_fn,
            "precision": round(ov_p, 4),
            "recall": round(ov_r, 4),
            "f1": round(ov_f1, 4),
            "median_err_px": round(float(np.median(all_errs)), 2) if all_errs else None,
            "p90_err_px": round(float(np.percentile(all_errs, 90)), 2) if all_errs else None,
            "latency_ms_median": round(float(np.median(latencies_ms)), 2) if latencies_ms else None,
        },
        "per_class": summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", type=Path, nargs="+", default=[Path("datasets/battle-units-r1")])
    ap.add_argument("--export-dir", type=Path, default=Path("datasets/battle-hero4-yolo-r1"))
    ap.add_argument("--init-weights", type=Path, default=Path("models/hero-guardian9-yolo26s-20261129.pt"))
    ap.add_argument("--out-weights", type=Path, default=Path("models/battle-hero4-yolo26s-r1.pt"))
    ap.add_argument("--run-name", default="hero4_r1")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--imgsz", type=int, default=832)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--val-battles", nargs="+", default=list(DEFAULT_VAL_BATTLES))
    args = ap.parse_args()

    samples = load_battle_datasets(args.datasets, require_pre=False)
    train_s, val_s = split_by_battle(samples, args.val_battles)
    n_tr_lava = sum(1 for s in train_s if is_lava_stem(s.stem))
    n_va_lava = sum(1 for s in val_s if is_lava_stem(s.stem))
    print(
        f"[hero-yolo] Loaded {len(samples)} labeled frames -> "
        f"train={len(train_s)} (green={len(train_s)-n_tr_lava}, lava={n_tr_lava}), "
        f"val={len(val_s)} (green={len(val_s)-n_va_lava}, lava={n_va_lava}) val_battles={args.val_battles}"
    )

    yaml_path = export_yolo_dataset(train_s, val_s, args.export_dir)

    from ultralytics import YOLO

    init_pt = str(args.init_weights) if args.init_weights.exists() else "yolo26s.pt"
    print(f"[hero-yolo] Initializing from {init_pt}")
    model = YOLO(init_pt)
    train_res = model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        patience=35,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs/battle_vision",
        name=args.run_name,
        exist_ok=True,
        workers=0,
        cache="ram",
        amp=True,
        optimizer="AdamW",
        lr0=0.0015,
        lrf=0.05,
        warmup_epochs=5.0,
        weight_decay=5e-4,
        cos_lr=True,
        # Preserve green vs purple HP bar hue!
        hsv_h=0.005,
        hsv_s=0.25,
        hsv_v=0.25,
        fliplr=0.5,
        flipud=0.0,
        degrees=0.0,
        translate=0.10,
        scale=0.35,
        mosaic=0.6,
        close_mosaic=20,
        mixup=0.0,
        copy_paste=0.0,
        seed=42,
        deterministic=True,
        plots=False,
    )

    best_pt = Path(train_res.save_dir) / "weights" / "best.pt"
    args.out_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, args.out_weights)
    print(f"[hero-yolo] Saved best weights -> {args.out_weights}")

    # Evaluate across confidence thresholds on unseen battles
    best_eval = None
    sweep = {}
    for cf in (0.20, 0.30, 0.40, 0.50):
        vis_p = Path(train_res.save_dir) / "val_hero_preds.jpg" if cf == 0.30 else None
        ev = evaluate_hero_detector(args.out_weights, val_s, imgsz=args.imgsz, conf_thresh=cf, device=args.device, vis_out=vis_p)
        sweep[f"conf_{cf:.2f}"] = ev["overall"]
        if cf == 0.30:
            best_eval = ev

    val_green = [s for s in val_s if not is_lava_stem(s.stem)]
    val_lava = [s for s in val_s if is_lava_stem(s.stem)]
    green_eval = evaluate_hero_detector(args.out_weights, val_green, imgsz=args.imgsz, conf_thresh=0.30, device=args.device) if val_green else None
    lava_eval = evaluate_hero_detector(args.out_weights, val_lava, imgsz=args.imgsz, conf_thresh=0.30, device=args.device) if val_lava else None

    # Official ultralytics val mAP50 / mAP50-95
    eval_model = YOLO(str(args.out_weights))
    val_metrics = eval_model.val(data=str(yaml_path), imgsz=args.imgsz, device=args.device, plots=False, verbose=False)
    out_json = args.out_weights.with_suffix(".metrics.json")
    report = {
        "train_frames": len(train_s),
        "val_frames": len(val_s),
        "val_battles": list(args.val_battles),
        "ultralytics_map50": round(float(val_metrics.box.map50), 4),
        "ultralytics_map50_95": round(float(val_metrics.box.map), 4),
        "ultralytics_per_class_ap50": {
            HERO_CLASSES[i]: round(float(val_metrics.box.ap50[i]), 4) for i in range(len(HERO_CLASSES))
        },
        "top1_unseen_eval_conf030": best_eval,
        "top1_green_val_conf030": green_eval,
        "top1_lava_val_conf030": lava_eval,
        "conf_sweep": sweep,
    }
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[hero-yolo] REPORT:\n" + json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
