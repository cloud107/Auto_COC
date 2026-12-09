"""Run combined Round-1 perception on unseen val frames + real Dev4 L01/L06 blind-test battles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from dragon_ice_block import BattleCamera
from .data_utils import DEFAULT_VAL_BATTLES, load_battle_datasets, split_by_battle
from .perception import BattleUnitPerception, draw_perception_overlay


def render_unseen_val_combined(
    perc: BattleUnitPerception,
    dataset_roots: List[Path],
    val_battles: List[str],
    out_path: Path,
) -> None:
    samples = load_battle_datasets(dataset_roots, require_pre=True)
    _, val_s = split_by_battle(samples, val_battles)
    tiles: List[np.ndarray] = []
    for s in val_s:
        im = cv2.imread(str(s.image_path))
        pre = cv2.imread(str(s.pre_path))
        res = perc.predict(im, pre)
        vis = draw_perception_overlay(im, res, army_thresh=perc.army_thresh, title=f"{s.stem} pmax={res.army_max_prob:.2f}")
        # Draw GT main_army polygons in thin white dashed/solid outline for visual comparison
        for poly in s.army_polys:
            cv2.polylines(vis, [np.round(poly).astype(np.int32)], True, (255, 255, 255), 2)
        tiles.append(cv2.resize(vis, (480, 384)))
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    while len(tiles) < rows * cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"Saved combined unseen-val grid -> {out_path}")


def sample_battle_video_frames(
    run_dir: Path,
    times_sec: List[float],
    tag_prefix: str,
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    pre_path = run_dir / "pre.png"
    vid_path = run_dir / "battle_annotated.mp4"
    if not pre_path.exists() or not vid_path.exists():
        print(f"Skipping {run_dir}: missing pre.png or battle_annotated.mp4")
        return []
    pre_raw = cv2.imread(str(pre_path))
    pre_bgr = cv2.resize(pre_raw, (1200, 960), interpolation=cv2.INTER_AREA)
    cam = BattleCamera(pre_bgr)

    cap = cv2.VideoCapture(str(vid_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for t in times_sec:
        fidx = min(max(0, int(round(t * fps))), max(0, total - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        fr = cv2.resize(fr, (1200, 960), interpolation=cv2.INTER_AREA)
        # Mask top black status banner (y=0..104) with pre_bgr so battle_annotated banner doesn't distract
        tf, _ = cam.align(fr)
        if tf is not None:
            pre_al = cv2.warpAffine(pre_bgr, tf, (1200, 960), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            pre_al = pre_bgr.copy()
        out.append((f"{tag_prefix}_t{int(round(t)):02d}s", fr, pre_al))
    cap.release()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hero-weights", type=Path, default=Path("models/battle-hero4-yolo26s-r1.pt"))
    ap.add_argument("--army-weights", type=Path, default=Path("models/main-army-heatmap-r1.pt"))
    ap.add_argument("--datasets", type=Path, nargs="+", default=[Path("datasets/battle-units-r1")])
    ap.add_argument("--val-battles", nargs="+", default=list(DEFAULT_VAL_BATTLES))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/battle_vision/eval_r1"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    perc = BattleUnitPerception(
        hero_weights=args.hero_weights,
        army_weights=args.army_weights,
        device=args.device,
        hero_conf=0.28,
        army_thresh=0.45,
    )

    render_unseen_val_combined(perc, args.datasets, list(args.val_battles), args.out_dir / "unseen_val_combined.jpg")

    # Test on real unseen Dev4 L01 & L06 blind-test runs (the exact Ice#1 & Heal#1 failure battles!)
    dev4_root = Path("runs/val-dev4-v3b-rl18c-icefix2-16")
    l01_dir = dev4_root / "layout-01-r01"
    l06_dir = dev4_root / "layout-06-r01"

    # Read actual event timestamps from run.json if present
    def _event_times(rdir: Path, fallback: List[float]) -> List[float]:
        rj = rdir / "run.json"
        if not rj.exists():
            return fallback
        data = json.loads(rj.read_text(encoding="utf-8"))
        # Find ice_block & heal times from actions/events if stored
        ts = list(fallback)
        for ev in data.get("events", []):
            et = ev.get("t") or ev.get("elapsed")
            nm = str(ev.get("action") or ev.get("kind") or ev.get("name") or "")
            if et is not None and any(k in nm.lower() for k in ("ice", "heal", "rage", "main_wave")):
                ts.append(float(et))
        # Deduplicate close times and pick 4 spread moments
        return fallback

    pairs = []
    pairs.extend(sample_battle_video_frames(l01_dir, [9.0, 16.0, 44.0, 58.0], "Dev4_L01"))
    pairs.extend(sample_battle_video_frames(l06_dir, [10.0, 18.0, 42.0, 50.0], "Dev4_L06"))

    # Also test 4 zero-shot LAVA War Base frames (unseen CLOUD2 scenery) if present
    lava_root = Path("runs/val-cloud2-v3b-rl17d-fix")
    if lava_root.is_dir():
        for lsub in sorted(lava_root.iterdir()):
            if lsub.is_dir() and (lsub / "battle_annotated.mp4").exists():
                pairs.extend(sample_battle_video_frames(lsub, [14.0, 48.0], f"LAVA_{lsub.name[:9]}"))
                if len(pairs) >= 12:
                    break

    if pairs:
        tiles = []
        stats = []
        for tag, fr, pre_al in pairs:
            res = perc.predict(fr, pre_al)
            vis = draw_perception_overlay(
                fr,
                res,
                army_thresh=0.45,
                title=f"{tag} H={len(res.heroes)} pmax={res.army_max_prob:.2f}",
            )
            tiles.append(cv2.resize(vis, (480, 384)))
            stats.append({
                "tag": tag,
                "heroes": {k: {"xy": [round(v.xy[0], 1), round(v.xy[1], 1)], "conf": round(v.conf, 3)} for k, v in res.heroes.items()},
                "army_max_prob": round(res.army_max_prob, 3),
                "army_centroid_px": [round(res.army_centroid_px[0], 1), round(res.army_centroid_px[1], 1)] if res.army_centroid_px else None,
            })
        cols = 4
        rows = (len(tiles) + cols - 1) // cols
        while len(tiles) < rows * cols:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
        out_ood = args.out_dir / "ood_dev4_l01_l06_lava.jpg"
        cv2.imwrite(str(out_ood), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (args.out_dir / "ood_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved OOD Dev4+LAVA visual test -> {out_ood}")
        print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
