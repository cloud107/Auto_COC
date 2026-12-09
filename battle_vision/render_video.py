"""Render full-battle perception video (4 friendly heroes + main_army heatmap) on any recorded battle."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from dragon_ice_block import BattleCamera
from .perception import BattleUnitPerception, draw_perception_overlay


def render_battle_video(
    video_path: Path,
    pre_path: Optional[Path],
    out_path: Path,
    hero_weights: Path,
    army_weights: Path,
    device: str = "cuda",
    out_fps: float = 10.0,
    max_sec: float = 130.0,
    out_size: tuple[int, int] = (960, 768),
    hero_conf: float = 0.28,
    army_thresh: float = 0.45,
) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # Load or derive pre.png from frame 0
    if pre_path is not None and pre_path.exists():
        pre_raw = cv2.imread(str(pre_path))
        pre_bgr = cv2.resize(pre_raw, (1200, 960), interpolation=cv2.INTER_AREA)
    else:
        ok, f0 = cap.read()
        if not ok or f0 is None:
            raise RuntimeError("Empty video")
        pre_bgr = cv2.resize(f0, (1200, 960), interpolation=cv2.INTER_AREA)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    cam = BattleCamera(pre_bgr)
    perc = BattleUnitPerception(
        hero_weights=hero_weights,
        army_weights=army_weights,
        device=device,
        hero_conf=hero_conf,
        army_thresh=army_thresh,
    )

    step = max(1, int(round(src_fps / max(1.0, out_fps))))
    eff_fps = src_fps / float(step)
    max_src_frame = min(total_frames, int(round(max_sec * src_fps))) if total_frames > 0 else int(round(max_sec * src_fps))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, eff_fps, out_size)

    rendered = 0
    army_active_frames = 0
    hero_counts = {"dragon_duke": 0, "archer_queen": 0, "grand_warden": 0, "royal_champion": 0}
    last_tf = None
    t_start = time.perf_counter()

    idx = 0
    while idx < max_src_frame:
        ok, raw = cap.read()
        if not ok or raw is None:
            break
        if idx % step != 0:
            idx += 1
            continue
        t_sec = idx / float(src_fps)
        fr = cv2.resize(raw, (1200, 960), interpolation=cv2.INTER_AREA)

        # Align every 3rd rendered frame (camera rarely moves mid-battle) for speed & stability
        if rendered % 3 == 0 or last_tf is None:
            tf, _ = cam.align(fr)
            if tf is not None:
                last_tf = tf
        if last_tf is not None:
            pre_al = cv2.warpAffine(pre_bgr, last_tf, (1200, 960), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            pre_al = pre_bgr

        res = perc.predict(fr, pre_al)
        if res.army_centroid_px is not None:
            army_active_frames += 1
        for hnm in res.heroes:
            if hnm in hero_counts:
                hero_counts[hnm] += 1

        title = f"t={t_sec:5.1f}s | army pmax={res.army_max_prob:.2f} area={res.army_active_frac*100:.2f}% | H={len(res.heroes)}"
        vis = draw_perception_overlay(fr, res, army_thresh=army_thresh, title=title)
        writer.write(cv2.resize(vis, out_size, interpolation=cv2.INTER_AREA))
        rendered += 1
        idx += 1

    cap.release()
    writer.release()
    elapsed = time.perf_counter() - t_start
    stats = {
        "video": str(video_path),
        "out": str(out_path),
        "rendered_frames": rendered,
        "eff_fps": round(eff_fps, 2),
        "elapsed_sec": round(elapsed, 2),
        "ms_per_frame_total": round(1000.0 * elapsed / max(1, rendered), 2),
        "army_active_frames": army_active_frames,
        "hero_detected_frames": hero_counts,
    }
    print(stats)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--pre", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hero-weights", type=Path, default=Path("models/battle-hero4-yolo26s-r1.pt"))
    ap.add_argument("--army-weights", type=Path, default=Path("models/main-army-heatmap-r1.pt"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max-sec", type=float, default=130.0)
    ap.add_argument("--hero-conf", type=float, default=0.28)
    ap.add_argument("--army-thresh", type=float, default=0.45)
    args = ap.parse_args()

    render_battle_video(
        video_path=args.video,
        pre_path=args.pre,
        out_path=args.out,
        hero_weights=args.hero_weights,
        army_weights=args.army_weights,
        device=args.device,
        out_fps=args.fps,
        max_sec=args.max_sec,
        hero_conf=args.hero_conf,
        army_thresh=args.army_thresh,
    )


if __name__ == "__main__":
    main()
