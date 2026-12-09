"""Build Round-2 auto-prelabeled X-AnyLabeling kit (~80 clean War Base LAVA + ~32 Green hard frames).

Uses Round-1 models (battle-hero4-yolo26s-r1.pt + main-army-heatmap-r1.pt) to pre-draw
both friendly hero rectangles and main_army polygons in native X-AnyLabeling JSON format.
Strictly excludes held-out unseen val battles (hA04, hB03, hB07, liveG04) from extraction.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from dragon_ice_block import BattleCamera
from .army_heatmap_net import heatmap_to_polygons
from .data_utils import HERO_CLASSES
from .perception import BattleUnitPerception

CLASSES_LIST = list(HERO_CLASSES) + ["main_army"]

# Held-out validation battles from Round 1 — keep 100% unseen for honest r1 vs r2 comparison
EXCLUDED_HUMAN_A = {"human_04"}             # hA04
EXCLUDED_HUMAN_B = {"human_03", "human_07"} # hB03, hB07


def _is_lava_pre(pre_bgr: np.ndarray) -> bool:
    patch = pre_bgr[120:220, 40:140]
    b, g, r = patch.mean(axis=(0, 1))
    return bool(r > g + 8.0)


def _sample_video_frames(
    video_path: Path,
    pre_bgr: np.ndarray,
    times_sec: List[Tuple[str, float, bool]],  # (tag_suffix, t_sec, is_stage1)
) -> List[Tuple[str, np.ndarray, np.ndarray, bool]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = total / max(1.0, fps)
    cam = BattleCamera(pre_bgr)

    out: List[Tuple[str, np.ndarray, np.ndarray, bool]] = []
    for suf, t_sec, is_s1 in times_sec:
        if t_sec >= dur - 2.0:
            continue
        fidx = min(max(0, int(round(t_sec * fps))), max(0, total - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        fr = cv2.resize(fr, (1200, 960), interpolation=cv2.INTER_AREA)
        tf, _ = cam.align(fr)
        if tf is not None:
            pre_al = cv2.warpAffine(pre_bgr, tf, (1200, 960), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            pre_al = pre_bgr.copy()
        out.append((suf, fr, pre_al, is_s1))
    cap.release()
    return out


def _make_xany_json(
    img_filename: str,
    heroes: Dict,
    army_polys: List[np.ndarray],
    w: int = 1200,
    h: int = 960,
) -> Dict:
    shapes = []
    for name, det in heroes.items():
        x1, y1, x2, y2 = det.bbox
        shapes.append(
            {
                "label": name,
                "score": round(float(det.conf), 3),
                "points": [
                    [round(x1, 2), round(y1, 2)],
                    [round(x2, 2), round(y1, 2)],
                    [round(x2, 2), round(y2, 2)],
                    [round(x1, 2), round(y2, 2)],
                ],
                "group_id": None,
                "description": "",
                "difficult": False,
                "shape_type": "rectangle",
                "flags": {},
                "attributes": {},
            }
        )
    for poly in army_polys:
        pts = [[round(float(x), 2), round(float(y), 2)] for x, y in poly]
        if len(pts) >= 3:
            shapes.append(
                {
                    "label": "main_army",
                    "score": None,
                    "points": pts,
                    "group_id": None,
                    "description": "",
                    "difficult": False,
                    "shape_type": "polygon",
                    "flags": {},
                    "attributes": {},
                }
            )
    return {
        "version": "2.4.4",
        "flags": {},
        "shapes": shapes,
        "imagePath": img_filename,
        "imageData": None,
        "imageHeight": h,
        "imageWidth": w,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lava-run-root", type=Path, default=Path("runs/vision-lava-raw-r2"))
    ap.add_argument("--out-dir", type=Path, default=Path("datasets/battle-units-r2"))
    ap.add_argument("--hero-weights", type=Path, default=Path("models/battle-hero4-yolo26s-r1.pt"))
    ap.add_argument("--army-weights", type=Path, default=Path("models/main-army-heatmap-r1.pt"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--include-green", action="store_true", default=True)
    ap.add_argument("--no-green", dest="include_green", action="store_false")
    args = ap.parse_args()

    out_dir = args.out_dir
    img_dir = out_dir / "images"
    pre_dir = out_dir / "pre_aligned"
    img_dir.mkdir(parents=True, exist_ok=True)
    pre_dir.mkdir(parents=True, exist_ok=True)

    cls_text = "\n".join(CLASSES_LIST) + "\n"
    (out_dir / "classes.txt").write_text(cls_text, encoding="utf-8")
    (img_dir / "classes.txt").write_text(cls_text, encoding="utf-8")

    perc = BattleUnitPerception(
        hero_weights=args.hero_weights,
        army_weights=args.army_weights,
        device=args.device,
        hero_conf=0.25,
        army_thresh=0.42,
    )

    extracted: List[Tuple[str, np.ndarray, np.ndarray, bool]] = []

    # 1. Extract clean War Base (LAVA) frames from battle_raw.mp4 (and fallback clean_frames/ if needed)
    if args.lava_run_root.is_dir():
        lava_idx = 0
        for ep_dir in sorted(args.lava_run_root.iterdir()):
            if not ep_dir.is_dir():
                continue
            pre_p = ep_dir / "pre.png"
            raw_v = ep_dir / "battle_raw.mp4"
            if not pre_p.exists() or not raw_v.exists():
                continue
            pre_bgr = cv2.resize(cv2.imread(str(pre_p)), (1200, 960), interpolation=cv2.INTER_AREA)
            if not _is_lava_pre(pre_bgr):
                print(f"[skip non-lava] {ep_dir.name}")
                continue
            lava_idx += 1
            # Read battle_raw.mp4 frame count; note Stage 1 has ~1 frame per write_banner_frame call,
            # followed by Stage 2 at ~10 fps. Sample cleanly by fraction & seconds!
            cap = cv2.VideoCapture(str(raw_v))
            fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            dur = total / max(1.0, fps)
            cap.release()
            if total < 120:
                print(f"[skip short video] {ep_dir.name} frames={total}")
                continue

            # Determine Stage 1 -> Stage 2 split from run.json if present, else estimate
            s2_start_t = None
            rj_p = ep_dir / "run.json"
            if rj_p.exists():
                try:
                    rj = json.loads(rj_p.read_text(encoding="utf-8"))
                    # Count clean frames in Stage 1: fallback to ~28% of video duration if not exact
                    # Actually check clean_frames/ if saved!
                except Exception:
                    pass

            # Even cleaner: pick 2 early Stage 1 frames from battle_raw.mp4 (first ~15% of video,
            # verify bottom HUD still shows Miners/Hogs unused or simply check time!) + 8 Stage 2 frames
            # from clean_frames/ (every 1.5s during Stage 2, guaranteed 100% Stage 2!) OR battle_raw.mp4!
            clean_dir = ep_dir / "clean_frames"
            cam = BattleCamera(pre_bgr)

            # 2 Stage 1 frames from battle_raw.mp4 (frames at ~6% and ~14% of video -> guaranteed Stage 1 funnel!)
            cap = cv2.VideoCapture(str(raw_v))
            s1_picks = [("s1a", int(total * 0.05)), ("s1b", int(total * 0.13))]
            for suf, fidx in s1_picks:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(1, min(total - 1, fidx)))
                ok, fr = cap.read()
                if not ok or fr is None:
                    continue
                fr = cv2.resize(fr, (1200, 960), interpolation=cv2.INTER_AREA)
                tf, _ = cam.align(fr)
                pre_al = cv2.warpAffine(pre_bgr, tf, (1200, 960), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) if tf is not None else pre_bgr.copy()
                extracted.append((f"lavaR2_{lava_idx:02d}_{suf}", fr, pre_al, True))

            # 8 Stage 2 frames: prefer clean_frames/*.jpg (guaranteed Stage 2, evenly spaced!)
            cf_list = sorted(clean_dir.glob("*.jpg")) + sorted(clean_dir.glob("*.png")) if clean_dir.is_dir() else []
            if len(cf_list) >= 6:
                # Pick 8 evenly spaced frames spanning 5%..82% of Stage 2 (before total cleanup)
                n_cf = len(cf_list)
                idxs = np.linspace(max(0, int(n_cf * 0.04)), max(1, int(n_cf * 0.82)), num=min(8, n_cf), dtype=int)
                idxs = sorted(set(int(i) for i in idxs))
                for k, ci in enumerate(idxs):
                    fr = cv2.resize(cv2.imread(str(cf_list[ci])), (1200, 960), interpolation=cv2.INTER_AREA)
                    tf, _ = cam.align(fr)
                    pre_al = cv2.warpAffine(pre_bgr, tf, (1200, 960), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) if tf is not None else pre_bgr.copy()
                    extracted.append((f"lavaR2_{lava_idx:02d}_s2{chr(97 + k)}", fr, pre_al, False))
            else:
                # Fallback to battle_raw.mp4 30%..85%
                for k, frac in enumerate(np.linspace(0.30, 0.84, 8)):
                    fidx = int(total * float(frac))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(1, min(total - 1, fidx)))
                    ok, fr = cap.read()
                    if not ok or fr is None:
                        continue
                    fr = cv2.resize(fr, (1200, 960), interpolation=cv2.INTER_AREA)
                    tf, _ = cam.align(fr)
                    pre_al = cv2.warpAffine(pre_bgr, tf, (1200, 960), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) if tf is not None else pre_bgr.copy()
                    extracted.append((f"lavaR2_{lava_idx:02d}_s2{chr(97 + k)}", fr, pre_al, False))
            cap.release()
            print(f"[lava] Extracted from {ep_dir.name} (total_frames={total}, clean_frames={len(cf_list)})")

    # 2. Optional ~28 extra Green Stage 2 frames from non-val human replays (at DIFFERENT timestamps from r1!)
    if args.include_green:
        green_specs = [
            (Path("runs/human-3star-replays-accA"), "hA", EXCLUDED_HUMAN_A, [54.0, 74.0]),
            (Path("runs/human-3star-replays"), "hB", EXCLUDED_HUMAN_B, [56.0, 76.0]),
        ]
        for base_d, pref, excl, ts_list in green_specs:
            if not base_d.is_dir():
                continue
            for sub in sorted(base_d.iterdir()):
                if not sub.is_dir() or sub.name.startswith("_") or sub.name in excl:
                    continue
                vid = sub / "replay.mp4"
                pre_p = sub / "pre.png"
                if not vid.exists() or not pre_p.exists():
                    continue
                pre_bgr = cv2.resize(cv2.imread(str(pre_p)), (1200, 960), interpolation=cv2.INTER_AREA)
                num = sub.name.split("_")[-1]
                picks = [(f"s2r2_{int(t):03d}", t, False) for t in ts_list]
                for suf, fr, pre_al, is_s1 in _sample_video_frames(vid, pre_bgr, picks):
                    extracted.append((f"{pref}{num}_{suf}", fr, pre_al, is_s1))

    # 3. Save images, pre_aligned, and auto-prelabeled X-AnyLabeling JSONs
    hero_totals = {c: 0 for c in HERO_CLASSES}
    army_poly_total = 0
    preview_tiles = []

    for idx, (stem, fr, pre_al, is_s1) in enumerate(extracted):
        img_fn = f"{stem}.jpg"
        cv2.imwrite(str(img_dir / img_fn), fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(pre_dir / img_fn), pre_al, [cv2.IMWRITE_JPEG_QUALITY, 95])

        res = perc.predict(fr, pre_al)
        # On Stage 1 frames, suppress grand_warden/royal_champion & main_army auto-prelabels
        heroes = dict(res.heroes)
        if is_s1:
            heroes.pop("grand_warden", None)
            heroes.pop("royal_champion", None)
            polys: List[np.ndarray] = []
        else:
            polys = heatmap_to_polygons(res.army_prob, thresh=0.42, min_area_px=260.0, orig_w=1200, orig_h=960)

        for k in heroes:
            hero_totals[k] = hero_totals.get(k, 0) + 1
        army_poly_total += len(polys)

        jdata = _make_xany_json(img_fn, heroes, polys, 1200, 960)
        (img_dir / f"{stem}.json").write_text(json.dumps(jdata, indent=2, ensure_ascii=False), encoding="utf-8")

        if len(preview_tiles) < 12 and (idx % max(1, len(extracted) // 12) == 0):
            vis = fr.copy()
            for poly in polys:
                cv2.polylines(vis, [np.round(poly).astype(np.int32)], True, (0, 255, 255), 3)
            for hnm, det in heroes.items():
                x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (60, 255, 80), 3)
                cv2.putText(vis, f"{hnm[:5]} {det.conf:.2f}", (x1, max(22, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 255, 80), 2)
            tile = cv2.resize(vis, (480, 384))
            cv2.rectangle(tile, (2, 2), (280, 30), (0, 0, 0), -1)
            cv2.putText(tile, f"{stem} H={len(heroes)} A={len(polys)}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 255), 2)
            preview_tiles.append(tile)

    if preview_tiles:
        cols = 4
        rows = (len(preview_tiles) + cols - 1) // cols
        while len(preview_tiles) < rows * cols:
            preview_tiles.append(np.zeros_like(preview_tiles[0]))
        grid = np.vstack([np.hstack(preview_tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
        cv2.imwrite(str(out_dir / "preview_r2_prelabels.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # Pack zip for fast Mac transfer
    zip_path = out_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, f"{out_dir.name}/{p.relative_to(out_dir).as_posix()}")

    print(
        f"[build_round2_kit] DONE: {len(extracted)} frames -> {out_dir} "
        f"| heroes={hero_totals} army_polys={army_poly_total} | zip={zip_path.stat().st_size:,} bytes"
    )


if __name__ == "__main__":
    main()
