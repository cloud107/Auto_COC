"""Unified real-time GPU battle perception wrapper (4 friendly heroes + main_army heatmap)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .army_heatmap_net import (
    HUD_BOTTOM_Y_FRAC,
    heatmap_centroid_and_mass,
    heatmap_to_polygons,
    load_army_heatmap_model,
    predict_army_heatmap,
)
from .data_utils import HERO_CLASSES


@dataclass
class HeroDetection:
    name: str
    xy: Tuple[float, float]                 # center (cx, cy) in frame pixels
    bbox: Tuple[float, float, float, float] # (x1, y1, x2, y2) in frame pixels
    conf: float


@dataclass
class BattlePerceptionResult:
    heroes: Dict[str, HeroDetection]
    army_prob: np.ndarray                   # (128, 160) float32 in [0, 1]
    army_centroid_px: Optional[Tuple[float, float]]
    army_active_frac: float
    army_max_prob: float


def heatmap_to_grid44(
    prob_map: np.ndarray,
    grid_proj,
    orig_w: int = 1200,
    orig_h: int = 960,
    transform: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Project (128, 160) pixel-space probability heatmap onto the 44x44 base grid (row, col)."""
    hm_h, hm_w = prob_map.shape[:2]
    sx = float(hm_w) / float(orig_w)
    sy = float(hm_h) / float(orig_h)

    # grid (col, row) -> ref pixel (x, y) -> optional current frame pixel via transform -> heatmap pixel
    ox, oy = grid_proj.origin
    ax, ay = grid_proj.column_step
    bx, by = grid_proj.row_step
    # M_g2ref maps (col, row) -> (x_ref, y_ref)
    M_g2ref = np.array([[ax, bx, ox], [ay, by, oy]], dtype=np.float32)

    if transform is not None:
        T3 = np.vstack([transform.astype(np.float32), [0.0, 0.0, 1.0]])
        G3 = np.vstack([M_g2ref, [0.0, 0.0, 1.0]])
        M_g2cur = (T3 @ G3)[:2, :]
    else:
        M_g2cur = M_g2ref

    M_g2hm = M_g2cur.copy()
    M_g2hm[0, :] *= sx
    M_g2hm[1, :] *= sy
    # Sample center of each cell (col + 0.5, row + 0.5)
    M_g2hm[:, 2] += 0.5 * (M_g2hm[:, 0] + M_g2hm[:, 1])

    # cv2.warpAffine with WARP_INVERSE_MAP maps dst(x=col, y=row) -> src(x_hm, y_hm)
    grid44 = cv2.warpAffine(
        prob_map.astype(np.float32),
        M_g2hm,
        (44, 44),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return np.clip(grid44, 0.0, 1.0)


class BattleUnitPerception:
    """Combines 4-class friendly hero YOLO26s + Siamese-Diff main_army heatmap net."""

    def __init__(
        self,
        hero_weights: Optional[Path] = None,
        army_weights: Optional[Path] = None,
        device: str = "cuda",
        hero_imgsz: int = 960,
        hero_conf: float = 0.25,
        army_thresh: float = 0.45,
    ):
        self.device = device
        self.hero_imgsz = hero_imgsz
        self.hero_conf = hero_conf
        self.army_thresh = army_thresh
        self.hero_model = None
        self.army_model = None

        if hero_weights is not None and Path(hero_weights).exists():
            from ultralytics import YOLO

            self.hero_model = YOLO(str(hero_weights))
        if army_weights is not None and Path(army_weights).exists():
            self.army_model, _ = load_army_heatmap_model(Path(army_weights), device=device)

    def predict(
        self,
        frame_bgr: np.ndarray,
        pre_aligned_bgr: Optional[np.ndarray] = None,
    ) -> BattlePerceptionResult:
        h, w = frame_bgr.shape[:2]
        heroes: Dict[str, HeroDetection] = {}

        if self.hero_model is not None:
            yolo_dev = "0" if str(self.device).startswith("cuda") else "cpu"
            res = self.hero_model.predict(
                frame_bgr,
                imgsz=self.hero_imgsz,
                conf=self.hero_conf,
                device=yolo_dev,
                verbose=False,
            )[0]
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for box, cf, cl in zip(xyxy, confs, clss):
                    if cl < 0 or cl >= len(HERO_CLASSES):
                        continue
                    x1, y1, x2, y2 = [float(v) for v in box]
                    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                    if cy >= HUD_BOTTOM_Y_FRAC * h:
                        continue
                    name = HERO_CLASSES[cl]
                    if name not in heroes or float(cf) > heroes[name].conf:
                        heroes[name] = HeroDetection(name=name, xy=(cx, cy), bbox=(x1, y1, x2, y2), conf=float(cf))

        if self.army_model is not None and pre_aligned_bgr is not None:
            prob = predict_army_heatmap(self.army_model, frame_bgr, pre_aligned_bgr, device=self.device)
            c_px, act_frac, max_p = heatmap_centroid_and_mass(prob, thresh=self.army_thresh, orig_w=w, orig_h=h)
        else:
            prob = np.zeros((128, 160), dtype=np.float32)
            c_px, act_frac, max_p = None, 0.0, 0.0

        return BattlePerceptionResult(
            heroes=heroes,
            army_prob=prob,
            army_centroid_px=c_px,
            army_active_frac=act_frac,
            army_max_prob=max_p,
        )


def draw_perception_overlay(
    frame_bgr: np.ndarray,
    result: BattlePerceptionResult,
    army_thresh: float = 0.45,
    title: str = "",
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    prob_full = cv2.resize(result.army_prob, (w, h), interpolation=cv2.INTER_LINEAR)
    hm_u8 = np.clip(prob_full * 255.0, 0, 255).astype(np.uint8)
    hm_col = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    alpha = np.clip((prob_full - 0.22) / 0.65, 0.0, 0.55)[:, :, None]
    canvas = (frame_bgr.astype(np.float32) * (1.0 - alpha) + hm_col.astype(np.float32) * alpha).astype(np.uint8)

    for poly in heatmap_to_polygons(result.army_prob, thresh=army_thresh, orig_w=w, orig_h=h):
        cv2.polylines(canvas, [np.round(poly).astype(np.int32)], True, (0, 255, 255), 3)

    if result.army_centroid_px is not None:
        cx, cy = int(round(result.army_centroid_px[0])), int(round(result.army_centroid_px[1]))
        cv2.drawMarker(canvas, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 28, 4)

    colors = {
        "dragon_duke": (255, 230, 0),
        "archer_queen": (255, 60, 230),
        "grand_warden": (60, 255, 80),
        "royal_champion": (0, 165, 255),
    }
    for name, det in result.heroes.items():
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        col = colors.get(name, (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 3)
        cv2.putText(
            canvas,
            f"{name[:6]} {det.conf:.2f}",
            (x1, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            col,
            2,
        )

    if title:
        cv2.rectangle(canvas, (4, 4), (min(w - 4, 520), 42), (0, 0, 0), -1)
        cv2.putText(canvas, title, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
    return canvas
