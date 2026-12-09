"""Dataset parsing, battle-grouped splitting, and mask rasterization for battle_vision."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

HERO_CLASSES: Tuple[str, ...] = (
    "dragon_duke",
    "archer_queen",
    "grand_warden",
    "royal_champion",
)
HERO_TO_ID = {name: i for i, name in enumerate(HERO_CLASSES)}

# Unseen-battle validation holdout (4 Green battles = 14 frames, plus optional LAVA battle lavaR2_03 = 10 frames)
DEFAULT_VAL_BATTLES = ("hA04", "hB03", "hB07", "liveG04")


@dataclass
class BattleFrameSample:
    stem: str
    battle_id: str
    is_stage1: bool
    image_path: Path
    pre_path: Path
    width: int
    height: int
    # Each hero: (cls_id, x1, y1, x2, y2) in pixel coordinates
    heroes: List[Tuple[int, float, float, float, float]]
    # Each polygon: np.ndarray of shape (N, 2) float32 in pixel coordinates
    army_polys: List[np.ndarray]


def battle_id_from_stem(stem: str) -> str:
    if stem.startswith(("lavaS1_", "lavaS2_", "lavaR2_")):
        parts = stem.split("_")
        return "_".join(parts[:2]) if len(parts) >= 2 else stem
    return stem.split("_")[0]


def is_lava_stem(stem: str) -> bool:
    return stem.startswith(("lavaS1_", "lavaS2_", "lavaR2_"))


def _points_to_xyxy(pts: Sequence[Sequence[float]], w: int, h: int) -> Tuple[float, float, float, float]:
    arr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    x1 = float(np.clip(arr[:, 0].min(), 0.0, float(w)))
    y1 = float(np.clip(arr[:, 1].min(), 0.0, float(h)))
    x2 = float(np.clip(arr[:, 0].max(), 0.0, float(w)))
    y2 = float(np.clip(arr[:, 1].max(), 0.0, float(h)))
    return x1, y1, x2, y2


def _shape_to_poly(pts: Sequence[Sequence[float]], shape_type: str, w: int, h: int) -> Optional[np.ndarray]:
    arr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if len(arr) < 2:
        return None
    if shape_type == "rectangle" and len(arr) == 2:
        x1, y1, x2, y2 = _points_to_xyxy(arr, w, h)
        arr = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    elif len(arr) < 3:
        return None
    arr[:, 0] = np.clip(arr[:, 0], 0.0, float(w - 1))
    arr[:, 1] = np.clip(arr[:, 1], 0.0, float(h - 1))
    return arr


def load_battle_dataset(
    dataset_root: Path,
    require_pre: bool = True,
) -> List[BattleFrameSample]:
    """Load all labeled frames (those having a matching .json file) from an X-AnyLabeling dataset root."""
    root = Path(dataset_root)
    img_dir = root / "images"
    pre_dir = root / "pre_aligned"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"images dir not found: {img_dir}")

    samples: List[BattleFrameSample] = []
    for jf in sorted(img_dir.glob("*.json")):
        stem = jf.stem
        img_path = img_dir / f"{stem}.jpg"
        if not img_path.exists():
            img_path = img_dir / f"{stem}.png"
        if not img_path.exists():
            continue
        pre_path = pre_dir / f"{stem}.jpg"
        if not pre_path.exists():
            pre_path = pre_dir / f"{stem}.png"
        if require_pre and not pre_path.exists():
            continue

        data = json.loads(jf.read_text(encoding="utf-8"))
        w = int(data.get("imageWidth") or 1200)
        h = int(data.get("imageHeight") or 960)
        heroes: List[Tuple[int, float, float, float, float]] = []
        army_polys: List[np.ndarray] = []

        for sh in data.get("shapes", []):
            lbl = str(sh.get("label", "")).strip()
            st = str(sh.get("shape_type", "")).strip()
            pts = sh.get("points", [])
            if not pts:
                continue
            if lbl in HERO_TO_ID:
                x1, y1, x2, y2 = _points_to_xyxy(pts, w, h)
                if (x2 - x1) >= 4.0 and (y2 - y1) >= 4.0:
                    heroes.append((HERO_TO_ID[lbl], x1, y1, x2, y2))
            elif lbl == "main_army":
                poly = _shape_to_poly(pts, st, w, h)
                if poly is not None:
                    army_polys.append(poly)

        samples.append(
            BattleFrameSample(
                stem=stem,
                battle_id=battle_id_from_stem(stem),
                is_stage1=("_s1" in stem),
                image_path=img_path,
                pre_path=pre_path,
                width=w,
                height=h,
                heroes=heroes,
                army_polys=army_polys,
            )
        )
    return samples


def load_battle_datasets(
    dataset_roots: Sequence[Path],
    require_pre: bool = True,
) -> List[BattleFrameSample]:
    """Load and merge multiple X-AnyLabeling dataset roots (deduplicating by stem if repeated)."""
    merged: List[BattleFrameSample] = []
    seen = set()
    for root in dataset_roots:
        for s in load_battle_dataset(Path(root), require_pre=require_pre):
            if s.stem not in seen:
                seen.add(s.stem)
                merged.append(s)
    return merged


def split_by_battle(
    samples: Sequence[BattleFrameSample],
    val_battles: Iterable[str] = DEFAULT_VAL_BATTLES,
) -> Tuple[List[BattleFrameSample], List[BattleFrameSample]]:
    val_set = set(val_battles)
    train_s = [s for s in samples if s.battle_id not in val_set]
    val_s = [s for s in samples if s.battle_id in val_set]
    return train_s, val_s


def rasterize_army_mask(
    army_polys: Sequence[np.ndarray],
    out_w: int,
    out_h: int,
    orig_w: int = 1200,
    orig_h: int = 960,
) -> np.ndarray:
    mask = np.zeros((out_h, out_w), dtype=np.float32)
    if not army_polys:
        return mask
    sx = float(out_w) / float(orig_w)
    sy = float(out_h) / float(orig_h)
    for poly in army_polys:
        scaled = np.empty_like(poly, dtype=np.float32)
        scaled[:, 0] = poly[:, 0] * sx
        scaled[:, 1] = poly[:, 1] * sy
        pts_i = np.round(scaled).astype(np.int32)
        cv2.fillPoly(mask, [pts_i], 1.0)
    return mask
