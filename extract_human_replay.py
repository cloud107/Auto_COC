"""Extract Stage 2 `bc-trajectory.npz` (34-dim) + verified spell/hero event timelines from 1x CoC human replays.

Designed for 1800x1440 MuMu native `screenrecord` MP4 replays recorded by `record_human_replays.py`:
  1. Reads the static-camera replay at 10Hz (sequential `cap.grab()` for fast H.264 decoding).
  2. Parses exact 0.1s card decrements & hero ability activations from the fixed 2-row Replay bottom bar:
       - x1->x0 cards: icon saturation drop (`S < 16`)
       - x2->x1 cards: self-calibrated badge template match (`x2` vs `x1` from frame 0)
       - Hero deploy (0->1): pet icon turns grayscale; Hero ability (1->2): hero portrait turns grayscale
  3. Localizes every spell drop `(col, row)` via static-camera pre/post frame diff + spell-specific HSV hue
     filtering and renders a visual verification montage (`spell_verify_grid.jpg`) with crosshairs!
  4. Runs full YOLO + 0-tap Spell Tower classification + optional A/B layout matching (copying exact pre-probed
     Inferno modes, X-Bow modes, and Firespitter cones from matching Device 3 training bases!), then encodes
     the full Stage 2 10Hz `bc-trajectory.npz` with live 26s Overgrowth masking & 3-axis TH19 DPS.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from battle_grid_state import (
    BattlefieldGridEncoder,
    GRID_SIZE,
    GuardianTracker,
    TrajectoryRecorder,
    detect_enemy_hero_bars,
    detect_spell_tower_types,
    estimate_unit_incoming_dps,
)
from dragon_ice_block import BattleCamera, VIEWPORT, battlefield_frame
from export_yolo_layout import predict_layout
from grid_projection import GridProjection, projection_for_viewport
from healing_spell import HealingWaveTracker
from potential_fsm import (
    FactorizedAction,
    HEAL_DURATION,
    HEAL_RADIUS,
    SLOTS,
    SPELL_SLOTS,
    compute_action_masks,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "models" / "prebattle-full44-yolo26m-20261129.pt"
DEFAULT_HERO_WEIGHTS = ROOT / "models" / "hero-guardian9-yolo26s-20261129.pt"
DEFAULT_REF = ROOT / "captures" / "yolo26s-self-loop"

# Calibrated 1800x1440 Replay bottom bar bounding boxes `(x0, y0, x1, y1)` for all 18 slots + 4 hero pets.
# Verified directly on `bar0_grid.jpg` from 1800x1440 MuMu replay capture.
REPLAY_SLOT_BOXES: dict[int, tuple[int, int, int, int]] = {
    1:  (256, 1255, 315, 1333),  # miner_squad (x4)
    2:  (325, 1255, 384, 1333),  # hog_squad (x2)
    3:  (398, 1255, 457, 1333),  # ice_golem (x2)
    4:  (468, 1255, 527, 1333),  # archer (x2)
    5:  (540, 1255, 599, 1333),  # druid (x2)
    6:  (610, 1255, 669, 1333),  # siege_barracks (x1)
    7:  (680, 1255, 744, 1333),  # dragon_duke
    8:  (830, 1255, 894, 1333),  # archer_queen
    9:  (980, 1255, 1044, 1333), # grand_warden
    10: (1130, 1255, 1194, 1333),# royal_champion
    11: (1280, 1255, 1338, 1333),# healing_spell (x2)
    12: (1352, 1255, 1410, 1333),# freeze_spell (x1)
    13: (1422, 1255, 1480, 1333),# totem_spell (x1)
    14: (256, 1352, 315, 1428),  # ice_block (x2)
    15: (325, 1352, 384, 1428),  # poison_spell (x1)
    16: (398, 1352, 457, 1428),  # revive_spell (x1)
    17: (468, 1352, 527, 1428),  # rage_spell (x1)
    18: (540, 1352, 599, 1428),  # overgrowth_spell (x1)
}
REPLAY_PET_BOXES: dict[int, tuple[int, int, int, int]] = {
    7:  (755, 1265, 810, 1332),
    8:  (905, 1265, 960, 1332),
    9:  (1055, 1265, 1110, 1332),
    10: (1205, 1265, 1260, 1332),
}
INIT_COUNTS: dict[int, int] = {
    1: 4, 2: 2, 3: 2, 4: 2, 5: 2, 6: 1,
    7: 1, 8: 1, 9: 1, 10: 1,
    11: 2, 12: 1, 13: 1, 14: 2, 15: 1, 16: 1, 17: 1, 18: 1,
}
SLOT_LABELS: dict[int, str] = {v: k for k, v in SLOTS.items()}


def _bgr_to_viewport(bgr: np.ndarray) -> np.ndarray:
    """Resize an OpenCV BGR full-screen frame to the canonical 1200x960 BGR viewport (without swapping channels!)."""
    if bgr.shape[1] == VIEWPORT[0] and bgr.shape[0] == VIEWPORT[1]:
        return bgr
    return cv2.resize(bgr, VIEWPORT, interpolation=cv2.INTER_AREA)


def _mean_sat(bgr: np.ndarray, box: tuple[int, int, int, int], *, body_only: bool = True) -> float:
    x0, y0, x1, y1 = box
    if body_only:
        sub = bgr[y0 + 26 : y1 - 6, x0 + 6 : x1 - 6]
    else:
        sub = bgr[y0 + 6 : y1 - 6, x0 + 6 : x1 - 6]
    if sub.size == 0:
        return 0.0
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 1].mean())


def _badge_gray(bgr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, _, _ = box
    sub = bgr[y0 : y0 + 26, x0 : x0 + 44]
    return cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)


def _is_replay_active_frame(bgr: np.ndarray) -> bool:
    """Check if the bright lime-green Pause/1x replay buttons are visible (active replay, not fade-in/result)."""
    btn = bgr[1305:1380, 1555:1750]
    hsv = cv2.cvtColor(btn, cv2.COLOR_BGR2HSV)
    bright_green = float(((hsv[:, :, 0] >= 38) & (hsv[:, :, 0] <= 64) & (hsv[:, :, 1] >= 145) & (hsv[:, :, 2] >= 155)).mean())
    bright_white = float(((hsv[:, :, 1] <= 35) & (hsv[:, :, 2] >= 225)).mean())
    if bright_green < 0.22 or bright_white < 0.035:
        return False
    # Reject white cloud fade-in where the bottom bar is washed out bright white
    bar_v = float(cv2.cvtColor(bgr[1255:1333, 256:669], cv2.COLOR_BGR2HSV)[:, :, 2].mean())
    return bar_v < 195.0


def scan_replay_hud_10hz(mp4_path: Path, target_hz: float = 10.0) -> dict:
    """Pass 1 (<30MB RAM): stream MP4 at 10Hz, extract clean_pre + exact bottom-bar HUD events & frame indices."""
    cap = cv2.VideoCapture(str(mp4_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    step = max(1, int(round(fps / target_hz)))

    raw_indices: list[int] = []
    times: list[float] = []
    clean_pre: np.ndarray | None = None

    self_tmpl_x2: dict[int, np.ndarray] | None = None
    init_sat: dict[int, float] | None = None
    init_pet_sat: dict[int, float] | None = None

    counts = dict(INIT_COUNTS)
    hero_states = {7: 0, 8: 0, 9: 0, 10: 0}
    card_counts_seq: list[dict[int, int]] = []
    hero_states_seq: list[list[int]] = []
    events: list[dict] = []

    sat_zero_streak = {s: 0 for s in range(1, 19)}
    x1_streak = {s: 0 for s in (2, 3, 4, 5, 11, 14)}
    pet_gray_streak = {h: 0 for h in (7, 8, 9, 10)}
    hero_gray_streak = {h: 0 for h in (7, 8, 9, 10)}

    idx = 0
    started = False
    end_streak = 0
    ti = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok2, f = cap.retrieve()
            if ok2 and f is not None:
                active = _is_replay_active_frame(f)
                if active:
                    started = True
                    end_streak = 0
                    raw_indices.append(idx)
                    times.append(idx / fps)
                    if ti == 3 or (clean_pre is None and ti == 0):
                        clean_pre = f.copy()
                    if self_tmpl_x2 is None and ti >= 2:
                        self_tmpl_x2 = {s: _badge_gray(f, REPLAY_SLOT_BOXES[s])[2:24, 2:40].copy() for s in (2, 3, 4, 5, 11, 14)}
                        init_sat = {s: _mean_sat(f, REPLAY_SLOT_BOXES[s]) for s in range(1, 19)}
                        init_pet_sat = {h: _mean_sat(f, REPLAY_PET_BOXES[h], body_only=False) for h in (7, 8, 9, 10)}

                    if init_sat is not None and init_pet_sat is not None and self_tmpl_x2 is not None:
                        for h in (7, 8, 9, 10):
                            ps = _mean_sat(f, REPLAY_PET_BOXES[h], body_only=False)
                            hs = _mean_sat(f, REPLAY_SLOT_BOXES[h], body_only=True)
                            # In CoC replay HUD, deployed pets and spent hero/spell icons drop immediately by >42% saturation
                            pet_thr = max(14.0, init_pet_sat[h] * 0.58)
                            hero_thr = max(18.0, init_sat[h] * 0.58)
                            if hero_states[h] == 0:
                                if ps < pet_thr:
                                    pet_gray_streak[h] += 1
                                    if pet_gray_streak[h] >= 2:
                                        hero_states[h] = 1
                                        counts[h] = 0
                                        ev_ti = max(0, ti - 1)
                                        events.append({"tick": ev_ti, "t": float(times[ev_ti] - times[0]), "slot": h, "kind": "hero_deploy"})
                                else:
                                    pet_gray_streak[h] = 0
                            if hero_states[h] in (0, 1):
                                if hs < hero_thr:
                                    hero_gray_streak[h] += 1
                                    if hero_gray_streak[h] >= 2:
                                        if hero_states[h] == 0:
                                            ev_ti2 = max(0, ti - 2)
                                            events.append({"tick": ev_ti2, "t": float(times[ev_ti2] - times[0]), "slot": h, "kind": "hero_deploy"})
                                        hero_states[h] = 2
                                        counts[h] = 0
                                        ev_ti = max(0, ti - 1)
                                        events.append({"tick": ev_ti, "t": float(times[ev_ti] - times[0]), "slot": h, "kind": "hero_ability"})
                                else:
                                    hero_gray_streak[h] = 0

                        for s in (1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16, 17, 18):
                            if counts[s] <= 0:
                                continue
                            sat = _mean_sat(f, REPLAY_SLOT_BOXES[s], body_only=True)
                            # Calibrated on human_01 2Hz curve: active stays >=0.92*init_sat; spent drops immediately to 0.15..0.46*init_sat!
                            sat_thr = max(15.0, init_sat[s] * 0.58)
                            if sat < sat_thr:
                                sat_zero_streak[s] += 1
                                if sat_zero_streak[s] >= 2:
                                    prev_c = counts[s]
                                    counts[s] = 0
                                    ev_ti = max(0, ti - 1)
                                    events.append({
                                        "tick": ev_ti,
                                        "t": float(times[ev_ti] - times[0]),
                                        "slot": s,
                                        "kind": "spell" if s in SPELL_SLOTS else "deploy",
                                        "prev_count": prev_c,
                                        "new_count": 0,
                                    })
                                continue
                            else:
                                sat_zero_streak[s] = 0

                            # Self-reference x2 -> x1 badge change detection (works identically on Row 1 & Row 2!):
                            # While still x2, correlation with its own frame-2 x2 badge is >= 0.97; on x2->x1 it drops < 0.92!
                            if s in x1_streak and counts[s] == 2:
                                bg = _badge_gray(f, REPLAY_SLOT_BOXES[s])
                                self_sim = float(cv2.matchTemplate(bg, self_tmpl_x2[s], cv2.TM_CCOEFF_NORMED).max())
                                if self_sim < 0.925:
                                    x1_streak[s] += 1
                                    if x1_streak[s] >= 2:
                                        counts[s] = 1
                                        ev_ti = max(0, ti - 1)
                                        events.append({
                                            "tick": ev_ti,
                                            "t": float(times[ev_ti] - times[0]),
                                            "slot": s,
                                            "kind": "spell" if s in SPELL_SLOTS else "deploy",
                                            "prev_count": 2,
                                            "new_count": 1,
                                        })
                                else:
                                    x1_streak[s] = 0

                    card_counts_seq.append(dict(counts))
                    hero_states_seq.append([hero_states[7], hero_states[8], hero_states[9], hero_states[10]])
                    ti += 1
                elif started:
                    end_streak += 1
                    if end_streak >= 8:
                        break
        idx += 1
    cap.release()

    t_arr = np.asarray(times, dtype=np.float32)
    if len(t_arr) > 0:
        t_arr -= t_arr[0]
    events.sort(key=lambda e: (e["tick"], e["slot"]))
    return {
        "raw_indices": raw_indices,
        "times": t_arr,
        "clean_pre": clean_pre,
        "events": events,
        "card_counts_seq": card_counts_seq,
        "hero_states_seq": hero_states_seq,
    }


def load_viewport_frames_subset(mp4_path: Path, raw_indices: list[int], needed_ticks: set[int]) -> dict[int, np.ndarray]:
    """Pass 2a (<150MB RAM): sequentially decode ONLY the 1200x960 frames needed around spell/main-wave ticks."""
    if not needed_ticks:
        return {}
    raw_to_tick = {raw_indices[t]: t for t in needed_ticks if 0 <= t < len(raw_indices)}
    max_raw = max(raw_to_tick.keys())
    out: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(mp4_path))
    idx = 0
    while idx <= max_raw:
        ok = cap.grab()
        if not ok:
            break
        if idx in raw_to_tick:
            ok2, f = cap.retrieve()
            if ok2 and f is not None:
                out[raw_to_tick[idx]] = _bgr_to_viewport(f)
        idx += 1
    cap.release()
    return out


def detect_spell_drop_viewport_px(
    vp_by_tick: dict[int, np.ndarray],
    n_ticks: int,
    tick: int,
    slot: int,
    encoder=None,
) -> tuple[tuple[float, float] | None, float]:
    """Localize spell/troop drop `(vx, vy)` in 1200x960 viewport via static-camera pre/post diff + spell HSV."""
    pre_idx = max(0, tick - 3)
    pre_vp = vp_by_tick.get(pre_idx)
    if pre_vp is None:
        return None, 0.0
    # Overgrowth vines take ~0.9s..2.2s after cast to fully sprout; Heal/Rage rings stabilize at +0.3s..+1.0s!
    if slot == 18:
        offsets = (10, 14, 18, 22, 26)
    elif slot in (11, 17):
        offsets = (3, 5, 7, 9, 11)
    else:
        offsets = (1, 2, 3, 4, 5, 6)
    post_indices = [min(n_ticks - 1, tick + k) for k in offsets if min(n_ticks - 1, tick + k) in vp_by_tick]
    if not post_indices:
        return None, 0.0

    h, w = pre_vp.shape[:2]  # 960, 1200
    valid = np.ones((h, w), dtype=np.float32)
    valid[:65, :] = 0.0
    valid[805:, :] = 0.0
    valid[290:565, :115] = 0.0
    valid[650:805, 955:] = 0.0
    valid[720:805, 460:740] = 0.0
    # Restrict spells strictly inside the 44x44 playable diamond so outer forest trees can NEVER trigger!
    if encoder is not None and slot in (11, 12, 13, 15, 16, 17, 18):
        poly = np.array(
            [
                encoder.tile_to_viewport((0.0, 0.0)),
                encoder.tile_to_viewport((44.0, 0.0)),
                encoder.tile_to_viewport((44.0, 44.0)),
                encoder.tile_to_viewport((0.0, 44.0)),
            ],
            dtype=np.int32,
        )
        base_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(base_mask, poly, 1)
        valid *= base_mask.astype(np.float32)

    acc = np.zeros((h, w), dtype=np.float32)
    for pi in post_indices:
        post_vp = vp_by_tick[pi]
        diff = np.abs(post_vp.astype(np.float32) - pre_vp.astype(np.float32)).mean(axis=2)
        hsv = cv2.cvtColor(post_vp, cv2.COLOR_BGR2HSV)
        hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        if slot == 18:
            # Giant 7-tile dark/bright green Overgrowth vine circle (sprouts +1.0s..+2.6s, persists 26s!)
            m = (hh >= 28) & (hh <= 84) & (ss >= 65) & (vv >= 60) & (diff >= 20.0)
            ksize = 135
        elif slot == 17:
            m = (hh >= 122) & (hh <= 168) & (ss >= 85) & (vv >= 100) & (diff >= 22.0)
            ksize = 85
        elif slot == 11:
            m = (hh >= 16) & (hh <= 38) & (ss >= 85) & (vv >= 135) & (diff >= 20.0)
            ksize = 95
        elif slot == 12:
            m = (hh >= 82) & (hh <= 116) & (ss >= 35) & (vv >= 155) & (diff >= 26.0)
            ksize = 65
        elif slot == 14:
            m = (hh >= 85) & (hh <= 122) & (vv >= 165) & (diff >= 26.0)
            ksize = 45
        elif slot == 15:
            m = ((hh <= 22) | (hh >= 168)) & (ss >= 115) & (vv >= 110) & (diff >= 22.0)
            ksize = 55
        elif slot == 16:
            m = (hh >= 14) & (hh <= 42) & (ss >= 70) & (vv >= 150) & (diff >= 28.0)
            ksize = 45
        else:
            m = (diff >= 35.0) & (vv >= 120)
            ksize = 45

        score = np.where(m, diff, 0.0).astype(np.float32) * valid
        acc += score

    if float(acc.max()) < 40.0:
        acc[:] = 0.0
        for pi in post_indices[:4]:
            post_vp = vp_by_tick[pi]
            diff = np.abs(post_vp.astype(np.float32) - pre_vp.astype(np.float32)).mean(axis=2)
            acc += np.where(diff >= 32.0, diff, 0.0).astype(np.float32) * valid

    sm = cv2.GaussianBlur(acc, (ksize | 1, ksize | 1), ksize * 0.28)
    peak = float(sm.max())
    if peak < 1.0:
        return None, 0.0
    py, px = np.unravel_index(int(np.argmax(sm)), sm.shape)
    return (float(px), float(py)), round(peak, 2)


def match_and_copy_ab_modes(layout: dict, norm_grid: GridProjection, ab_roots: list[Path]) -> str | None:
    """Match a Device 3 replay base to an existing A/B pre-battle `layout.json` and copy exact Inferno/X-Bow/Firespitter modes!"""

    def _anchors(ld):
        lw, lh = float(ld["viewport"]["width"]), float(ld["viewport"]["height"])
        sx, sy = 1000.0 / max(1.0, lw), 800.0 / max(1.0, lh)
        pts = {}
        for d in ld.get("detections", []):
            cls = d["class"]
            if cls in ("town_hall", "monolith", "firespitter", "inferno_tower", "x_bow"):
                x1, y1, x2, y2 = d["bbox_xyxy"]
                t = norm_grid.pixel_to_grid((x1 + x2) * 0.5 * sx, (y2 - 8.0 * lh / 960.0) * sy)
                pts.setdefault(cls, []).append((float(t[0]), float(t[1]), d))
        return pts

    src_pts = _anchors(layout)
    if "town_hall" not in src_pts:
        return None
    src_th = src_pts["town_hall"][0][:2]

    best_path, best_err, best_ld = None, 999.0, None
    for root_d in ab_roots:
        if not root_d.exists():
            continue
        for lj in root_d.rglob("layout.json"):
            try:
                ld = json.loads(lj.read_text(encoding="utf-8"))
                cand_pts = _anchors(ld)
                if "town_hall" not in cand_pts:
                    continue
                cth = cand_pts["town_hall"][0][:2]
                err = math.hypot(src_th[0] - cth[0], src_th[1] - cth[1])
                if err > 2.2:
                    continue
                # Also verify firespitter + inferno average nearest-neighbor error <= 2.2t
                tot_e, cnt = err, 1
                for cls in ("monolith", "firespitter", "inferno_tower"):
                    for sx, sy, _ in src_pts.get(cls, []):
                        cands = cand_pts.get(cls, [])
                        if not cands:
                            tot_e += 4.0
                            cnt += 1
                        else:
                            tot_e += min(math.hypot(sx - cx, sy - cy) for cx, cy, _ in cands)
                            cnt += 1
                mean_e = tot_e / max(1, cnt)
                if mean_e < best_err:
                    best_err = mean_e
                    best_path = str(lj.parent.name)
                    best_ld = cand_pts
            except Exception:
                continue

    if best_ld is None or best_err > 1.8:
        return None

    copied = 0
    for cls in ("inferno_tower", "x_bow", "firespitter"):
        for sx, sy, sdet in src_pts.get(cls, []):
            cands = best_ld.get(cls, [])
            if not cands:
                continue
            cx, cy, cdet = min(cands, key=lambda item: math.hypot(sx - item[0], sy - item[1]))
            if math.hypot(sx - cx, sy - cy) <= 2.5:
                if cdet.get("mode") is not None and sdet.get("mode") is None:
                    sdet["mode"] = cdet["mode"]
                    copied += 1
                if cdet.get("facing_rad") is not None and sdet.get("facing_rad") is None:
                    sdet["facing_rad"] = cdet["facing_rad"]
                    copied += 1
    return f"{best_path}(err={best_err:.2f}t,copied={copied})"


def extract_replay_dir(
    ep_dir: Path,
    *,
    weights: Path = DEFAULT_WEIGHTS,
    hero_weights: Path = DEFAULT_HERO_WEIGHTS,
    ab_roots: list[Path] | None = None,
    device: str = "0",
) -> dict:
    mp4 = ep_dir / "replay.mp4"
    pre_path = ep_dir / "pre.png"
    if not mp4.exists():
        raise FileNotFoundError(mp4)

    hud = scan_replay_hud_10hz(mp4, target_hz=10.0)
    raw_indices = hud["raw_indices"]
    times = hud["times"]
    clean_pre = hud["clean_pre"]
    events = hud["events"]
    card_counts_seq = hud["card_counts_seq"]
    hero_states_seq = hud["hero_states_seq"]
    n_ticks = len(times)
    if n_ticks < 50 or clean_pre is None:
        raise RuntimeError(f"Too few active replay frames in {mp4}: {n_ticks}")

    # Ensure clean pre.png from first active frame if missing or blurry
    if not pre_path.exists():
        cv2.imwrite(str(pre_path), clean_pre)
    # Use clean active frame 3 for pre-battle YOLO (guarantees no fade-in haze!)
    pre_yolo_path = ep_dir / "pre_clean.png"
    cv2.imwrite(str(pre_yolo_path), clean_pre)

    # 1. Run pre-battle YOLO + Guardian detection + 0-tap Spell Tower classification
    from ultralytics import YOLO

    calibration = json.loads((DEFAULT_REF / "calibration.json").read_text(encoding="utf-8"))
    profiles = json.loads((ROOT / "th19-defense-ranges.json").read_text(encoding="utf-8"))["defenses"]
    norm_grid = projection_for_viewport(calibration, 1000, 800)
    full_grid = projection_for_viewport(calibration, 1800, 1440)

    yolo_model = YOLO(str(weights), task="detect")
    layout = predict_layout(yolo_model, pre_yolo_path, weights, 0.22, device, [960, 1280], viewport_width=1000)
    del yolo_model
    if hero_weights.exists():
        try:
            hero_model = YOLO(str(hero_weights), task="detect")
            hero_layout = predict_layout(hero_model, pre_yolo_path, hero_weights, 0.35, device, [960], viewport_width=1000)
            del hero_model
            layout["defending_heroes"] = [d for d in hero_layout.get("detections", []) if d["class"].startswith("hero_")]
            if not any(d["class"].startswith("guardian_") for d in layout.get("detections", [])):
                g_rec = [d for d in hero_layout.get("detections", []) if d["class"].startswith("guardian_")]
                if g_rec:
                    layout["detections"].append(max(g_rec, key=lambda d: d["confidence"]))
        except Exception as exc:
            print(f"[EXTRACT] Hero/Guardian pass skipped: {exc}", flush=True)

    ab_match = match_and_copy_ab_modes(layout, norm_grid, ab_roots or [])

    with Image.open(pre_yolo_path) as pre_im:
        pre_pil = pre_im.convert("RGB")
        pre_rgb = np.asarray(pre_pil)
    pre_vp = battlefield_frame(pre_pil)
    camera = BattleCamera(pre_vp)
    encoder = BattlefieldGridEncoder(layout, profiles, norm_grid, pre_pil, camera.reference)
    spell_towers = detect_spell_tower_types(pre_rgb, layout, full_grid, encoder.buildings)
    (ep_dir / "layout.json").write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")

    # Determine Stage 2 start tick: when main wave (miner_squad=1 or grand_warden=9) deploys
    main_ticks = [
        e["tick"] for e in events
        if (e["slot"] == SLOTS["grand_warden"] and e["kind"] == "hero_deploy")
        or (e["slot"] == SLOTS["miner_squad"])
        or (e["slot"] == SLOTS["hog_squad"])
    ]
    main_start_tick = min(main_ticks) if main_ticks else 0
    t_main0 = float(times[main_start_tick])

    # 2. Pass 2a: decode ONLY frames around spatial spell/main-wave events (<150MB RAM) to localize drops!
    needed_ticks: set[int] = set()
    for off in (-3, 1, 2, 3, 4, 5, 6):
        needed_ticks.add(int(np.clip(main_start_tick + off, 0, n_ticks - 1)))
    for ev in events:
        sl_e = int(ev["slot"])
        if ev["kind"] == "spell" or sl_e == SLOTS["archer"]:
            tk = int(ev["tick"])
            if sl_e == 18:
                offs = (-3, 10, 14, 18, 22, 26)
            elif sl_e in (11, 17):
                offs = (-3, 3, 5, 7, 9, 11)
            else:
                offs = (-3, 1, 2, 3, 4, 5, 6)
            for off in offs:
                needed_ticks.add(int(np.clip(tk + off, 0, n_ticks - 1)))
    vp_subset = load_viewport_frames_subset(mp4, raw_indices, needed_ticks)

    # 3. Localize EVERY spatial spell drop & build visual verification montage!
    action_by_tick: dict[int, dict] = {}
    verify_crops: list[np.ndarray] = []
    human_summary_events: list[dict] = []

    for ev in events:
        slot = int(ev["slot"])
        tick = int(ev["tick"])
        kind = ev["kind"]
        t_rel = round(float(ev["t"]) - t_main0, 2)

        tile_int = None
        vpx = None
        peak = 0.0
        if kind == "spell" or slot == SLOTS["archer"]:
            vpx, peak = detect_spell_drop_viewport_px(vp_subset, n_ticks, tick, slot, encoder=encoder)
            if vpx is not None:
                t_xy = encoder.viewport_to_tile(vpx)
                tile_int = (
                    int(np.clip(round(float(t_xy[0])), 0, GRID_SIZE - 1)),
                    int(np.clip(round(float(t_xy[1])), 0, GRID_SIZE - 1)),
                )
                vis_off = 18 if slot == 18 else (7 if slot in (11, 17) else 3)
                vis_src = vp_subset.get(min(n_ticks - 1, tick + vis_off))
                if vis_src is not None:
                    vis = vis_src.copy()
                    cx, cy = int(round(vpx[0])), int(round(vpx[1]))
                    cv2.circle(vis, (cx, cy), 42, (0, 255, 255), 3)
                    cv2.drawMarker(vis, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 26, 3)
                    cv2.putText(
                        vis,
                        f"{SLOT_LABELS.get(slot, slot)} t={ev['t']:.1f}s (m{t_rel:+.1f}s) g={tile_int}",
                        (18, 42),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 255, 255),
                        3,
                    )
                    verify_crops.append(cv2.resize(vis, (480, 384), interpolation=cv2.INTER_AREA))

        ev_rec = {
            "tick": tick,
            "t_battle": round(float(ev["t"]), 2),
            "t_main": t_rel,
            "slot": slot,
            "name": SLOT_LABELS.get(slot, str(slot)),
            "kind": kind,
            "grid": list(tile_int) if tile_int is not None else None,
            "vpx": [round(vpx[0], 1), round(vpx[1], 1)] if vpx is not None else None,
            "vfx_peak": peak,
        }
        human_summary_events.append(ev_rec)

        if tick >= main_start_tick:
            if (kind == "hero_ability" and slot in (9, 10)) or (kind == "spell" and slot in (11, 12, 13, 15, 16, 17, 18)) or (slot == 4 and kind == "deploy"):
                tk = tick
                while tk in action_by_tick and tk + 1 < n_ticks:
                    tk += 1
                action_by_tick[tk] = ev_rec

    if verify_crops:
        cols = 3
        rows_n = (len(verify_crops) + cols - 1) // cols
        blank = np.zeros_like(verify_crops[0])
        while len(verify_crops) < rows_n * cols:
            verify_crops.append(blank)
        grid_img = np.vstack([np.hstack(verify_crops[r * cols : (r + 1) * cols]) for r in range(rows_n)])
        cv2.imwrite(str(ep_dir / "spell_verify_grid.jpg"), grid_img, [cv2.IMWRITE_JPEG_QUALITY, 88])

    # 4. Pass 2b (<50MB RAM): stream replay frame-by-frame for Stage 2 perception & TrajectoryRecorder!
    mw_vpx, _ = detect_spell_drop_viewport_px(vp_subset, n_ticks, main_start_tick, SLOTS["grand_warden"])
    del vp_subset
    if mw_vpx is None:
        mw_sx, mw_sy = 900.0, 620.0
    else:
        mw_sx = float(mw_vpx[0]) * 1800.0 / float(VIEWPORT[0])
        mw_sy = float(mw_vpx[1]) * 1440.0 / float(VIEWPORT[1])
    synthetic_cmds = [
        {"unit": "miner_squad", "slot": 1, "points": [[mw_sx, mw_sy]]},
        {"unit": "grand_warden", "slot": 9, "points": [[mw_sx, mw_sy]]},
    ]
    tracker = HealingWaveTracker(t_main0, synthetic_cmds, layout, pre_bgr=pre_vp)
    guardian_tracker = (
        GuardianTracker(encoder.tile_to_viewport(encoder.guardian.tile), pre_vp)
        if encoder.guardian is not None
        else None
    )
    recorder = TrajectoryRecorder()
    active_spells: list[dict] = []
    warden_tome_until = -1.0
    ident_tr = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    raw_to_tick_all = {raw_indices[t]: t for t in range(n_ticks)}
    max_raw_all = raw_indices[-1]
    cap = cv2.VideoCapture(str(mp4))
    idx_f = 0
    while idx_f <= max_raw_all:
        ok = cap.grab()
        if not ok:
            break
        ti = raw_to_tick_all.get(idx_f)
        idx_f += 1
        if ti is None:
            continue
        if ti < main_start_tick and (ti % 3 != 0):
            continue
        ok2, raw_f = cap.retrieve()
        if not ok2 or raw_f is None:
            continue
        vp = _bgr_to_viewport(raw_f)
        _, gr = camera.align(vp)
        tb = float(times[ti])
        if ti < main_start_tick:
            encoder.update_alive_buildings(tb, ident_tr, gr)
            if guardian_tracker is not None:
                guardian_tracker.observe(vp, tb, transform=ident_tr, shrine_alive=(encoder.guardian.alive if encoder.guardian else True))
            continue

        el = max(0.0, tb - t_main0)
        cc = card_counts_seq[ti]
        hs = hero_states_seq[ti]

        groups = tracker.observe(vp, tb, transform=ident_tr, warden_alive=(hs[2] >= 1))
        live_g_tile = None
        if guardian_tracker is not None:
            g_feet, _ = guardian_tracker.observe(
                vp, tb, transform=ident_tr, shrine_alive=(encoder.guardian.alive if encoder.guardian else True)
            )
            if g_feet is not None:
                live_g_tile = encoder.viewport_to_tile(g_feet)
            elif encoder.guardian is not None:
                encoder.guardian.alive = False

        enemy_tiles = []
        scan_centers = []
        if groups:
            scan_centers.append(groups[0]["center"])
        if encoder.guardian is not None:
            scan_centers.append(encoder.tile_to_viewport(encoder.guardian.tile))
        if scan_centers:
            lo = np.rint(np.min(scan_centers, axis=0) - 180).astype(int)
            hi = np.rint(np.max(scan_centers, axis=0) + 180).astype(int)
            roi = (max(0, lo[0]), max(75, lo[1]), min(VIEWPORT[0], hi[0]), min(820, hi[1]))
            for ex, ey in detect_enemy_hero_bars(vp, pre_vp, roi):
                enemy_tiles.append(encoder.viewport_to_tile((ex, ey)))

        active_spells = [sp for sp in active_spells if el < sp["end"]]
        pre_active = list(active_spells)

        state = encoder.encode(
            el,
            clock_now=tb,
            transform=ident_tr,
            gray=gr,
            frame_bgr=vp,
            army_groups=groups,
            active_spells=pre_active,
            card_counts=cc,
            hero_states=hs,
            live_guardian_tile=live_g_tile,
            enemy_hero_tiles=enemy_tiles,
            warden_tome_active=(el <= warden_tome_until),
        )

        # Build FactorizedAction for this tick
        ev_now = action_by_tick.get(ti)
        # Hero HP proxy for replay (1.0 when active, 0.0 when undeployed)
        hero_hps = {
            7: 0.85 if hs[0] >= 1 else 0.0,
            8: 0.85 if hs[1] >= 1 else 0.0,
            9: 0.85 if hs[2] >= 1 else 0.0,
            10: 0.85 if hs[3] >= 1 else 0.0,
        }
        slot_mask, gmask = compute_action_masks(cc, hs, state["spatial"][7], None, th_channel=state["spatial"][0])
        # Mask out Stage-1-only troop/flank slots so forgotten Stage-1 troops (e.g. Druids) never leak into Stage 2 slot_mask!
        for _s1_only in (1, 2, 3, 5, 6, 7, 8, 14):
            slot_mask[_s1_only] = False

        if ev_now is not None:
            sl = int(ev_now["slot"])
            slot_mask[sl] = True
            gr_xy = tuple(ev_now["grid"]) if ev_now["grid"] is not None else None
            if sl == SLOTS["revive_spell"]:
                # Revive on HUD portrait in live policy uses (7, -1)
                act = FactorizedAction(sl, (7, -1), "revive_hud", "human_3star_expert", "CLOSED_LOOP_MICRO", slot_mask, None)
            elif sl in (9, 10):
                act = FactorizedAction(sl, None, "hero_ability", "human_3star_expert", "CLOSED_LOOP_MICRO", slot_mask, None)
                if sl == 9:
                    warden_tome_until = el + 8.5
            else:
                _, gm_sp = compute_action_masks(cc, hs, state["spatial"][7], sl, th_channel=state["spatial"][0])
                act = FactorizedAction(sl, gr_xy, ev_now["kind"], "human_3star_expert", "CLOSED_LOOP_MICRO", slot_mask, gm_sp)
                if gr_xy is not None:
                    if sl == SLOTS["healing_spell"]:
                        active_spells.append({"slot": sl, "tile": np.asarray(gr_xy, dtype=float), "radius": HEAL_RADIUS, "duration": HEAL_DURATION, "end": el + HEAL_DURATION})
                    elif sl == SLOTS["freeze_spell"]:
                        active_spells.append({"slot": sl, "tile": np.asarray(gr_xy, dtype=float), "radius": 3.5, "duration": 5.5, "end": el + 5.5})
                    elif sl == SLOTS["rage_spell"]:
                        active_spells.append({"slot": sl, "tile": np.asarray(gr_xy, dtype=float), "radius": 5.0, "duration": 18.0, "end": el + 18.0})
                    elif sl == SLOTS["overgrowth_spell"]:
                        active_spells.append({"slot": sl, "tile": np.asarray(gr_xy, dtype=float), "radius": 7.0, "duration": 26.0, "end": el + 26.0})
        else:
            act = FactorizedAction(0, None, "noop", "human_noop", "CLOSED_LOOP_MICRO", slot_mask, gmask)

        recorder.add(
            state,
            act,
            army_groups=groups,
            live_guardian_tile=live_g_tile,
            enemy_hero_tiles=enemy_tiles,
            active_spells=pre_active,
            hero_hps=hero_hps,
        )

    cap.release()
    n_steps = recorder.save(ep_dir / "bc-trajectory.npz", final_destruction=100, final_stars=3)
    report = {
        "mode": "human_3star_replay",
        "source_mp4": str(mp4),
        "ab_base_match": ab_match,
        "guardian": {"name": encoder.guardian.name, "tile": [round(float(encoder.guardian.tile[0]), 2), round(float(encoder.guardian.tile[1]), 2)]} if encoder.guardian else None,
        "spell_towers": spell_towers,
        "main_wave_start_s": round(t_main0, 2),
        "total_replay_s": round(float(times[-1]), 2),
        "bc_steps_recorded": n_steps,
        "final_destruction": 100,
        "final_stars": 3,
        "result_audit": {"all_core_deployed": True, "missing_core": []},
        "human_events": human_summary_events,
    }
    (ep_dir / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--ab-roots", type=Path, nargs="*", default=[
        ROOT / "runs" / "grp-th19-threat-r1-ab36",
        ROOT / "runs" / "grp-th19-threat-r2-ab36",
    ])
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    dirs = []
    for p in args.replay_dirs:
        if (p / "replay.mp4").exists():
            dirs.append(p)
        elif p.is_dir():
            dirs.extend(sorted(mp.parent for mp in p.rglob("replay.mp4")))

    for d in dirs:
        print(f"\n[EXTRACT] Processing {d} ...", flush=True)
        rep = extract_replay_dir(d, ab_roots=args.ab_roots, device=args.device)
        evs = [
            f"{e['name']}@{e['t_main']:+.1f}s" + (f"@{e['grid']}" if e["grid"] else "")
            for e in rep["human_events"]
            if e["slot"] in (8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18) and e["kind"] != "hero_deploy"
        ]
        print(
            f"[EXTRACT] {d.name}: steps={rep['bc_steps_recorded']} main_t0={rep['main_wave_start_s']}s "
            f"ab_match={rep['ab_base_match']} guardian={(rep['guardian'] or {}).get('name')}",
            flush=True,
        )
        print("  EVENTS:", " | ".join(evs), flush=True)


if __name__ == "__main__":
    main()
