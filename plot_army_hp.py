"""Plot per-battle estimated main-army HP curves with spell/hero action markers.

Supports three data sources:
  1. Live in-memory ``hp_trace`` (via ``save_battle_hp_chart`` at battle end, <0.5s, zero video decode)
     or ``run.json["army_hp_trace"]``.
  2. Post-battle video replay (``battle_annotated.mp4`` + ``pre.png`` + ``layout.json`` + ``run.json``)
     using calibrated ``healing_spell.HealingWaveTracker`` & ``measure_cluster_hp_mass``, with optional
     ``--compare-old`` overlay of the legacy raw-pixel HP estimate.
  3. 10Hz trajectory archive (``bc-trajectory.npz``), automatically flagging legacy inflated files
     whose opening 3s median ``hurt_ratio >= 0.35``.

CLI examples:
  python plot_army_hp.py --run-dir runs/fc-dev2-all9-live01/layout-02-r01 --source video --compare-old
  python plot_army_hp.py --run-dirs dir1 dir2 dir3 dir4 --source video --compare-old --out-dir tmp_hp_charts
  python plot_army_hp.py --runs-dir runs/grp-stage2-v3-dev3-all9-v2 --source auto --out-dir tmp_hp_charts
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Key action slots to annotate with labeled vertical markers.
# Note: in CoC Stage 1/2 slot numbering, Overgrowth is slot 18 (slot 14 is Ice Block,
# though we also map slot 14 with "overgrowth" in reason to Overgrowth for compatibility).
ACTION_STYLES: dict[int, dict] = {
    11: {"label": "Heal", "short": "Heal", "color": "#F59E0B", "ls": "--", "lw": 1.65, "alpha": 0.92, "z": 5},
    9:  {"label": "Tome", "short": "Tome", "color": "#EA580C", "ls": "--", "lw": 1.75, "alpha": 0.94, "z": 5},
    10: {"label": "RC", "short": "RC", "color": "#2563EB", "ls": "-.", "lw": 1.50, "alpha": 0.88, "z": 4},
    12: {"label": "Freeze", "short": "Frz", "color": "#06B6D4", "ls": ":", "lw": 1.55, "alpha": 0.88, "z": 4},
    17: {"label": "CC Rage", "short": "Rage", "color": "#9333EA", "ls": "-.", "lw": 1.50, "alpha": 0.88, "z": 4},
    18: {"label": "Overgrowth", "short": "OG", "color": "#16A34A", "ls": ":", "lw": 1.15, "alpha": 0.62, "z": 3},
}

OVERGROWTH_STYLE = ACTION_STYLES[18]
LEGACY_HURT_MEDIAN_THRESHOLD = 0.35
VIEWPORT_WH = (1200, 960)


@dataclass
class BattleHPSeries:
    battle_name: str
    run_dir: Path
    mode: str  # "live_trace" | "video" | "npz"
    times: np.ndarray
    hurt_ratio: np.ndarray
    has_bars: np.ndarray
    green: np.ndarray | None = None
    yellow: np.ndarray | None = None
    red: np.ndarray | None = None
    army_ratio: np.ndarray | None = None
    destruction_curve: np.ndarray | None = None
    old_hurt_ratio: np.ndarray | None = None
    old_valid: np.ndarray | None = None
    actions: list[dict] = field(default_factory=list)
    stars: int | None = None
    destruction: int | None = None
    legacy_noisy_npz: bool = False


def measure_cluster_hp_mass_legacy(image: np.ndarray, pre_bgr: np.ndarray, center, radius: float = 72.0) -> dict:
    """Legacy raw-pixel HP estimator (pre-9885cae, commit 093b186) for --compare-old overlays."""
    import cv2

    cx, cy = int(round(center[0])), int(round(center[1]))
    rad = int(round(max(42.0, min(95.0, radius + 18.0))))
    x0, y0 = max(0, cx - rad), max(75, cy - rad)
    x1, y1 = min(image.shape[1], cx + rad), min(820, cy + rad)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return {"green_mass": 0.0, "yellow_mass": 0.0, "red_mass": 0.0, "hurt_mass": 0.0, "hurt_ratio": 0.0, "total_mass": 0.0}

    reg = image[y0:y1, x0:x1]
    pre_reg = pre_bgr[y0:y1, x0:x1]
    diff_pre = np.abs(reg.astype(np.int16) - pre_reg.astype(np.int16)).mean(axis=2)
    h, s, v = cv2.split(cv2.cvtColor(reg, cv2.COLOR_BGR2HSV))
    dark = (v < 108).astype(np.uint8)
    vert_kernel = np.ones((7, 1), dtype=np.uint8)
    near_dark = cv2.dilate(dark, vert_kernel) > 0
    valid = near_dark & (diff_pre >= 18.0)

    green_px = int(np.count_nonzero(
        valid & (
            ((h >= 44) & (h <= 70) & (s >= 140) & (v >= 130))
            | ((h >= 37) & (h <= 70) & (s >= 105) & (v >= 175) & (diff_pre >= 22.0))
        )
    ))
    yellow_px = int(np.count_nonzero(valid & (h >= 19) & (h <= 36) & (s >= 150) & (v >= 165)))
    red_px = int(np.count_nonzero(valid & ((h <= 18) | (h >= 170)) & (s >= 160) & (v >= 140)))

    g_mass = float(green_px) * 1.0
    y_mass = float(yellow_px) * 2.2
    r_mass = float(red_px) * 4.5
    hurt_mass = y_mass + r_mass
    total = g_mass + hurt_mass
    hurt_ratio = (hurt_mass / total) if total >= 35.0 else 0.0
    return {
        "green_mass": round(g_mass, 1),
        "yellow_mass": round(y_mass, 1),
        "red_mass": round(r_mass, 1),
        "hurt_mass": round(hurt_mass, 1),
        "hurt_ratio": round(hurt_ratio, 3),
        "total_mass": round(total, 1),
    }


def _safe_load_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _battle_label(run_dir: Path, title_meta: dict | None = None) -> str:
    if title_meta and title_meta.get("name"):
        return str(title_meta["name"])
    name = run_dir.name
    parent = run_dir.parent.name if run_dir.parent != run_dir else ""
    if parent and parent not in ("runs", ".", ""):
        return f"{parent}/{name}"
    return name


def _extract_meta(run_dir: Path, run_json: dict, title_meta: dict | None = None, npz_data=None) -> tuple[str, int | None, int | None]:
    name = _battle_label(run_dir, title_meta)
    stars = None
    dest = None
    if title_meta:
        if title_meta.get("stars") is not None:
            stars = int(title_meta["stars"])
        if title_meta.get("destruction") is not None:
            dest = int(round(float(title_meta["destruction"])))
    if stars is None and run_json.get("final_stars") is not None:
        try:
            s_val = int(run_json["final_stars"])
            if s_val >= 0:
                stars = s_val
        except (TypeError, ValueError):
            pass
    if dest is None and run_json.get("final_destruction") is not None:
        try:
            d_val = int(round(float(run_json["final_destruction"])))
            if d_val >= 0:
                dest = d_val
        except (TypeError, ValueError):
            pass
    if npz_data is not None:
        if stars is None and "final_stars" in npz_data:
            s_val = int(np.asarray(npz_data["final_stars"]).item())
            if s_val >= 0:
                stars = s_val
        if dest is None and "final_destruction" in npz_data:
            d_val = int(np.asarray(npz_data["final_destruction"]).item())
            if d_val >= 0:
                dest = d_val
    return name, stars, dest


def _resolve_action_style(slot: int, reason: str = "") -> dict | None:
    if slot in ACTION_STYLES:
        return ACTION_STYLES[slot]
    if slot == 14 and "overgrowth" in (reason or "").lower():
        return OVERGROWTH_STYLE
    return None


def _normalize_actions(raw_actions: list[dict] | None, max_t: float) -> list[dict]:
    """Filter and number key spell/hero actions within [0, max_t]."""
    if not raw_actions:
        return []
    out = []
    for a in raw_actions:
        if not isinstance(a, dict):
            continue
        try:
            t = float(a.get("t", -999.0))
            slot = int(a.get("slot", 0))
        except (TypeError, ValueError):
            continue
        reason = str(a.get("reason", ""))
        style = _resolve_action_style(slot, reason)
        if style is None:
            continue
        if t < 0.0 or t > max_t + 0.5:
            continue
        out.append({"t": t, "slot": slot, "reason": reason, "style": style})
    out.sort(key=lambda x: x["t"])

    # Count occurrences per logical label so repeated casts (e.g. Heal 1, Heal 2) are numbered cleanly.
    totals: dict[str, int] = {}
    for ev in out:
        lbl = ev["style"]["label"]
        totals[lbl] = totals.get(lbl, 0) + 1
    seen: dict[str, int] = {}
    for ev in out:
        lbl = ev["style"]["label"]
        short = ev["style"]["short"]
        seen[lbl] = seen.get(lbl, 0) + 1
        if totals[lbl] > 1:
            ev["display"] = f"{lbl} {seen[lbl]}"
            ev["short_display"] = f"{short}{seen[lbl]}"
        else:
            ev["display"] = lbl
            ev["short_display"] = short
    return out


def _actions_from_npz(times: np.ndarray, a_slot: np.ndarray) -> list[dict]:
    """Reconstruct action list from bc-trajectory.npz when run.json actions are absent."""
    events = []
    last_t_by_slot: dict[int, float] = {}
    for t_val, slot_val in zip(times, a_slot):
        slot = int(slot_val)
        if slot == 0 or _resolve_action_style(slot) is None:
            continue
        t = float(t_val)
        # Debounce consecutive frames with same slot within 0.4s
        if slot in last_t_by_slot and (t - last_t_by_slot[slot]) < 0.4:
            continue
        last_t_by_slot[slot] = t
        events.append({"t": t, "slot": slot, "reason": "npz"})
    return events


def _inspect_npz_hurt(npz_path: Path) -> tuple[bool, float]:
    """Return (is_clean, opening_median_hurt) for a bc-trajectory.npz file."""
    if not npz_path.is_file():
        return False, 1.0
    try:
        with np.load(str(npz_path), allow_pickle=True) as z:
            hurt = _extract_npz_hurt_array(z)
            if hurt.size == 0:
                return False, 1.0
            med = float(np.median(hurt[: min(30, hurt.size)]))
            return med < LEGACY_HURT_MEDIAN_THRESHOLD, med
    except Exception:
        return False, 1.0


def _extract_npz_hurt_array(z) -> np.ndarray:
    if "S_extra" in z:
        s_ex = z["S_extra"].astype(np.float32)
        if s_ex.ndim == 4 and s_ex.shape[1] >= 1:
            return np.clip(s_ex[:, 0].max(axis=(1, 2)), 0.0, 1.0)
    if "S_spatial" in z:
        s_sp = z["S_spatial"].astype(np.float32)
        if s_sp.ndim == 4 and s_sp.shape[1] > 8:
            return np.clip(s_sp[:, 8].max(axis=(1, 2)), 0.0, 1.0)
    return np.zeros(0, dtype=np.float32)


def load_series_from_live_trace(
    run_dir: Path,
    hp_trace: list[dict],
    *,
    actions: list[dict] | None = None,
    title_meta: dict | None = None,
    max_sec: float = 65.0,
) -> BattleHPSeries | None:
    run_json = _safe_load_json(run_dir / "run.json")
    name, stars, dest = _extract_meta(run_dir, run_json, title_meta=title_meta)

    rows = []
    for item in hp_trace:
        if not isinstance(item, dict) or "t" not in item:
            continue
        t = float(item["t"])
        if t < 0.0 or t > max_sec:
            continue
        hr = float(np.clip(float(item.get("hurt_ratio", 0.0)), 0.0, 1.0))
        g = float(item.get("green", 0.0) or 0.0)
        y = float(item.get("yellow", 0.0) or 0.0)
        r = float(item.get("red", 0.0) or 0.0)
        ar = item.get("army_ratio")
        d = item.get("destruction")
        rows.append((t, hr, g, y, r, None if ar is None else float(ar), None if d is None else float(d)))

    if not rows:
        return None
    rows.sort(key=lambda x: x[0])

    times = np.array([x[0] for x in rows], dtype=np.float32)
    hurt = np.array([x[1] for x in rows], dtype=np.float32)
    green = np.array([x[2] for x in rows], dtype=np.float32)
    yellow = np.array([x[3] for x in rows], dtype=np.float32)
    red = np.array([x[4] for x in rows], dtype=np.float32)
    has_bars = (green + yellow + red) > 0.0

    army_ratio = None
    if any(x[5] is not None for x in rows):
        army_ratio = np.array([np.nan if x[5] is None else x[5] for x in rows], dtype=np.float32)
    dest_curve = None
    if any(x[6] is not None for x in rows):
        vals = np.array([np.nan if x[6] is None else x[6] for x in rows], dtype=np.float32)
        if np.isfinite(vals).any() and float(np.nanmax(vals)) <= 1.05:
            vals = vals * 100.0
        dest_curve = vals

    if not np.any(has_bars) and army_ratio is not None and np.isfinite(army_ratio).any():
        has_bars = np.nan_to_num(army_ratio, nan=0.0) > 0.03

    raw_actions = actions if actions is not None else run_json.get("actions", [])
    norm_actions = _normalize_actions(raw_actions, max_t=max(float(times[-1]), 1.0))

    return BattleHPSeries(
        battle_name=name,
        run_dir=run_dir,
        mode="live_trace",
        times=times,
        hurt_ratio=hurt,
        has_bars=has_bars,
        green=green,
        yellow=yellow,
        red=red,
        army_ratio=army_ratio,
        destruction_curve=dest_curve,
        actions=norm_actions,
        stars=stars,
        destruction=dest,
        legacy_noisy_npz=False,
    )


def load_series_from_npz(
    run_dir: Path,
    *,
    actions: list[dict] | None = None,
    title_meta: dict | None = None,
    max_sec: float = 65.0,
) -> BattleHPSeries | None:
    npz_path = run_dir / "bc-trajectory.npz"
    if not npz_path.is_file():
        return None
    run_json = _safe_load_json(run_dir / "run.json")

    with np.load(str(npz_path), allow_pickle=True) as z:
        name, stars, dest = _extract_meta(run_dir, run_json, title_meta=title_meta, npz_data=z)
        times = z["times"].astype(np.float32)
        hurt = _extract_npz_hurt_array(z)
        if times.size == 0 or hurt.size == 0:
            return None
        n = min(times.size, hurt.size)
        times = times[:n]
        hurt = hurt[:n]

        opening_med = float(np.median(hurt[: min(30, n)]))
        legacy_noisy = opening_med >= LEGACY_HURT_MEDIAN_THRESHOLD

        s_sp = z["S_spatial"].astype(np.float32)[:n]
        army_mass = s_sp[:, 4].sum(axis=(1, 2))
        ref_mass = float(np.percentile(army_mass[: min(50, n)], 95)) if n > 0 else 1.0
        ref_mass = max(ref_mass, 1e-3)
        army_ratio = np.clip(army_mass / ref_mass, 0.0, 1.0)

        dest_curve = None
        if "S_global" in z:
            s_gl = z["S_global"].astype(np.float32)[:n]
            if s_gl.ndim == 2 and s_gl.shape[1] >= 2:
                dest_curve = np.maximum.accumulate(np.clip(s_gl[:, 1], 0.0, 1.0) * 100.0)

        a_slot = z["a_slot"][:n] if "a_slot" in z else None

    keep = (times >= 0.0) & (times <= max_sec)
    if not np.any(keep):
        return None
    times = times[keep]
    hurt = hurt[keep]
    army_ratio = army_ratio[keep]
    if dest_curve is not None:
        dest_curve = dest_curve[keep]
    has_bars = army_ratio > 0.03

    raw_actions = actions if actions is not None else run_json.get("actions")
    if not raw_actions and a_slot is not None:
        raw_actions = _actions_from_npz(times, a_slot[keep])
    norm_actions = _normalize_actions(raw_actions, max_t=max(float(times[-1]), 1.0))

    return BattleHPSeries(
        battle_name=name,
        run_dir=run_dir,
        mode="npz",
        times=times,
        hurt_ratio=hurt,
        has_bars=has_bars,
        army_ratio=army_ratio,
        destruction_curve=dest_curve,
        actions=norm_actions,
        stars=stars,
        destruction=dest,
        legacy_noisy_npz=legacy_noisy,
    )


def _is_write_step_frame(fr1200: np.ndarray) -> bool:
    """Detect BattleAnnotator.write_step HUD bar ((12,38)-(820,74) solid (20,20,20), gap below at y=75..79)."""
    in_box = float(np.abs(fr1200[68:73, 720:815].astype(np.int16) - 20).mean())
    if in_box >= 4.5:
        return False
    below_box = float(np.abs(fr1200[75:79, 40:780].astype(np.int16) - 20).mean())
    return below_box > 5.5


def _extract_main_wave_info(run_json: dict) -> tuple[list[dict], float | None, float | None, float | None, np.ndarray | None]:
    stages = run_json.get("stages", [])
    t_df = None
    if stages and isinstance(stages[0], dict):
        t_df = stages[0].get("dispatch_started_monotonic_s")
    mw = next((s for s in stages if isinstance(s, dict) and s.get("name") == "main_wave"), None)
    if mw is None:
        return [], t_df, None, None, None
    cmds = mw.get("commands", []) or []
    t_mw_start = mw.get("dispatch_started_monotonic_s")
    t_mw_fin = mw.get("dispatch_finished_monotonic_s")
    pts = []
    for c in cmds:
        if c.get("unit") in ("miner_squad", "hog_squad") and c.get("points"):
            pts.extend(c["points"])
    if not pts:
        for c in cmds:
            if c.get("points"):
                pts.extend(c["points"])
    seed = None
    if pts:
        seed = np.median(np.asarray(pts, dtype=float), axis=0) * np.array([VIEWPORT_WH[0] / 1800.0, VIEWPORT_WH[1] / 1440.0])
    return cmds, t_df, t_mw_start, t_mw_fin, seed


def load_series_from_video(
    run_dir: Path,
    *,
    actions: list[dict] | None = None,
    title_meta: dict | None = None,
    compare_old: bool = False,
    sample_dt: float = 0.2,
    max_sec: float = 65.0,
) -> BattleHPSeries | None:
    import cv2

    repo_root = Path(__file__).resolve().parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    import healing_spell as hs

    video_path = run_dir / "battle_annotated.mp4"
    pre_path = run_dir / "pre.png"
    layout_path = run_dir / "layout.json"
    run_json = _safe_load_json(run_dir / "run.json")
    if not (video_path.is_file() and pre_path.is_file() and layout_path.is_file() and run_json):
        return None

    cmds, t_df, t_mw_start, t_mw_fin, seed = _extract_main_wave_info(run_json)
    if not cmds:
        return None

    layout = _safe_load_json(layout_path)
    pre_bgr = cv2.imread(str(pre_path))
    if pre_bgr is None:
        return None
    pre1200 = cv2.resize(pre_bgr, VIEWPORT_WH, interpolation=cv2.INTER_AREA)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 10.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 10.0
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # Approximate video timestamp of main_wave finish (used to bound alignment search).
    if t_mw_fin is not None and t_df is not None:
        approx_t = max(4.0, float(t_mw_fin - t_df) + 2.0)
    else:
        approx_t = 40.0
    deploy_dur = max(0.5, float(t_mw_fin - t_mw_start)) if (t_mw_fin is not None and t_mw_start is not None) else 2.9

    # Load exact 10Hz closed-loop timestamps from bc-trajectory.npz if present.
    npz_times = None
    npz_path = run_dir / "bc-trajectory.npz"
    if npz_path.is_file():
        try:
            with np.load(str(npz_path), allow_pickle=True) as z:
                if "times" in z and len(z["times"]) > 0:
                    npz_times = z["times"].astype(np.float64)
        except Exception:
            npz_times = None

    # Step 1: Locate main_wave start in the video.
    # Primary: find the first pair of consecutive write_step HUD frames near approx_t.
    search_lo = max(25, int(round((approx_t - 12.0) * fps)))
    search_hi = min(nfr - 1, int(round((approx_t + 16.0) * fps)))
    step0_idx = None
    bar_start_idx = None
    prev_was_step = False

    cap.set(cv2.CAP_PROP_POS_FRAMES, search_lo)
    for idx in range(search_lo, search_hi + 1):
        ok, fr = cap.read()
        if not ok:
            break
        if fr.shape[:2] != (VIEWPORT_WH[1], VIEWPORT_WH[0]):
            fr = cv2.resize(fr, VIEWPORT_WH, interpolation=cv2.INTER_AREA)

        is_step = _is_write_step_frame(fr)
        if step0_idx is None:
            if is_step and prev_was_step:
                step0_idx = idx - 1
            prev_was_step = is_step

        if bar_start_idx is None and seed is not None:
            bars = hs.detect_validated_hp_bars(fr, pre1200, seed, radius=110.0)
            if len(bars) >= 2:
                bar_start_idx = idx

        # Once we have step0_idx (and either bar_start_idx or exact npz_times), we can stop searching.
        if step0_idx is not None and (npz_times is not None or bar_start_idx is not None):
            break

    # Decide frame-to-time alignment strategy:
    #   - Exact NPZ mapping: write_step frames map 1-to-1 to npz_times[k] (zero FPS drift!),
    #     plus ~deploy_dur seconds of pre-step deploying frames right before step0_idx.
    #   - Fallback (no NPZ or unannotated video): anchor on bar_start_idx (or step0_idx/approx_t) at fps.
    use_npz_clock = (step0_idx is not None) and (npz_times is not None) and (len(npz_times) >= 10)

    if use_npz_clock:
        t0_step = float(npz_times[0])
        pre_frames = min(step0_idx - 25, max(0, int(round(t0_step * fps))))
        start_idx = max(25, step0_idx - pre_frames)
    elif step0_idx is not None:
        t0_step = deploy_dur
        pre_frames = min(step0_idx - 25, max(0, int(round(t0_step * fps))))
        start_idx = max(25, step0_idx - pre_frames)
    elif bar_start_idx is not None:
        start_idx = bar_start_idx
        t0_step = 0.0
    else:
        start_idx = max(25, int(round(approx_t * fps)))
        t0_step = 0.0

    # Step 2: Run calibrated HealingWaveTracker + measure_cluster_hp_mass across the battle.
    tracker = hs.HealingWaveTracker(0.0, cmds, layout, pre_bgr=pre1200)
    times_list: list[float] = []
    hurt_list: list[float] = []
    has_bars_list: list[bool] = []
    green_list: list[float] = []
    yellow_list: list[float] = []
    red_list: list[float] = []
    old_hurt_list: list[float] = []
    old_valid_list: list[bool] = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
    step_k = 0
    last_sampled_t = -1e9
    last_center = seed.copy() if seed is not None else np.array([600.0, 480.0])
    min_dt = max(0.05, float(sample_dt) - 1e-4)

    for idx in range(start_idx, nfr):
        ok, fr = cap.read()
        if not ok:
            break
        if fr.shape[:2] != (VIEWPORT_WH[1], VIEWPORT_WH[0]):
            fr = cv2.resize(fr, VIEWPORT_WH, interpolation=cv2.INTER_AREA)

        if use_npz_clock:
            if idx < step0_idx:
                denom = max(1, step0_idx - start_idx)
                t_battle = t0_step * float(idx - start_idx) / float(denom)
            else:
                if not _is_write_step_frame(fr):
                    # Skip frozen Ice Block banner holds or post-battle result frames.
                    if step_k >= len(npz_times):
                        break
                    continue
                if step_k >= len(npz_times):
                    break
                t_battle = float(npz_times[step_k])
                step_k += 1
        elif step0_idx is not None:
            if idx < step0_idx:
                denom = max(1, step0_idx - start_idx)
                t_battle = t0_step * float(idx - start_idx) / float(denom)
            else:
                if not _is_write_step_frame(fr):
                    continue
                t_battle = t0_step + float(step_k) / fps
                step_k += 1
        else:
            t_battle = float(idx - start_idx) / fps

        if t_battle > max_sec + 0.05:
            break
        if (t_battle - last_sampled_t) < min_dt:
            continue
        last_sampled_t = t_battle

        groups = tracker.observe(fr, t_battle)
        if groups:
            g = groups[0]
            center = np.asarray(g["center"], dtype=float)
            last_center = center.copy()
            rad = max(72.0, float(g.get("radius", 72.0)))
            hp_mass = hs.measure_cluster_hp_mass(fr, pre1200, center, radius=rad)
        else:
            center = last_center
            rad = 72.0
            hp_mass = {
                "hurt_ratio": 0.0,
                "bar_counts": {"green": 0.0, "yellow": 0.0, "red": 0.0},
            }

        bc = hp_mass.get("bar_counts", {})
        g_cnt = float(bc.get("green", 0.0))
        y_cnt = float(bc.get("yellow", 0.0))
        r_cnt = float(bc.get("red", 0.0))
        tot_bars = g_cnt + y_cnt + r_cnt

        times_list.append(t_battle)
        hurt_list.append(float(np.clip(hp_mass.get("hurt_ratio", 0.0), 0.0, 1.0)))
        has_bars_list.append(tot_bars > 0.0)
        green_list.append(g_cnt)
        yellow_list.append(y_cnt)
        red_list.append(r_cnt)

        if compare_old:
            old_m = measure_cluster_hp_mass_legacy(fr, pre1200, center, radius=rad)
            old_hurt_list.append(float(np.clip(old_m.get("hurt_ratio", 0.0), 0.0, 1.0)))
            old_valid_list.append(float(old_m.get("total_mass", 0.0)) >= 35.0)

    cap.release()
    if not times_list:
        return None

    name, stars, dest = _extract_meta(run_dir, run_json, title_meta=title_meta)
    times = np.asarray(times_list, dtype=np.float32)
    raw_actions = actions if actions is not None else run_json.get("actions", [])
    norm_actions = _normalize_actions(raw_actions, max_t=max(float(times[-1]), 1.0))

    return BattleHPSeries(
        battle_name=name,
        run_dir=run_dir,
        mode="video",
        times=times,
        hurt_ratio=np.asarray(hurt_list, dtype=np.float32),
        has_bars=np.asarray(has_bars_list, dtype=bool),
        green=np.asarray(green_list, dtype=np.float32),
        yellow=np.asarray(yellow_list, dtype=np.float32),
        red=np.asarray(red_list, dtype=np.float32),
        old_hurt_ratio=np.asarray(old_hurt_list, dtype=np.float32) if compare_old else None,
        old_valid=np.asarray(old_valid_list, dtype=bool) if compare_old else None,
        actions=norm_actions,
        stars=stars,
        destruction=dest,
        legacy_noisy_npz=False,
    )


def load_battle_series(
    run_dir: str | Path,
    *,
    hp_trace: list[dict] | None = None,
    actions: list[dict] | None = None,
    title_meta: dict | None = None,
    source: str = "auto",
    compare_old: bool = False,
    sample_dt: float = 0.2,
    max_sec: float = 65.0,
) -> BattleHPSeries | None:
    """Load a BattleHPSeries according to source='auto'|'video'|'npz' (or live hp_trace)."""
    rdir = Path(run_dir)
    if hp_trace is not None and len(hp_trace) > 0:
        return load_series_from_live_trace(
            rdir, hp_trace, actions=actions, title_meta=title_meta, max_sec=max_sec
        )

    src = (source or "auto").lower().strip()
    if src == "video":
        return load_series_from_video(
            rdir,
            actions=actions,
            title_meta=title_meta,
            compare_old=compare_old,
            sample_dt=sample_dt,
            max_sec=max_sec,
        )
    if src == "npz":
        return load_series_from_npz(rdir, actions=actions, title_meta=title_meta, max_sec=max_sec)

    # Auto mode:
    # 1. If --compare-old requested and video exists -> video mode.
    has_video = (
        (rdir / "battle_annotated.mp4").is_file()
        and (rdir / "pre.png").is_file()
        and (rdir / "layout.json").is_file()
        and (rdir / "run.json").is_file()
    )
    if compare_old and has_video:
        return load_series_from_video(
            rdir,
            actions=actions,
            title_meta=title_meta,
            compare_old=True,
            sample_dt=sample_dt,
            max_sec=max_sec,
        )

    # 2. If run.json contains a recorded live army_hp_trace -> instant clean trace!
    run_json = _safe_load_json(rdir / "run.json")
    embedded_trace = run_json.get("army_hp_trace")
    if isinstance(embedded_trace, list) and len(embedded_trace) >= 3:
        series = load_series_from_live_trace(
            rdir, embedded_trace, actions=actions, title_meta=title_meta, max_sec=max_sec
        )
        if series is not None:
            return series

    # 3. If bc-trajectory.npz exists and is clean (opening median hurt < 0.35) -> npz mode.
    npz_path = rdir / "bc-trajectory.npz"
    if npz_path.is_file():
        is_clean, _ = _inspect_npz_hurt(npz_path)
        if is_clean:
            return load_series_from_npz(rdir, actions=actions, title_meta=title_meta, max_sec=max_sec)

    # 4. If video exists (e.g. legacy noisy npz or missing npz) -> video mode.
    if has_video:
        return load_series_from_video(
            rdir,
            actions=actions,
            title_meta=title_meta,
            compare_old=compare_old,
            sample_dt=sample_dt,
            max_sec=max_sec,
        )

    # 5. Last resort: legacy npz (flagged with [LEGACY NOISY NPZ]).
    if npz_path.is_file():
        return load_series_from_npz(rdir, actions=actions, title_meta=title_meta, max_sec=max_sec)
    return None


def _compute_ema_segments(
    times: np.ndarray,
    values: np.ndarray,
    valid: np.ndarray,
    alpha: float,
    gap_break_s: float,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[tuple[float, float], tuple[float, float]]]]:
    """Compute EMA strictly on valid points, splitting into solid segments and dotted burrowed bridges."""
    alpha = float(np.clip(alpha, 0.05, 1.0))
    idx_valid = np.flatnonzero(valid)
    if idx_valid.size == 0:
        return [], []

    segments: list[tuple[np.ndarray, np.ndarray]] = []
    bridges: list[tuple[tuple[float, float], tuple[float, float]]] = []

    cur_t: list[float] = []
    cur_v: list[float] = []
    ema: float | None = None
    prev_t: float | None = None

    for idx in idx_valid:
        t = float(times[idx])
        v = float(values[idx])
        if prev_t is not None and (t - prev_t) > gap_break_s:
            # Close previous surfaced segment and record dotted bridge across burrowed gap.
            if cur_t:
                segments.append((np.asarray(cur_t, dtype=float), np.asarray(cur_v, dtype=float)))
                last_pt = (cur_t[-1], cur_v[-1])
            else:
                last_pt = None
            # Softly blend into resurfacing value so the curve responds quickly after burrowing.
            ema = 0.65 * v + 0.35 * (ema if ema is not None else v)
            cur_t = [t]
            cur_v = [ema]
            if last_pt is not None:
                bridges.append((last_pt, (t, ema)))
        else:
            ema = v if ema is None else (alpha * v + (1.0 - alpha) * ema)
            cur_t.append(t)
            cur_v.append(ema)
        prev_t = t

    if cur_t:
        segments.append((np.asarray(cur_t, dtype=float), np.asarray(cur_v, dtype=float)))
    return segments, bridges


def _find_burrowed_spans(times: np.ndarray, has_bars: np.ndarray, min_span_s: float = 1.0) -> list[tuple[float, float]]:
    """Find contiguous time spans where has_bars is False for at least min_span_s (between first and last bar)."""
    idx_valid = np.flatnonzero(has_bars)
    if idx_valid.size < 2:
        return []
    spans = []
    for k in range(len(idx_valid) - 1):
        t0 = float(times[idx_valid[k]])
        t1 = float(times[idx_valid[k + 1]])
        if (t1 - t0) >= min_span_s:
            spans.append((t0, t1))
    return spans


def _mode_badge(series: BattleHPSeries) -> str:
    if series.mode == "live_trace":
        return "Live Validated"
    if series.mode == "video":
        return "Video Validated"
    if series.legacy_noisy_npz:
        return "NPZ | LEGACY NOISY NPZ"
    return "NPZ Clean"


def _format_title(series: BattleHPSeries, compact: bool = False) -> str:
    parts = [series.battle_name]
    res_bits = []
    if series.stars is not None:
        res_bits.append(f"{series.stars}-Star")
    if series.destruction is not None:
        res_bits.append(f"{series.destruction}%")
    if res_bits:
        parts.append(" ".join(res_bits))
    if not compact:
        parts.append(f"[{_mode_badge(series)}]")
    elif series.legacy_noisy_npz:
        parts.append("[LEGACY NOISY NPZ]")
    return "  |  ".join(parts)


def _draw_action_markers(
    ax_top,
    actions: list[dict],
    x_max: float,
    *,
    ax_bot=None,
    compact: bool = False,
) -> None:
    """Draw vertical action lines and non-overlapping staggered top badges."""
    if not actions:
        return
    y_tiers = [102.5, 93.0, 83.5] if not compact else [102.0, 90.5, 79.0]
    tier_right_edge = [-1e9] * len(y_tiers)
    char_w = (0.78 if not compact else 0.92) * (max(x_max, 20.0) / 65.0)
    min_pad = (1.6 if not compact else 1.8) * (max(x_max, 20.0) / 65.0)
    font_sz = 7.6 if not compact else 6.8

    for ev in actions:
        t = float(ev["t"])
        st = ev["style"]
        label = ev["short_display"] if compact else ev["display"]

        # Vertical line on top panel (and subtle guide on bottom panel)
        ax_top.axvline(
            t, color=st["color"], linestyle=st["ls"], linewidth=st["lw"], alpha=st["alpha"], zorder=st["z"]
        )
        if ax_bot is not None:
            ax_bot.axvline(
                t, color=st["color"], linestyle=st["ls"], linewidth=max(0.9, st["lw"] * 0.72),
                alpha=st["alpha"] * 0.55, zorder=2
            )

        # Estimate badge half-width in x-axis data units and select first non-overlapping tier.
        badge_w = max(3.0 * (max(x_max, 20.0) / 65.0), len(label) * char_w + min_pad)
        left_x = t - 0.5 * badge_w
        chosen = None
        for ti, right_edge in enumerate(tier_right_edge):
            if left_x >= right_edge:
                chosen = ti
                break
        if chosen is None:
            chosen = int(np.argmin(tier_right_edge))

        # Keep badge center safely inside [0.02 * x_max, 0.98 * x_max]
        bx = float(np.clip(t, 0.025 * x_max + 0.45 * badge_w, x_max - 0.025 * x_max - 0.45 * badge_w))
        if bx - 0.5 * badge_w < tier_right_edge[chosen]:
            bx = min(x_max - 0.5 * badge_w, tier_right_edge[chosen] + 0.5 * badge_w + 0.25)
        tier_right_edge[chosen] = bx + 0.5 * badge_w + 0.35

        by = y_tiers[chosen]
        ax_top.text(
            bx,
            by,
            label,
            fontsize=font_sz,
            fontweight="bold",
            color="#FFFFFF" if st["color"] not in ("#F59E0B", "#06B6D4") else "#0F172A",
            ha="center",
            va="center",
            zorder=8,
            bbox={
                "boxstyle": "round,pad=0.22,rounding_size=0.25",
                "facecolor": st["color"],
                "edgecolor": "#FFFFFF",
                "linewidth": 0.7,
                "alpha": 0.92 if st["alpha"] >= 0.8 else 0.78,
            },
        )


def _plot_top_hp_panel(
    ax,
    series: BattleHPSeries,
    *,
    smooth: float = 0.35,
    compact: bool = False,
    ax_bot=None,
) -> list:
    """Render the top HP (%) panel onto ``ax`` and return legend handles."""
    times = series.times.astype(float)
    hp_pct = np.clip((1.0 - series.hurt_ratio.astype(float)) * 100.0, 0.0, 100.0)
    valid = series.has_bars.astype(bool)
    x_max = max(float(times[-1]) if times.size else 60.0, 10.0)

    # Infer nominal sample step for gap breaking
    dt_med = float(np.median(np.diff(times))) if times.size >= 2 else 0.2
    gap_break_s = max(1.0, dt_med * 4.5)

    # Background style & guides
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, which="major", color="#E2E8F0", linewidth=0.75, zorder=0)
    ax.axhline(80.0, color="#CBD5E1", linestyle=":", linewidth=0.85, zorder=1)
    ax.axhline(50.0, color="#CBD5E1", linestyle=":", linewidth=0.85, zorder=1)

    # Subtle shading for burrowed / no-bar spans (video & live_trace)
    has_burrow_spans = False
    if series.mode in ("video", "live_trace"):
        spans = _find_burrowed_spans(times, valid, min_span_s=max(1.0, gap_break_s))
        for s0, s1 in spans:
            has_burrow_spans = True
            ax.axvspan(s0, s1, color="#E2E8F0", alpha=0.35, linewidth=0.0, zorder=1)
            if ax_bot is not None:
                ax_bot.axvspan(s0, s1, color="#E2E8F0", alpha=0.35, linewidth=0.0, zorder=1)

    # Optional legacy raw-pixel dashed gray comparison curve
    has_old = False
    if series.old_hurt_ratio is not None and series.old_hurt_ratio.size == times.size:
        old_hp = np.clip((1.0 - series.old_hurt_ratio.astype(float)) * 100.0, 0.0, 100.0)
        old_val = series.old_valid if series.old_valid is not None else np.ones(times.size, dtype=bool)
        if np.any(old_val):
            has_old = True
            old_segs, old_bridges = _compute_ema_segments(times, old_hp, old_val, alpha=min(0.4, smooth), gap_break_s=gap_break_s * 1.5)
            for st_t, st_v in old_segs:
                ax.plot(st_t, st_v, color="#64748B", linestyle="--", linewidth=1.35 if not compact else 1.1, alpha=0.72, zorder=3)
            for (x0, y0), (x1, y1) in old_bridges:
                ax.plot([x0, x1], [y0, y1], color="#94A3B8", linestyle=":", linewidth=0.9, alpha=0.45, zorder=2)

    # Raw surfaced scatter points (colored by tier for immediate visual read)
    idx_v = np.flatnonzero(valid)
    if idx_v.size > 0:
        pt_colors = np.where(hp_pct[idx_v] >= 72.0, "#10B981", np.where(hp_pct[idx_v] >= 45.0, "#F59E0B", "#EF4444"))
        ax.scatter(
            times[idx_v],
            hp_pct[idx_v],
            c=pt_colors,
            s=14 if not compact else 8,
            alpha=0.45,
            edgecolors="none",
            zorder=3,
        )

    # Smoothed EMA segments + dotted bridges across burrowed gaps
    segs, bridges = _compute_ema_segments(times, hp_pct, valid, alpha=smooth, gap_break_s=gap_break_s)
    curve_color = "#DC2626" if series.legacy_noisy_npz else "#0F766E"
    for st_t, st_v in segs:
        ax.plot(st_t, st_v, color=curve_color, linewidth=2.2 if not compact else 1.75, alpha=0.96, zorder=4)
        if st_t.size >= 2:
            ax.fill_between(st_t, 0.0, st_v, color=curve_color, alpha=0.08, zorder=2)
    for (x0, y0), (x1, y1) in bridges:
        ax.plot([x0, x1], [y0, y1], color="#64748B", linestyle=":", linewidth=1.15, alpha=0.65, zorder=3)

    # Action vertical lines + non-overlapping badges
    _draw_action_markers(ax, series.actions, x_max=x_max, ax_bot=ax_bot, compact=compact)

    # Legacy noisy NPZ banner inside plot
    if series.legacy_noisy_npz:
        ax.text(
            0.99,
            0.06,
            "WARNING: LEGACY NOISY NPZ (pre-9885cae raw-pixel hurt_ratio)",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0 if not compact else 6.8,
            fontweight="bold",
            color="#991B1B",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "alpha": 0.92},
            zorder=9,
        )

    ax.set_xlim(0.0, x_max)
    ax.set_ylim(0.0, 110.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Est. Army HP (%)", fontsize=9.5 if not compact else 8.5, fontweight="bold", color="#1E293B")
    ax.tick_params(colors="#334155", labelsize=8.5 if not compact else 7.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")

    # Build clean legend handles
    handles = [
        Line2D([0], [0], color=curve_color, lw=2.2, label="Smoothed Est. HP (EMA)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#10B981", markersize=5.5, alpha=0.75, label="Measured Frame"),
    ]
    if has_burrow_spans or bridges:
        handles.append(Patch(facecolor="#E2E8F0", edgecolor="#94A3B8", linestyle=":", label="Burrowed / No Bars"))
    if has_old:
        handles.append(Line2D([0], [0], color="#64748B", lw=1.4, linestyle="--", label="Legacy Raw-Pixel Est."))
    return handles


def _plot_bottom_panel(ax, series: BattleHPSeries) -> None:
    """Render the bottom diagnostic panel (Green/Yellow/Red bar counts OR NPZ army_ratio + destruction)."""
    times = series.times.astype(float)
    x_max = max(float(times[-1]) if times.size else 60.0, 10.0)
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, which="major", color="#E2E8F0", linewidth=0.75, zorder=0)

    if series.mode in ("video", "live_trace") and series.green is not None and series.yellow is not None and series.red is not None:
        g = series.green.astype(float)
        y = series.yellow.astype(float)
        r = series.red.astype(float)
        dt_med = float(np.median(np.diff(times))) if times.size >= 2 else 0.2
        bar_w = max(0.08, min(0.45, dt_med * 0.85))
        ax.bar(times, g, width=bar_w, color="#22C55E", alpha=0.88, label="Green (>=72%)", zorder=3, align="center")
        ax.bar(times, y, width=bar_w, bottom=g, color="#F59E0B", alpha=0.90, label="Yellow (45-72%)", zorder=3, align="center")
        ax.bar(times, r, width=bar_w, bottom=g + y, color="#EF4444", alpha=0.90, label="Red (<45%)", zorder=3, align="center")
        max_bars = float(np.max(g + y + r)) if times.size else 5.0
        ax.set_ylim(0.0, max(4.0, math.ceil(max_bars * 1.18)))
        ax.set_ylabel("HP Bars", fontsize=9.0, fontweight="bold", color="#1E293B")
        ax.legend(loc="upper right", fontsize=7.5, ncol=3, frameon=True, framealpha=0.88, edgecolor="#CBD5E1")
    else:
        if series.army_ratio is not None:
            ar_pct = np.clip(series.army_ratio.astype(float) * 100.0, 0.0, 100.0)
            ax.fill_between(times, 0.0, ar_pct, color="#0EA5E9", alpha=0.22, zorder=2)
            ax.plot(times, ar_pct, color="#0284C7", linewidth=1.6, label="Army Presence (%)", zorder=3)
        if series.destruction_curve is not None:
            dc = np.clip(series.destruction_curve.astype(float), 0.0, 100.0)
            ax.plot(times, dc, color="#6366F1", linestyle="--", linewidth=1.5, label="Destruction (%)", zorder=4)
        ax.set_ylim(0.0, 106.0)
        ax.set_yticks([0, 50, 100])
        ax.set_ylabel("Army / Dest %", fontsize=9.0, fontweight="bold", color="#1E293B")
        ax.legend(loc="upper right", fontsize=7.8, ncol=2, frameon=True, framealpha=0.88, edgecolor="#CBD5E1")

    ax.set_xlim(0.0, x_max)
    ax.set_xlabel("Battle Time After Main Wave (s)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax.tick_params(colors="#334155", labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")


def render_battle_chart(series: BattleHPSeries, out_path: str | Path, *, smooth: float = 0.35) -> Path:
    """Render a clean 2-panel per-battle HP chart PNG and close the figure immediately."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(11.0, 5.5),
        dpi=150,
        sharex=True,
        gridspec_kw={"height_ratios": [2.35, 1.0], "hspace": 0.10},
    )
    try:
        fig.patch.set_facecolor("#FFFFFF")
        handles = _plot_top_hp_panel(ax_top, series, smooth=smooth, compact=False, ax_bot=ax_bot)
        _plot_bottom_panel(ax_bot, series)

        fig.suptitle(
            _format_title(series, compact=False),
            fontsize=11.5,
            fontweight="bold",
            color="#0F172A",
            y=0.975,
        )
        ax_top.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=len(handles),
            fontsize=8.2,
            frameon=False,
            handlelength=2.0,
            columnspacing=1.4,
        )
        fig.subplots_adjust(left=0.075, right=0.98, top=0.875, bottom=0.105)
        fig.savefig(str(out), dpi=150, facecolor="#FFFFFF")
    finally:
        plt.close(fig)
    return out


def render_summary_grid(
    series_list: list[BattleHPSeries],
    out_path: str | Path,
    *,
    smooth: float = 0.35,
    title: str | None = None,
) -> Path | None:
    """Render a multi-battle 2-column comparison grid (summary_grid.png)."""
    if not series_list:
        return None
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    n = len(series_list)
    ncols = 2 if n > 1 else 1
    nrows = math.ceil(n / ncols)
    fig_w = 13.5 if ncols == 2 else 9.0
    fig_h = max(4.8, 3.65 * nrows + 1.25)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(fig_w, fig_h),
        dpi=150,
        squeeze=False,
    )
    try:
        fig.patch.set_facecolor("#FFFFFF")
        legend_handles = []
        seen_labels: set[str] = set()

        for i, ser in enumerate(series_list):
            r, c = divmod(i, ncols)
            ax = axes[r][c]
            h_list = _plot_top_hp_panel(ax, ser, smooth=smooth, compact=True)
            ax.set_title(_format_title(ser, compact=True), fontsize=9.8, fontweight="bold", color="#0F172A", pad=6)
            if r == nrows - 1 or i + ncols >= n:
                ax.set_xlabel("Battle Time After Main Wave (s)", fontsize=8.5, fontweight="bold", color="#1E293B")
            for h in h_list:
                lbl = h.get_label()
                if lbl not in seen_labels:
                    seen_labels.add(lbl)
                    legend_handles.append(h)

        for j in range(n, nrows * ncols):
            r, c = divmod(j, ncols)
            axes[r][c].axis("off")

        grid_title = title or f"Main Army Estimated HP Comparison ({n} Battles)"
        fig.suptitle(
            grid_title,
            fontsize=13.0,
            fontweight="bold",
            color="#0F172A",
            y=1.0 - 0.14 / fig_h,
            va="top",
        )
        if legend_handles:
            fig.legend(
                handles=legend_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 1.0 - 0.44 / fig_h),
                ncol=len(legend_handles),
                fontsize=8.5,
                frameon=False,
                columnspacing=1.5,
            )
            top_margin = 1.0 - 1.12 / fig_h
        else:
            top_margin = 1.0 - 0.78 / fig_h
        bottom_margin = 0.58 / fig_h
        fig.subplots_adjust(
            left=0.06,
            right=0.985,
            top=top_margin,
            bottom=bottom_margin,
            wspace=0.16,
            hspace=0.36,
        )
        fig.savefig(str(out), dpi=150, facecolor="#FFFFFF")
    finally:
        plt.close(fig)
    return out


def save_battle_hp_chart(
    run_dir: str | Path,
    *,
    hp_trace: list[dict] | None = None,
    actions: list[dict] | None = None,
    title_meta: dict | None = None,
    out_path: str | Path | None = None,
    source: str = "auto",
    compare_old: bool = False,
    sample_dt: float = 0.2,
    max_sec: float = 65.0,
    smooth: float = 0.35,
) -> Path | None:
    """Save a per-battle estimated main-army HP chart (callable directly at battle end).

    When ``hp_trace`` is provided (live post-battle hook), renders directly in <0.5s with zero
    video decoding and works even when ``--no-record-bc`` skipped ``bc-trajectory.npz``.
    """
    rdir = Path(run_dir)
    series = load_battle_series(
        rdir,
        hp_trace=hp_trace,
        actions=actions,
        title_meta=title_meta,
        source=source,
        compare_old=compare_old,
        sample_dt=sample_dt,
        max_sec=max_sec,
    )
    if series is None:
        return None
    target = Path(out_path) if out_path is not None else (rdir / "army_hp_curve.png")
    return render_battle_chart(series, target, smooth=smooth)


def discover_battle_dirs(root: str | Path) -> list[Path]:
    """Recursively discover battle directories containing run.json or bc-trajectory.npz."""
    root_p = Path(root)
    if not root_p.is_dir():
        return []
    found: set[Path] = set()
    for fname in ("run.json", "bc-trajectory.npz"):
        for p in root_p.rglob(fname):
            if p.is_file():
                found.add(p.parent)
    return sorted(found, key=lambda p: str(p))


def save_batch_summary_grid(
    run_dirs: str | Path | Iterable[str | Path],
    out_path: str | Path | None = None,
    *,
    source: str = "auto",
    compare_old: bool = False,
    sample_dt: float = 0.2,
    max_sec: float = 65.0,
    smooth: float = 0.35,
    title: str | None = None,
) -> Path | None:
    """Load multiple battle directories (or discover under a single runs_dir) and save summary_grid.png."""
    if isinstance(run_dirs, (str, Path)):
        root_p = Path(run_dirs)
        dirs = discover_battle_dirs(root_p)
        target = Path(out_path) if out_path is not None else (root_p / "summary_grid.png")
    else:
        dirs = [Path(d) for d in run_dirs]
        if not dirs:
            return None
        target = Path(out_path) if out_path is not None else (dirs[0].parent / "summary_grid.png")

    series_list = []
    for d in dirs:
        ser = load_battle_series(
            d, source=source, compare_old=compare_old, sample_dt=sample_dt, max_sec=max_sec
        )
        if ser is not None:
            series_list.append(ser)
    if not series_list:
        return None
    return render_summary_grid(series_list, target, smooth=smooth, title=title)


def _unique_chart_filename(run_dir: Path, all_dirs: list[Path]) -> str:
    base = run_dir.name
    collisions = sum(1 for d in all_dirs if d.name == base)
    if collisions > 1 and run_dir.parent != run_dir:
        slug = f"{run_dir.parent.name}__{base}"
    else:
        slug = base
    safe = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in slug)
    return f"{safe}_hp.png"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plot per-battle estimated main-army HP curves with spell/hero action markers."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir", type=Path, help="Single battle directory.")
    group.add_argument("--runs-dir", type=Path, help="Parent directory to recursively discover battle runs.")
    group.add_argument("--run-dirs", type=Path, nargs="+", help="Explicit list of battle directories.")

    parser.add_argument(
        "--source",
        choices=("auto", "video", "npz"),
        default="auto",
        help="Data source: auto (clean trace/npz, else video), video, or npz.",
    )
    parser.add_argument(
        "--compare-old",
        action="store_true",
        help="In video mode, overlay legacy raw-pixel (1 - old_hurt_ratio) as a dashed gray curve.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for PNG charts (default: <run_dir> for single run, or ./hp_charts for batch).",
    )
    parser.add_argument("--sample-dt", type=float, default=0.2, help="Video sampling interval in seconds (default: 0.2).")
    parser.add_argument("--max-sec", type=float, default=65.0, help="Max seconds after main_wave to plot (default: 65.0).")
    parser.add_argument("--smooth", type=float, default=0.35, help="EMA smoothing alpha on visible-bar points (default: 0.35).")
    args = parser.parse_args(argv)

    if args.run_dir is not None:
        battle_dirs = [args.run_dir]
        is_batch = False
        out_dir = args.out_dir if args.out_dir is not None else args.run_dir
    elif args.runs_dir is not None:
        battle_dirs = discover_battle_dirs(args.runs_dir)
        is_batch = True
        out_dir = args.out_dir if args.out_dir is not None else Path("./hp_charts")
    else:
        battle_dirs = list(args.run_dirs)
        is_batch = True
        out_dir = args.out_dir if args.out_dir is not None else Path("./hp_charts")

    if not battle_dirs:
        print("[plot_army_hp] No battle directories found.", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    rendered_series: list[BattleHPSeries] = []

    for rdir in battle_dirs:
        ser = load_battle_series(
            rdir,
            source=args.source,
            compare_old=args.compare_old,
            sample_dt=args.sample_dt,
            max_sec=args.max_sec,
        )
        if ser is None:
            print(f"[plot_army_hp] SKIP (missing data for source={args.source}): {rdir}")
            continue

        if not is_batch and out_dir.resolve() == rdir.resolve():
            chart_path = out_dir / "army_hp_curve.png"
        elif not is_batch:
            chart_path = out_dir / _unique_chart_filename(rdir, battle_dirs)
        else:
            chart_path = out_dir / _unique_chart_filename(rdir, battle_dirs)

        render_battle_chart(ser, chart_path, smooth=args.smooth)
        rendered_series.append(ser)
        print(
            f"[plot_army_hp] Saved {chart_path}  "
            f"(mode={ser.mode}, pts={len(ser.times)}, bars_frames={int(ser.has_bars.sum())}, "
            f"actions={len(ser.actions)}, legacy_npz={ser.legacy_noisy_npz})"
        )

    if not rendered_series:
        print("[plot_army_hp] No charts were generated.", file=sys.stderr)
        return 1

    if is_batch and len(rendered_series) >= 2:
        grid_path = out_dir / "summary_grid.png"
        render_summary_grid(rendered_series, grid_path, smooth=args.smooth)
        print(f"[plot_army_hp] Saved summary grid: {grid_path} ({len(rendered_series)} battles)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
