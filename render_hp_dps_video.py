"""Render human-inspectable HD audit videos for Army Localization + Live Incoming DPS + Leaky Damage-Load Integral (Ch 8).

Supports both raw `battle.mp4` captures (e.g. `captures/miner-hog-healing-two-live03`) and full Stage 1/2
`battle_annotated.mp4` runs (e.g. `runs/val-dev4-stage2-rl4b-all9/layout-05-r01`), automatically syncing
funnel building destruction before main-wave start.

Visualizes frame-by-frame:
  1. Army localization (Ch 4): green bars used strictly for centroid lock + Warden aura + velocity vector
  2. Live incoming ground DPS: Red lines = unfrozen AoE/Splash, Orange = Single-target, Cyan = Frozen/Overgrown (0 DPS)
  3. Smooth 4.5s leaky Damage-Load Integral (`Ch 8`, [0, 1]) with:
       - Red-shaded Recommended Heal Zone (>= 0.50)
       - Gold band during Grand Warden Eternal Tome invulnerability (rapid decay to 0)
       - Yellow-green band during Active Healing Spell coverage (rapid suppression)
       - Zero flicker during Miner burrowing or explosions!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from battle_grid_state import (
    ArmyDamageLoadTracker,
    BattlefieldGridEncoder,
    GuardianTracker,
    detect_enemy_hero_bars,
    estimate_army_incoming_dps,
)
from dragon_ice_block import BattleCamera, VIEWPORT
from grid_projection import projection_for_viewport
from healing_spell import HealingWaveTracker


SHORT_DEF_NAMES = {
    "scattershot": "SCAT",
    "firespitter": "FS",
    "multi_archer_tower": "MAT",
    "ricochet_cannon": "RICO",
    "inferno_tower": "INF",
    "super_wizard_tower": "SWIZ",
    "wizard_tower": "WIZ",
    "bomb_tower": "BOMB",
    "mortar": "MORT",
    "revenge_tower": "REV",
    "firecracker_tower": "FCRK",
    "spiky_tower": "SPIK",
    "monolith": "MONO",
    "multi_gear_tower": "GEAR",
    "x_bow": "XBOW",
    "hidden_tesla": "TESLA",
    "builder_hut": "HUT",
    "guardian_smasher": "G-SMASH",
    "guardian_longshot": "G-LONG",
    "guardian_log_thrower": "G-LOG",
    "guardian_live": "GUARD",
    "enemy_hero": "HERO",
}


def _find_calibration(root: Path) -> Path:
    for cand in (
        root / "artifacts" / "hud-reference" / "calibration.json",
        root / "calibration.json",
    ):
        if cand.exists():
            return cand
    found = sorted(root.rglob("calibration.json"))
    if not found:
        raise FileNotFoundError("Could not locate calibration.json")
    return found[0]


def _is_write_step_frame(fr: np.ndarray) -> bool:
    """Detect battle_annotator.write_step frames (thin dark top bar y=6..24, no wide banner at y=50..80)."""
    return float(fr[6:24, 10:350].mean()) < 58.0 and float(fr[50:80, 200:700].mean()) > 52.0


def _load_capture(ep_dir: Path) -> dict:
    """Inspect episode directory and return unified video/timeline/spell metadata."""
    rj = json.loads((ep_dir / "run.json").read_text(encoding="utf-8"))
    mw_stage = next((s for s in rj.get("stages", []) if s.get("name") == "main_wave"), None)
    mw_cmds = mw_stage.get("commands", []) if mw_stage else []

    raw_vid = ep_dir / "battle.mp4"
    ann_vid = ep_dir / "battle_annotated.mp4"
    is_annotated = (not raw_vid.exists()) and ann_vid.exists()
    vid_path = raw_vid if raw_vid.exists() else ann_vid
    if not vid_path.exists():
        raise FileNotFoundError(f"No battle.mp4 or battle_annotated.mp4 in {ep_dir}")

    cap = cv2.VideoCapture(str(vid_path))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0

    # Extract spell & hero ability events
    spell_events: list[dict] = []
    for act in rj.get("actions", []):
        if act.get("phase") == "CLOSED_LOOP_MICRO":
            spell_events.append({
                "t": float(act.get("t", 0.0)),
                "slot": int(act.get("slot", 0)),
                "grid": act.get("grid"),
            })
    if mw_stage and isinstance(mw_stage.get("healing"), dict):
        for hc in mw_stage["healing"].get("casts", []):
            if "t" in hc or "elapsed_s" in hc:
                spell_events.append({
                    "t": float(hc.get("elapsed_s", hc.get("t", 0.0))),
                    "slot": 11,
                    "grid": hc.get("grid"),
                })

    funnel_indices: list[int] = []
    mw_indices: list[int] = []
    mw_times: list[float] = []

    if not is_annotated:
        ft_path = ep_dir / "frame-times.json"
        if ft_path.exists():
            raw_ft = json.loads(ft_path.read_text(encoding="utf-8"))
            t0 = (
                float(mw_stage["dispatch_started_monotonic_s"])
                if (mw_stage and "dispatch_started_monotonic_s" in mw_stage)
                else float(raw_ft[0])
            )
            for i in range(min(n_frames, len(raw_ft))):
                tr = float(raw_ft[i]) - t0
                if tr >= 0.0:
                    mw_indices.append(i)
                    mw_times.append(tr)
        else:
            mw_indices = list(range(n_frames))
            mw_times = [i / fps for i in range(n_frames)]
    else:
        # Locate write_step frames inside battle_annotated.mp4 (skipping 2.5s pre banner + funnel + decision banners)
        step_idxs = []
        for fi in range(n_frames):
            ok, fr = cap.read()
            if not ok:
                break
            if _is_write_step_frame(fr):
                step_idxs.append(fi)
        if not step_idxs:
            raise RuntimeError(f"Could not find CLOSED_LOOP_MICRO frames in {vid_path}")
        fi_mw0 = step_idxs[0]
        funnel_indices = list(range(25, fi_mw0, 4))
        mw_indices = step_idxs

        # Align step frames cleanly onto exact main-wave clock from npz or army_hp_trace
        npz_path = ep_dir / "bc-trajectory.npz"
        if npz_path.exists():
            z = np.load(npz_path, allow_pickle=True)
            t_arr = z["times"].astype(float)
            t_start, t_end = float(t_arr[0]), float(t_arr[-1])
        else:
            tr_list = rj.get("army_hp_trace", [])
            if len(tr_list) >= 2:
                t_start, t_end = float(tr_list[0]["t"]), float(tr_list[-1]["t"])
            else:
                t_start, t_end = 0.0, len(step_idxs) / max(1.0, fps)
        n_s = max(1, len(step_idxs) - 1)
        mw_times = [t_start + (t_end - t_start) * (k / n_s) for k in range(len(step_idxs))]

    cap.release()
    return {
        "vid_path": vid_path,
        "fps": fps,
        "is_annotated": is_annotated,
        "mw_cmds": mw_cmds,
        "spell_events": spell_events,
        "funnel_indices": funnel_indices,
        "mw_indices": mw_indices,
        "mw_times": mw_times,
        "final_stars": rj.get("final_stars"),
        "final_destruction": rj.get("final_destruction"),
    }


def _draw_bottom_panel(
    width: int,
    height: int,
    t_hist: list[float],
    dps_tot_hist: list[float],
    dps_spl_hist: list[float],
    dps_eff_hist: list[float],
    load_hist: list[float],
    tome_hist: list[bool],
    heal_hist: list[bool],
    cur_t: float,
    t_max: float,
    spell_events: list[dict],
    heal_thresh: float = 0.50,
    burst_dps_thresh: float = 850.0,
) -> np.ndarray:
    panel = np.full((height, width, 3), (20, 22, 26), dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 58, 18, 32, 30
    half_w = width // 2
    t_span = max(10.0, t_max)

    def _tx(t_val: float, x0: int, pw: int) -> int:
        return int(round(x0 + np.clip(t_val / t_span, 0.0, 1.0) * pw))

    sp_cols = {9: (40, 185, 255), 10: (255, 165, 65), 11: (50, 235, 195), 12: (255, 225, 85), 17: (225, 85, 240), 18: (80, 210, 90)}
    sp_lbls = {9: "Tome", 10: "RC", 11: "Heal", 12: "Frz", 17: "Rage", 18: "OG"}

    # --- LEFT CHART: Gated Damage-Load Integral (Ch 8, exposure_norm [0..1]) + Recommended Heal Zone ---
    lx0, lw = pad_l, half_w - pad_l - pad_r
    ly0, lh = pad_t, height - pad_t - pad_b
    cv2.rectangle(panel, (lx0, ly0), (lx0 + lw, ly0 + lh), (30, 33, 40), -1)

    y_thresh = int(round(ly0 + lh * (1.0 - heal_thresh)))
    zone_ov = panel.copy()
    cv2.rectangle(zone_ov, (lx0 + 1, ly0 + 1), (lx0 + lw - 1, y_thresh), (38, 38, 125), -1)
    panel = cv2.addWeighted(zone_ov, 0.45, panel, 0.55, 0.0)

    # Shaded protection bands: Gold=Warden Tome invulnerable, Green=Active Heal
    for i in range(len(t_hist)):
        x1 = _tx(t_hist[i], lx0, lw)
        x2 = _tx(t_hist[i + 1] if i + 1 < len(t_hist) else t_hist[i] + 0.15, lx0, lw)
        if tome_hist[i]:
            cv2.rectangle(panel, (x1, ly0 + 1), (max(x1 + 1, x2), ly0 + lh - 1), (35, 115, 165), -1)
        elif heal_hist[i]:
            cv2.rectangle(panel, (x1, ly0 + 1), (max(x1 + 1, x2), ly0 + lh - 1), (45, 115, 70), -1)

    cv2.rectangle(panel, (lx0, ly0), (lx0 + lw, ly0 + lh), (72, 78, 90), 1)
    cv2.putText(
        panel,
        "Gated Damage Load (Ch 8, Heal) | Red>=0.50 Heal Zone | Gold=Tome | Green=Heal",
        (lx0, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (225, 232, 242), 1, cv2.LINE_AA,
    )

    for v_tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        yy = int(round(ly0 + lh * (1.0 - v_tick)))
        col_g = (95, 100, 220) if abs(v_tick - heal_thresh) < 1e-3 else (46, 50, 58)
        cv2.line(panel, (lx0, yy), (lx0 + lw, yy), col_g, 1)
        cv2.putText(panel, f"{v_tick:.2f}", (lx0 - 44, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (150, 160, 175), 1)
    cv2.putText(panel, "HEAL ZONE (>=0.50)", (lx0 + 8, ly0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (145, 155, 255), 1)

    for se in spell_events:
        st, sl = se["t"], se["slot"]
        if 0.0 <= st <= t_span and sl in sp_cols:
            sx = _tx(st, lx0, lw)
            cv2.line(panel, (sx, ly0), (sx, ly0 + lh), sp_cols[sl], 1)
            cv2.putText(panel, sp_lbls[sl], (sx + 2, ly0 + lh - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, sp_cols[sl], 1)

    if len(t_hist) >= 2:
        pts_ld = [
            (_tx(t_v, lx0, lw), int(round(ly0 + lh * (1.0 - np.clip(lv, 0.0, 1.0)))))
            for t_v, lv in zip(t_hist, load_hist)
        ]
        cv2.polylines(panel, [np.array(pts_ld, np.int32)], False, (255, 235, 95), 2, cv2.LINE_AA)

    cx_l = _tx(cur_t, lx0, lw)
    cv2.line(panel, (cx_l, ly0), (cx_l, ly0 + lh), (255, 255, 255), 1)

    # --- RIGHT CHART: Instantaneous Total / Splash DPS + Recommended Tome/Rage Burst Peak Zone ---
    rx0, rw = half_w + pad_l, width - (half_w + pad_l) - pad_r
    ry0, rh = pad_t, height - pad_t - pad_b
    cv2.rectangle(panel, (rx0, ry0), (rx0 + rw, ry0 + rh), (30, 33, 40), -1)

    dps_ceil = max(1200.0, float(max(dps_tot_hist, default=0.0)) * 1.15)
    y_burst = int(round(ry0 + rh * (1.0 - np.clip(burst_dps_thresh / dps_ceil, 0.0, 1.0))))
    burst_ov = panel.copy()
    cv2.rectangle(burst_ov, (rx0 + 1, ry0 + 1), (rx0 + rw - 1, y_burst), (35, 80, 130), -1)
    panel = cv2.addWeighted(burst_ov, 0.42, panel, 0.58, 0.0)

    cv2.rectangle(panel, (rx0, ry0), (rx0 + rw, ry0 + rh), (72, 78, 90), 1)
    cv2.putText(
        panel,
        "Instant DPS (Tome/Rage) | Orange=Total | Red=Splash | Amber Zone>=850 Peak",
        (rx0, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (225, 232, 242), 1, cv2.LINE_AA,
    )

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = int(round(ry0 + rh * (1.0 - frac)))
        cv2.line(panel, (rx0, yy), (rx0 + rw, yy), (46, 50, 58), 1)
        cv2.putText(panel, f"{int(round(dps_ceil * frac))}", (rx0 - 46, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 160, 175), 1)
    cv2.line(panel, (rx0, y_burst), (rx0 + rw, y_burst), (60, 180, 255), 1)
    cv2.putText(panel, "TOME/RAGE PEAK (>=850 DPS)", (rx0 + 8, ry0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (95, 210, 255), 1)

    if len(t_hist) >= 2:
        pts_spl = [(_tx(t_hist[0], rx0, rw), ry0 + rh)]
        pts_tot = []
        pts_eff = []
        for t_v, dtot, dspl, deff in zip(t_hist, dps_tot_hist, dps_spl_hist, dps_eff_hist):
            px = _tx(t_v, rx0, rw)
            pts_tot.append((px, int(round(ry0 + rh * (1.0 - np.clip(dtot / dps_ceil, 0.0, 1.0))))))
            pts_spl.append((px, int(round(ry0 + rh * (1.0 - np.clip(dspl / dps_ceil, 0.0, 1.0))))))
            pts_eff.append((px, int(round(ry0 + rh * (1.0 - np.clip(deff / dps_ceil, 0.0, 1.0))))))
        pts_spl.append((_tx(t_hist[-1], rx0, rw), ry0 + rh))
        ov = panel.copy()
        cv2.fillPoly(ov, [np.array(pts_spl, np.int32)], (45, 50, 195))
        panel = cv2.addWeighted(ov, 0.52, panel, 0.48, 0.0)
        cv2.polylines(panel, [np.array(pts_spl[1:-1], np.int32)], False, (75, 90, 255), 2, cv2.LINE_AA)
        cv2.polylines(panel, [np.array(pts_tot, np.int32)], False, (40, 175, 255), 2, cv2.LINE_AA)
        cv2.polylines(panel, [np.array(pts_eff, np.int32)], False, (70, 235, 255), 1, cv2.LINE_AA)

    for se in spell_events:
        st, sl = se["t"], se["slot"]
        if 0.0 <= st <= t_span and sl in sp_cols:
            sx = _tx(st, rx0, rw)
            cv2.line(panel, (sx, ry0), (sx, ry0 + rh), sp_cols[sl], 1)
            cv2.putText(panel, sp_lbls[sl], (sx + 2, ry0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.34, sp_cols[sl], 1)

    cx_r = _tx(cur_t, rx0, rw)
    cv2.line(panel, (cx_r, ry0), (cx_r, ry0 + rh), (255, 255, 255), 1)

    for ts in range(0, int(t_span) + 1, 10):
        for x0, pw in ((lx0, lw), (rx0, rw)):
            tx = _tx(float(ts), x0, pw)
            cv2.putText(panel, f"{ts}s", (tx - 8, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 170, 185), 1)
    return panel


def render_audit_video(ep_dir: Path, out_mp4: Path, *, max_seconds: float = 65.0) -> dict:
    root = Path(__file__).resolve().parent
    layout = json.loads((ep_dir / "layout.json").read_text(encoding="utf-8"))
    profiles = json.loads((root / "th19-defense-ranges.json").read_text(encoding="utf-8"))["defenses"]
    cal = json.loads(_find_calibration(root).read_text(encoding="utf-8"))

    pre_img = Image.open(ep_dir / "pre.png").convert("RGB")
    pre_bgr = cv2.resize(cv2.cvtColor(np.asarray(pre_img), cv2.COLOR_RGB2BGR), VIEWPORT, interpolation=cv2.INTER_AREA)
    norm_grid = projection_for_viewport(cal, 1000, 800)
    cam = BattleCamera(pre_bgr)
    encoder = BattlefieldGridEncoder(layout, profiles, norm_grid, pre_img, cam.reference)
    gtrack = GuardianTracker(encoder.tile_to_viewport(encoder.guardian.tile), pre_bgr) if encoder.guardian is not None else None

    meta = _load_capture(ep_dir)
    cap = cv2.VideoCapture(str(meta["vid_path"]))

    # Pre-warm alive-building & Guardian state across funnel frames when rendering full Stage 1/2 annotated videos
    funnel_idxs = meta["funnel_indices"]
    if funnel_idxs:
        for k, fi in enumerate(funnel_idxs):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if not ok:
                continue
            if fr.shape[:2] != VIEWPORT[::-1]:
                fr = cv2.resize(fr, VIEWPORT, interpolation=cv2.INTER_AREA)
            t_b = 34.0 * (k / max(1, len(funnel_idxs) - 1))
            tr, gray = cam.align(fr)
            if tr is not None and gray is not None:
                encoder.update_alive_buildings(t_b, tr, gray)
            if gtrack is not None and tr is not None:
                gtrack.observe(fr, t_b, transform=tr, shrine_alive=(encoder.guardian.alive if encoder.guardian else True))

    mw_indices = meta["mw_indices"]
    mw_times = meta["mw_times"]
    spell_events = meta["spell_events"]
    tracker = HealingWaveTracker(0.0, meta["mw_cmds"], layout, pre_bgr=pre_bgr)
    dmg_tracker = ArmyDamageLoadTracker()

    out_fps = float(np.clip(meta["fps"], 8.0, 12.0))
    out_w, out_h = VIEWPORT[0], VIEWPORT[1] + 250
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h))

    t_max = min(max_seconds, float(mw_times[-1]) if mw_times else 60.0)
    t_hist: list[float] = []
    dps_tot_hist: list[float] = []
    dps_spl_hist: list[float] = []
    dps_eff_hist: list[float] = []
    load_hist: list[float] = []
    tome_hist: list[bool] = []
    heal_hist: list[bool] = []

    tome_events = [se["t"] for se in spell_events if se["slot"] == 9]
    stats = {"frames": 0, "heal_rec_frames": 0, "tome_frames": 0, "under_heal_frames": 0, "max_dps": 0.0, "max_load": 0.0}
    font = cv2.FONT_HERSHEY_SIMPLEX

    for fi, t_rel in zip(mw_indices, mw_times):
        if t_rel > max_seconds:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            break
        if fr.shape[:2] != VIEWPORT[::-1]:
            fr = cv2.resize(fr, VIEWPORT, interpolation=cv2.INTER_AREA)

        t_clock = t_rel + 34.0
        tr, gray = cam.align(fr)

        # Build active spells (Heal 11, Freeze 12, Overgrowth 18) for exact DPS suppression & Heal decay
        active_spells = []
        for se in spell_events:
            sl = se["slot"]
            if sl in (11, 12, 18) and se.get("grid") is not None:
                dur = 12.0 if sl == 11 else (5.5 if sl == 12 else 26.0)
                rad = 5.0 if sl == 11 else (3.8 if sl == 12 else 4.8)
                if se["t"] <= t_rel <= se["t"] + dur:
                    active_spells.append({
                        "slot": sl,
                        "tile": se["grid"],
                        "radius": rad,
                        "end": se["t"] + dur,
                        "duration": dur,
                    })

        warden_tome_active = any(t0 <= t_rel <= t0 + 8.0 for t0 in tome_events)

        if tr is not None and gray is not None:
            encoder.update_alive_buildings(t_clock, tr, gray)
        g_tile = None
        if gtrack is not None and tr is not None:
            gf, _ = gtrack.observe(fr, t_clock, transform=tr, shrine_alive=(encoder.guardian.alive if encoder.guardian else True))
            if gf is not None:
                g_tile = encoder.viewport_to_tile(gf)
            elif encoder.guardian is not None:
                encoder.guardian.alive = False

        groups = tracker.observe(fr, t_rel, transform=tr, warden_alive=True)
        vis = fr.copy()
        inv = cv2.invertAffineTransform(tr) if tr is not None else None

        army_tile = None
        army_tiles = []
        pack_centers_vp = []
        if groups:
            for g_i in groups:
                gcx, gcy = float(g_i["center"][0]), float(g_i["center"][1])
                pack_centers_vp.append((gcx, gcy))
                c_ref = (inv @ np.r_[gcx, gcy, 1.0]) if inv is not None else np.array([gcx, gcy])
                army_tiles.append(encoder.viewport_to_tile(c_ref))
            army_tile = army_tiles[0]
            cx, cy = pack_centers_vp[0]
            rad = float(groups[0]["radius"])
        else:
            cx, cy, rad = 600.0, 480.0, 50.0

        # Detect badge-verified defending Enemy Heroes & unlabeled Guardians near any active army pack
        enemy_tiles = []
        if pack_centers_vp:
            pts_scan = list(pack_centers_vp)
            if encoder.guardian is not None:
                pts_scan.append(tuple(encoder.tile_to_viewport(encoder.guardian.tile, transform=tr)))
            lo = np.rint(np.min(pts_scan, axis=0) - 200).astype(int)
            hi = np.rint(np.max(pts_scan, axis=0) + 200).astype(int)
            roi_eh = (max(0, lo[0]), max(75, lo[1]), min(VIEWPORT[0], hi[0]), min(820, hi[1]))
            for ex, ey in detect_enemy_hero_bars(fr, pre_bgr, roi_eh):
                pt = inv @ np.r_[ex, ey, 1.0] if inv is not None else np.array([ex, ey])
                enemy_tiles.append(encoder.viewport_to_tile(pt))

        dps_info = estimate_army_incoming_dps(
            encoder.buildings,
            army_tile,
            army_tiles=army_tiles,
            active_spells=active_spells,
            now=t_rel,
            live_guardian_tile=g_tile,
            guardian_name=(encoder.guardian.name if encoder.guardian else None),
            guardian_alive=bool(encoder.guardian is not None and encoder.guardian.alive),
            enemy_hero_tiles=enemy_tiles,
        )
        dstate = dmg_tracker.update(
            t_rel,
            dps_info,
            army_tile=army_tile,
            active_spells=active_spells,
            warden_tome_active=warden_tome_active,
        )

        # 0. Draw live Town Hall 9.0-tile Overgrowth exclusion dashed circle (auto-lifts once TH falls!)
        th_b = next((b for b in encoder.buildings if b.is_town_hall and b.alive), None)
        if th_b is not None:
            th_c, th_r = float(th_b.tile[0]), float(th_b.tile[1])
            n_seg = 64
            ring_pts = [
                tuple(np.rint(encoder.tile_to_viewport(
                    (th_c + 9.0 * math.cos(2.0 * math.pi * k / n_seg), th_r + 9.0 * math.sin(2.0 * math.pi * k / n_seg)),
                    transform=tr,
                )).astype(int))
                for k in range(n_seg + 1)
            ]
            for k in range(0, n_seg, 2):
                cv2.line(vis, ring_pts[k], ring_pts[k + 1], (75, 235, 255), 2, cv2.LINE_AA)
            th_vp = tuple(np.rint(encoder.tile_to_viewport((th_c, th_r), transform=tr)).astype(int))
            cv2.drawMarker(vis, th_vp, (75, 235, 255), cv2.MARKER_DIAMOND, 12, 2)
            lbl_pt = ring_pts[n_seg * 3 // 4]
            cv2.putText(vis, "OG NO-TH (9t)", (lbl_pt[0] - 46, max(135, lbl_pt[1] - 8)), font, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, "OG NO-TH (9t)", (lbl_pt[0] - 46, max(135, lbl_pt[1] - 8)), font, 0.44, (75, 235, 255), 1, cv2.LINE_AA)

        # 1. Draw active spell rings on battlefield (Heal=gold, Freeze=cyan, Overgrowth=green)
        for sp in active_spells:
            sp_px = encoder.tile_to_viewport(sp["tile"], transform=tr)
            sp_i = (int(round(sp_px[0])), int(round(sp_px[1])))
            r_px = int(round(sp["radius"] * 18.0))
            if sp["slot"] == 11:
                cv2.circle(vis, sp_i, r_px, (60, 235, 195), 2, cv2.LINE_AA)
                cv2.putText(vis, "HEAL", (sp_i[0] - 18, sp_i[1] - r_px - 4), font, 0.45, (60, 235, 195), 2)
            elif sp["slot"] == 12:
                cv2.circle(vis, sp_i, r_px, (255, 225, 85), 2, cv2.LINE_AA)
                cv2.putText(vis, "FRZ", (sp_i[0] - 14, sp_i[1] - r_px - 4), font, 0.42, (255, 225, 85), 2)
            elif sp["slot"] == 18:
                cv2.circle(vis, sp_i, r_px, (80, 210, 90), 2, cv2.LINE_AA)
                cv2.putText(vis, "OG", (sp_i[0] - 10, sp_i[1] - r_px - 4), font, 0.42, (80, 210, 90), 2)

        # 2. Draw live incoming DPS targeting lines from defenses/Guardian to the EXACT hit army subgroup!
        if pack_centers_vp:
            for att in dps_info["attackers"]:
                t_idx = int(att.get("target_idx", 0))
                tx_c, ty_c = pack_centers_vp[t_idx] if 0 <= t_idx < len(pack_centers_vp) else pack_centers_vp[0]
                ac_i = (int(round(tx_c)), int(round(ty_c)))
                dp = encoder.tile_to_viewport(att["tile"], transform=tr)
                dp_i = (int(round(dp[0])), int(round(dp[1])))
                sname = SHORT_DEF_NAMES.get(att["name"], att["name"][:5].upper())
                if att["frozen"]:
                    cv2.line(vis, dp_i, ac_i, (255, 225, 90), 1, cv2.LINE_AA)
                    cv2.circle(vis, dp_i, 7, (255, 225, 90), 2)
                    cv2.putText(vis, f"{sname} FRZ", (dp_i[0] + 8, dp_i[1] - 4), font, 0.38, (255, 225, 90), 1, cv2.LINE_AA)
                elif att["is_splash"]:
                    is_g = att["name"].startswith("guardian")
                    col_sp = (255, 55, 235) if is_g else (55, 65, 255)
                    cv2.line(vis, dp_i, ac_i, col_sp, 3 if is_g else 2, cv2.LINE_AA)
                    cv2.circle(vis, dp_i, 10 if is_g else 8, col_sp, 2)
                    cv2.putText(vis, f"{sname} {int(att['dps'])}", (dp_i[0] + 10, dp_i[1] - 4), font, 0.44 if is_g else 0.40, col_sp, 2, cv2.LINE_AA)
                else:
                    cv2.line(vis, dp_i, ac_i, (40, 175, 255), 1, cv2.LINE_AA)
                    cv2.circle(vis, dp_i, 6, (40, 175, 255), 2)
                    cv2.putText(vis, f"{sname} {int(att['dps'])}", (dp_i[0] + 8, dp_i[1] - 4), font, 0.38, (60, 200, 255), 1, cv2.LINE_AA)

        # 3. Draw primary + secondary split army rings + velocity arrow + Warden halo + localization bar dots
        if groups:
            st_lbl = dstate["status"]
            ring_col = (
                (40, 200, 255) if st_lbl == "INVULN_TOME"
                else (60, 235, 180) if st_lbl == "UNDER_HEAL"
                else (60, 75, 255) if st_lbl == "HEAL_RECOMMENDED"
                else (40, 195, 255) if st_lbl == "MODERATE_FIRE"
                else (80, 235, 110)
            )
            for gi_idx, g_item in enumerate(groups):
                gcx, gcy = int(round(g_item["center"][0])), int(round(g_item["center"][1]))
                grad = int(round(g_item["radius"]))
                if gi_idx == 0:
                    cv2.circle(vis, (gcx, gcy), grad, ring_col, 3 if st_lbl in ("HEAL_RECOMMENDED", "INVULN_TOME") else 2, cv2.LINE_AA)
                    cv2.drawMarker(vis, (gcx, gcy), ring_col, cv2.MARKER_CROSS, 14, 2)
                    vx, vy = float(g_item["velocity"][0]), float(g_item["velocity"][1])
                    if math.hypot(vx, vy) >= 8.0:
                        cv2.arrowedLine(
                            vis, (gcx, gcy), (int(round(gcx + vx * 0.6)), int(round(gcy + vy * 0.6))),
                            (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.28,
                        )
                else:
                    sub_col = (240, 190, 60)
                    cv2.circle(vis, (gcx, gcy), grad, sub_col, 2, cv2.LINE_AA)
                    cv2.putText(vis, f"SUB#{gi_idx + 1}", (gcx - 20, gcy - grad - 5), font, 0.42, sub_col, 2)
                for bpt in g_item.get("bars", []):
                    bx, by = int(round(bpt["point"][0])), int(round(bpt["point"][1]))
                    cv2.circle(vis, (bx, by), 3, (90, 255, 110), -1)
            if groups[0].get("warden") is not None:
                wx, wy = groups[0]["warden"]
                cv2.circle(vis, (int(round(wx)), int(round(wy))), 18, (255, 240, 120), 2, cv2.LINE_AA)
                cv2.putText(vis, "GW", (int(round(wx)) - 12, int(round(wy)) - 22), font, 0.45, (255, 240, 120), 2)

        # 4. Top-Left Crisp Telemetry Card (Status Badge + Damage Load Gauge Bar + Live DPS)
        cv2.rectangle(vis, (10, 10), (740, 124), (18, 20, 26), -1)
        cv2.rectangle(vis, (10, 10), (740, 124), (82, 92, 108), 1)
        st_lbl = dstate["status"]
        badge_map = {
            "INVULN_TOME": ((30, 145, 210), "INVULN: WARDEN TOME"),
            "UNDER_HEAL": ((45, 155, 95), "PROTECTED: UNDER HEAL"),
            "HEAL_RECOMMENDED": ((40, 45, 210), "HEAL RECOMMENDED"),
            "MODERATE_FIRE": ((30, 130, 195), "MODERATE FIRE"),
            "SAFE_LOW_FIRE": ((38, 138, 56), "SAFE / LOW FIRE"),
        }
        badge_bg, badge_txt = badge_map[st_lbl]
        cv2.rectangle(vis, (18, 18), (272, 46), badge_bg, -1)
        cv2.putText(vis, badge_txt, (26, 38), font, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

        trk_src = groups[0]["source"] if groups else "none"
        n_loc = len(groups[0].get("bars", [])) if groups else 0
        cv2.putText(vis, f"t=+{t_rel:4.1f}s | track={trk_src} (loc_bars={n_loc})", (284, 38), font, 0.50, (220, 230, 240), 1, cv2.LINE_AA)

        # Damage Load horizontal progress gauge [0..1] with 0.50 threshold marker
        dl = float(dstate["damage_load"])
        cv2.putText(vis, f"Damage Load (Ch 8): {dl:.2f}", (20, 74), font, 0.52, (240, 245, 250), 1, cv2.LINE_AA)
        gx0, gy0, gw, gh = 248, 58, 320, 20
        cv2.rectangle(vis, (gx0, gy0), (gx0 + gw, gy0 + gh), (42, 46, 56), -1)
        fill_w = int(round(np.clip(dl, 0.0, 1.0) * gw))
        bar_col = (55, 70, 255) if dl >= 0.50 else ((40, 195, 255) if dl >= 0.25 else (80, 230, 110))
        if fill_w > 0:
            cv2.rectangle(vis, (gx0, gy0), (gx0 + fill_w, gy0 + gh), bar_col, -1)
        # 0.50 Heal threshold tick
        tx_half = gx0 + gw // 2
        cv2.line(vis, (tx_half, gy0 - 3), (tx_half, gy0 + gh + 3), (255, 255, 255), 2)
        cv2.rectangle(vis, (gx0, gy0), (gx0 + gw, gy0 + gh), (150, 160, 175), 1)
        cv2.putText(vis, "0.50 Heal", (tx_half + 6 + gw // 2, 74), font, 0.44, (190, 200, 220), 1)

        dps_col = (70, 90, 255) if dstate["splash_dps"] >= 350 else ((40, 195, 255) if dstate["total_dps"] >= 300 else (150, 230, 170))
        cv2.putText(
            vis,
            f"DPS: Total={dstate['total_dps']:4.0f} | Splash={dstate['splash_dps']:4.0f} | Single={dstate['single_dps']:3.0f} | Eff={dstate['eff_dps']:4.0f} | Atk={dps_info['n_attackers']} Frz={dps_info['n_frozen']}",
            (20, 108), font, 0.48, dps_col, 2, cv2.LINE_AA,
        )

        # Stats & History
        stats["frames"] += 1
        stats["max_dps"] = max(stats["max_dps"], float(dstate["total_dps"]))
        stats["max_load"] = max(stats["max_load"], dl)
        if dstate["heal_recommended"]:
            stats["heal_rec_frames"] += 1
        if dstate["under_tome"]:
            stats["tome_frames"] += 1
        if dstate["under_heal"]:
            stats["under_heal_frames"] += 1

        t_hist.append(t_rel)
        dps_tot_hist.append(float(dstate["total_dps"]))
        dps_spl_hist.append(float(dstate["splash_dps"]))
        dps_eff_hist.append(float(dstate["eff_dps"]))
        load_hist.append(dl)
        tome_hist.append(bool(dstate["under_tome"]))
        heal_hist.append(bool(dstate["under_heal"]))

        bottom = _draw_bottom_panel(
            out_w, 250, t_hist, dps_tot_hist, dps_spl_hist, dps_eff_hist,
            load_hist, tome_hist, heal_hist, t_rel, t_max, spell_events,
        )
        writer.write(np.vstack([vis, bottom]))

    cap.release()
    writer.release()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ep_dir", type=Path, help="Episode directory containing pre.png, layout.json, run.json, battle*.mp4")
    parser.add_argument("--out", type=Path, required=True, help="Output MP4 path")
    parser.add_argument("--max-seconds", type=float, default=65.0)
    args = parser.parse_args()
    stats = render_audit_video(args.ep_dir, args.out, max_seconds=args.max_seconds)
    print(f"[DPS-LOAD-VIDEO] Rendered -> {args.out} | stats={stats}", flush=True)


if __name__ == "__main__":
    main()
