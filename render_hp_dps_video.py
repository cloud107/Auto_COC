"""Render a human-inspectable HD audit video visualizing Army HP recognition, burrow/occlusion state, and live incoming DPS.

Designed to let a human visually inspect frame-by-frame:
  1. Every detected troop HP bar (with 3x magnified army inset):
       - Readable HP bars boxed in Green/Yellow/Red with measured `XX%` fill fraction
       - Clipped/occluded green stubs boxed in Gray with `OCC` (used for localization only, never fake-healthy)
  2. Explicit state distinction:
       - [HEALTHY] (confirmed readable bars, low hurt_ratio)
       - [DAMAGED] (confirmed readable bars, real damage)
       - [BURROWED / OCCLUDED] (0 readable bars -> HP=UNKNOWN, showing last valid HP, age, and decayed confidence)
  3. Live incoming ground DPS targeting the army cluster:
       - Red lines from unfrozen AoE/Splash defenses, orange lines from Single-target defenses, cyan lines if frozen
       - Synchronized scrolling Army HP + Burrow-band & Incoming DPS strip at the bottom.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from battle_grid_state import BattlefieldGridEncoder, GuardianTracker, estimate_army_incoming_dps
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


def _load_capture(ep_dir: Path) -> tuple[Path, list[float], float, list[dict], list[dict]]:
    """Return (video_path, frame_timestamps_s, main_wave_t0, main_wave_commands, spell_events)."""
    rj = json.loads((ep_dir / "run.json").read_text(encoding="utf-8"))
    mw_stage = next((s for s in rj.get("stages", []) if s.get("name") == "main_wave"), None)
    mw_cmds = mw_stage.get("commands", []) if mw_stage else []

    raw_vid = ep_dir / "battle.mp4"
    ann_vid = ep_dir / "battle_annotated.mp4"
    vid_path = raw_vid if raw_vid.exists() else ann_vid
    if not vid_path.exists():
        raise FileNotFoundError(f"No battle.mp4 or battle_annotated.mp4 in {ep_dir}")

    cap = cv2.VideoCapture(str(vid_path))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    cap.release()

    ft_path = ep_dir / "frame-times.json"
    if ft_path.exists():
        raw_ft = json.loads(ft_path.read_text(encoding="utf-8"))
        if isinstance(raw_ft, list) and len(raw_ft) >= 2:
            t0 = float(mw_stage["dispatch_started_monotonic_s"]) if (mw_stage and "dispatch_started_monotonic_s" in mw_stage) else float(raw_ft[0])
            times_rel = [float(t) - t0 for t in raw_ft]
        else:
            times_rel = [i / fps for i in range(n_frames)]
    else:
        times_rel = [i / fps for i in range(n_frames)]

    # Extract spell casts (Heal 11, Freeze 12, Rage 17, Overgrowth 18, Tome 9, RC 10) for chart markers & freeze suppression
    spell_events: list[dict] = []
    # Check both Stage 2 actions list and legacy healing_spell report format
    for act in rj.get("actions", []):
        if act.get("phase") == "CLOSED_LOOP_MICRO" or act.get("slot") in (9, 10, 11, 12, 17, 18):
            spell_events.append({
                "t": float(act.get("t", 0.0)),
                "slot": int(act.get("slot", 0)),
                "grid": act.get("grid"),
            })
    for hc in rj.get("healing_casts", []):
        if "t" in hc or "elapsed_s" in hc:
            spell_events.append({
                "t": float(hc.get("elapsed_s", hc.get("t", 0.0))),
                "slot": 11,
                "grid": None,
            })
    return vid_path, times_rel, 0.0, mw_cmds, spell_events


def _draw_bottom_panel(
    width: int,
    height: int,
    t_hist: list[float],
    hp_valid_hist: list[bool],
    hp_meas_hist: list[float | None],
    eff_hp_hist: list[float],
    dps_tot_hist: list[float],
    dps_spl_hist: list[float],
    cur_t: float,
    t_max: float,
    spell_events: list[dict],
) -> np.ndarray:
    panel = np.full((height, width, 3), (22, 24, 28), dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 58, 20, 32, 30
    half_w = width // 2
    t_span = max(10.0, t_max)

    def _tx(t_val: float, x0: int, pw: int) -> int:
        return int(round(x0 + np.clip(t_val / t_span, 0.0, 1.0) * pw))

    # --- LEFT CHART: Army HP (%) + Burrowed/Occluded Bands ---
    lx0, lw = pad_l, half_w - pad_l - pad_r
    ly0, lh = pad_t, height - pad_t - pad_b
    cv2.rectangle(panel, (lx0, ly0), (lx0 + lw, ly0 + lh), (32, 35, 42), -1)
    cv2.rectangle(panel, (lx0, ly0), (lx0 + lw, ly0 + lh), (70, 75, 85), 1)
    cv2.putText(panel, "Army HP (%) | Green/Yel/Red=Measured | Gray Band=Burrowed/Occluded | Cyan=Conf-Hold",
                (lx0, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 230, 240), 1, cv2.LINE_AA)

    for pct in (0, 25, 50, 75, 100):
        yy = int(round(ly0 + lh * (1.0 - pct / 100.0)))
        cv2.line(panel, (lx0, yy), (lx0 + lw, yy), (48, 52, 60), 1)
        cv2.putText(panel, f"{pct}%", (lx0 - 44, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 160, 175), 1)

    # Shade burrowed/occluded spans
    for i in range(len(t_hist)):
        if not hp_valid_hist[i]:
            x1 = _tx(t_hist[i], lx0, lw)
            x2 = _tx(t_hist[i + 1] if i + 1 < len(t_hist) else t_hist[i] + 0.12, lx0, lw)
            cv2.rectangle(panel, (x1, ly0 + 1), (max(x1 + 1, x2), ly0 + lh - 1), (48, 56, 72), -1)

    # Spell markers
    sp_cols = {9: (40, 150, 255), 11: (0, 210, 255), 12: (255, 220, 80), 17: (220, 80, 240), 18: (90, 210, 90)}
    sp_lbls = {9: "Tome", 11: "Heal", 12: "Frz", 17: "Rage", 18: "OG"}
    for se in spell_events:
        st = se["t"]
        sl = se["slot"]
        if 0.0 <= st <= t_span and sl in sp_cols:
            sx = _tx(st, lx0, lw)
            cv2.line(panel, (sx, ly0), (sx, ly0 + lh), sp_cols[sl], 1)
            cv2.putText(panel, sp_lbls[sl], (sx + 2, ly0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, sp_cols[sl], 1)

    # Confidence-decayed effective HP line (100*(1-effective_hurt)) in cyan
    pts_eff = []
    for t_v, e_hp in zip(t_hist, eff_hp_hist):
        pts_eff.append((_tx(t_v, lx0, lw), int(round(ly0 + lh * (1.0 - np.clip(e_hp, 0.0, 100.0) / 100.0)))))
    if len(pts_eff) >= 2:
        cv2.polylines(panel, [np.array(pts_eff, np.int32)], False, (235, 195, 70), 1, cv2.LINE_AA)

    # Measured HP dots colored by tier
    prev_m = None
    for t_v, is_v, m_hp in zip(t_hist, hp_valid_hist, hp_meas_hist):
        if is_v and m_hp is not None:
            px = _tx(t_v, lx0, lw)
            py = int(round(ly0 + lh * (1.0 - np.clip(m_hp, 0.0, 100.0) / 100.0)))
            col = (80, 235, 100) if m_hp >= 72.0 else ((40, 210, 255) if m_hp >= 45.0 else (60, 75, 255))
            if prev_m is not None and (t_v - prev_m[2]) <= 0.6:
                cv2.line(panel, (prev_m[0], prev_m[1]), (px, py), (120, 240, 160), 2, cv2.LINE_AA)
            cv2.circle(panel, (px, py), 2, col, -1)
            prev_m = (px, py, t_v)
        else:
            prev_m = None

    cx_l = _tx(cur_t, lx0, lw)
    cv2.line(panel, (cx_l, ly0), (cx_l, ly0 + lh), (255, 255, 255), 1)

    # --- RIGHT CHART: Live Incoming DPS (Total + Splash/AoE) ---
    rx0, rw = half_w + pad_l, width - (half_w + pad_l) - pad_r
    ry0, rh = pad_t, height - pad_t - pad_b
    cv2.rectangle(panel, (rx0, ry0), (rx0 + rw, ry0 + rh), (32, 35, 42), -1)
    cv2.rectangle(panel, (rx0, ry0), (rx0 + rw, ry0 + rh), (70, 75, 85), 1)
    cv2.putText(panel, "Incoming Local DPS | Orange=Total Ground DPS | Red Fill=AoE/Splash DPS",
                (rx0, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 230, 240), 1, cv2.LINE_AA)

    dps_ceil = max(1000.0, float(max(dps_tot_hist, default=0.0)) * 1.15)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = int(round(ry0 + rh * (1.0 - frac)))
        cv2.line(panel, (rx0, yy), (rx0 + rw, yy), (48, 52, 60), 1)
        cv2.putText(panel, f"{int(round(dps_ceil * frac))}", (rx0 - 46, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 160, 175), 1)

    if len(t_hist) >= 2:
        pts_spl = [(_tx(t_hist[0], rx0, rw), ry0 + rh)]
        pts_tot = []
        for t_v, dtot, dspl in zip(t_hist, dps_tot_hist, dps_spl_hist):
            px = _tx(t_v, rx0, rw)
            py_t = int(round(ry0 + rh * (1.0 - np.clip(dtot / dps_ceil, 0.0, 1.0))))
            py_s = int(round(ry0 + rh * (1.0 - np.clip(dspl / dps_ceil, 0.0, 1.0))))
            pts_tot.append((px, py_t))
            pts_spl.append((px, py_s))
        pts_spl.append((_tx(t_hist[-1], rx0, rw), ry0 + rh))
        fill_ov = panel.copy()
        cv2.fillPoly(fill_ov, [np.array(pts_spl, np.int32)], (45, 50, 195))
        panel = cv2.addWeighted(fill_ov, 0.55, panel, 0.45, 0.0)
        cv2.polylines(panel, [np.array(pts_spl[1:-1], np.int32)], False, (70, 85, 255), 2, cv2.LINE_AA)
        cv2.polylines(panel, [np.array(pts_tot, np.int32)], False, (40, 180, 255), 2, cv2.LINE_AA)

    cx_r = _tx(cur_t, rx0, rw)
    cv2.line(panel, (cx_r, ry0), (cx_r, ry0 + rh), (255, 255, 255), 1)

    # X-axis time ticks on both charts
    step_s = 10
    for ts in range(0, int(t_span) + 1, step_s):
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

    vid_path, times_rel, _, mw_cmds, spell_events = _load_capture(ep_dir)
    cap = cv2.VideoCapture(str(vid_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    tracker = HealingWaveTracker(0.0, mw_cmds, layout, pre_bgr=pre_bgr)

    out_w, out_h = VIEWPORT[0], VIEWPORT[1] + 240
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(min(12.0, fps)), (out_w, out_h))

    t_max = min(max_seconds, float(times_rel[-1]) if times_rel else n_frames / fps)
    t_hist: list[float] = []
    hp_valid_hist: list[bool] = []
    hp_meas_hist: list[float | None] = []
    eff_hp_hist: list[float] = []
    dps_tot_hist: list[float] = []
    dps_spl_hist: list[float] = []

    stats = {"frames": 0, "healthy": 0, "damaged": 0, "burrowed": 0, "unseen": 0, "occ_bars_total": 0, "valid_bars_total": 0.0}
    font = cv2.FONT_HERSHEY_SIMPLEX

    for fi in range(n_frames):
        ok, fr = cap.read()
        if not ok:
            break
        t_rel = float(times_rel[fi]) if fi < len(times_rel) else (fi / fps)
        if t_rel < 0.0:
            continue
        if t_rel > max_seconds:
            break
        if fr.shape[:2] != VIEWPORT[::-1]:
            fr = cv2.resize(fr, VIEWPORT, interpolation=cv2.INTER_AREA)

        tr, gray = cam.align(fr)
        # Reconstruct active Freeze (12) / Overgrowth (18) spells for accurate DPS suppression
        active_spells = []
        for se in spell_events:
            sl = se["slot"]
            if sl in (12, 18) and se.get("grid") is not None:
                dur = 5.5 if sl == 12 else 26.0
                if se["t"] <= t_rel <= se["t"] + dur:
                    active_spells.append({
                        "slot": sl,
                        "tile": se["grid"],
                        "radius": 3.8 if sl == 12 else 4.8,
                        "end": se["t"] + dur,
                        "duration": dur,
                    })

        if tr is not None and gray is not None:
            encoder.update_alive_buildings(t_rel + 34.0, tr, gray)
        g_tile = None
        if gtrack is not None and tr is not None:
            gf, _ = gtrack.observe(fr, t_rel + 34.0, transform=tr, shrine_alive=(encoder.guardian.alive if encoder.guardian else True))
            if gf is not None:
                g_tile = encoder.viewport_to_tile(gf)
            elif encoder.guardian is not None:
                encoder.guardian.alive = False

        groups = tracker.observe(fr, t_rel, transform=tr, warden_alive=True)
        vis = fr.copy()
        inv = cv2.invertAffineTransform(tr) if tr is not None else None

        army_tile = None
        hp_mass = None
        if groups:
            g0 = groups[0]
            cx, cy = float(g0["center"][0]), float(g0["center"][1])
            rad = float(g0["radius"])
            hp_mass = g0["hp_mass"]
            c_ref = (inv @ np.r_[cx, cy, 1.0]) if inv is not None else np.array([cx, cy])
            army_tile = encoder.viewport_to_tile(c_ref)
        else:
            cx, cy, rad = 600.0, 480.0, 50.0

        dps_info = estimate_army_incoming_dps(
            encoder.buildings,
            army_tile,
            active_spells=active_spells,
            now=t_rel,
            live_guardian_tile=g_tile,
            guardian_name=(encoder.guardian.name if encoder.guardian else None),
            guardian_alive=bool(encoder.guardian is not None and encoder.guardian.alive),
        )

        # 1. Draw live incoming DPS firing lines from defenses to army centroid
        if groups:
            ac_i = (int(round(cx)), int(round(cy)))
            for att in dps_info["attackers"]:
                dp = encoder.tile_to_viewport(att["tile"], transform=tr)
                dp_i = (int(round(dp[0])), int(round(dp[1])))
                sname = SHORT_DEF_NAMES.get(att["name"], att["name"][:4].upper())
                if att["frozen"]:
                    cv2.line(vis, dp_i, ac_i, (255, 225, 90), 1, cv2.LINE_AA)
                    cv2.circle(vis, dp_i, 7, (255, 225, 90), 2)
                    cv2.putText(vis, f"{sname} FRZ", (dp_i[0] + 8, dp_i[1] - 4), font, 0.38, (255, 225, 90), 1, cv2.LINE_AA)
                elif att["is_splash"]:
                    cv2.line(vis, dp_i, ac_i, (55, 65, 255), 2, cv2.LINE_AA)
                    cv2.circle(vis, dp_i, 8, (55, 65, 255), 2)
                    cv2.putText(vis, f"{sname} {int(att['dps'])}", (dp_i[0] + 8, dp_i[1] - 4), font, 0.40, (90, 120, 255), 2, cv2.LINE_AA)
                else:
                    cv2.line(vis, dp_i, ac_i, (40, 175, 255), 1, cv2.LINE_AA)
                    cv2.circle(vis, dp_i, 6, (40, 175, 255), 2)
                    cv2.putText(vis, f"{sname} {int(att['dps'])}", (dp_i[0] + 8, dp_i[1] - 4), font, 0.38, (60, 200, 255), 1, cv2.LINE_AA)

        # 2. Draw army cluster circle + Warden marker + every single detected HP bar
        bar_detail = hp_mass.get("bars_detail", []) if hp_mass else []
        if groups:
            st_lbl = hp_mass["hp_status"]
            ring_col = (
                (70, 235, 95) if st_lbl == "HEALTHY"
                else (40, 210, 255) if (st_lbl == "DAMAGED" and hp_mass["hurt_ratio"] < 0.55)
                else (60, 70, 255) if st_lbl == "DAMAGED"
                else (215, 165, 95)
            )
            cv2.circle(vis, (int(round(cx)), int(round(cy))), int(round(rad)), ring_col, 2, cv2.LINE_AA)
            cv2.drawMarker(vis, (int(round(cx)), int(round(cy))), ring_col, cv2.MARKER_CROSS, 14, 2)
            vx, vy = float(groups[0]["velocity"][0]), float(groups[0]["velocity"][1])
            if math.hypot(vx, vy) >= 8.0:
                cv2.arrowedLine(
                    vis,
                    (int(round(cx)), int(round(cy))),
                    (int(round(cx + vx * 0.6)), int(round(cy + vy * 0.6))),
                    (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.28,
                )
            if groups[0].get("warden") is not None:
                wx, wy = groups[0]["warden"]
                cv2.circle(vis, (int(round(wx)), int(round(wy))), 18, (255, 240, 120), 2, cv2.LINE_AA)
                cv2.putText(vis, "GW", (int(round(wx)) - 12, int(round(wy)) - 22), font, 0.45, (255, 240, 120), 2)

            for bx, by, bw, bh, tier, est_cnt, hp_f, readable in bar_detail:
                if readable:
                    bcol = (70, 240, 90) if tier == "green" else ((35, 215, 255) if tier == "yellow" else (55, 70, 255))
                    cv2.rectangle(vis, (bx - 1, by - 1), (bx + bw + 1, by + bh + 1), bcol, 2)
                else:
                    cv2.rectangle(vis, (bx - 1, by - 1), (bx + bw + 1, by + bh + 1), (190, 190, 190), 1)

        # 3. Top-right 3x Zoom-In Inset around Army Cluster so every HP bar pixel & % is human-verifiable!
        inset_sz = 270
        half_crop = inset_sz // 6  # 45px radius -> 90x90 -> 3x = 270x270
        ix0 = int(np.clip(round(cx) - half_crop, 0, VIEWPORT[0] - 2 * half_crop))
        iy0 = int(np.clip(round(cy) - half_crop, 0, VIEWPORT[1] - 2 * half_crop))
        crop_raw = fr[iy0:iy0 + 2 * half_crop, ix0:ix0 + 2 * half_crop]
        zoom = cv2.resize(crop_raw, (inset_sz, inset_sz), interpolation=cv2.INTER_NEAREST)
        for bx, by, bw, bh, tier, est_cnt, hp_f, readable in bar_detail:
            zx = (bx - ix0) * 3
            zy = (by - iy0) * 3
            zw = bw * 3
            zh = bh * 3
            if -10 <= zx <= inset_sz and -10 <= zy <= inset_sz:
                if readable:
                    bcol = (70, 240, 90) if tier == "green" else ((35, 215, 255) if tier == "yellow" else (55, 70, 255))
                    cv2.rectangle(zoom, (zx - 1, zy - 1), (zx + zw + 1, zy + zh + 1), bcol, 2)
                    lbl = f"{int(round(hp_f * 100))}%"
                    cv2.putText(zoom, lbl, (max(2, zx), max(13, zy - 4)), font, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(zoom, lbl, (max(2, zx), max(13, zy - 4)), font, 0.44, bcol, 1, cv2.LINE_AA)
                else:
                    cv2.rectangle(zoom, (zx - 1, zy - 1), (zx + zw + 1, zy + zh + 1), (200, 200, 200), 1)
                    cv2.putText(zoom, "OCC", (max(2, zx), max(13, zy - 4)), font, 0.40, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(zoom, "OCC", (max(2, zx), max(13, zy - 4)), font, 0.40, (210, 210, 210), 1, cv2.LINE_AA)
        # Paste inset at top-right with crisp border
        px_in, py_in = VIEWPORT[0] - inset_sz - 12, 12
        cv2.rectangle(vis, (px_in - 3, py_in - 3), (px_in + inset_sz + 3, py_in + inset_sz + 24), (20, 22, 26), -1)
        vis[py_in + 22:py_in + 22 + inset_sz, px_in:px_in + inset_sz] = zoom
        cv2.rectangle(vis, (px_in - 2, py_in + 21), (px_in + inset_sz + 1, py_in + 22 + inset_sz), (200, 210, 225), 1)
        cv2.putText(vis, "3x ARMY ZOOM (%=Readable, OCC=Occluded)", (px_in + 4, py_in + 15), font, 0.37, (235, 240, 245), 1, cv2.LINE_AA)

        # 4. Top-left crisp status HUD card
        cv2.rectangle(vis, (10, 10), (685, 118), (18, 20, 26), -1)
        cv2.rectangle(vis, (10, 10), (685, 118), (80, 90, 105), 1)
        if hp_mass is not None:
            st_lbl = hp_mass["hp_status"]
            if st_lbl == "HEALTHY":
                badge_bg, badge_fg = (35, 140, 50), (255, 255, 255)
                hp_line = f"HP={hp_mass['est_hp_pct']:.0f}%  hurt={hp_mass['hurt_ratio']:.2f}  valid_bars={hp_mass['valid_bars']:.0f}  occ={hp_mass['occluded_bars']}  conf=1.00"
                stats["healthy"] += 1
            elif st_lbl == "DAMAGED":
                badge_bg = (30, 130, 195) if hp_mass["hurt_ratio"] < 0.55 else (40, 45, 200)
                badge_fg = (255, 255, 255)
                hp_line = f"HP={hp_mass['est_hp_pct']:.0f}%  hurt={hp_mass['hurt_ratio']:.2f}  valid_bars={hp_mass['valid_bars']:.0f}  occ={hp_mass['occluded_bars']}  conf=1.00"
                stats["damaged"] += 1
            elif st_lbl == "BURROWED_OR_OCCLUDED":
                badge_bg, badge_fg = (135, 95, 55), (255, 255, 255)
                lhp = f"{hp_mass['last_valid_hp_pct']:.0f}%" if hp_mass["last_valid_hp_pct"] is not None else "?"
                hp_line = f"HP=UNKNOWN  last={lhp}  age={hp_mass['hurt_age_s']:.1f}s  eff_hurt={hp_mass['effective_hurt']:.2f}  conf={hp_mass['hp_conf']:.2f}  occ={hp_mass['occluded_bars']}"
                stats["burrowed"] += 1
            else:
                badge_bg, badge_fg = (75, 75, 85), (220, 220, 220)
                hp_line = "HP=UNSEEN (waiting for first readable troop bar)"
                stats["unseen"] += 1
            stats["occ_bars_total"] += int(hp_mass.get("occluded_bars", 0))
            stats["valid_bars_total"] += float(hp_mass.get("valid_bars", 0.0))
        else:
            st_lbl, badge_bg, badge_fg = "NO_TRACK", (75, 75, 85), (220, 220, 220)
            hp_line = "Waiting for main wave tracker"

        cv2.rectangle(vis, (18, 18), (242, 46), badge_bg, -1)
        cv2.putText(vis, st_lbl, (26, 38), font, 0.52, badge_fg, 2, cv2.LINE_AA)
        trk_src = groups[0]["source"] if groups else "none"
        cv2.putText(vis, f"t=+{t_rel:4.1f}s | track={trk_src}", (254, 38), font, 0.52, (220, 230, 240), 1, cv2.LINE_AA)
        cv2.putText(vis, hp_line, (20, 72), font, 0.50, (240, 245, 250), 1, cv2.LINE_AA)

        dps_col = (70, 90, 255) if dps_info["splash_dps"] >= 350 else ((40, 195, 255) if dps_info["total_dps"] >= 300 else (150, 230, 170))
        cv2.putText(
            vis,
            f"Incoming DPS: {dps_info['total_dps']:5.0f}  (Splash/AoE: {dps_info['splash_dps']:4.0f} | Attackers: {dps_info['n_attackers']} | Frozen: {dps_info['n_frozen']})",
            (20, 102), font, 0.50, dps_col, 2, cv2.LINE_AA,
        )

        # Record telemetry history & draw bottom scrolling strip
        t_hist.append(t_rel)
        is_v = bool(hp_mass and hp_mass["hp_valid"])
        hp_valid_hist.append(is_v)
        hp_meas_hist.append(hp_mass["est_hp_pct"] if is_v else None)
        eff_hp_hist.append(100.0 * (1.0 - float(hp_mass["effective_hurt"])) if hp_mass else 100.0)
        dps_tot_hist.append(float(dps_info["total_dps"]))
        dps_spl_hist.append(float(dps_info["splash_dps"]))

        bottom = _draw_bottom_panel(
            out_w, 240, t_hist, hp_valid_hist, hp_meas_hist, eff_hp_hist,
            dps_tot_hist, dps_spl_hist, t_rel, t_max, spell_events,
        )
        frame_out = np.vstack([vis, bottom])
        writer.write(frame_out)
        stats["frames"] += 1

    cap.release()
    writer.release()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ep_dir", type=Path, help="Episode directory containing pre.png, layout.json, run.json, battle.mp4")
    parser.add_argument("--out", type=Path, required=True, help="Output MP4 path")
    parser.add_argument("--max-seconds", type=float, default=65.0)
    args = parser.parse_args()
    stats = render_audit_video(args.ep_dir, args.out, max_seconds=args.max_seconds)
    print(f"[HP-DPS-VIDEO] Rendered -> {args.out} | stats={stats}", flush=True)


if __name__ == "__main__":
    main()
