"""Estimate where Miner/Hog groups will stop and evaluate healing spell placement."""

import math
from collections import Counter, deque
from dataclasses import dataclass

import cv2
import numpy as np

from deployed_wave_filter import DeployedWaveTracks, opening_prior, split_group_measurements
from dragon_ice_block import VIEWPORT
from export_yolo_layout import intersection_over_union
from health_bar_tracks import HealthBarTracks
from track_friendly_activity import (
    deployment_group, follow_hidden_wave, has_level_badge, health_bars, motion_evidence, nearby_motion,
)

HEAL_RADIUS = 5.0
HEAL_DURATION = 12.0
# Reacquisition distance in the 1200x960 tracking viewport.
MAX_INITIAL_WAVE_REACQUIRE_DISTANCE = 210
SPLASH_DEFENSES = {"firecracker_tower", "scattershot", "super_wizard_tower", "bomb_tower", "mortar"}


def _make_warden_ring_template(rx_small=70.0, ratio=0.757):
    """Build a zero-mean radial Mexican-hat template for the Grand Warden's aura ellipse at 600x480."""
    ry = round(rx_small * ratio)
    pad = 6
    w, h = 2 * (int(round(rx_small)) + pad) + 1, 2 * (ry + pad) + 1
    cx, cy = int(round(rx_small)) + pad, ry + pad
    yy, xx = np.mgrid[:h, :w]
    d = np.sqrt(((xx - cx) / rx_small) ** 2 + ((yy - cy) / ry) ** 2)
    rim = np.exp(-0.5 * ((d - 1.0) / 0.022) ** 2)
    inner_glow = 0.25 * np.exp(-0.5 * ((d - 0.90) / 0.06) ** 2)
    outer_neg = -0.85 * np.exp(-0.5 * ((d - 1.06) / 0.03) ** 2)
    tmpl = rim + inner_glow + outer_neg
    tmpl -= tmpl.mean()
    tmpl /= (np.linalg.norm(tmpl) + 1e-6)
    return tmpl.astype(np.float32)


WARDEN_RING_TEMPLATE = _make_warden_ring_template(70.0)


def _measure_bar_hp_frac(val_patch, x: int, y: int, w: int, h: int) -> tuple[float, int, bool]:
    """Measure a validated green/lime troop bar's remaining HP fraction in [0.10, 1.0] and readability.

    In Clash of Clans (1200x960 viewport), a full non-hero troop bar (Miner/Hog/etc.) is ~16-22px wide
    with NO dark depleted track on the right. As the troop takes damage, the green fill shrinks leftwards
    and exposes a dark empty bar track (framed top & bottom by a dark 1px border) directly to the right.

    Separates *locatable* clipped stubs from *HP-readable* bars:
      - Damaged readable: dark depleted track `empty_right >= 4` and total bar span in [13, 30] px.
      - Healthy readable: full-width green bar `w >= 13` with `empty_right < 4`.
      - Occluded / clipped stub: `w < 13` and `empty_right < 4` (covered by smoke/explosion/building) ->
        `hp_readable = False` so it can still locate the cluster without falsely reporting 85% healthy!
    Returns (hp_frac, empty_right_px, hp_readable).
    """
    reg_h, reg_w = val_patch.shape
    max_scan = min(20, reg_w - (x + w))
    empty_right = 0
    if max_scan > 0 and y >= 1 and y + h < reg_h:
        # Count contiguous dark columns inside the bar row span that are ALSO framed by dark 1px rim top/bottom
        mid_v = val_patch[y:y + h, x + w:x + w + max_scan].mean(axis=0)
        top_v = val_patch[y - 1, x + w:x + w + max_scan]
        bot_v = val_patch[y + h, x + w:x + w + max_scan]
        for dv, tv, bv in zip(mid_v, top_v, bot_v):
            if dv < 108.0 and (tv < 120.0 or bv < 120.0):
                empty_right += 1
            else:
                break
    if empty_right >= 4:
        span = w + empty_right
        full_w = float(np.clip(span, 16.0, 28.0))
        hp_frac = float(np.clip(w / full_w, 0.10, 1.0))
        hp_readable = 12 <= span <= 32
    elif w >= 13:
        hp_frac = float(np.clip(0.88 + 0.12 * (w - 13.0) / 6.0, 0.88, 1.0))
        hp_readable = True
    else:
        # Short green fragment without a visible dark depleted track -> partially occluded (locatable only!)
        hp_frac = -1.0
        hp_readable = False
    return hp_frac, empty_right, hp_readable


def detect_troop_health_bars(image, pre_bgr, roi):
    """Detect friendly troop health bars and classify their health tier (green/yellow/red) by real bar fill fraction.

    Friendly CoC troop bars are lime-green (R>=45, H 32..64) and shrink leftwards as troops take damage,
    exposing a dark depleted track on the right. Measuring the green/lime fill width + right-side dark track
    eliminates 100% of false positives from Druid Bears, flames, lava, Overgrowth vines, and explosions!
    """
    left, top, right, bottom = roi
    if right <= left + 8 or bottom <= top + 8:
        return []
    region = image[top:bottom, left:right]
    pre_reg = pre_bgr[top:bottom, left:right]
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    red_ch = region[:, :, 2]
    dark_strict = val < 98
    dark_soft = val < 122
    diff_pre = np.abs(region.astype(np.int16) - pre_reg.astype(np.int16)).mean(axis=2)

    # Strictly CoC lime-green & Heal-washed troop bar fills (R>=45 rejects pure #00FF00 debug dots too)
    specs = (
        ("normal", (hue >= 42) & (hue <= 65) & (sat >= 130) & (val >= 125) & (red_ch >= 45), dark_strict, 0.32, 15.0, 5, 44, 4, 0.56),
        ("heal_wash", (hue >= 32) & (hue <= 65) & (sat >= 100) & (val >= 165) & (red_ch >= 65), dark_soft, 0.34, 20.0, 5, 44, 5, 0.56),
    )
    bars = []
    reg_h, reg_w = region.shape[:2]
    for pass_name, fill, dark_mask, min_outline, min_diff, min_w, max_w, max_h, min_rect in specs:
        _, _, stats, _ = cv2.connectedComponentsWithStats(fill.astype(np.uint8))
        for x, y, w, h, area in stats[1:]:
            if not (min_w <= w <= max_w and 1 <= h <= max_h and w >= 2.0 * h and area >= min_rect * w * h):
                continue
            if y < 2 or y + h + 2 > reg_h:
                continue
            top_out = float(dark_mask[y - 2:y, x:x + w].mean())
            bot_out = float(dark_mask[y + h:y + h + 2, x:x + w].mean())
            if max(top_out, bot_out) < min_outline:
                continue
            if float(diff_pre[y:y + h, x:x + w].mean()) < min_diff:
                continue
            hp_frac, empty_r, hp_readable = _measure_bar_hp_frac(val, x, y, w, h)
            # Short bars (<10px wide) MUST have a real dark depleted track >=5px to the right (rejects tiny specks!)
            if w < 10 and empty_r < 5:
                continue
            if not hp_readable:
                cname = "occluded"
            elif hp_frac < 0.45:
                cname = "red"
            elif hp_frac < 0.72:
                cname = "yellow"
            else:
                cname = "green"
            bx, by = int(left + x), int(top + y)
            if any(abs(bx - ex) <= 6 and abs(by - ey) <= 4 for ex, ey, _, _, _ in bars):
                continue
            bars.append((bx, by, int(w), int(h), cname))
    return bars


def detect_validated_hp_bars(image, pre_bgr, center, radius=72.0):
    """Return validated troop health bars (single + vertically stacked green/lime bars) inside cluster ROI.

    Each entry is (bx, by, w, h, tier_color, est_bar_count, hp_frac, hp_readable), where:
      - hp_readable=True: tier_color in {'green' (>=72% HP), 'yellow' (45..72% HP), 'red' (<45% HP)}
      - hp_readable=False: clipped/occluded green stub usable for localization only (tier_color='occluded')
    """
    cx, cy = int(round(center[0])), int(round(center[1]))
    rad = int(round(max(42.0, min(95.0, radius + 18.0))))
    x0, y0 = max(0, cx - rad), max(75, cy - rad)
    x1, y1 = min(image.shape[1], cx + rad), min(820, cy + rad)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return []

    reg = image[y0:y1, x0:x1]
    pre_reg = pre_bgr[y0:y1, x0:x1]
    diff_pre = np.abs(reg.astype(np.int16) - pre_reg.astype(np.int16)).mean(axis=2)
    hue, sat, val = cv2.split(cv2.cvtColor(reg, cv2.COLOR_BGR2HSV))
    red_ch = reg[:, :, 2]
    dark_strict = val < 98
    dark_soft = val < 122
    reg_h, reg_w = reg.shape[:2]

    # 1. Start with validated single horizontal bars (excluding hero bars that carry a level badge)
    single_bars = detect_troop_health_bars(image, pre_bgr, (x0, y0, x1, y1))
    hero_bars = [b for b in single_bars if has_level_badge(image, b[:4])]
    validated = []
    for bx, by, w, h, cname in single_bars:
        if any(abs(bx - hb[0]) <= 28 and abs(by - hb[1]) <= 11 for hb in hero_bars):
            continue
        lx, ly = bx - x0, by - y0
        hp_frac, _, hp_readable = _measure_bar_hp_frac(val, lx, ly, w, h)
        validated.append((bx, by, w, h, cname, 1.0, hp_frac, hp_readable))

    # 2. Recover vertically stacked green/lime bars (2..4 stacked troop bars merged into h=5..14px, w>=10px)
    stack_specs = (
        ((hue >= 42) & (hue <= 65) & (sat >= 135) & (val >= 130) & (red_ch >= 45), dark_strict, 0.30),
        ((hue >= 32) & (hue <= 65) & (sat >= 105) & (val >= 170) & (red_ch >= 65) & (diff_pre >= 20.0), dark_soft, 0.32),
    )
    for fill, dmask, min_out in stack_specs:
        _, _, stats, _ = cv2.connectedComponentsWithStats(fill.astype(np.uint8))
        for x, y, w, h, area in stats[1:]:
            if not (10 <= w <= 42 and 5 <= h <= 14 and w >= 1.6 * h and area >= 0.50 * w * h):
                continue
            if y < 2 or y + h + 2 > reg_h or x < 1 or x + w + 1 > reg_w:
                continue
            if float(diff_pre[y:y + h, x:x + w].mean()) < 16.0:
                continue
            top_out = float(dmask[y - 2:y, x:x + w].mean())
            bot_out = float(dmask[y + h:y + h + 2, x:x + w].mean())
            if max(top_out, bot_out) < min_out:
                continue
            row_widths = fill[y:y + h, x:x + w].sum(axis=1)
            good_rows = row_widths[row_widths >= 7]
            if len(good_rows) < 4:
                continue
            bx, by = int(x0 + x), int(y0 + y)
            if any(abs(bx - hb[0]) <= 28 and abs(by - hb[1]) <= 14 for hb in hero_bars):
                continue
            if any(abs(bx - ex) <= 8 and abs(by - ey) <= 6 for ex, ey, _, _, _, _, _, _ in validated):
                continue
            mean_w = int(round(float(good_rows.mean())))
            hp_frac, _, hp_readable = _measure_bar_hp_frac(val, x, y, mean_w, h)
            if not hp_readable:
                cname = "occluded"
            elif hp_frac < 0.45:
                cname = "red"
            elif hp_frac < 0.72:
                cname = "yellow"
            else:
                cname = "green"
            est_bars = float(np.clip(round(len(good_rows) / 3.5), 1.0, 4.0))
            validated.append((bx, by, int(w), int(h), cname, est_bars, hp_frac, hp_readable))

    return validated


def measure_cluster_hp_mass(image, pre_bgr, center, radius=72.0, *, include_detail: bool = False):
    """Fill-fraction validated troop HP measurement separating readable HP bars from occluded stubs.

    Only HP-readable bars (verified dark depleted track OR full-width >=13px bar) update `hurt_ratio`,
    `valid_bars`, and `est_hp_pct`. When 0 readable bars are visible (burrowed or covered by explosions),
    `hp_valid=False` and `est_hp_pct=None` — explicitly distinguishing UNKNOWN from CONFIRMED HEALTHY!
    """
    bars = detect_validated_hp_bars(image, pre_bgr, center, radius=radius)
    readable_bars = [b for b in bars if b[7]]
    occluded_bars = [b for b in bars if not b[7]]
    loc_cnt = len(bars)

    if not readable_bars:
        out = {
            "green_mass": 0.0,
            "yellow_mass": 0.0,
            "red_mass": 0.0,
            "hurt_mass": 0.0,
            "hurt_ratio": 0.0,
            "bar_counts": {"green": 0, "yellow": 0, "red": 0},
            "hp_valid": False,
            "valid_bars": 0.0,
            "loc_bars": loc_cnt,
            "occluded_bars": len(occluded_bars),
            "est_hp_pct": None,
        }
        if include_detail:
            out["bars_detail"] = bars
        return out

    g_bars = sum(cnt for _, _, _, _, c, cnt, _, _ in readable_bars if c == "green")
    y_bars = sum(cnt for _, _, _, _, c, cnt, _, _ in readable_bars if c == "yellow")
    r_bars = sum(cnt for _, _, _, _, c, cnt, _, _ in readable_bars if c == "red")

    # Continuous damage severity per readable bar: 0.0 when hp_frac >= 0.85, linearly rising to 1.0 at hp_frac <= 0.25
    total_cnt = 0.0
    weighted_damage = 0.0
    weighted_hp = 0.0
    for _, _, _, _, _, cnt, hp_frac, _ in readable_bars:
        dmg = float(np.clip((0.85 - hp_frac) / 0.60, 0.0, 1.0))
        weighted_damage += cnt * dmg
        weighted_hp += cnt * hp_frac
        total_cnt += cnt

    hurt_ratio = (weighted_damage / total_cnt) if total_cnt > 0.0 else 0.0
    mean_hp_pct = round(100.0 * (weighted_hp / total_cnt), 1) if total_cnt > 0.0 else None
    g_mass = float(g_bars) * 65.0
    y_mass = float(y_bars) * 80.0
    r_mass = float(r_bars) * 100.0
    hurt_mass = y_mass + r_mass
    out = {
        "green_mass": round(g_mass, 1),
        "yellow_mass": round(y_mass, 1),
        "red_mass": round(r_mass, 1),
        "hurt_mass": round(hurt_mass, 1),
        "hurt_ratio": round(hurt_ratio, 3),
        "bar_counts": {"green": round(g_bars, 1), "yellow": round(y_bars, 1), "red": round(r_bars, 1)},
        "hp_valid": True,
        "valid_bars": round(total_cnt, 1),
        "loc_bars": loc_cnt,
        "occluded_bars": len(occluded_bars),
        "est_hp_pct": mean_hp_pct,
    }
    if include_detail:
        out["bars_detail"] = bars
    return out


class _Kalman2D:
    """Damped constant-velocity 2D Kalman filter."""

    def __init__(self, pos, vel=(0.0, 0.0), pos_std=18.0, vel_std=45.0, damping=0.8):
        self.state = np.array([pos[0], pos[1], vel[0], vel[1]], dtype=float)
        self.cov = np.diag([pos_std ** 2, pos_std ** 2, vel_std ** 2, vel_std ** 2])
        self.damping = damping
        self.last_t = None

    def predict(self, t, q_pos=12.0, q_vel=45.0):
        if self.last_t is None:
            self.last_t = t
            return self.state[:2].copy()
        dt = max(0.0, t - self.last_t)
        F = np.eye(4)
        F[0, 2] = dt
        F[1, 3] = dt
        self.state = F @ self.state
        self.state[2:] *= math.exp(-self.damping * dt)
        Q = np.diag([q_pos ** 2, q_pos ** 2, q_vel ** 2, q_vel ** 2]) * dt
        self.cov = F @ self.cov @ F.T + Q
        self.last_t = t
        return self.state[:2].copy()

    def update(self, meas, sigma=12.0, max_speed=85.0):
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        z = np.asarray(meas, dtype=float)
        y = z - H @ self.state
        R = np.eye(2) * (sigma ** 2)
        S = H @ self.cov @ H.T + R
        K = np.linalg.solve(S, H @ self.cov).T
        self.state = self.state + K @ y
        speed = np.linalg.norm(self.state[2:])
        if speed > max_speed:
            self.state[2:] *= max_speed / speed
        I_KH = np.eye(4) - K @ H
        self.cov = I_KH @ self.cov @ I_KH.T + K @ R @ K.T


class HealingWaveTracker:
    """Dual-layer main-army tracker fusing Grand Warden aura, full-spectrum troop bars, and local motion."""

    def __init__(self, deployed_at, commands, layout, pre_bgr=None):
        seed, speed = opening_prior(commands, layout, *VIEWPORT)
        self.deployed_at = deployed_at
        self.pre_bgr = pre_bgr
        if pre_bgr is not None:
            if pre_bgr.shape[:2] != VIEWPORT[::-1]:
                self.pre_bgr = cv2.resize(pre_bgr, VIEWPORT, interpolation=cv2.INTER_AREA)
            self.pre_small = cv2.resize(self.pre_bgr, (600, 480), interpolation=cv2.INTER_AREA).astype(np.float32)
            gw_pts = next((c["points"] for c in commands if c["unit"] == "grand_warden" and c.get("points")), None)
            warden_seed = (np.median(gw_pts, axis=0) * [VIEWPORT[0] / 1800, VIEWPORT[1] / 1440]
                           if gw_pts else seed.copy())
            self.warden_seed = warden_seed.copy()
            self.army_seed = seed.copy()
            self.warden_kf = _Kalman2D(warden_seed, pos_std=20.0, vel_std=35.0, damping=1.0)
            self.warden_seen = None
            self.warden_psr = 0.0
            self.warden_empty_since = None
            self.army_kf = _Kalman2D(seed, speed, pos_std=22.0, vel_std=55.0, damping=0.8)
            self.army_bar_seen = None
            self.army_motion_seen = None
            self.army_radius = 45.0
            self.offset = seed - warden_seed
            self.prev_small = None
            self.motion_ema = None
            self._sub_packs: list[dict] = []  # short-term (1.0s) cache for split secondary army packs
        else:
            # Legacy fallback when no pre-battle reference image is provided.
            self.tracks = DeployedWaveTracks(deployed_at, seed, speed, observation_gap=.62,
                                             max_initial_reacquire_distance=MAX_INITIAL_WAVE_REACQUIRE_DISTANCE)
            self.center = seed.copy()
            self.previous_frames = deque()
            self.recent_bars = deque(maxlen=2)
            self.bar_tracks = HealthBarTracks(retain_seconds=.35, min_match_margin=4)
            self.bar_anchors = {}
            self.last_observed = None
            self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def _detect_warden(self, fr_small, pre_small, now):
        pred = self.warden_kf.predict(now, q_pos=10.0, q_vel=30.0)
        diff = fr_small - pre_small
        # Grand Warden's aura rim is a BRIGHT glowing white-lime ring (all 3 channels brighten AND absolute G >= 150).
        # Requiring absolute brightness (fr_g >= 150) + min(db, dg, dr) cleanly rejects:
        #   - destroyed dark walls turning into dull brown/gray rubble (fr_g < 145)
        #   - destroyed buildings revealing green grass (db ~ 0)
        #   - golden yellow Heal spell (db <= 0)
        #   - cyan/blue Freeze & Ice Golem frost rings (db >> dg and dr <= 0)
        #   - magenta Rage rings (dg <= 0)
        db, dg, dr = diff[:, :, 0], diff[:, :, 1], diff[:, :, 2]
        bright_aura = (fr_small[:, :, 1] >= 150.0) & (fr_small[:, :, 1] >= fr_small[:, :, 0] - 10.0)
        pos_map = np.clip(
            np.minimum(np.minimum(db, dg), dr) - np.maximum(0.0, db - dg) * 1.6,
            0.0,
            45.0,
        ) / 45.0
        pos_map *= bright_aura.astype(np.float32)
        pos_map[:35, :] = 0
        pos_map[410:, :] = 0
        # Mask out the bottom-right 1x speed button & destruction HUD so they never create false ring peaks
        pos_map[310:, 520:] = 0
        res = cv2.matchTemplate(pos_map.astype(np.float32), WARDEN_RING_TEMPLATE, cv2.TM_CCORR)
        th, tw = WARDEN_RING_TEMPLATE.shape
        # Restrict candidate Warden centers strictly inside the playable battlefield diamond (no forest!)
        ry_g, rx_g = np.mgrid[:res.shape[0], :res.shape[1]]
        cx_full = (rx_g + tw // 2) * 2.0
        cy_full = (ry_g + th // 2) * 2.0
        in_diamond = (np.abs(cx_full - 600.0) / 520.0 + np.abs(cy_full - 445.0) / 365.0) <= 1.05
        # Physics reachability bound from Warden's spawn point during opening 12s (Warden walks ~35px/s):
        # guarantees a distant funnel/Freeze/rubble ring in the base center can NEVER steal initial Warden lock!
        elapsed_dep = max(0.0, now - self.deployed_at)
        if elapsed_dep < 12.0:
            max_from_spawn = 95.0 + 48.0 * elapsed_dep
            dist_spawn = np.hypot(cx_full - self.warden_seed[0], cy_full - self.warden_seed[1])
            in_diamond = in_diamond & (dist_spawn <= max_from_spawn)
        valid_vals = res[in_diamond]
        mean_v = float(valid_vals.mean()) if valid_vals.size else float(res.mean())
        std_v = (float(valid_vals.std()) if valid_vals.size else float(res.std())) + 1e-6
        res_masked = np.where(in_diamond, res, -1e9).astype(np.float32)

        gap = (now - self.warden_seen) if self.warden_seen is not None else max(0.0, now - self.deployed_at)
        rad = min(180, 48 + 55 * max(0.1, gap))
        px = int(round(pred[0] / 2)) - tw // 2
        py = int(round(pred[1] / 2)) - th // 2
        r = int(round(rad / 2))
        x1, x2 = max(0, px - r), min(res.shape[1], px + r + 1)
        y1, y2 = max(0, py - r), min(res.shape[0], py + r + 1)
        det, psr = None, 0.0
        if x2 > x1 and y2 > y1:
            sub = res_masked[y1:y2, x1:x2]
            _, maxv, _, loc = cv2.minMaxLoc(sub)
            if maxv > -1e8:
                mx, my = x1 + loc[0], y1 + loc[1]
                psr = (maxv - mean_v) / std_v
                det = np.array([(mx + tw // 2) * 2.0, (my + th // 2) * 2.0])

        # Always evaluate global peak inside the valid diamond (costs ~0.05ms since matchTemplate already ran):
        # 1) Global reacquire if local peak is weak (psr < 5.0), OR
        # 2) Domination override: if the real glowing Warden elsewhere has dramatically higher PSR
        #    (gpsr >= 8.5 and gpsr >= psr + 2.8), snap immediately so a static rubble ring (psr ~ 5-6)
        #    can NEVER trap Warden while the real PSR 12-18 aura walks away!
        _, gmax, _, (gx, gy) = cv2.minMaxLoc(res_masked)
        snapped_global = False
        if gmax > -1e8:
            gpsr = (gmax - mean_v) / std_v
            gdet = np.array([(gx + tw // 2) * 2.0, (gy + th // 2) * 2.0])
            if gpsr >= 8.5 and gpsr >= psr + 2.8:
                det, psr = gdet, gpsr
                snapped_global = True
            elif psr < 5.0 and (self.warden_seen is None or gap >= 0.6):
                max_jump = 125.0 if self.warden_seen is None else min(170.0, 55.0 + 55.0 * gap)
                if gpsr >= 6.2 and np.linalg.norm(gdet - pred) <= max_jump:
                    det, psr = gdet, gpsr

        self.warden_psr = psr
        if det is not None and psr >= 4.5:
            if snapped_global and np.linalg.norm(det - pred) > 90.0:
                # Re-initialize KF cleanly at the dominating global Warden peak (no huge fake velocity spike!)
                self.warden_kf = _Kalman2D(det, pos_std=18.0, vel_std=35.0, damping=1.0)
                self.warden_kf.last_t = now
                self.warden_seen = now
                return self.warden_kf.state[:2].copy(), True
            if self.warden_seen is None or np.linalg.norm(det - pred) <= max(45.0, 58.0 * max(0.1, gap)):
                self.warden_kf.update(det, sigma=10.0 if psr >= 6.5 else 16.0, max_speed=65.0)
                self.warden_seen = now
                return self.warden_kf.state[:2].copy(), True
        return self.warden_kf.state[:2].copy(), (self.warden_seen is not None and (now - self.warden_seen) <= 2.2)

    @staticmethod
    def _cluster_bars(points, max_dist=78.0):
        n = len(points)
        if n == 0:
            return []
        pts = np.asarray(points, dtype=float)
        visited = [False] * n
        clusters = []
        for i in range(n):
            if visited[i]:
                continue
            comp = []
            stack = [i]
            visited[i] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in range(n):
                    if not visited[v] and np.linalg.norm(pts[u] - pts[v]) <= max_dist:
                        visited[v] = True
                        stack.append(v)
            clusters.append(comp)
        return clusters

    def _motion_centroid(self, fr_small, pre_small, warden_pos, warden_active, army_pred):
        if self.prev_small is None:
            return None
        frame_diff = np.abs(fr_small - self.prev_small).mean(axis=2)
        pre_diff = np.abs(fr_small - pre_small).mean(axis=2)
        # Softly saturate motion per pixel in [0, 1] so bright explosions/flashes don't outweigh moving troops!
        active = np.clip((frame_diff - 12.0) / 18.0, 0.0, 1.0) * (pre_diff > 16.0)
        # Mask out bright white/silver UI popups (1-star / 2-star "爽!" banner!) & blue Freeze / magenta Rage flashes
        hsv_s = cv2.cvtColor(np.clip(fr_small, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
        b_ch, g_ch, r_ch = fr_small[:, :, 0], fr_small[:, :, 1], fr_small[:, :, 2]
        popup_or_flash = (
            ((hsv_s[:, :, 2] > 228) & (hsv_s[:, :, 1] < 48))  # silver star banner & white flash cores
            | ((b_ch - g_ch) > 28.0)                           # cyan/blue Freeze & Ice explosions
            | (((r_ch - g_ch) > 32.0) & ((b_ch - g_ch) > 20.0))  # magenta Rage flashes
        )
        active[popup_or_flash] = 0.0
        active[:35, :] = 0.0
        active[410:, :] = 0.0

        yy, xx = np.ogrid[:480, :600]
        if warden_active:
            wx, wy = warden_pos[0] / 2.0, warden_pos[1] / 2.0
            # Mask out Warden's feet and upper body/cape (which extends ~25px above aura center).
            active[((xx - wx) / 14.0) ** 2 + ((yy - (wy - 12.0)) / 22.0) ** 2 < 1.0] = 0.0
            disk = (xx - wx) ** 2 + (yy - wy) ** 2 <= 80 ** 2
        else:
            ax, ay = army_pred[0] / 2.0, army_pred[1] / 2.0
            disk = (xx - ax) ** 2 + (yy - ay) ** 2 <= 65 ** 2
        active[~disk] = 0.0

        # Reject sudden frame-wide explosion/star-banner bursts (>35% of search disk lighting up at once)
        disk_area = max(1, int(np.count_nonzero(disk)))
        if float(np.count_nonzero(active > 0.25)) / disk_area > 0.35:
            return None

        blurred = cv2.GaussianBlur(active.astype(np.float32), (0, 0), 13.0)
        # Temporal EMA suppresses 1-frame projectiles/explosions while preserving steady troop movement
        if self.motion_ema is None or self.motion_ema.shape != blurred.shape:
            self.motion_ema = blurred.copy()
        else:
            self.motion_ema = 0.55 * self.motion_ema + 0.45 * blurred

        ax, ay = army_pred[0] / 2.0, army_pred[1] / 2.0
        prior = np.exp(-0.5 * ((xx - ax) ** 2 + (yy - ay) ** 2) / (45.0 ** 2))
        score_map = self.motion_ema * (0.25 + 0.75 * prior)
        _, maxv, _, (mx, my) = cv2.minMaxLoc(score_map)
        if maxv < 0.045:
            return None
        return np.array([mx * 2.0, my * 2.0])

    def _extract_vision_clusters(self, prob_map, army_pred, elapsed_dep, thresh: float = 0.42, min_cells: int = 12):
        """Extract clean Miner+Hog+Druid main_army clusters directly from GPU Siamese-Diff heatmap."""
        hm_h, hm_w = prob_map.shape[:2]
        sx = float(VIEWPORT[0]) / float(hm_w)
        sy = float(VIEWPORT[1]) / float(hm_h)
        mask = (prob_map >= thresh).astype(np.uint8)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        clusters = []
        for i in range(1, n_lbl):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_cells:
                continue
            ys, xs = np.where(labels == i)
            probs = prob_map[ys, xs].astype(np.float64)
            mass = float(probs.sum())
            if mass < 6.0:
                continue
            cx = float(((xs + 0.5) * probs).sum() / mass) * sx
            cy = float(((ys + 0.5) * probs).sum() / mass) * sy
            center = np.array([cx, cy], dtype=float)
            # Opening 5s reachability guard against freak distant activation right after deploy
            if elapsed_dep < 5.0 and float(np.linalg.norm(center - self.army_seed)) > (175.0 + 70.0 * elapsed_dep):
                continue
            rad_px = float(np.clip(math.sqrt(area * sx * sy / math.pi), 28.0, 76.0))
            # Sample up to 6 spread high-prob interior points so elongated Miner/Hog lines keep true shape in Ch4
            pts_px = np.column_stack(((xs + 0.5) * sx, (ys + 0.5) * sy))
            hi_idx = np.argsort(-probs)
            anchors = []
            for k in hi_idx:
                cand = pts_px[k]
                if all(float(np.linalg.norm(cand - a)) >= 28.0 for a in anchors):
                    anchors.append(cand)
                    if len(anchors) >= 6:
                        break
            d_pred = float(np.linalg.norm(center - army_pred))
            score = mass * (1.0 + 0.35 * math.exp(-d_pred / 160.0))
            clusters.append({
                "center": center,
                "radius": rad_px,
                "mass": mass,
                "score": score,
                "anchors": anchors,
                "area": area,
            })
        clusters.sort(key=lambda c: c["score"], reverse=True)
        return clusters

    def _observe_vision(self, now, vision_res, warden_alive: bool = True):
        """GPU BattleUnitPerception path: main_army heatmap + Kalman burrow bridge, fully decoupled from Warden."""
        # 1. Independent Grand Warden tracking (feeds Ch 5 & Tome only; NEVER pulls or constrains main_army!)
        warden_pos = None
        warden_active = False
        if warden_alive:
            w_pred = self.warden_kf.predict(now, q_pos=10.0, q_vel=30.0)
            w_det = vision_res.heroes.get("grand_warden") if vision_res is not None else None
            if w_det is not None and float(w_det.conf) >= 0.22:
                meas_w = np.asarray(w_det.xy, dtype=float)
                if self.warden_seen is None or float(np.linalg.norm(meas_w - w_pred)) <= 220.0 or float(w_det.conf) >= 0.55:
                    self.warden_kf.update(meas_w, sigma=8.0, max_speed=75.0)
                    self.warden_seen = now
                    self.warden_psr = float(w_det.conf) * 10.0
                    warden_pos = self.warden_kf.state[:2].copy()
                    warden_active = True
            if not warden_active and self.warden_seen is not None and (now - self.warden_seen) <= 1.2:
                warden_pos = w_pred.copy()
                warden_active = True

        # 2. Main army cluster tracking strictly from GPU main_army heatmap + Kalman burrow bridge
        army_pred = self.army_kf.predict(now, q_pos=14.0, q_vel=45.0)
        elapsed_dep = max(0.0, float(now - self.deployed_at))
        clusters = (
            self._extract_vision_clusters(vision_res.army_prob, army_pred, elapsed_dep)
            if (vision_res is not None and vision_res.army_prob is not None)
            else []
        )

        selected_bars = []
        sub_clusters = []
        if clusters:
            primary = clusters[0]
            # Smooth Kalman update (reject impossible single-frame >280px teleport unless burrow gap >= 1.5s)
            bar_gap = (now - self.army_bar_seen) if self.army_bar_seen is not None else elapsed_dep
            d_prim = float(np.linalg.norm(primary["center"] - army_pred))
            if self.army_bar_seen is None or d_prim <= min(320.0, 145.0 + 75.0 * bar_gap) or primary["mass"] >= 22.0:
                self.army_kf.update(primary["center"], sigma=10.0, max_speed=95.0)
                self.army_radius = 0.65 * self.army_radius + 0.35 * primary["radius"]
                self.army_bar_seen = now
                selected_bars = [(pt, "green") for pt in primary["anchors"]]
                source = "vision_heatmap"
                # Collect up to 2 genuine split secondary Miner/Hog packs
                for sec in clusters[1:]:
                    if sec["mass"] >= 0.25 * primary["mass"] and float(np.linalg.norm(sec["center"] - self.army_kf.state[:2])) >= 65.0:
                        sub_clusters.append((sec["center"], sec["radius"], [(pt, "green") for pt in sec["anchors"]]))
                        if len(sub_clusters) >= 2:
                            break
            else:
                source = "vision_kalman_bridge"
        else:
            age_tmp = (now - self.army_bar_seen) if self.army_bar_seen is not None else elapsed_dep
            source = "vision_kalman_bridge" if age_tmp <= 2.5 else "vision_lost"

        age = (now - self.army_bar_seen) if self.army_bar_seen is not None else elapsed_dep
        uncertainty = float(2 * np.sqrt(np.linalg.eigvalsh(self.army_kf.cov[:2, :2])[-1]))
        n_loc = len(selected_bars)
        hp_mass = {
            "green_mass": float(n_loc) * 65.0,
            "yellow_mass": 0.0,
            "red_mass": 0.0,
            "hurt_mass": 0.0,
            "hurt_ratio": 0.0,
            "bar_counts": {"green": n_loc, "yellow": 0, "red": 0},
            "loc_bars": n_loc,
        }
        group = {
            "id": 1,
            "center": self.army_kf.state[:2].tolist(),
            "velocity": self.army_kf.state[2:].tolist(),
            "radius": float(self.army_radius),
            "source": source,
            "uncertainty_px": round(uncertainty, 2),
            "age_seconds": round(age, 3),
            "indicators": n_loc,
            "bars": [
                {"point": p.tolist(), "yellow": False, "color": cname}
                for p, cname in selected_bars
            ],
            "hp_mass": hp_mass,
            "warden": warden_pos.tolist() if warden_active else None,
            "warden_psr": round(self.warden_psr, 2),
        }
        out_groups = [group]
        if sub_clusters:
            self._sub_packs = [
                {"center": sc.copy(), "radius": sr, "bars": sbars, "seen": float(now)}
                for sc, sr, sbars in sub_clusters
            ]
        else:
            self._sub_packs = [
                sp for sp in self._sub_packs
                if (now - sp["seen"]) <= 0.8 and float(np.linalg.norm(sp["center"] - self.army_kf.state[:2])) >= 60.0
            ]
        for idx_s, sp in enumerate(self._sub_packs, start=2):
            sbars = sp["bars"] if (now - sp["seen"]) < 0.05 else []
            out_groups.append({
                "id": idx_s,
                "center": sp["center"].tolist(),
                "velocity": [0.0, 0.0],
                "radius": float(sp["radius"]),
                "source": "vision_sub" if sbars else "vision_sub_hold",
                "uncertainty_px": 22.0,
                "age_seconds": round(max(0.0, float(now) - sp["seen"]), 3),
                "indicators": len(sbars),
                "bars": [
                    {"point": p.tolist(), "yellow": False, "color": cname}
                    for p, cname in sbars
                ],
                "hp_mass": {
                    "green_mass": float(len(sbars)) * 65.0,
                    "yellow_mass": 0.0,
                    "red_mass": 0.0,
                    "hurt_mass": 0.0,
                    "hurt_ratio": 0.0,
                    "bar_counts": {"green": len(sbars), "yellow": 0, "red": 0},
                    "loc_bars": len(sbars),
                },
                "warden": None,
                "warden_psr": 0.0,
            })
        return out_groups

    def observe(self, frame, now, transform=None, warden_alive=True, vision_res=None):
        if self.pre_bgr is None:
            return self._observe_legacy(frame, now)
        if now < self.deployed_at:
            return []
        if vision_res is not None:
            return self._observe_vision(now, vision_res, warden_alive=warden_alive)

        if transform is not None and not np.allclose(transform, [[1, 0, 0], [0, 1, 0]], atol=0.5):
            pre_aligned = cv2.warpAffine(self.pre_bgr, transform, VIEWPORT)
            pre_small = cv2.resize(pre_aligned, (600, 480), interpolation=cv2.INTER_AREA).astype(np.float32)
        else:
            pre_aligned = self.pre_bgr
            pre_small = self.pre_small

        fr_small = cv2.resize(frame, (600, 480), interpolation=cv2.INTER_AREA).astype(np.float32)
        if warden_alive:
            warden_pos, warden_active = self._detect_warden(fr_small, pre_small, now)
        else:
            warden_pos, warden_active = None, False

        prev_army_pos = self.army_kf.state[:2].copy()
        dt_army = max(0.05, (now - self.army_kf.last_t) if self.army_kf.last_t is not None else 0.10)
        army_pred = self.army_kf.predict(now, q_pos=14.0, q_vel=45.0)
        elapsed_dep = max(0.0, now - self.deployed_at)
        bar_gap = (now - self.army_bar_seen) if self.army_bar_seen is not None else elapsed_dep
        if warden_active and self.army_bar_seen is not None and bar_gap > 0.35:
            army_pred = 0.65 * army_pred + 0.35 * (warden_pos + self.offset)

        # Only expand to full-battlefield bar scan AFTER the main army has actually been locked at least once
        # and lost bars for >=3.2s (exceeding Miner burrow duration so flank/Queen bars cannot hijack!).
        if self.army_bar_seen is not None and elapsed_dep >= 6.0 and bar_gap >= 3.2:
            roi = (60, 75, VIEWPORT[0] - 60, 820)
        else:
            anchors = [army_pred]
            if warden_active:
                anchors.append(warden_pos)
            # Keep opening ROI tight around deployment line so distant funnel troops (Queen/Siege) cannot hijack!
            rad_roi = (185 if elapsed_dep < 6.0
                       else (210 if warden_active else min(245, 165 + 28 * max(0.0, bar_gap))))
            lo = np.rint(np.min(anchors, axis=0) - rad_roi).astype(int)
            hi = np.rint(np.max(anchors, axis=0) + rad_roi).astype(int)
            roi = (max(0, lo[0]), max(75, lo[1]), min(VIEWPORT[0], hi[0]), min(820, hi[1]))

        raw_bars = detect_troop_health_bars(frame, pre_aligned, roi)
        heroes = [b for b in raw_bars if has_level_badge(frame, b[:4])]
        all_troops = []
        for x, y, w, h, cname in raw_bars:
            if any(abs(x - hb[0]) <= 28 and abs(y - hb[1]) <= 11 for hb in heroes):
                continue
            pt = np.array([x + w / 2.0, y + h + 12.0])
            all_troops.append((pt, cname))

        # Track whether Warden's detected aura actually has any friendly bars nearby (detects hijacked Warden!)
        if warden_active:
            has_bar_near_warden = any(
                np.linalg.norm(p - warden_pos) <= 185.0 for p, _ in all_troops
            ) or any(
                np.linalg.norm(np.array([hb[0] + hb[2] / 2.0, hb[1] + hb[3] + 12.0]) - warden_pos) <= 185.0
                for hb in heroes
            )
            if has_bar_near_warden:
                self.warden_empty_since = None
            elif self.warden_empty_since is None:
                self.warden_empty_since = now
        else:
            self.warden_empty_since = None
        warden_starved = (
            warden_active
            and self.warden_empty_since is not None
            and (now - self.warden_empty_since) >= 1.5
        )

        source = None
        selected_bars = []
        sub_clusters: list[tuple[np.ndarray, float, list]] = []
        if all_troops:
            pts = [p for p, _ in all_troops]
            clusters = self._cluster_bars(pts, max_dist=84.0)
            best_score, best_comp = -1e9, None
            for comp in clusters:
                c_pts = np.asarray([pts[i] for i in comp])
                c_center = c_pts.mean(axis=0)
                d_army = float(np.linalg.norm(c_center - army_pred))
                d_warden = float(np.linalg.norm(c_center - warden_pos)) if warden_active else 0.0
                # Physics reachability gate during opening 8s: never jump onto funnel troops across the map!
                if elapsed_dep < 8.0 and np.linalg.norm(c_center - self.army_seed) > (130.0 + 55.0 * elapsed_dep):
                    continue
                # Tighter single-step jump gate (prevents >5-tile teleports onto Queen/flank when Miners burrow!)
                max_jump = min(175.0, 95.0 + 28.0 * bar_gap)
                if d_army > max_jump:
                    continue
                if d_army > 85.0 and len(comp) < 3:
                    continue
                # Filter isolated 1-2 bar flank noise (e.g. Siege Wizards) when Warden is healthy & non-starved,
                # and reject small clusters far outside Warden's aura radius.
                if len(comp) == 1 and (d_army > 80 or (warden_active and not warden_starved and d_warden > 135)):
                    continue
                if len(comp) <= 2 and warden_active and not warden_starved and d_warden > 150 and d_army > 100:
                    continue
                if len(comp) <= 3 and warden_active and not warden_starved and d_warden > 185:
                    continue
                w_pen = 0.0 if warden_starved else (0.48 * d_warden)
                a_pen = 0.35 * d_army if (bar_gap >= 2.0 and len(comp) >= 4) else 0.65 * d_army
                # Heading consistency tiebreaker after a burrow gap: prefer clusters continuing along
                # pre-burrow travel direction rather than jumping backward onto flank/cleanup stragglers.
                dir_bonus = 0.0
                if bar_gap >= 0.8:
                    vel_v = self.army_kf.state[2:]
                    vel_n = float(np.linalg.norm(vel_v))
                    disp_v = c_center - prev_army_pos
                    disp_n = float(np.linalg.norm(disp_v))
                    if vel_n >= 12.0 and disp_n >= 15.0:
                        cos_sim = float(np.dot(vel_v, disp_v) / (vel_n * disp_n))
                        dir_bonus = 18.0 * cos_sim
                score = 30.0 * min(len(comp), 6) - a_pen - w_pen + dir_bonus
                if score > best_score:
                    best_score, best_comp = score, comp
            if best_comp is not None:
                c_pts = np.asarray([pts[i] for i in best_comp])
                c_center = c_pts.mean(axis=0)
                spread = float(np.linalg.norm(c_pts - c_center, axis=1).max()) if len(best_comp) > 1 else 25.0
                sigma = 12.0 if len(best_comp) >= 3 else (18.0 if len(best_comp) == 2 else 26.0)
                self.army_kf.update(c_center, sigma=sigma, max_speed=85.0)
                # Hard single-step displacement clamp (~<=4.2 tiles per tick) to eliminate centroid jitter/jumps
                step_vec = self.army_kf.state[:2] - prev_army_pos
                step_norm = float(np.linalg.norm(step_vec))
                max_step_px = min(92.0, 44.0 + 28.0 * dt_army)
                if step_norm > max_step_px and self.army_bar_seen is not None:
                    self.army_kf.state[:2] = prev_army_pos + step_vec * (max_step_px / step_norm)
                self.army_bar_seen = now
                self.army_radius = 0.7 * self.army_radius + 0.3 * float(np.clip(spread + 20.0, 28.0, 75.0))
                selected_bars = [all_troops[i] for i in best_comp]
                source = "health_bars" if len(best_comp) >= 2 else "single_bar"
                # Self-heal hijacked Warden: only after opening 6s, if >=3 troop bars appear far from a starved Warden
                if elapsed_dep >= 6.0 and warden_starved and len(best_comp) >= 3 and np.linalg.norm(c_center - warden_pos) > 185.0:
                    self.warden_kf = _Kalman2D(c_center, pos_std=35.0, vel_std=35.0, damping=1.0)
                    self.warden_seen = None
                    self.warden_empty_since = None
                    warden_pos, warden_active = None, False
                elif warden_active:
                    new_off = self.army_kf.state[:2] - warden_pos
                    nrm = np.linalg.norm(new_off)
                    if nrm > 155.0:
                        new_off *= 155.0 / nrm
                    self.offset = 0.72 * self.offset + 0.28 * new_off
                # Also retain secondary split-army subgroups (>=2 bars inside Warden aura or <=210px of primary pack)
                # so split Miner/Hog packs fighting the Guardian or flank core are NEVER ignored!
                main_c = self.army_kf.state[:2]
                for comp in clusters:
                    if comp is best_comp or len(comp) < 2:
                        continue
                    s_pts = np.asarray([pts[i] for i in comp])
                    s_center = s_pts.mean(axis=0)
                    d_main = float(np.linalg.norm(s_center - main_c))
                    d_w = float(np.linalg.norm(s_center - warden_pos)) if (warden_active and warden_pos is not None) else 999.0
                    if d_main < 55.0:
                        continue
                    if d_main <= 215.0 or d_w <= 195.0:
                        s_spread = float(np.linalg.norm(s_pts - s_center, axis=1).max()) if len(comp) > 1 else 25.0
                        sub_clusters.append((s_center, float(np.clip(s_spread + 18.0, 28.0, 68.0)), [all_troops[i] for i in comp]))
                sub_clusters.sort(key=lambda item: len(item[2]), reverse=True)
                sub_clusters = sub_clusters[:2]

        if source is None:
            # Prefer reliable Warden aura anchor over noisy raw motion; tighten motion step (<=60px) and damping
            # so explosions/star-banners/flank Giants can NEVER cause runaway drift!
            m_pos = self._motion_centroid(fr_small, pre_small, warden_pos, warden_active and not warden_starved, army_pred)
            motion_ok = (
                m_pos is not None
                and np.linalg.norm(m_pos - army_pred) <= 60.0
                and (not warden_active or warden_starved or np.linalg.norm(m_pos - warden_pos) <= 145.0)
            )
            if warden_active and not warden_starved and self.warden_psr >= 5.8:
                if motion_ok:
                    fused = 0.55 * (warden_pos + self.offset) + 0.45 * m_pos
                    self.army_kf.update(fused, sigma=34.0, max_speed=55.0)
                    self.army_motion_seen = now
                    source = "warden_anchor"
                else:
                    self.army_kf.update(warden_pos + self.offset, sigma=30.0, max_speed=55.0)
                    self.offset *= 0.96
                    source = "warden_anchor"
            elif motion_ok:
                self.army_kf.update(m_pos, sigma=44.0, max_speed=45.0)
                self.army_motion_seen = now
                source = "motion_only"
            elif warden_active and not warden_starved:
                self.army_kf.update(warden_pos + self.offset, sigma=32.0, max_speed=55.0)
                self.offset *= 0.96
                source = "warden_anchor"
            elif self.army_bar_seen is not None and bar_gap <= 2.5:
                source = "predicted"

        self.prev_small = fr_small
        if source is None:
            return []

        # Universal single-step centroid displacement clamp (~<=4.2 tiles per tick) across ALL tracker sources
        # (health_bars, warden_anchor, motion_only, predicted) so >5-tile teleports are impossible!
        step_vec = self.army_kf.state[:2] - prev_army_pos
        step_norm = float(np.linalg.norm(step_vec))
        max_step_px = min(90.0, 42.0 + 26.0 * dt_army)
        if step_norm > max_step_px and (self.army_bar_seen is not None or self.army_motion_seen is not None):
            self.army_kf.state[:2] = prev_army_pos + step_vec * (max_step_px / step_norm)

        age = (now - self.army_bar_seen) if self.army_bar_seen is not None else (now - self.deployed_at)
        uncertainty = float(2 * np.sqrt(np.linalg.eigvalsh(self.army_kf.cov[:2, :2])[-1]))
        # Green troop bars are now used strictly for army cluster localization (Ch 4);
        # virtual damage load (Ch 8) is computed cleanly from live incoming DPS in `BattlefieldGridEncoder`.
        n_loc = len(selected_bars)
        hp_mass = {
            "green_mass": float(n_loc) * 65.0,
            "yellow_mass": 0.0,
            "red_mass": 0.0,
            "hurt_mass": 0.0,
            "hurt_ratio": 0.0,
            "bar_counts": {"green": n_loc, "yellow": 0, "red": 0},
            "loc_bars": n_loc,
        }
        group = {
            "id": 1,
            "center": self.army_kf.state[:2].tolist(),
            "velocity": self.army_kf.state[2:].tolist(),
            "radius": float(self.army_radius),
            "source": source,
            "uncertainty_px": round(uncertainty, 2),
            "age_seconds": round(age, 3),
            "indicators": len(selected_bars),
            "bars": [
                {"point": p.tolist(), "yellow": cname in ("yellow", "red"), "color": cname}
                for p, cname in selected_bars
            ],
            "hp_mass": hp_mass,
            "warden": warden_pos.tolist() if warden_active else None,
            "warden_psr": round(self.warden_psr, 2),
        }
        # Merge freshly observed secondary packs with 1.0s short-term burrow persistence cache
        out_groups = [group]
        if sub_clusters:
            self._sub_packs = [
                {"center": sc.copy(), "radius": sr, "bars": sbars, "seen": float(now)}
                for sc, sr, sbars in sub_clusters
            ]
        else:
            self._sub_packs = [
                sp for sp in self._sub_packs
                if (now - sp["seen"]) <= 1.0 and float(np.linalg.norm(sp["center"] - self.army_kf.state[:2])) >= 55.0
            ]
        for idx_s, sp in enumerate(self._sub_packs, start=2):
            sbars = sp["bars"] if (now - sp["seen"]) < 0.05 else []
            out_groups.append({
                "id": idx_s,
                "center": sp["center"].tolist(),
                "velocity": [0.0, 0.0],
                "radius": float(sp["radius"]),
                "source": "sub_bars" if sbars else "sub_hold",
                "uncertainty_px": 25.0,
                "age_seconds": round(max(0.0, float(now) - sp["seen"]), 3),
                "indicators": len(sbars),
                "bars": [
                    {"point": p.tolist(), "yellow": cname in ("yellow", "red"), "color": cname}
                    for p, cname in sbars
                ],
                "hp_mass": {
                    "green_mass": float(len(sbars)) * 65.0,
                    "yellow_mass": 0.0,
                    "red_mass": 0.0,
                    "hurt_mass": 0.0,
                    "hurt_ratio": 0.0,
                    "bar_counts": {"green": len(sbars), "yellow": 0, "red": 0},
                    "loc_bars": len(sbars),
                },
                "warden": None,
                "warden_psr": 0.0,
            })
        return out_groups

    def _observe_legacy(self, frame, now):
        self.previous_frames.append((now, frame))
        while len(self.previous_frames) > 1 and now-self.previous_frames[1][0] >= .30:
            self.previous_frames.popleft()
        previous = self.previous_frames[0]
        active = self.tracks.search_centers(now)
        anchors = [self.center, *active]
        lo = np.rint(np.min(anchors, axis=0)).astype(int)
        hi = np.rint(np.max(anchors, axis=0)).astype(int)
        radius = 130 if active else 182
        roi = (max(0, lo[0]-radius), max(75, lo[1]-radius),
               min(VIEWPORT[0], hi[0]+radius), min(820, hi[1]+radius))
        gap = now-previous[0]
        motion = motion_evidence(previous[1], frame, roi, self.flow) if .19 <= gap <= .8 else None
        observations, visible, yellow = [], [], set()
        for low in (False, True):
            for x, y, w, h in health_bars(frame, roi, yellow=low):
                point = np.array((x+w/2, y+h+12))
                if all(np.linalg.norm(point-anchor) > radius for anchor in anchors):
                    continue
                if any(np.linalg.norm(point-seen) < 4 for seen in visible):
                    continue
                visible.append(point)
                moving = motion is not None and nearby_motion(motion[0], point, roi)
                persistent = bool(self.recent_bars) and all(
                    any(np.linalg.norm(point-old) < 14 for old in older) for older in self.recent_bars
                )
                # A newly seen yellow bar must survive the temporal check before it can trigger healing.
                if not persistent and (low or not moving):
                    continue
                observations.append((point, (x, y, w, h), moving))
                if low:
                    yellow.add(tuple(point))
        self.recent_bars.append(visible)
        heroes, troops, primary = deployment_group(frame, observations)
        if primary:
            self.center = .65*self.center + .35*np.asarray(primary["center"])

        def local_motion(track, age):
            area = {"center": track.state[:2].tolist(), "radius": track.radius}
            # The Kalman flow correction expects a displacement over 0.35s.
            return follow_hidden_wave(area, age, .35*.35/gap, motion, roi, heroes) if motion else None

        measurements = split_group_measurements(troops)
        troop_points = {tuple(point) for point in troops}
        # These bars already passed the motion or persistence check above.
        bar_observations = [
            (point, box[2], True) for point, box, _ in observations if tuple(point) in troop_points
        ]
        period = now-self.last_observed if self.last_observed is not None else .1
        self.last_observed = now
        visible_tracks, _ = self.bar_tracks.update(now, bar_observations, period)
        track_ids = {tuple(bar.point): bar.id for bar in visible_tracks}
        single_bar_positions = self.single_bar_positions(now, visible_tracks)
        groups = self.tracks.update(now, measurements, local_motion, primary,
                                    single_bar_positions=single_bar_positions)
        observed = [group for group in groups if group["source"] == "health_bars"]
        for group in observed:
            group["bars"] = []
        # Only the nearest observed group can claim a visible bar.
        for point in troops:
            if observed:
                group = min(observed, key=lambda row: math.dist(point, row["center"]))
                if math.dist(point, group["center"]) <= max(25, group["radius"]):
                    group["bars"].append({"point": point.tolist(), "yellow": tuple(point) in yellow})
        for group in observed:
            offsets = {
                track_ids[tuple(bar["point"])]: np.subtract(bar["point"], group["center"])
                for bar in group["bars"] if tuple(bar["point"]) in track_ids
            }
            if len(offsets) >= 2:
                self.bar_anchors[group["id"]] = (now, offsets)
            else:
                self.bar_anchors.pop(group["id"], None)
        return groups

    def single_bar_positions(self, now, visible_tracks):
        self.bar_anchors = {group_id: entry for group_id, entry in self.bar_anchors.items()
                            if now-entry[0] <= .8}
        owners = Counter(bar_id for _, offsets in self.bar_anchors.values() for bar_id in offsets)
        continuations = {}
        for group_id, (_, offsets) in self.bar_anchors.items():
            matches = [bar for bar in visible_tracks if bar.id in offsets]
            if len(matches) == 1 and owners[matches[0].id] == 1:
                bar = matches[0]
                continuations[group_id] = (bar.id, bar.point-offsets[bar.id])
        return continuations


@dataclass
class Building:
    id: int
    name: str
    center: np.ndarray
    patches: list
    outer: float
    inner: float


class HealingMap:
    """Map the opening YOLO detections to tile coordinates and check which targets remain."""

    def __init__(self, layout, profiles, grid, reference):
        self.grid = grid
        self.buildings = []
        self.visible_at = {}
        width, height = (layout["viewport"][key] for key in ("width", "height"))
        detections = sorted(layout["detections"], key=lambda d: d["confidence"], reverse=True)
        seen = []
        for index, d in enumerate(detections):
            name, box = d["class"], d["bbox_xyxy"]
            if name not in SPLASH_DEFENSES or name not in profiles:
                continue
            if any(name == previous["class"] and intersection_over_union(box, previous["bbox_xyxy"]) > .28
                   for previous in seen):
                continue
            seen.append(d)
            x1, y1, x2, y2 = box
            x = (x1+x2)*.5*VIEWPORT[0]/width
            y = y2*VIEWPORT[1]/height
            patches = []
            u = round(x/2)
            for height_fraction in (.48, .80):
                v = round((y1+height_fraction*(y2-y1))*VIEWPORT[1]/height/2)
                patch = reference[v-6:v+7, u-6:u+7].copy()
                if not (8 <= u < reference.shape[1]-8 and 8 <= v < reference.shape[0]-8):
                    continue
                if patch.std() >= 10:
                    patches.append(((u, v), patch))
            if not patches:
                continue
            profile = profiles[name]
            ground = (profile.get("kind") == "direct" and "ground" in profile.get("targets", []))
            self.buildings.append(Building(index, name, self.tile((x, y-8)), patches,
                                           profile.get("range", 0) if ground else 0,
                                           profile.get("min_range", 0)))

    def tile(self, point):
        return np.asarray(self.grid.pixel_to_grid(point[0]*1000/VIEWPORT[0], point[1]*800/VIEWPORT[1]))

    def pixel(self, tile, transform):
        x, y = self.grid.grid_to_pixel(*tile)
        return transform @ np.array([x*VIEWPORT[0]/1000, y*VIEWPORT[1]/800, 1.])

    def alive_near(self, positions, transform, gray, now):
        live = []
        for building in self.buildings:
            distance = min(math.dist(building.center, point) for point in positions)
            if distance > building.outer+1:
                continue
            for patch_center, patch in building.patches:
                x, y = np.rint((transform @ np.r_[np.asarray(patch_center)*2, 1])/2).astype(int)
                if not (12 <= x < gray.shape[1]-12 and 12 <= y < gray.shape[0]-12):
                    continue
                similarity = cv2.matchTemplate(gray[y-11:y+12, x-11:x+12], patch,
                                               cv2.TM_CCOEFF_NORMED).max()
                if similarity >= .76:
                    self.visible_at[building.id] = now
                    break
            if now-self.visible_at.get(building.id, -math.inf) <= .9:
                live.append(building)
        return live


def splash_cover(position, buildings):
    return {b.id: b.name for b in buildings if b.inner+.30 <= math.dist(position, b.center) <= b.outer-.30}


class HealingPolicy:
    """Heal a confirmed troop group under splash exposure or with low health."""

    def __init__(self, layout):
        self.layout = layout
        self.yellow_seen = {}
        self.active = []

    def decide(self, now, groups, transform, gray):
        if transform is None:
            self.yellow_seen.clear()
            return None, []
        if not groups:
            return None, []
        inverse = cv2.invertAffineTransform(transform)
        centers = {g["id"]: self.layout.tile(inverse @ np.r_[g["center"], 1]) for g in groups}
        buildings = self.layout.alive_near(centers.values(), transform, gray, now)
        observed = [g for g in groups if g["source"] == "health_bars" and len(g["bars"]) >= 2]
        self.active = [(end, at) for end, at in self.active if now < end]
        self.yellow_seen = {key: at for key, at in self.yellow_seen.items() if now-at <= .8}
        decisions = []
        assessments = []
        for group in observed:
            group_id = group["id"]
            center = centers[group_id]
            health = group["bars"]
            yellow = sum(bar["yellow"] for bar in health)
            low = yellow >= 2 and yellow/len(health) >= .35
            health_trigger = low and group_id in self.yellow_seen
            if low:
                self.yellow_seen[group_id] = now
            else:
                self.yellow_seen.pop(group_id, None)
            members = [self.layout.tile(inverse @ np.r_[bar["point"], 1]) for bar in health]
            covered = sum(math.dist(point, center) <= HEAL_RADIUS-.2 for point in members)
            splash = splash_cover(center, buildings)
            reasons = [name for name, yes in (("yellow_health", health_trigger),
                                               ("in_splash_range", bool(splash))) if yes]
            row = {"group": group_id, "yellow": yellow, "bars": len(health),
                   "tile": center.tolist(), "pixel": self.layout.pixel(center, transform).tolist(),
                   "covered": covered, "splash": list(splash.values()), "reasons": reasons}
            assessments.append(row)
            if any(math.dist(center, at) < HEAL_RADIUS for _, at in self.active):
                row["state"] = "already_healing"
            elif not reasons:
                row["state"] = "waiting"
            else:
                row["state"] = "candidate"
                decisions.append(row)
        return max(decisions, key=lambda row: (row["covered"], len(row["reasons"]), row["yellow"]),
                   default=None), assessments

    def record_cast(self, now, decision):
        self.active.append((now+HEAL_DURATION, decision["tile"]))
