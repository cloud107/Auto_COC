"""Dual-device automated Friendly Challenge runner for Stage 2 training data & repeatable benchmarks.

Defender device cycles through its saved layout slots (1..9) and posts Friendly Challenges in Clan Chat;
Attacker device accepts each challenge, runs `run_stage1_fsm.py --ready --full --record-bc` (or a Stage 2
checkpoint via `--stage2-policy`), records full 10Hz trajectories + per-layout stats, and returns home.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from capture_realistic_layouts import leave_battle, read_frame, taps, wait_for_phase
from recognize_hud import BATTLE_REFERENCE, REFERENCE, RESULT_REFERENCE, normalized_image

ROOT = Path(__file__).resolve().parent

# Calibrated 1800x1440 MuMu coordinates (5:4 landscape)
CLAN_CHAT_TAB = (108, 710)
FC_GREEN_BTN = (557, 1377)
GROUP_FC_GREEN_BTN = (1016, 1380)
GROUP_GLOBE_TAB = (820, 860)  # Bottom globe icon when Clan Chat drawer is open
GROUP_CL_CIRCLE = (96, 350)
FC_CHANGE_LAYOUT_BTN = (362, 664)
FC_START_BTN = (1472, 664)
FC_LAYOUT_CARDS = ((320, 520), (800, 520), (1280, 520))
FC_ARMY_ATTACK_BTN = (1524, 1072)
RESULT_RETURN_HOME = (902, 1193)
# (515, 835) lands directly on both "重试" (disconnect) and "重新载入游戏" (idle timeout)
IDLE_RELOAD_BTN = (515, 835)
# Atrasis News/Commands popup coordinates (1800x1440) for auto-clearing obstacles blocking a layout
NEWS_BTN = (615, 1365)
CMD_REMOVE_OBSTACLES_BTN = (500, 990)
NEWS_CLOSE_BTN = (1696, 134)
# Supercell ID account switcher coordinates (1800x1440) — ONLY training accounts A (cloud) & B (cloud10710);
# Row 3 (CLOUD, Barbarian avatar) is Device 4's strictly held-out validation account and is NEVER selectable here!
PROFILE_TOP_LEFT_BTN = (105, 115)
SETTINGS_TAB_BTN = (1465, 275)
SCID_SWITCH_ICON_BTN = (1205, 385)
# Calibrated 1800x1440 Supercell ID switcher rows on Device 3 (127.0.0.1:16448):
# (row_xy, needs_scroll_down)
DEFENDER_ACCOUNT_ROWS: dict[str, tuple[tuple[int, int], bool, str]] = {
    "A": ((1350, 855), False, "cloud"),
    "B": ((1350, 1075), False, "cloud10710"),
    "C": ((1350, 955), True, "cloud1"),
    "CLOUD1": ((1350, 955), True, "cloud1"),
    "D": ((1350, 1175), True, "cloud2"),
    "CLOUD2": ((1350, 1175), True, "cloud2"),
}


def defender_switch_account(def_adb: list[str], account: str) -> None:
    """Switch Defender MuMu device cleanly between Device 3 accounts (A=cloud, B=cloud10710, C/CLOUD1=cloud1, D/CLOUD2=cloud2)."""
    acc = account.strip().upper()
    if acc not in DEFENDER_ACCOUNT_ROWS:
        raise ValueError(f"Unsupported defender account '{account}' (allowed: {', '.join(DEFENDER_ACCOUNT_ROWS)})")
    row_xy, needs_scroll, label = DEFENDER_ACCOUNT_ROWS[acc]
    print(f"[DEF] Switching Defender account -> {acc} ({label})...", flush=True)
    _ensure_awake(def_adb, "DEF")
    # Close any open Clan or Group chat drawer first so the top-left profile badge is visible
    bgr = _screencap_bgr(def_adb)
    if _is_group_chat_open(bgr):
        taps(def_adb, "input tap 1165 710; sleep 0.6")
    elif _is_clan_chat_open(bgr):
        taps(def_adb, "input tap 820 710; sleep 0.6")
    taps(def_adb, f"input tap {PROFILE_TOP_LEFT_BTN[0]} {PROFILE_TOP_LEFT_BTN[1]}")
    time.sleep(1.3)
    taps(def_adb, f"input tap {SETTINGS_TAB_BTN[0]} {SETTINGS_TAB_BTN[1]}")
    time.sleep(1.0)
    taps(def_adb, f"input tap {SCID_SWITCH_ICON_BTN[0]} {SCID_SWITCH_ICON_BTN[1]}")
    time.sleep(1.5)
    if needs_scroll:
        subprocess.run([*def_adb, "shell", "input swipe 1350 1250 1350 650 350"], check=True)
        time.sleep(0.8)
    taps(def_adb, f"input tap {row_xy[0]} {row_xy[1]}")
    time.sleep(9.0)
    _ensure_awake(def_adb, "DEF")


def _defender_clear_obstacles(def_adb: list[str]) -> None:
    """Auto-clear village obstacles via Atrasis Commands -> REMOVE ALL OBSTACLES if a layout is blocked."""
    print("[DEF] Layout may be blocked by obstacle -> running Commands: REMOVE ALL OBSTACLES...", flush=True)
    # Dismiss any open layout picker / FC dialog / chat drawer back to Home Village
    taps(def_adb, "input keyevent 4; sleep 0.6; input keyevent 4; sleep 0.6; input tap 1696 134; sleep 0.8")
    taps(def_adb, f"input tap {NEWS_BTN[0]} {NEWS_BTN[1]}")
    time.sleep(3.5)
    taps(def_adb, f"input tap {CMD_REMOVE_OBSTACLES_BTN[0]} {CMD_REMOVE_OBSTACLES_BTN[1]}")
    time.sleep(1.5)
    taps(def_adb, f"input tap {NEWS_CLOSE_BTN[0]} {NEWS_CLOSE_BTN[1]}")
    time.sleep(1.2)


def _adb_cmd(adb_bin: str, serial: str) -> list[str]:
    return [adb_bin, "-s", serial]


def _screencap_bgr(adb: list[str]) -> np.ndarray:
    png = subprocess.check_output([*adb, "exec-out", "screencap", "-p"], timeout=10)
    arr = np.frombuffer(png, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to decode screencap from {' '.join(adb)}")
    return img


def _is_idle_popup(bgr: np.ndarray) -> bool:
    """Detect the dark '还在吗？重新载入游戏' or '连接中断/重试' modal in the screen center."""
    h, w = bgr.shape[:2]
    # Sample the empty right-hand dark slate region of the modal (y=54..61%, x=46..74%) -> 100% uniform slate (30..45 BGR)
    box = bgr[int(h * 0.54) : int(h * 0.61), int(w * 0.46) : int(w * 0.74)]
    b_ch, g_ch, r_ch = box[:, :, 0].astype(np.int16), box[:, :, 1].astype(np.int16), box[:, :, 2].astype(np.int16)
    # Exact modal background is cool dark slate ~(38, 33, 28) BGR with tiny channel spread and very low variance
    is_slate = (
        (b_ch >= 24) & (b_ch <= 58)
        & (g_ch >= 20) & (g_ch <= 50)
        & (r_ch >= 16) & (r_ch <= 46)
        & (np.abs(b_ch - r_ch) <= 18)
    )
    return float(is_slate.mean()) > 0.85


def _is_clan_chat_open(bgr: np.ndarray) -> bool:
    """Detect whether the left Clan Chat drawer is currently open via its orange '<' close tab (x=43..48%, y=42..52%)."""
    h, w = bgr.shape[:2]
    # Bright orange '<' drawer tab sits at x=774..864, y=605..748 on 1800x1440 (invariant to chat message scroll!)
    tab = bgr[int(h * 0.42) : int(h * 0.52), int(w * 0.43) : int(w * 0.48)]
    hsv = cv2.cvtColor(tab, cv2.COLOR_BGR2HSV)
    orange = (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 26) & (hsv[:, :, 1] >= 160) & (hsv[:, :, 2] >= 160)
    return float(orange.mean()) > 0.35


def _is_group_sidebar_open(bgr: np.ndarray) -> bool:
    """Detect the Group Chat left icon rail (top-left green Home circle at x=45..140, y=45..140)."""
    h, w = bgr.shape[:2]
    if h < 800 or w < 1000:
        return False
    roi_home = bgr[int(h * 0.03) : int(h * 0.10), int(w * 0.025) : int(w * 0.08)]
    hsv_h = cv2.cvtColor(roi_home, cv2.COLOR_BGR2HSV)
    green_h = (hsv_h[:, :, 0] >= 30) & (hsv_h[:, :, 0] <= 85) & (hsv_h[:, :, 1] >= 100) & (hsv_h[:, :, 2] >= 100)
    # Also confirm dark charcoal chat sidebar directly below the icons (x=0..8%, y=55..85%)
    rail = bgr[int(h * 0.55) : int(h * 0.85), int(w * 0.01) : int(w * 0.08)]
    dark_rail = (rail.max(axis=2) <= 95).mean()
    return float(green_h.mean()) >= 0.12 and float(dark_rail) >= 0.70


def _is_group_chat_open(bgr: np.ndarray) -> bool:
    """Detect whether the CL Group Chat panel is open and ready to issue/accept FCs.

    Handles BOTH normal state (orange '<' tab at x=62..68%) AND retracted-tab state (e.g. when a village
    popup opens behind the drawer and the orange tab shrinks to x=61..63%) by also checking the Group Chat
    sidebar + bottom-right green FC button at (962..1072, 1340..1420).
    """
    h, w = bgr.shape[:2]
    if h < 800 or w < 1000:
        return False
    roi_fc = bgr[int(h * 0.93) : int(h * 0.985), int(w * 0.535) : int(w * 0.596)]
    hsv_fc = cv2.cvtColor(roi_fc, cv2.COLOR_BGR2HSV)
    green_fc = (hsv_fc[:, :, 0] >= 30) & (hsv_fc[:, :, 0] <= 85) & (hsv_fc[:, :, 1] >= 100) & (hsv_fc[:, :, 2] >= 100)
    if _is_group_sidebar_open(bgr) and float(green_fc.mean()) >= 0.22:
        return True
    tab = bgr[int(h * 0.42) : int(h * 0.52), int(w * 0.61) : int(w * 0.68)]
    hsv = cv2.cvtColor(tab, cv2.COLOR_BGR2HSV)
    orange = (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 26) & (hsv[:, :, 1] >= 160) & (hsv[:, :, 2] >= 160)
    return float(orange.mean()) > 0.30 and float(green_fc.mean()) >= 0.15


GAME_PACKAGE = "com.atrasis.live"
GAME_ACTIVITY = "com.atrasis.live/com.atrasis.main.AtrasisGameApp"


def _ensure_game_foreground(adb: list[str], label: str) -> bool:
    """Bring AtrasisGameApp back to the foreground if Chrome, another app, or an in-app AdActivity stole focus.

    Returns True if recovery action was needed, False if AtrasisGameApp was already focused.
    """
    out = subprocess.check_output([*adb, "shell", "dumpsys", "window"], timeout=10, text=True, errors="ignore")
    focused = [line.strip() for line in out.splitlines() if "mCurrentFocus" in line or "mFocusedApp" in line]
    if any("AtrasisGameApp" in line for line in focused):
        return False
    if any("chrome" in line.lower() for line in focused):
        print(f"[{label}] Chrome ad redirect detected -> force-stopping Chrome & returning to game...", flush=True)
        subprocess.run([*adb, "shell", "am", "force-stop", "com.android.chrome"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.6)
    elif any(GAME_PACKAGE in line for line in focused):
        print(f"[{label}] In-app ad activity detected ({focused[0] if focused else ''}) -> dismissing...", flush=True)
        taps(adb, "input tap 1733 90; sleep 0.6; input keyevent 4")
        time.sleep(1.0)
    else:
        print(f"[{label}] {GAME_PACKAGE} not in foreground -> bringing game to front...", flush=True)
    subprocess.run([*adb, "shell", "am", "start", "-n", GAME_ACTIVITY], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3.5)
    return True


def _ensure_awake(adb: list[str], label: str) -> np.ndarray:
    _ensure_game_foreground(adb, label)
    bgr = _screencap_bgr(adb)
    for attempt in range(3):
        if not _is_idle_popup(bgr):
            break
        print(f"[{label}] Disconnect/idle modal detected (attempt {attempt + 1}/3) -> tapping reload...", flush=True)
        taps(adb, f"input tap {IDLE_RELOAD_BTN[0]} {IDLE_RELOAD_BTN[1]}")
        time.sleep(9.0)
        bgr = _screencap_bgr(adb)
    return bgr


def _ensure_chat_open(adb: list[str], label: str, chat_mode: str = "clan") -> np.ndarray:
    bgr = _ensure_awake(adb, label)
    if chat_mode == "group":
        if not _is_group_chat_open(bgr):
            if _is_group_sidebar_open(bgr):
                # Group drawer is already open (e.g. on Home/News tab) -> tap CL circle directly!
                taps(adb, f"input tap {GROUP_CL_CIRCLE[0]} {GROUP_CL_CIRCLE[1]}")
                time.sleep(1.2)
            elif _is_clan_chat_open(bgr):
                # Switch from Clan Chat drawer to Global/Group Chat via the bottom Globe icon
                taps(adb, f"input tap {GROUP_GLOBE_TAB[0]} {GROUP_GLOBE_TAB[1]}")
                time.sleep(1.2)
                taps(adb, f"input tap {GROUP_CL_CIRCLE[0]} {GROUP_CL_CIRCLE[1]}")
                time.sleep(1.2)
            else:
                taps(adb, f"input tap {CLAN_CHAT_TAB[0]} {CLAN_CHAT_TAB[1]}")
                time.sleep(1.3)
                bgr = _screencap_bgr(adb)
                if _is_group_sidebar_open(bgr) and not _is_group_chat_open(bgr):
                    taps(adb, f"input tap {GROUP_CL_CIRCLE[0]} {GROUP_CL_CIRCLE[1]}")
                    time.sleep(1.2)
                elif _is_clan_chat_open(bgr) and not _is_group_chat_open(bgr):
                    taps(adb, f"input tap {GROUP_GLOBE_TAB[0]} {GROUP_GLOBE_TAB[1]}")
                    time.sleep(1.2)
                    taps(adb, f"input tap {GROUP_CL_CIRCLE[0]} {GROUP_CL_CIRCLE[1]}")
                    time.sleep(1.2)
            bgr = _screencap_bgr(adb)
        return bgr
    if not _is_clan_chat_open(bgr):
        taps(adb, f"input tap {CLAN_CHAT_TAB[0]} {CLAN_CHAT_TAB[1]}")
        time.sleep(1.3)
        bgr = _screencap_bgr(adb)
    return bgr


def _find_chat_attack_button(bgr: np.ndarray, chat_mode: str = "clan") -> tuple[int, int] | None:
    """Locate the bottom-most red '进攻' button inside the left Clan/Group Chat panel."""
    h, w = bgr.shape[:2]
    # Red '进攻' button sits in the right half of the chat drawer
    if chat_mode == "group":
        x0, x1 = int(w * 0.44), int(w * 0.60)
    else:
        x0, x1 = int(w * 0.21), int(w * 0.36)
    y0, y1 = int(h * 0.15), int(h * 0.92)
    roi = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    red = ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 140)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(red.astype(np.uint8), connectivity=8)
    best: tuple[int, int] | None = None
    best_y = -1
    for i in range(1, num_labels):
        bw, bh, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
        # '进攻' button is ~195x70 px (~10000+ red pixels)
        if bw >= 110 and bh >= 35 and area >= 4500:
            cx, cy = int(centroids[i][0]) + x0, int(centroids[i][1]) + y0
            if cy > best_y:
                best_y = cy
                best = (cx, cy)
    return best


def _is_challenge_already_played(bgr: np.ndarray, atk_btn: tuple[int, int]) -> bool:
    """Detect the bright blue replay '▶' button in row 1 directly below the red '进攻' button.

    Fresh Friendly Challenge cards have an empty brown row 1 (blue fraction ~0.000); already-attacked
    cards display a bright cyan/blue replay button directly below '进攻' (blue fraction ~0.12-0.30).
    """
    h, w = bgr.shape[:2]
    cx, cy = atk_btn
    x0, x1 = max(0, cx - 20), min(w, cx + 145)
    y0, y1 = max(0, cy + 45), min(h, cy + 175)
    if x1 <= x0 or y1 <= y0:
        return False
    roi = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blue = (hsv[:, :, 0] >= 92) & (hsv[:, :, 0] <= 118) & (hsv[:, :, 1] >= 130) & (hsv[:, :, 2] >= 130)
    return float(blue.mean()) >= 0.06


def _is_fc_dialog_open(bgr: np.ndarray) -> bool:
    """Detect the main Friendly Challenge dialog via its top-right red 'X' button (and absence of green back arrow)."""
    h, w = bgr.shape[:2]
    if h < 800 or w < 1000:
        return False
    roi_x = bgr[130:230, 1655:1750]
    hsv_x = cv2.cvtColor(roi_x, cv2.COLOR_BGR2HSV)
    red_x = ((hsv_x[:, :, 0] <= 10) | (hsv_x[:, :, 0] >= 170)) & (hsv_x[:, :, 1] >= 130) & (hsv_x[:, :, 2] >= 130)
    roi_back = bgr[145:225, 80:250]
    hsv_b = cv2.cvtColor(roi_back, cv2.COLOR_BGR2HSV)
    green_b = (hsv_b[:, :, 0] >= 30) & (hsv_b[:, :, 0] <= 85) & (hsv_b[:, :, 1] >= 110) & (hsv_b[:, :, 2] >= 110)
    return float(red_x.mean()) >= 0.22 and float(green_b.mean()) < 0.12


def _is_fc_picker_open(bgr: np.ndarray) -> bool:
    """Detect the '选择新的友谊战阵型' layout picker carousel via its top-left green back arrow '<-'."""
    h, w = bgr.shape[:2]
    if h < 800 or w < 1000:
        return False
    roi_back = bgr[145:225, 80:250]
    hsv_b = cv2.cvtColor(roi_back, cv2.COLOR_BGR2HSV)
    green_b = (hsv_b[:, :, 0] >= 30) & (hsv_b[:, :, 0] <= 85) & (hsv_b[:, :, 1] >= 110) & (hsv_b[:, :, 2] >= 110)
    roi_x = bgr[130:230, 1655:1750]
    hsv_x = cv2.cvtColor(roi_x, cv2.COLOR_BGR2HSV)
    red_x = ((hsv_x[:, :, 0] <= 10) | (hsv_x[:, :, 0] >= 170)) & (hsv_x[:, :, 1] >= 130) & (hsv_x[:, :, 2] >= 130)
    return float(green_b.mean()) >= 0.25 and float(red_x.mean()) < 0.10


def _fc_layout_thumb(bgr: np.ndarray) -> np.ndarray:
    """Extract normalized 96x64 RGB thumbnail of the '当前阵型' preview inside the FC dialog."""
    crop = bgr[290:570, 140:580]
    return cv2.resize(crop, (96, 64), interpolation=cv2.INTER_AREA).astype(np.float32)


def _open_fc_dialog(def_adb: list[str], chat_mode: str = "clan") -> None:
    """Ensure the main Friendly Challenge dialog (top-right red 'X') is open, recovering from Atrasis ads/redirects."""
    fc_btn = GROUP_FC_GREEN_BTN if chat_mode == "group" else FC_GREEN_BTN
    for attempt in range(3):
        bgr = _ensure_awake(def_adb, "DEF")
        if _is_fc_dialog_open(bgr):
            return
        if _is_fc_picker_open(bgr):
            taps(def_adb, "input tap 160 180")
            time.sleep(1.0)
            if _is_fc_dialog_open(_screencap_bgr(def_adb)):
                return
        bgr = _ensure_chat_open(def_adb, "DEF", chat_mode=chat_mode)
        chat_open = _is_group_chat_open(bgr) if chat_mode == "group" else _is_clan_chat_open(bgr)
        if not chat_open:
            print(f"[DEF] Chat drawer blocked (attempt {attempt + 1}/3) -> checking foreground/ad...", flush=True)
            if not _ensure_game_foreground(def_adb, "DEF"):
                taps(def_adb, "input tap 1733 90; sleep 0.6; input tap 1696 134")
                time.sleep(1.0)
            continue
        taps(def_adb, f"input tap {fc_btn[0]} {fc_btn[1]}")
        time.sleep(1.5)
        if _is_fc_dialog_open(_screencap_bgr(def_adb)):
            return
        print(f"[DEF] FC dialog did not open (attempt {attempt + 1}/3) -> checking foreground/ad...", flush=True)
        if not _ensure_game_foreground(def_adb, "DEF"):
            taps(def_adb, "input tap 1733 90; sleep 0.6; input tap 1696 134")
            time.sleep(1.0)
    raise RuntimeError("Could not open Friendly Challenge dialog after 3 attempts (blocked by ad or overlay)")


def defender_issue_challenge(
    def_adb: list[str],
    layout_slot: int,
    chat_mode: str = "clan",
    seen_slot_thumbs: dict[int, np.ndarray] | None = None,
) -> None:
    """Have Defender open Friendly Challenge, pick `layout_slot` (1..9), visually verify no duplicate, and post.

    Calibrated zero-drift scroll positions on 1800x1440 (9 total slots: 1..3 Home Village, 4..9 War Base):
      - Slots 1..3 (left wall, no scroll): x = 320, 800, 1280
      - Slots 4..5 (1 swipe 1400->920 420ms): x = 930, 1405
      - Slot  6    (1 slow swipe 1620->180 1000ms): x = 575
      - Slots 7..9 (5 swipes to right wall): x = 525, 1005, 1485
    """
    _open_fc_dialog(def_adb, chat_mode=chat_mode)

    # Closed-loop layout selection with strict picker-open & thumbnail duplicate verification (up to 3 attempts)
    picked_ok = False
    for pick_try in range(3):
        # Open layout picker and verify top-left green back arrow '<-' is actually visible!
        picker_ready = False
        for _ in range(2):
            bgr_now = _screencap_bgr(def_adb)
            if _is_fc_picker_open(bgr_now):
                picker_ready = True
                break
            if not _is_fc_dialog_open(bgr_now):
                _open_fc_dialog(def_adb, chat_mode=chat_mode)
            taps(def_adb, f"input tap {FC_CHANGE_LAYOUT_BTN[0]} {FC_CHANGE_LAYOUT_BTN[1]}")
            time.sleep(1.5)
            if _is_fc_picker_open(_screencap_bgr(def_adb)):
                picker_ready = True
                break
        if not picker_ready:
            print(f"[DEF] Layout picker did not open for slot #{layout_slot} (attempt {pick_try + 1}/3) -> retrying...", flush=True)
            continue

        if layout_slot <= 6:
            # COC remembers the last-selected layout scroll position when opening the picker!
            # Always hard-anchor to the left wall first so slots 1..6 have zero drift even after slots 6..9.
            for _ in range(4):
                taps(def_adb, "input swipe 400 520 1400 520 250")
                time.sleep(0.32)
            time.sleep(0.55)
        if layout_slot <= 3:
            cx, cy = FC_LAYOUT_CARDS[layout_slot - 1]
        elif layout_slot in (4, 5):
            taps(def_adb, "input swipe 1400 520 920 520 420")
            time.sleep(0.95)
            cx, cy = (930, 520) if layout_slot == 4 else (1405, 520)
        elif layout_slot == 6:
            taps(def_adb, "input swipe 1620 520 180 520 1000")
            time.sleep(0.95)
            cx, cy = (575, 520)
        else:
            # Hard right-wall anchor for slots 7, 8, 9 (zero cumulative drift)
            for _ in range(5):
                taps(def_adb, "input swipe 1400 520 700 520 300")
                time.sleep(0.35)
            time.sleep(0.60)
            right_cards = {7: (525, 520), 8: (1005, 520), 9: (1485, 520)}
            cx, cy = right_cards.get(layout_slot, (1485, 520))

        taps(def_adb, f"input tap {cx} {cy}")
        time.sleep(1.3)
        bgr_after = _screencap_bgr(def_adb)
        if not _is_fc_dialog_open(bgr_after):
            # Tap didn't register (e.g., landed during inertia or on gap); retry tap once
            if _is_fc_picker_open(bgr_after):
                taps(def_adb, f"input tap {cx} {cy}")
                time.sleep(1.3)
                bgr_after = _screencap_bgr(def_adb)
            if not _is_fc_dialog_open(bgr_after):
                # Back out to FC dialog and retry the whole swipe
                taps(def_adb, "input tap 160 180")
                time.sleep(1.1)
                print(f"[DEF] Slot #{layout_slot} tap did not close picker (attempt {pick_try + 1}/3) -> retrying...", flush=True)
                continue

        if seen_slot_thumbs is not None:
            thumb_now = _fc_layout_thumb(bgr_after)
            dup_slot = None
            dup_mad = 999.0
            for other_slot, other_thumb in seen_slot_thumbs.items():
                if other_slot == layout_slot:
                    continue
                mad = float(np.mean(np.abs(thumb_now - other_thumb)))
                if mad < 6.5 and mad < dup_mad:
                    dup_mad = mad
                    dup_slot = other_slot
            if dup_slot is not None:
                print(
                    f"[DEF] Visual duplicate guard: slot #{layout_slot} matched slot #{dup_slot} "
                    f"(MAD={dup_mad:.1f}) -> retrying selection ({pick_try + 1}/3)...",
                    flush=True,
                )
                continue
            seen_slot_thumbs[layout_slot] = thumb_now
        picked_ok = True
        break

    if not picked_ok:
        raise RuntimeError(f"Failed to verify unique layout selection for slot #{layout_slot} after 3 attempts")

    # Post Friendly Challenge
    taps(def_adb, f"input tap {FC_START_BTN[0]} {FC_START_BTN[1]}")
    time.sleep(1.8)


def attacker_return_home(atk_adb: list[str], templates: list) -> None:
    """Ensure Attacker leaves any active battle/result screen cleanly back to Home Village."""
    _ensure_awake(atk_adb, "ATK")
    _, _, phase = read_frame(atk_adb, templates)
    if phase == "pre_deployment":
        print("[ATK] Leaving lingering pre_deployment screen...", flush=True)
        taps(atk_adb, "input tap 143 1238")
        time.sleep(2.5)
        _, _, phase = read_frame(atk_adb, templates)
    if phase == "battle":
        print("[ATK] Leaving lingering battle screen...", flush=True)
        leave_battle(atk_adb, templates)
        time.sleep(1.8)
        _, _, phase = read_frame(atk_adb, templates)
    if phase == "result":
        taps(atk_adb, f"input tap {RESULT_RETURN_HOME[0]} {RESULT_RETURN_HOME[1]}")
        time.sleep(3.5)


def attacker_accept_challenge(atk_adb: list[str], templates: list, chat_mode: str = "clan") -> None:
    """Have Attacker return home if needed, tap the latest red '进攻' in Clan/Group Chat, and enter pre_deployment."""
    attacker_return_home(atk_adb, templates)

    btn = None
    scroll_x = 550 if chat_mode == "group" else 350
    for attempt in range(4):
        bgr = _ensure_chat_open(atk_adb, "ATK", chat_mode=chat_mode)
        btn = _find_chat_attack_button(bgr, chat_mode=chat_mode)
        if btn is not None:
            break
        # Scroll chat to bottom just in case
        taps(atk_adb, f"input swipe {scroll_x} 1100 {scroll_x} 400 250")
        time.sleep(1.0)
    if btn is None:
        raise RuntimeError(f"Could not find red '进攻' Friendly Challenge button in Attacker {chat_mode} chat")
    if _is_challenge_already_played(bgr, btn):
        raise RuntimeError("Latest Friendly Challenge card already has a replay (stale layout) — re-issuing")

    taps(atk_adb, f"input tap {btn[0]} {btn[1]}")
    time.sleep(1.6)
    taps(atk_adb, f"input tap {FC_ARMY_ATTACK_BTN[0]} {FC_ARMY_ATTACK_BTN[1]}")
    time.sleep(2.5)
    wait_for_phase(atk_adb, templates, "pre_deployment")


def _default_adb() -> str:
    cfg = ROOT / "config.json"
    if cfg.exists():
        data = json.loads(cfg.read_text(encoding="utf-8"))
        if data.get("adb"):
            return str(data["adb"])
    mumu = Path(r"D:\MuMuPlayer\nx_device\15.0\shell\adb.exe")
    return str(mumu) if mumu.exists() else "adb"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attacker-serial", default="127.0.0.1:16384", help="ADB serial of attacking device (Dev 1)")
    parser.add_argument("--defender-serial", default="127.0.0.1:16416", help="ADB serial of defending device (Dev 2)")
    parser.add_argument("--adb", default=_default_adb(), help="Path to adb executable")
    parser.add_argument("--layouts", default="1,2,3", help="Comma-separated Defender layout slot indices (1-based)")
    parser.add_argument("--rounds", type=int, default=1, help="Number of full cycles across --layouts")
    parser.add_argument("--out-root", type=Path, default=ROOT / "runs" / time.strftime("fc-batch-%Y%m%d-%H%M%S"))
    parser.add_argument("--record-bc", action="store_true", default=True)
    parser.add_argument("--no-record-bc", dest="record_bc", action="store_false")
    parser.add_argument("--record-video", action="store_true", help="Keep annotated mp4 videos")
    parser.add_argument("--save-clean-frames", action="store_true", help="Save clean unannotated frames")
    parser.add_argument("--stage2-policy", type=Path, default=None, help="Optional Stage 2 checkpoint .pt")
    parser.add_argument("--stage2-temp", type=float, default=0.0)
    parser.add_argument("--micro-ucb", action="store_true", help="Enable training-only Rage/Tome timing-bucket UCB exploration (buckets 0..3)")
    parser.add_argument("--og-explore", action="store_true", help="Enable training-only Overgrowth (slot 18) spatial flank-cluster exploration")
    parser.add_argument("--flank-policy", type=Path, default=None, help="Optional FlankHeroMicroNet .pt checkpoint for Ice Block (14) & Queen Ability (8)")
    parser.add_argument("--flank-explore", action="store_true", help="Enable training-only Ice Block / Queen Ability threshold-bucket exploration (0..2)")
    parser.add_argument("--opening-planner", type=Path, default=None, help="Optional Stage 1 OpeningPlannerNet .pt checkpoint (24-choose-1)")
    parser.add_argument("--opening-temp", type=float, default=0.0, help="Opening planner sampling temperature (0.0=greedy)")
    parser.add_argument("--opening-explore", choices=("none", "diverse", "ucb"), default="none", help="Opening exploration mode for paired A/B collection")
    parser.add_argument("--opening-history-dirs", type=Path, nargs="*", default=[], help="Past run dirs whose visited candidate_ids count toward exploration diversity")
    parser.add_argument("--chat-mode", choices=("clan", "group"), default="clan", help="Friendly Challenge chat drawer mode")
    parser.add_argument("--defender-accounts", default="", help="Optional comma-separated Defender training accounts to cycle (e.g. A,B)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cooldown", type=float, default=3.0)
    parser.add_argument("--max-consecutive-failures", type=int, default=2, help="Abort batch immediately after N consecutive broken/failed/undeployed battles (0=disabled)")
    args = parser.parse_args()

    layouts = [int(x.strip()) for x in args.layouts.split(",") if x.strip()]
    if not layouts:
        raise SystemExit("No layout slots specified in --layouts")
    accounts = [x.strip().upper() for x in args.defender_accounts.split(",") if x.strip()] or [None]

    # Prevent Windows from sleeping when remote desktop (UU) disconnects during a long batch
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
        except Exception:
            pass

    # Ensure both MuMu instances are connected to adb server
    for ser in (args.attacker_serial, args.defender_serial):
        subprocess.run([args.adb, "connect", ser], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    atk_adb = _adb_cmd(args.adb, args.attacker_serial)
    def_adb = _adb_cmd(args.adb, args.defender_serial)
    templates = [normalized_image(p)[0] for p in (REFERENCE, BATTLE_REFERENCE, RESULT_REFERENCE)]

    args.out_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_root / "fc_summary.json"
    results: list[dict] = []
    total = len(accounts) * len(layouts) * args.rounds
    ep_num = 0

    # Track per-(account, layout) visited opening candidate IDs across past history dirs + current batch
    opening_visits: dict[tuple[str | None, int], dict[int, int]] = {}
    if args.opening_explore != "none":
        from opening_planner.encoder import (
            infer_dragon_shift_from_plan,
            infer_queen_shift_from_plan,
            infer_wing_swap_from_plan,
            spec_to_candidate_id,
        )
        for hdir in [*(args.opening_history_dirs or []), args.out_root]:
            if not hdir.exists():
                continue
            for rj_path in hdir.rglob("run.json"):
                try:
                    name = rj_path.parent.name
                    rj_data = json.loads(rj_path.read_text(encoding="utf-8"))
                    pl = rj_data.get("plan") or {}
                    if not pl.get("side"):
                        continue
                    ws = infer_wing_swap_from_plan(pl)
                    ds = infer_dragon_shift_from_plan(pl)
                    qs = infer_queen_shift_from_plan(pl)
                    cid = spec_to_candidate_id(str(pl["side"]), ws, ds, qs)
                    h_acc = None
                    if name.startswith("acc") and "-layout-" in name:
                        h_acc = name.split("-layout-")[0][3:].upper()
                    if "layout-" in name:
                        h_slot = int(name.split("layout-")[1].split("-")[0])
                    else:
                        continue
                    bucket = opening_visits.setdefault((h_acc, h_slot), {})
                    bucket[int(cid)] = bucket.get(int(cid), 0) + 1
                except Exception:
                    continue
        print(f"[DUAL-FC] Loaded opening visit history for {len(opening_visits)} (account, layout) bases", flush=True)
    consecutive_failures = 0
    # Training-only UCB1 tracker over Rage/Tome timing buckets 0..3
    micro_ucb_counts = {b: 0 for b in range(4)}
    micro_ucb_sums = {b: 0.0 for b in range(4)}
    micro_ucb_total = 0

    # Visual duplicate-layout guard per account across the batch
    seen_thumbs_by_acc: dict[str | None, dict[int, np.ndarray]] = {}

    for rnd in range(1, args.rounds + 1):
        for acc in accounts:
            if acc is not None:
                defender_switch_account(def_adb, acc)
            acc_thumbs = seen_thumbs_by_acc.setdefault(acc, {})
            for slot in layouts:
                ep_num += 1
                prefix = f"acc{acc}-" if acc is not None else ""
                ep_dir = args.out_root / f"{prefix}layout-{slot:02d}-r{rnd:02d}"
                print(
                    f"\n[DUAL-FC {ep_num}/{total}] Defender({args.defender_serial}"
                    f"{' acc=' + acc if acc else ''}) layout #{slot} -> "
                    f"Attacker({args.attacker_serial}) -> {ep_dir}",
                    flush=True,
                )
                t0 = time.monotonic()
                setup_ok = False
                last_exc = None
                for setup_try in range(2):
                    try:
                        if args.defender_serial == args.attacker_serial:
                            attacker_return_home(atk_adb, templates)
                        defender_issue_challenge(
                            def_adb, slot, chat_mode=args.chat_mode, seen_slot_thumbs=acc_thumbs
                        )
                        attacker_accept_challenge(atk_adb, templates, chat_mode=args.chat_mode)
                        setup_ok = True
                        break
                    except Exception as exc:
                        last_exc = exc
                        print(f"[DUAL-FC {ep_num}/{total}] Setup attempt {setup_try + 1}/2 failed: {exc}", flush=True)
                        if setup_try == 0 and slot <= 3 and ("replay" in str(exc).lower() or "stale" in str(exc).lower()):
                            # Home Village slots 1..3 can be blocked by spawned obstacles; auto-clear before retry
                            try:
                                _defender_clear_obstacles(def_adb)
                            except Exception as clr_exc:
                                print(f"[DEF] Auto-clear obstacles warning: {clr_exc}", flush=True)
                        time.sleep(2.0)
                if not setup_ok:
                    results.append({"episode": ep_num, "account": acc, "layout": slot, "round": rnd, "error": str(last_exc)})
                    consecutive_failures += 1
                    if args.max_consecutive_failures > 0 and consecutive_failures >= args.max_consecutive_failures:
                        print(
                            f"[CIRCUIT-BREAKER] Aborting batch after {consecutive_failures} consecutive setup/audit failures!",
                            flush=True,
                        )
                        sys.exit(2)
                    continue

                cmd = [
                    sys.executable,
                    str(ROOT / "run_stage1_fsm.py"),
                    str(ROOT / "captures" / "yolo26s-self-loop"),
                    str(ep_dir),
                    "--ready",
                    "--full",
                    "--adb",
                    args.adb,
                    "--serial",
                    args.attacker_serial,
                    "--device",
                    args.device,
                ]
                if args.record_bc:
                    cmd.append("--record-bc")
                if args.save_clean_frames:
                    cmd.append("--save-clean-frames")
                if not args.record_video:
                    cmd.append("--no-record-video")
                chosen_micro_bucket = None
                if args.stage2_policy:
                    cmd.extend(["--stage2-policy", str(args.stage2_policy), "--stage2-temp", str(args.stage2_temp)])
                    if args.og_explore:
                        cmd.append("--og-explore")
                    if args.micro_ucb:
                        import math
                        unvisited = [b for b in range(4) if micro_ucb_counts[b] == 0]
                        if unvisited:
                            chosen_micro_bucket = unvisited[0]
                        else:
                            chosen_micro_bucket = max(
                                range(4),
                                key=lambda b: (micro_ucb_sums[b] / micro_ucb_counts[b])
                                + 0.35 * math.sqrt(math.log(micro_ucb_total + 1.0) / micro_ucb_counts[b]),
                            )
                        cmd.extend(["--micro-explore-bucket", str(chosen_micro_bucket)])
                if args.flank_policy:
                    cmd.extend(["--flank-policy", str(args.flank_policy)])
                elif args.flank_explore:
                    # Cycle (ice_bucket, queen_bucket) evenly across {0,1,2} x {0,1,2} for balanced contrast data
                    fb_ice = (ep_num - 1) % 3
                    fb_queen = ((ep_num - 1) // 3 + (ep_num - 1)) % 3
                    cmd.extend(["--flank-explore-ice", str(fb_ice), "--flank-explore-queen", str(fb_queen)])
                if args.opening_planner:
                    cmd.extend(["--opening-planner", str(args.opening_planner), "--opening-temp", str(args.opening_temp)])
                if args.opening_explore != "none":
                    cmd.extend(["--opening-explore", args.opening_explore, "--opening-round", str(rnd)])
                    visits_for_base = opening_visits.get((acc, slot), {})
                    if visits_for_base:
                        ep_dir.mkdir(parents=True, exist_ok=True)
                        vpath = ep_dir / "_opening_visits.json"
                        vpath.write_text(json.dumps({str(k): v for k, v in visits_for_base.items()}), encoding="utf-8")
                        cmd.extend(["--opening-visits-json", str(vpath)])

                try:
                    proc = subprocess.run(cmd, cwd=str(ROOT), timeout=320)
                    proc_rc = proc.returncode
                except subprocess.TimeoutExpired:
                    print(f"[TIMEOUT] Episode {ep_num} (layout #{slot}) exceeded 320s; recovering ADB and continuing...", flush=True)
                    proc_rc = 124
                dur = round(time.monotonic() - t0, 1)

                # Return Attacker home cleanly so next Friendly Challenge can be accepted immediately
                try:
                    attacker_return_home(atk_adb, templates)
                except Exception:
                    pass

                entry = {
                    "episode": ep_num,
                    "account": acc,
                    "layout": slot,
                    "round": rnd,
                    "dir": str(ep_dir),
                    "returncode": proc_rc,
                    "duration_s": dur,
                }
                rj = ep_dir / "run.json"
                if rj.exists():
                    data = json.loads(rj.read_text(encoding="utf-8"))
                    entry["final_stars"] = data.get("final_stars")
                    entry["final_destruction"] = data.get("final_destruction")
                    entry["bc_steps"] = data.get("bc_steps_recorded")
                    entry["guardian"] = (data.get("guardian") or {}).get("name")
                    entry["side"] = (data.get("plan") or {}).get("side")
                    telem = data.get("opening_telemetry") or {}
                    entry["candidate_id"] = (data.get("plan") or {}).get("candidate_id")
                    entry["wing_swap"] = (data.get("plan") or {}).get("wing_swap")
                    entry["dragon_shift"] = (data.get("plan") or {}).get("dragon_shift")
                    entry["queen_shift"] = (data.get("plan") or {}).get("queen_shift")
                    entry["dragon_alive_s"] = telem.get("dragon_total_alive_s")
                    entry["dragon_final_alive"] = telem.get("dragon_final_alive")
                    ra = data.get("result_audit")
                    if isinstance(ra, dict):
                        entry["audit_pass"] = bool(ra.get("all_core_deployed"))
                        entry["audit_missing"] = ra.get("missing_core", [])
                    if entry["candidate_id"] is not None:
                        bucket = opening_visits.setdefault((acc, slot), {})
                        cid_i = int(entry["candidate_id"])
                        bucket[cid_i] = bucket.get(cid_i, 0) + 1
                    if chosen_micro_bucket is not None:
                        entry["micro_explore_bucket"] = chosen_micro_bucket
                        if entry.get("final_destruction") is not None and entry.get("audit_pass", True):
                            st_val = int(entry.get("final_stars") or 0)
                            rew = float(entry["final_destruction"]) / 100.0 + 0.30 * (st_val >= 2) + 0.30 * (st_val >= 3)
                            micro_ucb_counts[chosen_micro_bucket] += 1
                            micro_ucb_sums[chosen_micro_bucket] += rew
                            micro_ucb_total += 1
                ep_healthy = (
                    proc_rc == 0
                    and entry.get("final_destruction") is not None
                    and entry.get("audit_pass", True)
                )
                if ep_healthy:
                    consecutive_failures = 0
                else:
                    consecutive_failures += 1
                results.append(entry)

                # Aggregate overall + per-layout metrics
                per_layout: dict[str, dict] = {}
                for s in layouts:
                    sub = [r for r in results if r.get("layout") == s and isinstance(r.get("final_destruction"), int)]
                    if sub:
                        ds = [r["final_destruction"] for r in sub]
                        st = [r["final_stars"] for r in sub if isinstance(r.get("final_stars"), int)]
                        per_layout[f"layout_{s:02d}"] = {
                            "battles": len(sub),
                            "mean_destruction": round(sum(ds) / len(ds), 1),
                            "three_stars": sum(1 for v in st if v == 3),
                            "destructions": ds,
                        }
                valid_d = [r["final_destruction"] for r in results if isinstance(r.get("final_destruction"), int)]
                valid_s = [r["final_stars"] for r in results if isinstance(r.get("final_stars"), int)]
                three = sum(1 for v in valid_s if v == 3)
                summary = {
                    "attacker_serial": args.attacker_serial,
                    "defender_serial": args.defender_serial,
                    "mode": "stage2" if args.stage2_policy else "stage1",
                    "stage2_policy": str(args.stage2_policy) if args.stage2_policy else None,
                    "completed": len(results),
                    "target": total,
                    "mean_destruction": round(sum(valid_d) / len(valid_d), 1) if valid_d else None,
                    "mean_stars": round(sum(valid_s) / len(valid_s), 2) if valid_s else None,
                    "three_star_count": three,
                    "per_layout": per_layout,
                    "episodes": results,
                }
                summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                audit_tag = (
                    "audit=PASS"
                    if entry.get("audit_pass", True)
                    else f"audit=FAIL(missing={entry.get('audit_missing')})"
                )
                print(
                    f"[DUAL-FC {ep_num}/{total}] {'acc=' + acc + ' ' if acc else ''}layout=#{slot} rc={proc_rc} dur={dur}s "
                    f"stars={entry.get('final_stars')} dest={entry.get('final_destruction')}% {audit_tag} "
                    f"bc_steps={entry.get('bc_steps')} guardian={entry.get('guardian')} "
                    f"| overall_avg={summary['mean_destruction']}% 3-stars={three}/{len(valid_s)}",
                    flush=True,
                )
                if args.max_consecutive_failures > 0 and consecutive_failures >= args.max_consecutive_failures:
                    print(
                        f"[CIRCUIT-BREAKER] Aborting batch after {consecutive_failures} consecutive broken/undeployed battles! "
                        f"Check {ep_dir} before resuming.",
                        flush=True,
                    )
                    sys.exit(2)
                if ep_num < total:
                    time.sleep(args.cooldown)

    if any((Path(r["dir"]) / "run.json").exists() for r in results if "dir" in r):
        try:
            from plot_army_hp import save_batch_summary_grid

            grid_path = save_batch_summary_grid(
                args.out_root,
                out_path=args.out_root / "summary_grid.png",
                title=f"Army HP Summary - {args.out_root.name}",
            )
            if grid_path is not None:
                print(f"[PLOT] Saved batch summary grid -> {grid_path}", flush=True)
        except Exception as exc:
            print(f"[PLOT] Warning: failed to save batch summary_grid.png: {exc}", flush=True)

    print(f"\nDual-device Friendly Challenge batch complete! Summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
