"""Record the latest N 3-star replays from CoC Group Chat at 1x speed using native MuMu screenrecord.

Strictly skips 2-star cards, deduplicates 3-star cards by their `100% M:SS` result badge patch,
starts `screenrecord` right before tapping Play so frame 0 is never missed, stops cleanly with
SIGINT on battle settlement, and saves `replay.mp4`, `pre.png`, `card_badge.png`, and `meta.json`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from capture_realistic_layouts import read_frame, taps
from recognize_hud import BATTLE_REFERENCE, REFERENCE, RESULT_REFERENCE, normalized_image
from run_dual_fc import (
    CLAN_CHAT_TAB,
    GROUP_CL_CIRCLE,
    GROUP_GLOBE_TAB,
    RESULT_RETURN_HOME,
    _ensure_awake,
    _is_clan_chat_open,
    _is_group_chat_open,
    _screencap_bgr,
)


def _is_replay_result_screen(bgr: np.ndarray) -> bool:
    """Detect Replay Result screen via the big bright-green `重播` play arrow at bottom-right (x=1590..1780, y=1240..1410)."""
    roi = bgr[1245:1410, 1595:1775]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    bright_green = float(((hsv[:, :, 0] >= 36) & (hsv[:, :, 0] <= 66) & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 150)).mean())
    return bright_green >= 0.30


def ensure_home_village(adb: list[str]) -> None:
    """Guarantee we are back on Home Village (NOT stuck on Replay Result screen, which hides Play buttons in chat!)."""
    for _ in range(4):
        bgr = _screencap_bgr(adb)
        if is_in_active_replay(bgr):
            taps(adb, "input tap 135 1320")
            time.sleep(2.5)
            continue
        if _is_replay_result_screen(bgr):
            # If chat drawer is covering the left `回营` villager button, close chat first at (1165, 675)
            if _is_group_chat_open(bgr) or _is_clan_chat_open(bgr):
                taps(adb, "input tap 1165 675")
                time.sleep(0.8)
            # On Replay Result screen, `回营` is the bottom-left villager icon at (135, 1320)!
            taps(adb, "input tap 135 1320")
            time.sleep(2.8)
            continue
        break


def open_group_chat(adb: list[str]) -> None:
    _ensure_awake(adb, "ATK")
    ensure_home_village(adb)
    bgr = _screencap_bgr(adb)
    if _is_group_chat_open(bgr):
        return
    if not _is_clan_chat_open(bgr):
        taps(adb, f"input tap {CLAN_CHAT_TAB[0]} {CLAN_CHAT_TAB[1]}")
        time.sleep(1.2)
    bgr = _screencap_bgr(adb)
    if not _is_group_chat_open(bgr):
        taps(adb, f"input tap {GROUP_GLOBE_TAB[0]} {GROUP_GLOBE_TAB[1]}")
        time.sleep(1.0)
        taps(adb, f"input tap {GROUP_CL_CIRCLE[0]} {GROUP_CL_CIRCLE[1]}")
        time.sleep(1.3)


def find_visible_replay_buttons(bgr: np.ndarray) -> list[dict]:
    """Find all visible blue Play buttons in Group Chat (`y in [190, 1210]`) and classify 3-star vs <3-star."""
    # Blue play button sits at x=965..1028; calibrated BGR~(210..235, 175..200, 90..110)
    strip = bgr[:, 965:1028]
    b = strip[:, :, 0].astype(np.int16)
    g = strip[:, :, 1].astype(np.int16)
    r = strip[:, :, 2].astype(np.int16)
    blue = (b >= 165) & (g >= 115) & (r <= 125) & ((b - r) >= 75)
    row_cov = blue.mean(axis=1)

    out: list[dict] = []
    in_band = False
    y0 = 0
    for y in range(185, 1220):
        if row_cov[y] >= 0.30 and not in_band:
            in_band, y0 = True, y
        elif (row_cov[y] < 0.30 or y == 1219) and in_band:
            in_band = False
            if 32 <= (y - y0) <= 95:
                cy = (y0 + y) // 2
                # Measure brightness of the 3 star icons to the left: x=[652..690], [694..732], [736..774]
                star_scores = []
                for sx0, sx1 in ((652, 690), (694, 732), (736, 774)):
                    box = bgr[max(0, cy - 22) : min(1440, cy + 22), sx0:sx1]
                    hsv = cv2.cvtColor(box, cv2.COLOR_BGR2HSV)
                    lit = float(((hsv[:, :, 2] >= 175) & (hsv[:, :, 1] <= 65)).mean())
                    star_scores.append(round(lit, 3))
                stars = sum(1 for sc in star_scores if sc >= 0.16)
                badge = bgr[max(0, cy - 26) : min(1440, cy + 26), 780:955].copy()
                out.append({
                    "cy": cy,
                    "cx": 996,
                    "stars": stars,
                    "star_scores": star_scores,
                    "badge": badge,
                })
    # Return bottom-to-top (newest first!)
    out.sort(key=lambda item: item["cy"], reverse=True)
    return out


def is_same_badge(badge_a: np.ndarray, badge_b: np.ndarray) -> float:
    """Return normalized cross-correlation strictly on the right-hand `M:SS` duration digits."""
    if badge_a.shape != badge_b.shape:
        badge_b = cv2.resize(badge_b, (badge_a.shape[1], badge_a.shape[0]))
    ga = cv2.cvtColor(badge_a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(badge_b, cv2.COLOR_BGR2GRAY)
    h, w = ga.shape
    # Crop strictly to the `M:SS` right half (ignore shared `100%` prefix on the left!)
    x0 = w // 2
    ra = ga[:, x0:]
    rb = gb[:, x0:]
    templ = rb[4 : h - 4, 4 : rb.shape[1] - 4]
    sim = float(cv2.matchTemplate(ra, templ, cv2.TM_CCOEFF_NORMED).max())
    return sim


def is_in_active_replay(bgr: np.ndarray) -> bool:
    """Return True iff the screen shows an active CoC replay (top-right red/white replay banner + bottom bar)."""
    # In active 1800x1440 replay, bottom-right has two solid green rounded buttons:
    # Pause (`||`) at x=1560..1635, y=1305..1375 and Speed (`1x`) at x=1655..1745, y=1305..1375,
    # both containing bright white glyphs (`||` / `1x`) over bright lime-green button fill.
    # On the Result screen or Home Village, those buttons are absent!
    btn = bgr[1305:1380, 1555:1750]
    hsv = cv2.cvtColor(btn, cv2.COLOR_BGR2HSV)
    # Button green is high-sat bright lime (S>=140, V>=145, H in 38..62); grass is much darker/yellower
    bright_green = float(((hsv[:, :, 0] >= 38) & (hsv[:, :, 0] <= 64) & (hsv[:, :, 1] >= 145) & (hsv[:, :, 2] >= 155)).mean())
    bright_white = float(((hsv[:, :, 1] <= 35) & (hsv[:, :, 2] >= 225)).mean())
    return (bright_green >= 0.25) and (bright_white >= 0.04)


def is_replay_finished(bgr: np.ndarray, templates) -> bool:
    """Detect whether the replay reached the post-battle result screen or returned home."""
    from PIL import Image
    from recognize_hud import recognize

    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    ph = recognize(pil, pil.size, *templates)["phase"]
    if ph == "result":
        return True
    return not is_in_active_replay(bgr)


def record_one_replay(
    adb: list[str],
    play_xy: tuple[int, int],
    out_dir: Path,
    templates,
    *,
    max_s: float = 175.0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    remote_mp4 = "/sdcard/ai4coc_human_replay.mp4"
    subprocess.run([*adb, "shell", f"rm -f {remote_mp4}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Start native 60fps screenrecord slightly BEFORE tapping Play so frame 0 is guaranteed captured
    rec_proc = subprocess.Popen(
        [*adb, "shell", "screenrecord", "--bit-rate", "8000000", "--time-limit", "180", remote_mp4],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.35)
    t_start = time.monotonic()
    taps(adb, f"input tap {play_xy[0]} {play_xy[1]}")
    time.sleep(2.4)

    # Capture uncompressed pre.png right after replay loads and verify we ACTUALLY entered replay!
    pre_png = subprocess.check_output([*adb, "exec-out", "screencap", "-p"], timeout=10)
    pre_bgr = cv2.imdecode(np.frombuffer(pre_png, np.uint8), cv2.IMREAD_COLOR)
    if pre_bgr is None or not is_in_active_replay(pre_bgr):
        time.sleep(1.5)
        pre_png = subprocess.check_output([*adb, "exec-out", "screencap", "-p"], timeout=10)
        pre_bgr = cv2.imdecode(np.frombuffer(pre_png, np.uint8), cv2.IMREAD_COLOR)
    if pre_bgr is None or not is_in_active_replay(pre_bgr):
        subprocess.run([*adb, "shell", "pkill", "-2", "screenrecord"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            rec_proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            rec_proc.kill()
        subprocess.run([*adb, "shell", f"rm -f {remote_mp4}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"ok": False, "error": "did_not_enter_replay"}
    (out_dir / "pre.png").write_bytes(pre_png)

    # Wait until replay ends (result screen appears)
    ended_by_result = False
    consec_done = 0
    while (time.monotonic() - t_start) < max_s:
        time.sleep(2.2)
        if rec_proc.poll() is not None:
            break
        try:
            cur_bgr = _screencap_bgr(adb)
        except Exception:
            continue
        if (time.monotonic() - t_start) >= 12.0 and is_replay_finished(cur_bgr, templates):
            consec_done += 1
            if consec_done >= 2:
                ended_by_result = True
                break
        else:
            consec_done = 0

    # Stop screenrecord cleanly with SIGINT so MP4 header/moov atom is written properly!
    subprocess.run([*adb, "shell", "pkill", "-2", "screenrecord"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        rec_proc.wait(timeout=8.0)
    except subprocess.TimeoutExpired:
        rec_proc.kill()
    time.sleep(1.0)

    local_mp4 = out_dir / "replay.mp4"
    subprocess.run([*adb, "pull", remote_mp4, str(local_mp4)], check=True, timeout=60)
    subprocess.run([*adb, "shell", f"rm -f {remote_mp4}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Verify MP4 integrity with OpenCV
    cap = cv2.VideoCapture(str(local_mp4))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    # Return cleanly to Home Village (must exit Replay Result screen so Group Chat shows blue Play buttons!)
    ensure_home_village(adb)

    dur = round(time.monotonic() - t_start, 1)
    return {
        "ok": True,
        "duration_s": dur,
        "ended_by_result": ended_by_result,
        "mp4_bytes": local_mp4.stat().st_size if local_mp4.exists() else 0,
        "frames": n_frames,
        "fps": round(fps, 2),
        "size": [w, h],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", default="127.0.0.1:16480")
    parser.add_argument("--adb", default=r"D:\MuMuPlayer\nx_device\15.0\shell\adb.exe")
    parser.add_argument("--count", type=int, default=9, help="Number of newest 3-star replays to record")
    parser.add_argument("--out-root", type=Path, default=Path(r"D:\AI4COC\runs\human-3star-replays"))
    args = parser.parse_args()

    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
        except Exception:
            pass

    adb = [args.adb, "-s", args.serial]
    subprocess.run([args.adb, "connect", args.serial], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    templates = [normalized_image(p)[0] for p in (REFERENCE, BATTLE_REFERENCE, RESULT_REFERENCE)]

    args.out_root.mkdir(parents=True, exist_ok=True)
    seen_badges: list[np.ndarray] = []
    manifest: list[dict] = []

    # Resume support: load any previously recorded card_badge.png so we don't re-record on restart
    for d in sorted(args.out_root.glob("human_*")):
        bp = d / "card_badge.png"
        mp = d / "replay.mp4"
        if bp.exists() and mp.exists() and mp.stat().st_size > 1_000_000:
            im = cv2.imread(str(bp))
            if im is not None:
                seen_badges.append(im)
                print(f"[RESUME] Already recorded {d.name} ({mp.stat().st_size // 1024} KB)", flush=True)

    while len(seen_badges) < args.count:
        idx = len(seen_badges) + 1
        open_group_chat(adb)
        # Ensure we start from the bottom of Group Chat (tap verified green down-arrow if visible)
        taps(adb, "input tap 1034 1274")
        time.sleep(0.9)

        found_item = None
        for scroll_step in range(25):
            bgr = _screencap_bgr(adb)
            btns = find_visible_replay_buttons(bgr)
            for item in btns:
                if item["stars"] < 3:
                    continue
                sims = [is_same_badge(item["badge"], prev) for prev in seen_badges]
                max_sim = max(sims) if sims else 0.0
                if max_sim >= 0.965:
                    continue
                # Avoid edge-clipped buttons near bottom/top of chat viewport
                if item["cy"] < 230 or item["cy"] > 1130:
                    continue
                found_item = item
                print(
                    f"[REC {idx}/{args.count}] Found new 3* replay at scroll={scroll_step} cy={item['cy']} "
                    f"stars={item['stars']} scores={item['star_scores']} max_prev_sim={max_sim:.3f}",
                    flush=True,
                )
                break
            if found_item is not None:
                break
            # Smaller scroll step (~380px) so no card is ever jumped over or clipped at the bottom!
            subprocess.run([*adb, "shell", "input swipe 600 480 600 860 360"], check=True)
            time.sleep(0.80)

        if found_item is None:
            print(f"[WARN] Could not find replay #{idx} after 25 scrolls; stopping.", flush=True)
            break

        ep_dir = args.out_root / f"human_{idx:02d}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        info = record_one_replay(adb, (found_item["cx"], found_item["cy"]), ep_dir, templates)
        if not info.get("ok", False):
            print(f"[WARN] Replay tap at cy={found_item['cy']} did not enter replay; backing out and retrying...", flush=True)
            taps(adb, "input keyevent 4")
            time.sleep(1.2)
            continue
        cv2.imwrite(str(ep_dir / "card_badge.png"), found_item["badge"])
        info["index"] = idx
        info["star_scores"] = found_item["star_scores"]
        (ep_dir / "meta.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        seen_badges.append(found_item["badge"])
        manifest.append(info)
        (args.out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(
            f"[REC {idx}/{args.count}] DONE -> {ep_dir / 'replay.mp4'} | "
            f"dur={info['duration_s']}s frames={info['frames']} fps={info['fps']} size={info['size']} "
            f"bytes={info['mp4_bytes'] // 1024}KB ended_by_result={info['ended_by_result']}",
            flush=True,
        )

    print(f"\nAll {len(seen_badges)}/{args.count} human 3-star replays archived in {args.out_root}!", flush=True)


if __name__ == "__main__":
    main()
