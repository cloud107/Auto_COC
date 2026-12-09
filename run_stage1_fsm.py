"""Stage 1 Live Runner: 8x44x44 Grid State + Potential-Field FSM + BC Trajectory Recorder."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from battle_annotator import AnnotatedBattleRecorder, draw_opening_yolo
from battle_grid_state import (
    BattlefieldGridEncoder,
    GuardianTracker,
    TrajectoryRecorder,
    detect_enemy_hero_bars,
    detect_firespitter_orientations,
    detect_inferno_modes,
    detect_spell_tower_types,
    detect_xbow_modes,
    estimate_unit_incoming_dps,
)
from capture_realistic_layouts import read_frame, taps, wait_for_phase, zoom_out
from dragon_ice_block import BattleCamera, DefenseFire, DragonTracker, IceBlockPolicy, VIEWPORT, battlefield_frame
from export_yolo_layout import predict_layout
from flank_micro.features import FlankFeatureTracker, FlankMicroRecorder
from flank_micro.inference import FlankHeroController
from grid_projection import projection_for_viewport
from healing_spell import HealingWaveTracker
from miner_hog_opening import (
    CARDS,
    cast_dragon_ice_blocks,
    collect_predeployment,
    healing_frames,
    read_battle_frame,
    stage_card_changes,
)
from potential_fsm import PotentialFieldFSM, SLOTS, retarget_main_line_to_outer_buildings, score_entry_sides
from read_destruction import read_result, read_stars
from recognize_hud import (
    BATTLE_REFERENCE,
    CARD_CENTERS,
    REFERENCE,
    RESULT_REFERENCE,
    normalized_image,
    recognize,
)

ROOT = Path(__file__).resolve().parent
_HUD_BAR_DX: int = 0


def hero_hp_fraction(image: Image.Image, slot: int) -> float:
    """Measure a deployed hero's HUD HP bar fraction in [0.0, 1.0] (full bar = 37px strictly at y=719..724).

    Hero portraits dim/turn black once their ability is spent even while alive; the HP bar at
    y=719..724 (1000x800 normalized HUD) stays green/yellow/red (and flashes red during Phoenix!)
    while alive, and drops to 0.0 once truly KO'd (avoiding portrait top pixels at y>=725).
    """
    x = CARD_CENTERS[slot - 1] + _HUD_BAR_DX
    strip = np.asarray(image.crop((x - 20, 719, x + 20, 724)).convert("RGB"))
    hsv = cv2.cvtColor(strip, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # Neon green/yellow bars need high S/V to reject grass (S~159, V~138); red/flashing bars are never grass.
    green_yellow = (h >= 15) & (h <= 75) & (s >= 180) & (v >= 160)
    red_hp = ((h <= 15) | (h >= 165)) & (s >= 95) & (v >= 95)
    hp_px = green_yellow | red_hp
    cols = np.flatnonzero(hp_px.sum(axis=0) >= 2)
    if len(cols) < 2 or int(np.count_nonzero(hp_px)) < 4:
        return 0.0
    return min(1.0, len(cols) / 37.0)


def hero_is_alive(image: Image.Image, slot: int) -> bool:
    """Detect whether a deployed hero is alive via the neon green/yellow/red HP bar above their HUD card."""
    return hero_hp_fraction(image, slot) > 0.0


def spell_slot_available(image: Image.Image, slot: int) -> bool:
    """Return True if a spell card in the normalized 1000x800 HUD is still colored (unspent) vs grayscale (x0)."""
    x = CARD_CENTERS[slot - 1] + _HUD_BAR_DX
    crop = np.asarray(image.crop((x - 16, 732, x + 16, 782)).convert("RGB"))
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    return float(hsv[:, :, 1].mean()) >= 45.0 and float(hsv[:, :, 2].mean()) >= 120.0


def run_stage1(adb, args):
    args.output.mkdir(parents=True, exist_ok=True)
    templates = [normalized_image(p)[0] for p in (REFERENCE, BATTLE_REFERENCE, RESULT_REFERENCE)]
    _, viewport = normalized_image(args.reference / "pre.png")
    calibration = json.loads((args.reference / "calibration.json").read_text())
    profiles = json.loads((ROOT / "th19-defense-ranges.json").read_text())["defenses"]

    from ultralytics import YOLO

    model = YOLO(str(args.weights), task="detect")
    if args.ready:
        wait_for_phase(adb, templates, "pre_deployment")
        try:
            zoom_out(args.zoom_result, adb=adb)
            time.sleep(0.45)
        except Exception as exc:
            print(f"[PRE] ADB zoom_out warning: {exc}", flush=True)
        png, image = wait_for_phase(adb, templates, "pre_deployment")
    else:
        png, image = collect_predeployment(adb, templates, args.zoom_result, args.commands_open)
    (args.output / "pre.png").write_bytes(png)

    live_grid = projection_for_viewport(calibration, *image.size)
    norm_grid = projection_for_viewport(calibration, 1000, 800)
    # Dual-scale [960, 1280] pre-battle inference eliminates Guardian misses (~80ms on GPU)
    layout = predict_layout(
        model, args.output / "pre.png", args.weights, 0.22, args.device, [960, 1280], viewport_width=1000
    )
    del model
    # Optional 9-class Hero + Guardian pre-battle pass (~12ms on GPU): records defending hero locations
    # and recovers any walking Guardian missed by the building model.
    if args.hero_weights is not None and Path(args.hero_weights).exists():
        try:
            hero_model = YOLO(str(args.hero_weights), task="detect")
            hero_layout = predict_layout(
                hero_model, args.output / "pre.png", args.hero_weights, 0.35, args.device, [960], viewport_width=1000
            )
            del hero_model
            def_heroes = [d for d in hero_layout.get("detections", []) if d["class"].startswith("hero_")]
            layout["defending_heroes"] = def_heroes
            has_guardian = any(d["class"].startswith("guardian_") for d in layout.get("detections", []))
            if not has_guardian:
                g_recover = [d for d in hero_layout.get("detections", []) if d["class"].startswith("guardian_")]
                if g_recover:
                    layout["detections"].append(max(g_recover, key=lambda d: d["confidence"]))
            print(f"[PRE] Hero+Guardian pass: {len(def_heroes)} defending heroes", flush=True)
        except Exception as exc:
            print(f"[PRE] Hero+Guardian pass skipped: {exc}", flush=True)
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    (args.output / "layout.json").write_text(json.dumps(layout, indent=2) + "\n")

    with Image.open(args.output / "pre.png") as source:
        pre_pil = source.convert("RGB")
        pre_bgr = battlefield_frame(pre_pil)
    camera = BattleCamera(pre_bgr)

    # Build 8x44x44 encoder; probe Firespitter 150° cones AND X-Bow ground/air modes in pre-deployment
    encoder = BattlefieldGridEncoder(layout, profiles, norm_grid, pre_pil, camera.reference)
    full_grid = projection_for_viewport(calibration, *viewport)
    pre_rgb_arr = np.asarray(pre_pil)
    w_src, h_src = layout["viewport"]["width"], layout["viewport"]["height"]

    firespitter_orientations = []
    fs_dets = sorted(
        (d for d in layout.get("detections", []) if d["class"] == "firespitter" and d.get("confidence", 0.0) >= 0.45),
        key=lambda d: d["confidence"],
        reverse=True,
    )
    if fs_dets:
        try:
            x1, y1, x2, y2 = fs_dets[0]["bbox_xyxy"]
            fx = round((x1 + x2) * 0.5 * viewport[0] / w_src)
            fy = round((y1 + (y2 - y1) * 0.55) * viewport[1] / h_src)
            taps(adb, f"input tap {fx} {fy}")
            time.sleep(0.40)
            cone_png, _, cone_phase = read_frame(adb, templates)
            if cone_phase == "pre_deployment":
                cone_path = args.output / "pre_firespitter_cone.png"
                cone_path.write_bytes(cone_png)
                with Image.open(cone_path) as cone_src:
                    cone_rgb = np.asarray(cone_src.convert("RGB"))
                firespitter_orientations = detect_firespitter_orientations(
                    pre_rgb_arr, cone_rgb, layout, full_grid, encoder.buildings
                )
                print(f"[PRE] Firespitter cones: {firespitter_orientations}", flush=True)
        except Exception as exc:
            print(f"[PRE] Firespitter cone probe skipped: {exc}", flush=True)

    xbow_modes = []
    xb_dets = sorted(
        (d for d in layout.get("detections", []) if d["class"] == "x_bow" and d.get("confidence", 0.0) >= 0.45),
        key=lambda d: d["confidence"],
        reverse=True,
    )
    if xb_dets:
        try:
            x1, y1, x2, y2 = xb_dets[0]["bbox_xyxy"]
            xx = round((x1 + x2) * 0.5 * viewport[0] / w_src)
            xy = round((y1 + (y2 - y1) * 0.55) * viewport[1] / h_src)
            taps(adb, f"input tap {xx} {xy}")
            time.sleep(0.40)
            xb_png, _, xb_phase = read_frame(adb, templates)
            if xb_phase == "pre_deployment":
                xb_path = args.output / "pre_xbow_modes.png"
                xb_path.write_bytes(xb_png)
                with Image.open(xb_path) as xb_src:
                    xb_rgb = np.asarray(xb_src.convert("RGB"))
                xbow_modes = detect_xbow_modes(
                    pre_rgb_arr, xb_rgb, layout, full_grid, encoder.buildings
                )
                print(f"[PRE] X-Bow modes: {xbow_modes}", flush=True)
        except Exception as exc:
            print(f"[PRE] X-Bow mode probe skipped: {exc}", flush=True)

    inferno_modes = []
    inf_dets = sorted(
        (d for d in layout.get("detections", []) if d["class"] == "inferno_tower" and d.get("confidence", 0.0) >= 0.45),
        key=lambda d: d["confidence"],
        reverse=True,
    )
    if inf_dets:
        try:
            x1, y1, x2, y2 = inf_dets[0]["bbox_xyxy"]
            ix = round((x1 + x2) * 0.5 * viewport[0] / w_src)
            iy = round((y1 + (y2 - y1) * 0.55) * viewport[1] / h_src)
            taps(adb, f"input tap {ix} {iy}")
            time.sleep(0.40)
            inf_png, _, inf_phase = read_frame(adb, templates)
            if inf_phase == "pre_deployment":
                inf_path = args.output / "pre_inferno_modes.png"
                inf_path.write_bytes(inf_png)
                with Image.open(inf_path) as inf_src:
                    inf_rgb = np.asarray(inf_src.convert("RGB"))
                inferno_modes = detect_inferno_modes(
                    pre_rgb_arr, inf_rgb, layout, full_grid, encoder.buildings
                )
                print(f"[PRE] Inferno modes: {inferno_modes}", flush=True)
        except Exception as exc:
            print(f"[PRE] Inferno mode probe skipped: {exc}", flush=True)

    spell_tower_types = []
    try:
        spell_tower_types = detect_spell_tower_types(pre_rgb_arr, layout, full_grid, encoder.buildings)
        if spell_tower_types:
            print(f"[PRE] Spell towers: {[(s['mode'], s['tile']) for s in spell_tower_types]}", flush=True)
    except Exception as exc:
        print(f"[PRE] Spell tower classifier skipped: {exc}", flush=True)

    if firespitter_orientations or xbow_modes or inferno_modes or spell_tower_types:
        (args.output / "layout.json").write_text(json.dumps(layout, indent=2) + "\n")

    # Build DefenseFire AFTER pre-deployment probes so ground-only X-Bows are excluded & Firespitter cones respected!
    fire = DefenseFire(layout, profiles, live_grid, camera.reference)

    init_state = encoder.encode(0.0)
    opening_meta = {"planner_mode": "heuristic"}
    if args.opening_planner is not None or args.opening_candidate >= 0 or args.opening_explore != "none":
        from opening_planner.encoder import enumerate_72_candidates, extract_static_buildings
        from opening_planner.inference import OpeningPlannerPolicy, pick_diverse_exploration_candidate

        static_blds = extract_static_buildings(
            layout,
            encoder_buildings=encoder.buildings,
            encoder_non_defense=encoder.non_defense_buildings,
            norm_grid=norm_grid,
        )
        th_blds = [b.tile for b in static_blds if b.name == "town_hall"]
        th_tile_open = th_blds[0] if th_blds else None
        visit_counts: dict[int, int] = {}
        if args.opening_visits_json is not None and args.opening_visits_json.exists():
            raw_vc = json.loads(args.opening_visits_json.read_text(encoding="utf-8"))
            visit_counts = {int(k): int(v) for k, v in raw_vc.items()}

        if args.opening_candidate >= 0:
            cands72 = enumerate_72_candidates(encoder.deployable_mask, th_tile=th_tile_open, buildings=static_blds)
            plan = cands72[int(args.opening_candidate)]
            opening_meta = {
                "planner_mode": "fixed_candidate",
                "candidate_id": plan["candidate_id"],
                "side": plan["side"],
                "wing_swap": plan["wing_swap"],
                "dragon_shift": plan["dragon_shift"],
                "queen_shift": plan["queen_shift"],
            }
            print(
                f"[OPENING] Fixed candidate #{plan['candidate_id']} "
                f"(side={plan['side']} swap={plan['wing_swap']} d={plan['dragon_shift_name']} q={plan['queen_shift_name']})",
                flush=True,
            )
        elif args.opening_planner is not None:
            op_dev = "cuda" if (args.device != "cpu") else "cpu"
            op_policy = OpeningPlannerPolicy(args.opening_planner, device=op_dev)
            ucb_c = 0.22 if args.opening_explore == "ucb" else 0.0
            plan, ranked72 = op_policy.select_plan(
                static_blds,
                encoder.deployable_mask,
                th_tile=th_tile_open,
                temp=args.opening_temp,
                visit_counts=visit_counts if ucb_c > 0.0 else None,
                ucb_c=ucb_c,
            )
            opening_meta = {
                "planner_mode": "neural_ucb" if ucb_c > 0.0 else "neural",
                "ckpt": str(args.opening_planner),
                "temp": float(args.opening_temp),
                "candidate_id": plan["candidate_id"],
                "side": plan["side"],
                "wing_swap": plan["wing_swap"],
                "dragon_shift": plan["dragon_shift"],
                "queen_shift": plan["queen_shift"],
                "top5": [
                    {
                        "cid": x["candidate_id"],
                        "side": x["side"],
                        "swap": x["wing_swap"],
                        "ds": x["dragon_shift"],
                        "qs": x["queen_shift"],
                        "score": x["nn_score"],
                        "dest": x["pred_dest"],
                        "p2": x["pred_2star"],
                        "p3": x["pred_3star"],
                        "dsurv": x["pred_dragon_surv"],
                        "fq": x["pred_funnel"],
                    }
                    for x in ranked72[:5]
                ],
            }
            print(
                f"[OPENING-NN] Picked #{plan['candidate_id']} "
                f"(side={plan['side']} swap={plan['wing_swap']} d={plan['dragon_shift_name']} q={plan['queen_shift_name']}) "
                f"score={plan['nn_score']:.3f} dest={plan['pred_dest']*100:.1f}% "
                f"p2={plan['pred_2star']*100:.0f}% p3={plan['pred_3star']*100:.0f}% dsurv={plan['pred_dragon_surv']:.2f} "
                f"drift=(d:{plan.get('d_inward_drift',0):.2f},q:{plan.get('q_inward_drift',0):.2f}) "
                f"dd=(spiky:{plan.get('d_in_spiky',0)},mono:{plan.get('d_in_mono',0)},sinf:{plan.get('d_in_sinf',0)},ahero:{plan.get('d_in_ahero',0)},refl:{plan.get('d_refl_hps',0):.1f}/s,spl:{plan.get('flank_splash_val',0):.1f})",
                flush=True,
            )
        else:
            plan, ranked72 = pick_diverse_exploration_candidate(
                static_blds,
                encoder.deployable_mask,
                th_tile=th_tile_open,
                visited_counts=visit_counts,
                round_idx=args.opening_round,
            )
            opening_meta = {
                "planner_mode": "explore_diverse",
                "candidate_id": plan["candidate_id"],
                "side": plan["side"],
                "wing_swap": plan["wing_swap"],
                "dragon_shift": plan["dragon_shift"],
                "queen_shift": plan["queen_shift"],
                "explore_score": plan.get("explore_score"),
                "prior_score": plan.get("prior_score"),
                "d_inward_drift": plan.get("d_inward_drift"),
                "q_inward_drift": plan.get("q_inward_drift"),
            }
            print(
                f"[OPENING-EXPLORE] Picked #{plan['candidate_id']} "
                f"(side={plan['side']} swap={plan['wing_swap']} d={plan['dragon_shift_name']} q={plan['queen_shift_name']}) "
                f"explore={plan.get('explore_score')} prior={plan.get('prior_score')} "
                f"drift=(d:{plan.get('d_inward_drift',0):.2f},q:{plan.get('q_inward_drift',0):.2f})",
                flush=True,
            )
    else:
        plan = score_entry_sides(init_state["spatial"], encoder.buildings)
    guardian_tracker = (
        GuardianTracker(encoder.tile_to_viewport(encoder.guardian.tile), pre_bgr)
        if encoder.guardian is not None else None
    )

    # Save opening YOLO + 44x44 entry plan preview image
    opening_vis = draw_opening_yolo(pre_bgr, layout, plan, encoder, encoder.guardian)
    cv2.imwrite(str(args.output / "pre_yolo.jpg"), opening_vis)
    raw_vid_path = (args.output / "battle_raw.mp4") if (args.save_raw_video or args.save_clean_frames) else None
    video_recorder = (
        AnnotatedBattleRecorder(args.output / "battle_annotated.mp4", fps=10.0, raw_output_path=raw_vid_path)
        if not args.no_record_video else None
    )
    if video_recorder is not None:
        video_recorder.write_still(opening_vis, seconds=2.5)

    hud = recognize(image, viewport, *templates)
    global _HUD_BAR_DX
    _HUD_BAR_DX = int(hud.get("bar_dx", 0))
    available = {c["slot"]: c for c in hud.get("cards", []) if c["matches_reference"]}
    _default_counts = {
        1: 4, 2: 2, 3: 2, 4: 2, 5: 2, 6: 1, 7: 1, 8: 1, 9: 1, 10: 1,
        11: 2, 12: 1, 13: 1, 14: 2, 15: 1, 16: 1, 17: 1, 18: 1,
    }
    card_counts = {slot: (c["remaining"] or _default_counts.get(slot, 1)) for slot, c in available.items()}
    cc_found = [s for s in (17, 18) if s in available]
    print(f"[HUD] bar_dx={_HUD_BAR_DX} matched={len(available)} cards cc_spells={cc_found}", flush=True)
    hero_states = [0, 0, 0, 0]  # [Dragon, Queen, Warden, RC]

    def tile_to_screen(cell, transform=None, deploy: bool = False):
        if deploy:
            cell = encoder.raw_lawn_map.get((int(round(cell[0])), int(round(cell[1]))), cell)
        vp = encoder.tile_to_viewport((cell[0] + 0.5, cell[1] + 0.5), transform=transform)
        return (round(float(vp[0]) * viewport[0] / VIEWPORT[0]), round(float(vp[1]) * viewport[1] / VIEWPORT[1]))

    report = {
        "mode": "stage1_potential_fsm",
        "weights": str(args.weights),
        "guardian": (
            {"name": encoder.guardian.name, "tile": [round(float(v), 2) for v in encoder.guardian.tile]}
            if encoder.guardian is not None else None
        ),
        "firespitters": firespitter_orientations,
        "x_bows": xbow_modes,
        "inferno_towers": inferno_modes,
        "spell_towers": spell_tower_types,
        "plan": {k: (list(v) if isinstance(v, tuple) else v) for k, v in plan.items()},
        "opening_planner": opening_meta,
        "stages": [],
        "actions": [],
    }
    report_path = args.output / "run.json"

    def persist():
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    def build_tap_batch(cmd_list):
        instructions = []
        for cmd in cmd_list:
            slot = cmd["slot"]
            if slot not in available:
                continue
            sx, sy = available[slot]["center"]
            instructions.extend((f"input tap {sx} {sy}", "sleep 0.14"))
            for px, py in cmd["points"]:
                instructions.extend((f"input tap {px} {py}", "sleep 0.11"))
            pause_after = float(cmd.get("pause_after", 0.0))
            if pause_after > 0.0:
                instructions.append(f"sleep {pause_after:.2f}")
        return "; ".join(instructions)

    def make_stage(name, unit_cells):
        return {
            "name": name,
            "commands": [
                {"unit": u, "slot": CARDS[u], "points": [tile_to_screen(c, deploy=True) for c in cells]}
                for u, cells in unit_cells
            ],
            "status": "preview",
        }

    dragon_stage = make_stage("dragon_flank", [("dragon_duke", [plan["dragon_flank"]])])
    # Match human 3-star opening: 2 Ice Golems + Archer Queen + Siege Barracks at 6 o'clock corner (t=+6s in parallel)
    queen_stage = make_stage("queen_flank", [
        ("ice_golem", [plan["queen_flank"], plan["queen_flank"]]),
        ("archer_queen", [plan["queen_flank"]]),
        ("siege_barracks", [plan["queen_flank"]]),
    ])
    main_stage = make_stage("main_wave", [
        ("miner_squad", plan["main_line"]),
        ("grand_warden", [plan["center"]]),
        ("druid", plan["main_line"][1:3]),
        ("hog_squad", plan["main_line"][1:3]),
        ("royal_champion", [plan["center"]]),
    ])
    report["stages"] = [dragon_stage, queen_stage, main_stage]
    persist()

    if not args.execute:
        if video_recorder is not None:
            video_recorder.close()
        print(report_path, flush=True)
        return

    # --- PHASE 1: PARALLEL FUNNEL (Dragon @ t=0s + 2x Ice Golem & Queen @ t=6s + live Ice Blocks) ---
    dragon_stage["dispatch_started_monotonic_s"] = time.monotonic()
    taps(adb, build_tap_batch(dragon_stage["commands"]))
    dragon_stage["dispatch_finished_monotonic_s"] = time.monotonic()
    battle_started_at = dragon_stage["dispatch_started_monotonic_s"]
    dragon_stage["status"] = "sent"
    hero_states[0] = 1

    deadline = time.monotonic() + 8.5
    retry_at = time.monotonic() + 2.2
    retries = 0
    while True:
        first_frame = read_battle_frame(adb, templates, viewport)
        after_dragon, _, phase, _ = first_frame
        if phase == "battle":
            break
        now_t = time.monotonic()
        if now_t >= retry_at and retries < 2 and dragon_stage["commands"]:
            retries += 1
            retry_at = now_t + 2.4
            px0, py0 = dragon_stage["commands"][0]["points"][0]
            # Nudge outward from base center & stay safely below top timer HUD (y >= 175)
            dx, dy = px0 - 900.0, py0 - 620.0
            norm = max(1.0, math.hypot(dx, dy))
            step_px = 45.0 * retries
            nx = int(np.clip(round(px0 + dx / norm * step_px), 90, 1710))
            ny = int(np.clip(round(py0 + dy / norm * step_px), 175, 1140))
            print(f"[PRE] Dragon tap ({px0},{py0}) still {phase}; retrying outward at ({nx},{ny})", flush=True)
            retry_cmd = dict(dragon_stage["commands"][0], points=[(nx, ny)])
            taps(adb, build_tap_batch([retry_cmd]))
            dragon_stage["dispatch_finished_monotonic_s"] = time.monotonic()
            continue
        if now_t >= deadline:
            raise RuntimeError(f"Dragon deployment did not enter battle: {phase}")
    after_dragon.save(args.output / "dragon_flank.png")
    stage_card_changes(dragon_stage, image, after_dragon, viewport, templates, persist)
    dd_delta = float((dragon_stage.get("card_changes") or {}).get("dragon_duke", {}).get("appearance_delta") or 0.0)
    if dd_delta < 0.15 and dragon_stage["commands"]:
        px0, py0 = dragon_stage["commands"][0]["points"][0]
        dx, dy = px0 - 900.0, py0 - 620.0
        norm = max(1.0, math.hypot(dx, dy))
        nx = int(np.clip(round(px0 + dx / norm * 55.0), 90, 1710))
        ny = int(np.clip(round(py0 + dy / norm * 55.0), 175, 1140))
        print(f"[PRE] Dragon card unchanged (delta={dd_delta:.2f}); retrying outward at ({nx},{ny})", flush=True)
        retry_cmd = dict(dragon_stage["commands"][0], points=[(nx, ny)])
        taps(adb, build_tap_batch([retry_cmd]))
        time.sleep(0.5)
        after_dragon, _, _, _ = read_battle_frame(adb, templates, viewport)
        after_dragon.save(args.output / "dragon_flank.png")
        stage_card_changes(dragon_stage, image, after_dragon, viewport, templates, persist)

    sx, sy = tile_to_screen(plan["dragon_flank"], deploy=True)
    dragon_seed = (sx * VIEWPORT[0] / viewport[0], sy * VIEWPORT[1] / viewport[1])
    qsx, qsy = tile_to_screen(plan["queen_flank"], deploy=True)
    queen_seed_vp = (qsx * VIEWPORT[0] / viewport[0], qsy * VIEWPORT[1] / viewport[1])
    dragon_tracker = DragonTracker(dragon_seed, pre_bgr=pre_bgr, exclude_point=queen_seed_vp)

    battle_perc = None
    if not args.no_battle_vision:
        hw_p = args.hero_vision_weights
        aw_p = args.army_vision_weights
        if (hw_p is not None and hw_p.exists()) or (aw_p is not None and aw_p.exists()):
            try:
                import torch as _bv_torch
                from battle_vision.perception import BattleUnitPerception

                bv_dev = "cuda" if (_bv_torch.cuda.is_available() and str(args.device) != "cpu") else "cpu"
                battle_perc = BattleUnitPerception(
                    hero_weights=(hw_p if (hw_p is not None and hw_p.exists()) else None),
                    army_weights=(aw_p if (aw_p is not None and aw_p.exists()) else None),
                    device=bv_dev,
                    hero_imgsz=832,
                    hero_conf=0.22,
                    army_thresh=0.42,
                )
                battle_perc.predict(pre_bgr, pre_bgr)  # warmup GPU kernels before live loop
                report["battle_vision"] = {
                    "hero_weights": str(hw_p) if (hw_p is not None and hw_p.exists()) else None,
                    "army_weights": str(aw_p) if (aw_p is not None and aw_p.exists()) else None,
                    "device": bv_dev,
                }
                print(
                    f"[BATTLE-VISION] Active on {bv_dev}: hero={hw_p.name if hw_p else None}, "
                    f"army={aw_p.name if aw_p else None}",
                    flush=True,
                )
            except Exception as bv_exc:
                print(f"[BATTLE-VISION] Warning: fallback to legacy HSV trackers ({bv_exc})", flush=True)
                battle_perc = None
    queen_last_tile = np.asarray(plan["queen_flank"], dtype=float)
    ice_policy = IceBlockPolicy(args.ice_block_cooldown)
    flank_tracker = FlankFeatureTracker()
    flank_ctrl = FlankHeroController(
        args.flank_policy,
        device="cpu",
        explore_bucket_ice=args.flank_explore_ice,
        explore_bucket_queen=args.flank_explore_queen,
    )
    flank_recorder = (
        FlankMicroRecorder(
            explore_bucket_ice=args.flank_explore_ice,
            explore_bucket_queen=args.flank_explore_queen,
        )
        if (args.record_bc or args.record_flank)
        else None
    )
    ice_slot_xy = available[CARDS["ice_block"]]["center"]
    ice_casts = []
    dragon_stage["ice_block"] = {"casts": ice_casts}
    if args.flank_policy is not None:
        report["flank_policy"] = str(args.flank_policy)
    if args.flank_explore_ice >= 0 or args.flank_explore_queen >= 0:
        report["flank_explore"] = {"ice": args.flank_explore_ice, "queen": args.flank_explore_queen}

    df = np.asarray(plan["dragon_flank"], dtype=float)
    dragon_last_tile = df + 5.0 * (np.array([22.0, 22.0]) - df) / max(1.0, float(np.linalg.norm(np.array([22.0, 22.0]) - df)))
    dragon_still_alive = True
    # Phoenix pet revives Dragon Duke ~1s after 1st death; track death transitions so Revive waits for 2nd (true) death!
    dragon_prev_alive = True
    dragon_death_count = 0
    dragon_gray_since: float | None = None
    dragon_ready_to_revive = False
    dragon_first_death_t_s: float | None = None
    dragon_total_alive_s = 0.0
    dragon_life_last_t = 0.0

    def update_dragon_life(hud_img, t_battle: float):
        nonlocal dragon_still_alive, dragon_prev_alive, dragon_death_count, dragon_gray_since
        nonlocal dragon_ready_to_revive, dragon_first_death_t_s, dragon_total_alive_s, dragon_life_last_t
        dt_life = max(0.0, min(2.0, t_battle - dragon_life_last_t))
        dragon_life_last_t = max(dragon_life_last_t, t_battle)
        if dragon_still_alive:
            dragon_total_alive_s += dt_life
        if t_battle < 4.0:
            return
        # While Dragon Duke is alive OR in Phoenix invulnerability, the HUD HP bar either stays colored
        # or flashes red every ~0.5-1.0s; once truly KO'd, the bar stays 0.0 continuously with NO red flash!
        alive_now = hero_hp_fraction(hud_img, SLOTS["dragon_duke"]) > 0.0
        if alive_now:
            dragon_still_alive = True
            dragon_prev_alive = True
            dragon_gray_since = None
        else:
            if dragon_gray_since is None:
                dragon_gray_since = t_battle
            gray_dur = t_battle - dragon_gray_since
            # Continuously 0.0 (no green/yellow/red flash at all) for >= 2.5s means Phoenix is over & truly KO'd!
            if gray_dur >= 2.5:
                if dragon_first_death_t_s is None:
                    dragon_first_death_t_s = round(dragon_gray_since, 2)
                dragon_still_alive = False
                dragon_ready_to_revive = True

    queen_deployed = False
    queen_deployed_at: float | None = None
    queen_hp_hist: list[tuple[float, float]] = []
    queen_zero_since: float | None = None
    queen_still_alive = False
    queen_first_death_t_s: float | None = None
    queen_total_alive_s = 0.0
    queen_life_last_t = 0.0

    def update_queen_life(hud_img, t_battle: float):
        nonlocal queen_still_alive, queen_first_death_t_s, queen_total_alive_s, queen_life_last_t
        if not queen_deployed or queen_deployed_at is None:
            return
        dt_q = max(0.0, min(2.0, t_battle - queen_life_last_t))
        queen_life_last_t = max(queen_life_last_t, t_battle)
        q_hp_now = hero_hp_fraction(hud_img, SLOTS["archer_queen"])
        if q_hp_now > 0.0:
            queen_still_alive = True
            queen_total_alive_s += dt_q
        elif t_battle - queen_deployed_at >= 3.0:
            if queen_zero_since is not None and (t_battle - queen_zero_since) >= 2.0:
                if queen_first_death_t_s is None:
                    queen_first_death_t_s = round(queen_zero_since, 2)
                queen_still_alive = False

    def maybe_trigger_queen_ability(
        hud_img,
        frame_bgr,
        t_battle: float,
        t_log: float,
        phase_label: str,
        *,
        p_queen_precomputed: float | None = None,
    ) -> bool:
        nonlocal queen_hp_hist, queen_zero_since
        if not queen_deployed or hero_states[1] != 1 or queen_deployed_at is None:
            return False
        if t_battle - queen_deployed_at < 1.5:
            return False
        q_slot = SLOTS["archer_queen"]
        q_info = available.get(q_slot)
        if q_info is None:
            return False
        q_hp = hero_hp_fraction(hud_img, q_slot)
        if q_hp <= 0.0:
            if queen_hp_hist:
                if queen_zero_since is None:
                    queen_zero_since = t_battle
                elif t_battle - queen_zero_since >= 1.2:
                    hero_states[1] = 2  # already KO'd or auto-ability spent
            return False
        queen_zero_since = None
        queen_hp_hist.append((t_battle, q_hp))
        queen_hp_hist = [(t, v) for t, v in queen_hp_hist if t_battle - t <= 1.6]
        should_cast, reason = flank_ctrl.evaluate_queen_ability(
            tracker=flank_tracker,
            t_battle=t_battle,
            queen_deployed=queen_deployed,
            queen_deployed_at=queen_deployed_at,
            queen_ability_ready=(hero_states[1] == 1),
            queen_hud_hp=q_hp,
            queen_hp_hist=queen_hp_hist,
            p_queen_precomputed=p_queen_precomputed,
        )
        if not should_cast or reason is None:
            return False
        peak_hp = max((v for _, v in queen_hp_hist), default=q_hp)
        cur_hp = q_hp
        qx, qy = q_info["center"]
        taps(adb, f"input tap {qx} {qy}")
        hero_states[1] = 2
        ev = {
            "t": round(t_log, 3),
            "slot": q_slot,
            "grid": None,
            "kind": "hero_ability",
            "reason": reason,
            "phase": phase_label,
        }
        report["actions"].append(ev)
        persist()
        if video_recorder is not None:
            video_recorder.write_banner_frame(
                frame_bgr,
                f"DECISION +{t_battle:.1f}s: QUEEN ABILITY ({reason})",
                f"hp={int(round(cur_hp * 100))}% (peak={int(round(peak_hp * 100))}%)",
                seconds=0.8,
            )
        return True

    funnel_log = {"samples": []}
    funnel_extended_logged = False
    max_funnel_extend_s = 8.0
    early_clean_min_s = max(30.5, float(args.main_wave_at) - 3.0)
    last_edge_rim_cnt: int | None = None
    last_rim_progress_t: float | None = None
    funnel_wait_reason = "base_timer"
    dragon_trail_tiles: list[np.ndarray] = []

    with closing(healing_frames(adb, templates, viewport, funnel_log)) as fframes:
        for fs in fframes:
            elapsed_b = time.monotonic() - battle_started_at
            if fs.phase != "battle":
                break
            dragon_frozen_now = bool(ice_casts and (elapsed_b - float(ice_casts[-1]["t"])) < 6.8)

            # Fast exit if both flank heroes already fell (waiting burns battle clock with zero clearing)
            if queen_deployed and elapsed_b >= 27.0 and (not dragon_still_alive) and (not queen_still_alive):
                funnel_wait_reason = "both_flanks_fallen_early"
                print(
                    f"[FUNNEL] Both flank heroes fallen at t={elapsed_b:.1f}s -> launching main_wave early!",
                    flush=True,
                )
                break

            # Evaluate full-edge connected-chain funnel readiness from early_clean_min_s onward
            if elapsed_b >= early_clean_min_s:
                live_rt = retarget_main_line_to_outer_buildings(
                    plan,
                    encoder.deployable_mask,
                    encoder.buildings,
                    encoder.non_defense_buildings,
                    dragon_tile=dragon_last_tile,
                    dragon_trail=dragon_trail_tiles,
                    queen_tile=np.asarray(plan["queen_flank"], dtype=float) if queen_deployed else None,
                    dragon_alive=dragon_still_alive,
                    dragon_frozen=dragon_frozen_now,
                    queen_alive=queen_still_alive,
                )
                cur_edge_cnt = int(live_rt.get("total_edge_rim_cnt", 0))
                if last_edge_rim_cnt is None or cur_edge_cnt < last_edge_rim_cnt:
                    last_edge_rim_cnt = cur_edge_cnt
                    last_rim_progress_t = elapsed_b
                elif last_rim_progress_t is None:
                    last_rim_progress_t = elapsed_b

                live_clean = bool(live_rt.get("funnel_clean", False))
                live_chain_span = float(live_rt.get("full_chain_span", 0.0))
                live_l_leak = int(live_rt.get("left_leak_cnt", 0))
                live_r_leak = int(live_rt.get("right_leak_cnt", 0))
                live_n_outer = len(live_rt.get("outer_targets") or [])

                if elapsed_b < args.main_wave_at:
                    # Early launch ONLY when BOTH flanks already severed clean >=6.5t gaps & narrow mouth
                    if live_clean and live_n_outer <= 4 and elapsed_b >= (args.main_wave_at - 3.0):
                        funnel_wait_reason = "early_clean_funnel"
                        print(
                            f"[FUNNEL] Clean bilateral funnel achieved early at t={elapsed_b:.1f}s "
                            f"(chain={live_chain_span:.1f}t, gaps=L{live_rt.get('left_gap_t')}/R{live_rt.get('right_gap_t')}, "
                            f"outer={live_n_outer}) -> launching main_wave!",
                            flush=True,
                        )
                        break
                else:
                    # Past base main_wave_at (34s): dynamically wait up to +8.0s (42s max) ONLY while
                    # the entry edge still leaks AND an active flank hero can productively cut a leaking side!
                    if live_clean:
                        funnel_wait_reason = "extended_until_clean" if funnel_extended_logged else "clean_at_base"
                        if funnel_extended_logged:
                            print(
                                f"[FUNNEL] Entry funnel cleanly severed at t={elapsed_b:.1f}s "
                                f"(chain={live_chain_span:.1f}t, gaps=L{live_rt.get('left_gap_t')}/R{live_rt.get('right_gap_t')}) -> launching main_wave!",
                                flush=True,
                            )
                        break

                    within_budget = elapsed_b < (args.main_wave_at + max_funnel_extend_s)
                    d_help = bool(live_rt.get("dragon_can_help", False))
                    q_help = bool(live_rt.get("queen_can_help", False))
                    # If Dragon is temporarily in Ice Block but will unfreeze with >=2.5s left in wait budget
                    # AND his flank side still leaks, allow waiting if he was clearing that edge.
                    d_unfreeze_soon = bool(
                        dragon_still_alive and dragon_frozen_now and ice_casts
                        and (float(ice_casts[-1]["t"]) + 7.0) <= (args.main_wave_at + max_funnel_extend_s - 2.5)
                        and (live_l_leak > 0 or live_r_leak > 0)
                    )
                    hero_can_help = d_help or q_help or d_unfreeze_soon
                    # Anti-stall: stop waiting if no outer-rim building on the entry edge fell for 6.5s
                    stalled_s = (elapsed_b - last_rim_progress_t) if last_rim_progress_t is not None else 0.0
                    is_stalled = (elapsed_b >= args.main_wave_at + 3.0) and (stalled_s >= 6.5)

                    if within_budget and hero_can_help and (not is_stalled):
                        if not funnel_extended_logged:
                            print(
                                f"[FUNNEL] Edge still leaking at t={elapsed_b:.1f}s "
                                f"(mode={live_rt.get('launch_mode')}, chain={live_chain_span:.1f}t, "
                                f"leak=L{live_l_leak}/R{live_r_leak}, D_help={d_help}, Q_help={q_help}, D_ice={dragon_frozen_now}) "
                                f"-> extending up to +{max_funnel_extend_s:.0f}s...",
                                flush=True,
                            )
                            funnel_extended_logged = True
                    else:
                        if not within_budget:
                            funnel_wait_reason = "max_extend_timeout"
                        elif is_stalled:
                            funnel_wait_reason = "rim_stalled_active_cut"
                        else:
                            funnel_wait_reason = "no_hero_on_leak_active_cut"
                        print(
                            f"[FUNNEL] Launching main_wave at t={elapsed_b:.1f}s ({funnel_wait_reason}: "
                            f"mode={live_rt.get('launch_mode')}, chain={live_chain_span:.1f}t, leak=L{live_l_leak}/R{live_r_leak})",
                            flush=True,
                        )
                        break
            if time.monotonic() - fs.timestamp > 0.35:
                continue

            # Deploy 2 Ice Golems + Archer Queen at 6 o'clock corner at t >= 6.0s (parallel funnel!)
            if not queen_deployed and elapsed_b >= args.queen_delay:
                queen_stage["dispatch_started_monotonic_s"] = time.monotonic()
                taps(adb, build_tap_batch(queen_stage["commands"]))
                queen_stage["dispatch_finished_monotonic_s"] = time.monotonic()
                queen_stage["status"] = "sent"
                hero_states[1] = 1
                card_counts[SLOTS["siege_barracks"]] = 0
                card_counts[SLOTS["ice_golem"]] = 0
                queen_deployed = True
                queen_deployed_at = time.monotonic() - battle_started_at
                queen_still_alive = True
                queen_life_last_t = queen_deployed_at
                persist()
                if video_recorder is not None:
                    video_recorder.write_banner_frame(
                        fs.frame,
                        f"FUNNEL +{elapsed_b:.1f}s: 2x ICE GOLEM + QUEEN + SIEGE @ 6 O'CLOCK",
                        f"queen_flank={list(plan['queen_flank'])} (parallel with Dragon)",
                        seconds=0.8,
                    )
                continue

            # Track Dragon Duke, Guardian & outer non-defense funnel clearance continuously during funnel!
            ftr, fgray = camera.align(fs.frame)
            if ftr is not None and fgray is not None:
                encoder.update_alive_buildings(elapsed_b, ftr, fgray, frame_bgr=fs.frame)
            live_g_tile_s1 = None
            if guardian_tracker is not None and ftr is not None:
                g_px_s1, _ = guardian_tracker.observe(
                    fs.frame,
                    elapsed_b,
                    transform=ftr,
                    shrine_alive=(encoder.guardian.alive if encoder.guardian is not None else True),
                )
                if g_px_s1 is not None:
                    live_g_tile_s1 = np.asarray(encoder.viewport_to_tile(g_px_s1), dtype=float)
            if live_g_tile_s1 is None and encoder.guardian is not None and encoder.guardian.alive:
                live_g_tile_s1 = np.asarray(encoder.guardian.tile, dtype=float)

            update_queen_life(fs.image, elapsed_b)
            update_dragon_life(fs.image, elapsed_b)
            dragon_hud_hp = hero_hp_fraction(fs.image, SLOTS["dragon_duke"])
            queen_hud_hp_s1 = hero_hp_fraction(fs.image, SLOTS["archer_queen"]) if queen_deployed else 0.0
            obs = None
            dragon_pos_for_ice = None
            v_res_s1 = (
                battle_perc.predict(fs.frame, pre_aligned_bgr=None)
                if (battle_perc is not None and battle_perc.hero_model is not None)
                else None
            )
            if v_res_s1 is not None and ftr is not None and queen_deployed and "archer_queen" in v_res_s1.heroes:
                q_det = v_res_s1.heroes["archer_queen"]
                inv_q = cv2.invertAffineTransform(ftr)
                q_cand = np.asarray(encoder.viewport_to_tile(inv_q @ np.r_[q_det.xy[0], q_det.xy[1], 1.0]), dtype=float)
                if float(np.linalg.norm(q_cand - queen_last_tile)) <= 14.0 or q_det.conf >= 0.55:
                    queen_last_tile = q_cand
            if dragon_still_alive and ftr is not None:
                obs = dragon_tracker.observe(
                    fs.frame,
                    ftr,
                    fs.timestamp,
                    hud_hp_frac=dragon_hud_hp,
                    vision_det=(v_res_s1.heroes.get("dragon_duke") if v_res_s1 is not None else None),
                    vision_enabled=(v_res_s1 is not None),
                )
                if obs is not None:
                    dragon_pos_for_ice = obs.position
                    inv_f = cv2.invertAffineTransform(ftr)
                    dragon_last_tile = encoder.viewport_to_tile(inv_f @ np.r_[obs.position, 1.0])
                    dragon_trail_tiles.append(dragon_last_tile.copy())
                else:
                    # Brief VFX / overlapping enemy-hero holdover (up to 1.8s, strictly after confirmed lock!)
                    dragon_pos_for_ice = dragon_tracker.recent_position(ftr, fs.timestamp, max_age=1.8)

            confirmed_s1: list[dict] = []
            air_score_s1 = 0.0
            if dragon_still_alive and dragon_pos_for_ice is not None and ftr is not None:
                confirmed_s1, _ = fire.estimate(dragon_pos_for_ice, ftr, fgray, fs.timestamp)
                air_score_s1 = float(sum(2 if item["class"] in {"air_defense", "monolith", "inferno_tower", "firespitter", "scattershot", "spiky_tower", "revenge_tower", "guardian_longshot", "guardian_log_thrower"} else 1 for item in confirmed_s1))

            # Scan live defending hero purple bars around Dragon Duke so enemy hero focus fire is visible to Flank-NN!
            d_dist_ehero_s1 = None
            d_near_ehero_cnt_s1 = 0
            if dragon_still_alive and ftr is not None and dragon_pos_for_ice is not None:
                dx_p, dy_p = int(round(float(dragon_pos_for_ice[0]))), int(round(float(dragon_pos_for_ice[1])))
                roi_d = (max(0, dx_p - 170), max(45, dy_p - 170), min(VIEWPORT[0], dx_p + 170), min(820, dy_p + 170))
                inv_e = cv2.invertAffineTransform(ftr)
                eh_dists = []
                for ex, ey in detect_enemy_hero_bars(fs.frame, pre_bgr, roi_d):
                    eh_t = np.asarray(encoder.viewport_to_tile(inv_e @ np.r_[ex, ey, 1.0]), dtype=float)
                    eh_d = float(np.linalg.norm(dragon_last_tile - eh_t))
                    eh_dists.append(eh_d)
                    if eh_d <= 6.5:
                        d_near_ehero_cnt_s1 += 1
                if eh_dists:
                    d_dist_ehero_s1 = min(eh_dists)
                if d_near_ehero_cnt_s1 > 0:
                    air_score_s1 += 2.0 * d_near_ehero_cnt_s1

            d_dist_g_s1 = (
                float(np.linalg.norm(dragon_last_tile - live_g_tile_s1))
                if (live_g_tile_s1 is not None) else None
            )
            q_tile_approx = queen_last_tile.copy()
            q_dist_g_s1 = (
                float(np.linalg.norm(q_tile_approx - live_g_tile_s1))
                if (queen_deployed and live_g_tile_s1 is not None) else None
            )
            ice_rem_s1 = max(0, 2 - len(ice_casts))
            mask_ice_s1 = bool(
                dragon_still_alive and ice_rem_s1 > 0 and dragon_pos_for_ice is not None and ftr is not None
                and ((elapsed_b - flank_tracker.last_ice_t) >= flank_ctrl.min_ice_spacing_s if flank_tracker.last_ice_t is not None else True)
            )
            mask_queen_s1 = bool(
                queen_deployed and hero_states[1] == 1 and queen_deployed_at is not None
                and (elapsed_b - queen_deployed_at) >= 1.5 and queen_hud_hp_s1 > 0.0
            )
            g_name_live = encoder.guardian.name if encoder.guardian is not None else None
            g_alive_live = bool(encoder.guardian is not None and encoder.guardian.alive)
            d_air_dps_s1, d_lethal_s1 = estimate_unit_incoming_dps(
                encoder.buildings,
                dragon_last_tile,
                target_unit="dragon",
                dest_frac=0.15,
                live_guardian_tile=live_g_tile_s1,
                guardian_name=g_name_live,
                guardian_alive=g_alive_live,
            )
            if d_near_ehero_cnt_s1 > 0:
                d_air_dps_s1 += 260.0 * d_near_ehero_cnt_s1
                d_lethal_s1 += d_near_ehero_cnt_s1
            q_gnd_dps_s1, _ = (
                estimate_unit_incoming_dps(
                    encoder.buildings,
                    q_tile_approx,
                    target_unit="queen",
                    dest_frac=0.15,
                    live_guardian_tile=live_g_tile_s1,
                    guardian_name=g_name_live,
                    guardian_alive=g_alive_live,
                )
                if queen_deployed
                else (0.0, 0)
            )
            flank_feat_s1 = flank_tracker.build_step(
                t_battle=elapsed_b,
                is_stage2=False,
                t_since_main=0.0,
                dragon_alive=dragon_still_alive,
                dragon_hud_hp=dragon_hud_hp,
                dragon_bar_w=(obs.health_width if obs is not None else None),
                air_fire_score=air_score_s1,
                air_fire_count=len(confirmed_s1) + d_near_ehero_cnt_s1,
                ice_remaining=ice_rem_s1,
                dragon_dist_main=None,
                dragon_safe_for_ice=True,
                dragon_dist_guard=d_dist_g_s1,
                dragon_dist_ehero=d_dist_ehero_s1,
                queen_deployed=queen_deployed,
                queen_ability_ready=(hero_states[1] == 1),
                queen_hud_hp=queen_hud_hp_s1,
                queen_deployed_at=queen_deployed_at,
                queen_dist_guard=q_dist_g_s1,
                queen_dist_ehero=None,
                dragon_air_dps=d_air_dps_s1,
                dragon_lethal_cnt=d_lethal_s1,
                queen_ground_dps=q_gnd_dps_s1,
                guardian_name=g_name_live,
            )
            p_ice_s1, p_q_s1 = flank_ctrl.predict_probs(flank_tracker) if flank_ctrl.is_neural else (None, None)

            did_q_s1 = maybe_trigger_queen_ability(
                fs.image, fs.frame, elapsed_b, -max(0.0, args.main_wave_at - elapsed_b), "FUNNEL",
                p_queen_precomputed=p_q_s1,
            )
            did_ice_s1 = False
            if (not did_q_s1) and dragon_still_alive and len(ice_casts) < 2 and dragon_pos_for_ice is not None and ftr is not None:
                should_cast, score, ice_reason = flank_ctrl.evaluate_ice_block(
                    tracker=flank_tracker,
                    t_battle=elapsed_b,
                    now_mono=fs.timestamp,
                    ice_policy=ice_policy,
                    health_width=(obs.health_width if obs is not None else None),
                    confirmed_defenses=confirmed_s1,
                    dragon_hud_hp=dragon_hud_hp,
                    ice_remaining=ice_rem_s1,
                    dragon_alive=dragon_still_alive,
                    dragon_safe_for_ice=True,
                    p_ice_precomputed=p_ice_s1,
                )
                if should_cast:
                    shadow_pos = (float(dragon_pos_for_ice[0]), min(float(VIEWPORT[1] - 10), float(dragon_pos_for_ice[1]) + 28.0))
                    px = round(shadow_pos[0] * viewport[0] / VIEWPORT[0])
                    py = round(shadow_pos[1] * viewport[1] / VIEWPORT[1])
                    taps(adb, f"input tap {ice_slot_xy[0]} {ice_slot_xy[1]}; sleep 0.14; input tap {px} {py}")
                    ice_policy.record_attempt(fs.timestamp)
                    flank_tracker.reset_ice_history(elapsed_b)
                    did_ice_s1 = True
                    ev = {
                        "number": len(ice_casts) + 1,
                        "t": round(elapsed_b, 2),
                        "point": [px, py],
                        "health_width": (obs.health_width if obs is not None else None),
                        "score": round(float(score), 1),
                        "reason": ice_reason,
                    }
                    ice_casts.append(ev)
                    card_counts[SLOTS["ice_block"]] = max(0, card_counts.get(SLOTS["ice_block"], 0) - 1)
                    persist()
                    if video_recorder is not None:
                        video_recorder.write_banner_frame(
                            fs.frame,
                            f"DECISION +{elapsed_b:.1f}s: ICE BLOCK #{ev['number']} ({ice_reason})",
                            f"hp_w={ev['health_width']} | air_fire_score={score:.1f}",
                            target_px=shadow_pos,
                            seconds=1.2,
                        )

            if flank_recorder is not None:
                flank_recorder.record(
                    elapsed_b,
                    flank_feat_s1,
                    act_ice=did_ice_s1,
                    act_queen=did_q_s1,
                    mask_ice=mask_ice_s1,
                    mask_queen=mask_queen_s1,
                    dragon_alive=dragon_still_alive,
                    queen_alive=queen_still_alive,
                )
            if did_q_s1 or did_ice_s1:
                continue

            if video_recorder is not None:
                rem_s = max(0.0, args.main_wave_at - elapsed_b)
                video_recorder.write_banner_frame(
                    fs.frame,
                    f"PARALLEL FUNNEL +{elapsed_b:.1f}s | main wave in {rem_s:.1f}s | ice={len(ice_casts)}/2",
                    f"Dragon {'alive' if dragon_still_alive else 'fallen'} @ {[round(float(v),1) for v in dragon_last_tile]} | Queen {'clearing' if queen_deployed else 'waiting'}",
                    target_px=(obs.position if obs is not None else None),
                    seconds=0.1,
                )

    # Snapshot funnel-end telemetry (Dragon/Queen flank clearance & survival right before main_wave launches)
    def _flank_cleared_ratio(flank_cell, radius: float = 13.5) -> float | None:
        all_b = [*encoder.buildings, *encoder.non_defense_buildings]
        near = [b for b in all_b if math.hypot(float(b.tile[0]) - flank_cell[0], float(b.tile[1]) - flank_cell[1]) <= radius]
        if not near:
            return None
        return round(sum(1 for b in near if not b.alive) / len(near), 3)

    dragon_alive_at_main_wave = bool(dragon_still_alive)
    queen_alive_at_main_wave = bool(queen_still_alive)
    dragon_flank_cleared_ratio = _flank_cleared_ratio(plan["dragon_flank"])
    queen_flank_cleared_ratio = _flank_cleared_ratio(plan["queen_flank"])
    # Center corridor intact ratio: we WANT outer buildings directly in front of main_wave STILL ALIVE
    # (so Dragon/Queen didn't hollow out the center and cause Miners/Hogs to split sideways!)
    all_b_funnel = [*encoder.buildings, *encoder.non_defense_buildings]
    center_near_b = [
        b for b in all_b_funnel
        if math.hypot(float(b.tile[0]) - plan["center"][0], float(b.tile[1]) - plan["center"][1]) <= 10.5
    ]
    center_corridor_intact_ratio = (
        round(sum(1 for b in center_near_b if b.alive) / len(center_near_b), 3)
        if center_near_b else None
    )
    funnel_dest_est = (
        round(sum(1 for b in all_b_funnel if not b.alive) / len(all_b_funnel), 3)
        if all_b_funnel else None
    )
    th_destroyed_t_s: float | None = None
    army_compact_samples: list[float] = []

    # --- PHASE 2 & 3: MAIN_PUSH + FULL-EDGE SYNCHRONIZED OUTER-RIM ALIGNMENT + 10Hz CLOSED_LOOP_MICRO ---
    # Re-aim main_wave directly at the remaining alive outer buildings across the entry rim so all outer
    # buildings fall synchronously (or leaking shoulders are pre-cut 2.1s early) before Hogs/Warden/RC surge!
    main_launch_elapsed_b = round(time.monotonic() - battle_started_at, 2)
    dragon_frozen_at_launch = bool(ice_casts and (main_launch_elapsed_b - float(ice_casts[-1]["t"])) < 6.8)
    retarget = retarget_main_line_to_outer_buildings(
        plan,
        encoder.deployable_mask,
        encoder.buildings,
        encoder.non_defense_buildings,
        dragon_tile=dragon_last_tile,
        dragon_trail=dragon_trail_tiles,
        queen_tile=np.asarray(plan["queen_flank"], dtype=float) if queen_deployed else None,
        dragon_alive=dragon_still_alive,
        dragon_frozen=dragon_frozen_at_launch,
        queen_alive=queen_still_alive,
    )
    report["main_wave_retarget"] = {
        "retargeted": retarget["retargeted"],
        "main_wave_elapsed_s": main_launch_elapsed_b,
        "funnel_wait_reason": funnel_wait_reason,
        "launch_mode": retarget.get("launch_mode", "clean_sync"),
        "funnel_clean": bool(retarget.get("funnel_clean", True)),
        "full_chain_span": float(retarget.get("full_chain_span", 0.0)),
        "left_leak_cnt": int(retarget.get("left_leak_cnt", 0)),
        "right_leak_cnt": int(retarget.get("right_leak_cnt", 0)),
        "left_gap_t": float(retarget.get("left_gap_t", 15.0)),
        "right_gap_t": float(retarget.get("right_gap_t", 15.0)),
        "orig_main_line": [list(c) for c in plan["main_line"]],
        "new_main_line": [list(c) for c in retarget["main_line"]],
        "orig_center": list(plan["center"]),
        "new_center": list(retarget["center"]),
        "raw_rim_span": retarget.get("raw_rim_span", 0.0),
        "rim_span": retarget.get("rim_span", 0.0),
        "pinch_mode": bool(retarget.get("pinch_mode", False)),
        "shoulder_line": [list(c) for c in retarget.get("shoulder_line", [])],
        "inner_miner_line": [list(c) for c in retarget.get("inner_miner_line", [])],
        "pinch_archers": [list(c) for c in retarget.get("pinch_archers", [])],
        "outer_targets": retarget["outer_targets"],
    }
    pinch_archers_used = 0
    if retarget["retargeted"]:
        main_line_now = retarget["main_line"]
        core_line_now = retarget.get("core_line", main_line_now[1:3])
        center_now = retarget["center"]
        miner_pause_s = float(retarget.get("miner_headstart_s", 1.35))
        if retarget.get("pinch_mode") and retarget.get("shoulder_line") and retarget.get("inner_miner_line"):
            # Synchronized Two-Beat Launch (bilateral_pinch OR asym_shoulder_cut):
            # Beat 1 cuts protruding shoulder outer building(s) + optional edge-snip Archers ~2.1s early;
            # Beat 2 drops remaining inner Miners + Warden + Druids + Hogs + RC synchronously into the core!
            sh_line = retarget["shoulder_line"]
            in_line = retarget["inner_miner_line"]
            pinch_pause_s = float(retarget.get("pinch_pause_s", 2.1))
            p_arch = list(retarget.get("pinch_archers") or [])
            cmds_now = []
            if p_arch and SLOTS["archer"] in available and card_counts.get(SLOTS["archer"], 0) >= 1:
                use_arch = p_arch[: int(card_counts.get(SLOTS["archer"], 0))]
                cmds_now.append({
                    "unit": "archer",
                    "slot": SLOTS["archer"],
                    "points": [tile_to_screen(c, deploy=True) for c in use_arch],
                })
                pinch_archers_used = len(use_arch)
            cmds_now.append({
                "unit": "miner_squad",
                "slot": CARDS["miner_squad"],
                "points": [tile_to_screen(c, deploy=True) for c in sh_line],
                "pause_after": pinch_pause_s,
            })
            cmds_now.append({
                "unit": "miner_squad",
                "slot": CARDS["miner_squad"],
                "points": [tile_to_screen(c, deploy=True) for c in in_line],
            })
            cmds_now.append({
                "unit": "grand_warden",
                "slot": CARDS["grand_warden"],
                "points": [tile_to_screen(center_now, deploy=True)],
                "pause_after": miner_pause_s,
            })
            for u, cells in (("druid", core_line_now), ("hog_squad", core_line_now), ("royal_champion", [center_now])):
                cmds_now.append({
                    "unit": u,
                    "slot": CARDS[u],
                    "points": [tile_to_screen(c, deploy=True) for c in cells],
                })
            main_stage["commands"] = cmds_now
            mode_tag = str(retarget.get("launch_mode", "pinch")).upper()
            print(
                f"[MAIN] {mode_tag} ({len(retarget['outer_targets'])} outer blds, "
                f"chain={retarget.get('full_chain_span', 0.0)}t, leak=L{retarget.get('left_leak_cnt', 0)}/R{retarget.get('right_leak_cnt', 0)}, "
                f"pinch={pinch_pause_s:.2f}s, archers={pinch_archers_used}, headstart={miner_pause_s:.2f}s): "
                f"shoulders={sh_line} inner={in_line} core={core_line_now} center={center_now}",
                flush=True,
            )
        else:
            # Cleanly funneled rim: tight 4-Miner synchronized sweep + Warden, then HP-weighted headstart before Hogs/Druids/RC
            main_stage["commands"] = [
                {
                    "unit": u,
                    "slot": CARDS[u],
                    "points": [tile_to_screen(c, deploy=True) for c in cells],
                    **({"pause_after": miner_pause_s} if u == "grand_warden" else {}),
                }
                for u, cells in (
                    ("miner_squad", main_line_now),
                    ("grand_warden", [center_now]),
                    ("druid", core_line_now),
                    ("hog_squad", core_line_now),
                    ("royal_champion", [center_now]),
                )
            ]
            print(
                f"[MAIN] CLEAN_SYNC onto {len(retarget['outer_targets'])} surviving outer buildings "
                f"(chain={retarget.get('full_chain_span', 0.0)}t, gaps=L{retarget.get('left_gap_t')}/R{retarget.get('right_gap_t')}, "
                f"span={retarget.get('rim_span', 0.0)}t, headstart={miner_pause_s:.2f}s): "
                f"miner_line={main_line_now} core_line={core_line_now} center={center_now}",
                flush=True,
            )
    else:
        center_now = plan["center"]
        # Even without retargeting, give fanned Miners + Warden a 1.1s head-start before Hogs jump in
        for cmd in main_stage["commands"]:
            if cmd["unit"] == "grand_warden":
                cmd["pause_after"] = 1.10
    if pinch_archers_used > 0:
        card_counts[SLOTS["archer"]] = max(0, int(card_counts.get(SLOTS["archer"], 0)) - pinch_archers_used)
    persist()

    fsm = PotentialFieldFSM(
        funnel_wait_s=args.funnel_wait,
        warden_min_delay_s=args.warden_min_delay,
        enable_freeze=args.enable_freeze,
        enable_totem=args.enable_totem,
        enable_warden_ability=args.enable_warden_ability,
        enable_rc_ability=args.enable_rc_ability,
        enable_cleanup=args.enable_cleanup,
        enable_revive=args.enable_revive,
    )
    fsm.phase = "CLOSED_LOOP_MICRO"
    fsm.entry_center = tuple(center_now)
    stage2_agent = None
    if getattr(args, "stage2_policy", None) is not None:
        from stage2.policy_adapter import MICRO_EXPLORE_BUCKET_NAMES, Stage2PolicyAgent
        mbkt = int(getattr(args, "micro_explore_bucket", -1))
        mbkt_use = mbkt if mbkt >= 0 else None
        stage2_agent = Stage2PolicyAgent(
            args.stage2_policy,
            device=("cuda:0" if str(args.device) == "0" else str(args.device)),
            temperature=float(getattr(args, "stage2_temp", 0.0)),
            micro_explore_bucket=mbkt_use,
            og_explore=bool(getattr(args, "og_explore", False)),
        )
        report["mode"] = "stage2_neural_policy"
        report["stage2_policy"] = str(args.stage2_policy)
        if mbkt_use is not None:
            report["micro_explore_bucket"] = mbkt_use
            report["micro_explore_bucket_name"] = MICRO_EXPLORE_BUCKET_NAMES.get(mbkt_use, f"bucket_{mbkt_use}")
        bkt_str = f" micro_bucket={mbkt_use}({MICRO_EXPLORE_BUCKET_NAMES.get(mbkt_use, '')})" if mbkt_use is not None else ""
        print(f"[STAGE2] Loaded neural policy: {args.stage2_policy} (temp={args.stage2_temp}{bkt_str})", flush=True)
    recorder = TrajectoryRecorder() if args.record_bc else None
    stream_report = {"samples": [], "casts": []}
    main_stage["fsm_micro"] = stream_report
    main_batch = build_tap_batch(main_stage["commands"])

    def dispatch_main():
        taps(adb, main_batch)
        return time.monotonic()

    result_image = None
    with closing(healing_frames(adb, templates, viewport, stream_report)) as frames:
        before = next(frames)
        if before.phase != "battle":
            raise RuntimeError(f"Cannot deploy main wave from {before.phase}")
        started = time.monotonic()
        main_stage["dispatch_started_monotonic_s"] = started
        main_stage["status"] = "sent"
        tracker = HealingWaveTracker(started, main_stage["commands"], layout, pre_bgr=pre_bgr)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(dispatch_main)
            while not pending.done():
                sample = next(frames)
                if sample.timestamp >= started and sample.phase == "battle":
                    tr, _ = camera.align(sample.frame)
                    # Do NOT search for Grand Warden before dispatch_main() has finished placing him!
                    tracker.observe(sample.frame, sample.timestamp, transform=tr, warden_alive=False)
                    if video_recorder is not None:
                        video_recorder.write_banner_frame(
                            sample.frame,
                            f"MAIN PUSH DEPLOYING  |  +{sample.timestamp - started:.1f}s",
                            f"Miners + Hogs + Warden + RC + Druids @ {plan['side']}",
                            seconds=0.1,
                        )
            finished = pending.result()
        main_stage["dispatch_finished_monotonic_s"] = finished
        # Ironclad closed-loop main_wave landing verification:
        # Wait 0.45s so freshly dropped hero HP bars (especially last-dropped RC) render before checking!
        time.sleep(0.45)
        after_mw = next(frames)
        if after_mw.phase == "battle":
            stage_card_changes(main_stage, before.image, after_mw.image, viewport, templates, persist)

            def _find_undeployed(img_now, cc_now):
                bad = []
                seen_units = set()
                for cmd in main_stage["commands"]:
                    u = cmd["unit"]
                    if u in seen_units or u == "archer":
                        continue
                    seen_units.add(u)
                    sl = int(cmd["slot"])
                    info = cc_now.get(u) or {}
                    delta = float(info.get("appearance_delta") or 0.0)
                    rem = info.get("remaining")
                    all_pts = [pt for c in main_stage["commands"] if c["unit"] == u for pt in c["points"]]
                    merged_cmd = dict(cmd, points=all_pts) if len(all_pts) > len(cmd["points"]) else cmd
                    if u in ("grand_warden", "royal_champion"):
                        if hero_hp_fraction(img_now, sl) <= 0.0:
                            bad.append(merged_cmd)
                    else:
                        if rem is not None and int(rem) > 0:
                            bad.append(merged_cmd)
                        elif u == "miner_squad" and delta < 22.0:
                            bad.append(merged_cmd)
                return bad

            retried_log = []
            cur_img_mw = after_mw.image
            for attempt_idx, (direction, step_px) in enumerate((("outward", -42.0), ("inward", 38.0)), start=1):
                cc_mw = main_stage.get("card_changes") or {}
                bad_cmds = _find_undeployed(cur_img_mw, cc_mw)
                if not bad_cmds:
                    break
                retry_cmds = []
                for cmd in bad_cmds:
                    nudged = []
                    for px0, py0 in cmd["points"]:
                        dx, dy = 900.0 - px0, 620.0 - py0
                        norm = max(1.0, math.hypot(dx, dy))
                        nx = int(np.clip(round(px0 + dx / norm * step_px), 80, 1720))
                        ny = int(np.clip(round(py0 + dy / norm * step_px), 175, 1140))
                        nudged.append((nx, ny))
                    retry_cmds.append(dict(cmd, points=nudged, pause_after=0.0))
                retry_names = [c["unit"] for c in retry_cmds]
                print(
                    f"[MAIN] Undeployed cards detected ({retry_names}); retry #{attempt_idx} {abs(int(step_px))}px {direction}",
                    flush=True,
                )
                taps(adb, build_tap_batch(retry_cmds))
                after_retry = next(frames)
                if after_retry.phase != "battle":
                    break
                cur_img_mw = after_retry.image
                stage_card_changes(main_stage, before.image, cur_img_mw, viewport, templates, persist)
                retried_log.extend(retry_names)
            if retried_log:
                main_stage["retry_units"] = retried_log
                persist()
        hero_states[2] = 1  # Warden ready
        hero_states[3] = 1  # Royal Champion ready
        for u in ("miner_squad", "hog_squad", "druid"):
            card_counts[SLOTS[u]] = 0
        encoder.reset_ledger()

        unknown_since = None
        warden_zero_since: float | None = None
        rc_zero_since: float | None = None
        warden_tome_until: float = -99.0
        last_revive_attempt_at = -99.0
        revive_pending_hero: int | None = None
        revive_attempts = 0
        clean_dir = (args.output / "clean_frames") if args.save_clean_frames else None
        if clean_dir is not None:
            clean_dir.mkdir(parents=True, exist_ok=True)
        last_clean_save = -99.0
        clean_idx = 0
        army_hp_trace: list[dict] = []
        army_mass_raw: list[float] = []
        last_hp_trace_t = -99.0
        for sample in frames:
            ts, img, frame, phase, capture_ms, source = sample
            if ts - finished >= 150:
                break
            if phase != "battle":
                if phase == "result":
                    result_image = img
                    break
                if unknown_since is None:
                    unknown_since = ts
                if ts - unknown_since >= 1.5:
                    break
                continue
            unknown_since = None
            if time.monotonic() - ts > 0.30:
                continue

            tr, gray = camera.align(frame)
            elapsed_main = ts - started
            # Debounce Warden/RC zero-HP readings (>=1.8s continuous after t>=5.0s) so single-frame HUD flicker
            # right after deployment (especially after Miner head-start pause!) NEVER permanently disables RC/Warden!
            warden_hud_hp = 1.0 if elapsed_main < 5.0 else hero_hp_fraction(img, SLOTS["grand_warden"])
            rc_hud_hp = 1.0 if elapsed_main < 5.0 else hero_hp_fraction(img, SLOTS["royal_champion"])
            if warden_hud_hp > 0.0:
                warden_zero_since = None
                warden_alive = True
            else:
                if warden_zero_since is None:
                    warden_zero_since = elapsed_main
                warden_alive = (elapsed_main - warden_zero_since) < 1.8
                if not warden_alive and hero_states[2] == 1:
                    hero_states[2] = 2
            if rc_hud_hp > 0.0:
                rc_zero_since = None
            else:
                if rc_zero_since is None:
                    rc_zero_since = elapsed_main
                if (elapsed_main - rc_zero_since) >= 1.8 and hero_states[3] == 1:
                    hero_states[3] = 2
            v_res_s2 = None
            if battle_perc is not None:
                if tr is not None and not np.allclose(tr, [[1, 0, 0], [0, 1, 0]], atol=0.5):
                    pre_al_s2 = cv2.warpAffine(pre_bgr, tr, VIEWPORT, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                else:
                    pre_al_s2 = pre_bgr
                v_res_s2 = battle_perc.predict(frame, pre_aligned_bgr=pre_al_s2)
                if tr is not None and queen_deployed and "archer_queen" in v_res_s2.heroes:
                    q_det2 = v_res_s2.heroes["archer_queen"]
                    inv_q2 = cv2.invertAffineTransform(tr)
                    q_cand2 = np.asarray(encoder.viewport_to_tile(inv_q2 @ np.r_[q_det2.xy[0], q_det2.xy[1], 1.0]), dtype=float)
                    if float(np.linalg.norm(q_cand2 - queen_last_tile)) <= 16.0 or q_det2.conf >= 0.55:
                        queen_last_tile = q_cand2
            groups = tracker.observe(
                frame,
                ts,
                transform=tr,
                warden_alive=warden_alive,
                vision_res=(v_res_s2 if (v_res_s2 is not None and battle_perc.army_model is not None) else None),
            )
            if 1.5 <= elapsed_main <= 15.0 and groups:
                n_g = len(groups)
                army_compact_samples.append(1.0 if n_g == 1 else (0.55 if n_g == 2 else 0.25))

            # Continuously track the walking Guardian using unified battle clock (stops cleanly upon Guardian KO!)
            live_guardian_tile = None
            guardian_awake = False
            battle_clock_now = ts - battle_started_at
            if guardian_tracker is not None:
                g_feet_ref, guardian_awake = guardian_tracker.observe(
                    frame,
                    battle_clock_now,
                    transform=tr,
                    shrine_alive=(encoder.guardian.alive if encoder.guardian is not None else True),
                )
                if g_feet_ref is not None:
                    live_guardian_tile = encoder.viewport_to_tile(g_feet_ref)
                elif encoder.guardian is not None:
                    encoder.guardian.alive = False

            # Scan for defending Guardian / enemy hero purple bars around BOTH main army AND Guardian shrine
            enemy_tiles = []
            scan_centers = []
            if groups:
                scan_centers.append(groups[0]["center"])
            if encoder.guardian is not None:
                scan_centers.append(encoder.tile_to_viewport(encoder.guardian.tile, transform=tr))
            if scan_centers:
                lo = np.rint(np.min(scan_centers, axis=0) - 180).astype(int)
                hi = np.rint(np.max(scan_centers, axis=0) + 180).astype(int)
                roi = (max(0, lo[0]), max(75, lo[1]), min(VIEWPORT[0], hi[0]), min(820, hi[1]))
                inv = cv2.invertAffineTransform(tr) if tr is not None else None
                for ex, ey in detect_enemy_hero_bars(frame, pre_bgr, roi):
                    pt = inv @ np.r_[ex, ey, 1.0] if inv is not None else np.array([ex, ey])
                    enemy_tiles.append(encoder.viewport_to_tile(pt))

            # Continue monitoring Queen & Dragon Duke across Stage 2 with unified FlankHeroController + FlankMicroRecorder!
            t_b_s2 = ts - battle_started_at
            update_queen_life(img, t_b_s2)
            update_dragon_life(img, t_b_s2)
            if th_destroyed_t_s is None:
                th_blds_live = [b for b in encoder.buildings if b.is_town_hall]
                if th_blds_live and not any(b.alive for b in th_blds_live):
                    th_destroyed_t_s = round(t_b_s2, 2)

            dragon_hud_hp_main = hero_hp_fraction(img, SLOTS["dragon_duke"])
            queen_hud_hp_main = hero_hp_fraction(img, SLOTS["archer_queen"]) if queen_deployed else 0.0
            d_obs = None
            dragon_dist_main_s2: float | None = None
            near_main = False
            confirmed_d: list[dict] = []
            air_score_s2 = 0.0
            if dragon_still_alive and tr is not None:
                d_obs = dragon_tracker.observe(
                    frame,
                    tr,
                    ts,
                    hud_hp_frac=dragon_hud_hp_main,
                    vision_det=(v_res_s2.heroes.get("dragon_duke") if v_res_s2 is not None else None),
                    vision_enabled=(v_res_s2 is not None and battle_perc is not None and battle_perc.hero_model is not None),
                )
                if d_obs is not None:
                    inv_d = cv2.invertAffineTransform(tr)
                    dragon_last_tile = encoder.viewport_to_tile(inv_d @ np.r_[d_obs.position, 1.0])
                    if groups:
                        g_ref = inv_d @ np.r_[groups[0]["center"], 1.0]
                        g_tile = encoder.viewport_to_tile(g_ref)
                        dragon_dist_main_s2 = float(np.linalg.norm(dragon_last_tile - g_tile))
                        near_main = dragon_dist_main_s2 < 7.0
                    confirmed_d, _ = fire.estimate(d_obs.position, tr, gray, ts)
                    air_score_s2 = float(sum(2 if item["class"] in {"air_defense", "monolith", "inferno_tower", "firespitter", "scattershot", "spiky_tower", "revenge_tower", "guardian_longshot", "guardian_log_thrower"} else 1 for item in confirmed_d))

            live_g_tile_s2 = live_guardian_tile
            if live_g_tile_s2 is None and encoder.guardian is not None and encoder.guardian.alive:
                live_g_tile_s2 = np.asarray(encoder.guardian.tile, dtype=float)
            d_dist_g_s2 = float(np.linalg.norm(dragon_last_tile - live_g_tile_s2)) if live_g_tile_s2 is not None else None
            d_dist_eh_s2 = min((float(np.linalg.norm(dragon_last_tile - et)) for et in enemy_tiles), default=None)
            q_tile_s2 = queen_last_tile.copy()
            q_dist_g_s2 = float(np.linalg.norm(q_tile_s2 - live_g_tile_s2)) if (queen_deployed and live_g_tile_s2 is not None) else None
            q_dist_eh_s2 = min((float(np.linalg.norm(q_tile_s2 - et)) for et in enemy_tiles), default=None) if queen_deployed else None

            ice_rem_s2 = int(card_counts.get(SLOTS["ice_block"], 0))
            mask_ice_s2 = bool(
                dragon_still_alive and ice_rem_s2 > 0 and d_obs is not None and (not near_main)
                and ((t_b_s2 - flank_tracker.last_ice_t) >= flank_ctrl.min_ice_spacing_s if flank_tracker.last_ice_t is not None else True)
            )
            mask_queen_s2 = bool(
                queen_deployed and hero_states[1] == 1 and queen_deployed_at is not None
                and (t_b_s2 - queen_deployed_at) >= 1.5 and queen_hud_hp_main > 0.0
            )
            g_name_s2 = encoder.guardian.name if encoder.guardian is not None else None
            g_alive_s2 = bool(encoder.guardian is not None and encoder.guardian.alive)
            dest_frac_s2 = float(sum(1 for b in encoder.buildings if not b.alive)) / float(max(1, len(encoder.buildings)))
            d_air_dps_s2, d_lethal_s2 = estimate_unit_incoming_dps(
                encoder.buildings,
                dragon_last_tile,
                target_unit="dragon",
                dest_frac=dest_frac_s2,
                live_guardian_tile=live_g_tile_s2,
                guardian_name=g_name_s2,
                guardian_alive=g_alive_s2,
                active_spells=fsm.active_spells,
                now=elapsed_main,
            )
            q_gnd_dps_s2, _ = (
                estimate_unit_incoming_dps(
                    encoder.buildings,
                    q_tile_s2,
                    target_unit="queen",
                    dest_frac=dest_frac_s2,
                    live_guardian_tile=live_g_tile_s2,
                    guardian_name=g_name_s2,
                    guardian_alive=g_alive_s2,
                    active_spells=fsm.active_spells,
                    now=elapsed_main,
                )
                if queen_deployed
                else (0.0, 0)
            )
            flank_feat_s2 = flank_tracker.build_step(
                t_battle=t_b_s2,
                is_stage2=True,
                t_since_main=elapsed_main,
                dragon_alive=dragon_still_alive,
                dragon_hud_hp=dragon_hud_hp_main,
                dragon_bar_w=(d_obs.health_width if d_obs is not None else None),
                air_fire_score=air_score_s2,
                air_fire_count=len(confirmed_d),
                ice_remaining=ice_rem_s2,
                dragon_dist_main=dragon_dist_main_s2,
                dragon_safe_for_ice=(not near_main),
                dragon_dist_guard=d_dist_g_s2,
                dragon_dist_ehero=d_dist_eh_s2,
                queen_deployed=queen_deployed,
                queen_ability_ready=(hero_states[1] == 1),
                queen_hud_hp=queen_hud_hp_main,
                queen_deployed_at=queen_deployed_at,
                queen_dist_guard=q_dist_g_s2,
                queen_dist_ehero=q_dist_eh_s2,
                dragon_air_dps=d_air_dps_s2,
                dragon_lethal_cnt=d_lethal_s2,
                queen_ground_dps=q_gnd_dps_s2,
                guardian_name=g_name_s2,
            )
            p_ice_s2, p_q_s2 = flank_ctrl.predict_probs(flank_tracker) if flank_ctrl.is_neural else (None, None)

            did_q_s2 = maybe_trigger_queen_ability(
                img, frame, t_b_s2, elapsed_main, fsm.phase, p_queen_precomputed=p_q_s2
            )
            did_ice_s2 = False
            if dragon_still_alive and ice_rem_s2 > 0 and d_obs is not None and (not near_main):
                should_ice, ice_score, ice_reason = flank_ctrl.evaluate_ice_block(
                    tracker=flank_tracker,
                    t_battle=t_b_s2,
                    now_mono=ts,
                    ice_policy=ice_policy,
                    health_width=d_obs.health_width,
                    confirmed_defenses=confirmed_d,
                    dragon_hud_hp=dragon_hud_hp_main,
                    ice_remaining=ice_rem_s2,
                    dragon_alive=dragon_still_alive,
                    dragon_safe_for_ice=(not near_main),
                    p_ice_precomputed=p_ice_s2,
                )
                if should_ice:
                    shadow_pos = (float(d_obs.position[0]), min(float(VIEWPORT[1] - 10), float(d_obs.position[1]) + 28.0))
                    ipx = round(shadow_pos[0] * viewport[0] / VIEWPORT[0])
                    ipy = round(shadow_pos[1] * viewport[1] / VIEWPORT[1])
                    taps(adb, f"input tap {ice_slot_xy[0]} {ice_slot_xy[1]}; sleep 0.12; input tap {ipx} {ipy}")
                    ice_policy.record_attempt(ts)
                    flank_tracker.reset_ice_history(t_b_s2)
                    did_ice_s2 = True
                    ev = {
                        "number": len(ice_casts) + 1,
                        "t": round(t_b_s2, 2),
                        "point": [ipx, ipy],
                        "health_width": d_obs.health_width,
                        "score": round(float(ice_score), 1),
                        "reason": ice_reason,
                    }
                    ice_casts.append(ev)
                    card_counts[SLOTS["ice_block"]] = max(0, card_counts.get(SLOTS["ice_block"], 0) - 1)
                    persist()
                    if video_recorder is not None:
                        video_recorder.write_banner_frame(
                            frame,
                            f"DECISION +{elapsed_main:.1f}s: ICE BLOCK #{ev['number']} ({ice_reason})",
                            f"hp_w={d_obs.health_width} | air_fire_score={ice_score:.1f}",
                            target_px=shadow_pos,
                            seconds=0.9,
                        )
            if flank_recorder is not None:
                flank_recorder.record(
                    t_b_s2,
                    flank_feat_s2,
                    act_ice=did_ice_s2,
                    act_queen=did_q_s2,
                    mask_ice=mask_ice_s2,
                    mask_queen=mask_queen_s2,
                    dragon_alive=dragon_still_alive,
                    queen_alive=queen_still_alive,
                )

            # Verify whether a previous Revive Spell attempt was consumed (slot 16 turned grayscale x0).
            # Cap retries at 2 (with 3.5s spacing) so Revive NEVER spams or delays other battle micro!
            if revive_pending_hero is not None and (ts - last_revive_attempt_at) >= 0.9:
                if not spell_slot_available(img, SLOTS["revive_spell"]):
                    card_counts[SLOTS["revive_spell"]] = 0
                    if revive_pending_hero == SLOTS["dragon_duke"]:
                        dragon_ready_to_revive = False
                        dragon_still_alive = True
                    revive_pending_hero = None
                elif (ts - last_revive_attempt_at) >= 3.5:
                    revive_pending_hero = None
                    if revive_attempts >= 2:
                        # Stop retrying after 2 failed attempts (e.g. hero wasn't actually KO'd); wait for next real KO.
                        dragon_ready_to_revive = False
                        dragon_gray_since = None
                        revive_attempts = 0

            state = encoder.encode(
                elapsed_main,
                clock_now=battle_clock_now,
                transform=tr,
                gray=gray,
                frame_bgr=frame,
                army_groups=groups,
                active_spells=fsm.active_spells,
                card_counts=card_counts,
                hero_states=hero_states,
                live_guardian_tile=live_guardian_tile,
                enemy_hero_tiles=enemy_tiles,
                warden_tome_active=(elapsed_main <= warden_tome_until),
            )
            if guardian_tracker is not None and not guardian_tracker.alive and encoder.guardian is not None:
                encoder.guardian.alive = False

            # Revive Spell: STRICTLY reserved for Dragon Duke while ANY defense remains alive.
            # If an alive Monolith (<=11.5t) or Smasher (<=10.5t) is sitting right on Dragon Duke's death spot,
            # HOLD Revive until either that lethal threat dies OR the main army arrives (<=11.0t) to tank/clear it!
            fallen_target = None
            if (
                args.enable_revive
                and revive_pending_hero is None
                and card_counts.get(SLOTS["revive_spell"], 0) > 0
                and spell_slot_available(img, SLOTS["revive_spell"])
            ):
                if dragon_ready_to_revive:
                    d_tile = np.asarray(dragon_last_tile, dtype=float)
                    mono_near = any(
                        b.alive and b.name == "monolith"
                        and float(np.linalg.norm(b.tile - d_tile)) <= 11.5
                        for b in encoder.buildings
                    )
                    g_pos = (
                        live_guardian_tile
                        if live_guardian_tile is not None
                        else (encoder.guardian.tile if (encoder.guardian is not None and encoder.guardian.alive) else None)
                    )
                    smasher_near = (
                        encoder.guardian is not None
                        and encoder.guardian.alive
                        and encoder.guardian.name == "guardian_smasher"
                        and g_pos is not None
                        and float(np.linalg.norm(np.asarray(g_pos, dtype=float) - d_tile)) <= 10.5
                    )
                    army_t = state.get("army_tile")
                    army_arrived = (
                        army_t is not None
                        and float(np.linalg.norm(np.asarray(army_t, dtype=float) - d_tile)) <= 11.0
                    )
                    if (not mono_near and not smasher_near) or army_arrived or elapsed_main >= 55.0:
                        fallen_target = SLOTS["dragon_duke"]
                else:
                    alive_defs = sum(1 for b in encoder.buildings if b.alive)
                    if dragon_still_alive and alive_defs == 0 and elapsed_main >= 65.0:
                        if not hero_is_alive(img, SLOTS["archer_queen"]):
                            fallen_target = SLOTS["archer_queen"]
                        elif rc_hud_hp <= 0.0:
                            fallen_target = SLOTS["royal_champion"]
                        elif not warden_alive:
                            fallen_target = SLOTS["grand_warden"]
            hero_hps = {
                SLOTS["dragon_duke"]: dragon_hud_hp_main,
                SLOTS["archer_queen"]: hero_hp_fraction(img, SLOTS["archer_queen"]),
                SLOTS["grand_warden"]: warden_hud_hp,
                SLOTS["royal_champion"]: rc_hud_hp,
            }
            pre_active_spells = list(fsm.active_spells)
            if stage2_agent is not None:
                fsm.active_spells = [sp for sp in fsm.active_spells if elapsed_main < sp["end"]]
                act = stage2_agent.step(
                    state, card_counts, hero_states,
                    army_groups=groups, enemy_hero_tiles=enemy_tiles,
                    fallen_hero_slot=fallen_target, live_guardian_tile=live_guardian_tile,
                    active_spells=fsm.active_spells, hero_hps=hero_hps, phase=fsm.phase,
                )
                if act.slot in (SLOTS["healing_spell"], SLOTS["freeze_spell"], SLOTS["rage_spell"], SLOTS["overgrowth_spell"]) and act.grid is not None:
                    fsm.record_spell(elapsed_main, act.slot, act.grid)
            else:
                act = fsm.step(
                    state, card_counts, hero_states, groups,
                    enemy_hero_tiles=enemy_tiles, fallen_hero_tile=fallen_target,
                    live_guardian_tile=live_guardian_tile, guardian_awake=guardian_awake,
                    hero_hps=hero_hps,
                )
            if recorder is not None:
                recorder.add(
                    state, act,
                    army_groups=groups,
                    live_guardian_tile=live_guardian_tile,
                    enemy_hero_tiles=enemy_tiles,
                    active_spells=pre_active_spells,
                    hero_hps=hero_hps,
                )
            # Record compact live main-army damage-load & DPS telemetry (always active, even with --no-record-bc)
            if (elapsed_main - last_hp_trace_t) >= 0.20 or act.slot != 0:
                last_hp_trace_t = elapsed_main
                ds_info = state.get("damage_state", {})
                dl_val = float(state.get("damage_load", 0.0))
                raw_army_mass = float(state["spatial"][4].sum())
                dest_est = float(np.clip(state["global"][1], 0.0, 1.0))
                army_mass_raw.append(raw_army_mass)
                army_hp_trace.append({
                    "t": round(float(elapsed_main), 2),
                    "hurt_ratio": round(dl_val, 3),
                    "damage_load": round(dl_val, 3),
                    "total_dps": float(ds_info.get("total_dps", 0.0)),
                    "splash_dps": float(ds_info.get("splash_dps", 0.0)),
                    "eff_dps": float(ds_info.get("eff_dps", 0.0)),
                    "under_heal": bool(ds_info.get("under_heal", False)),
                    "under_tome": bool(ds_info.get("under_tome", False)),
                    "green": len(groups[0].get("bars", [])) if groups else 0,
                    "yellow": 0,
                    "red": 0,
                    "army_ratio": None,
                    "destruction": round(dest_est, 3),
                })
            if clean_dir is not None and (elapsed_main - last_clean_save) >= 1.5:
                clean_idx += 1
                last_clean_save = elapsed_main
                cv2.imwrite(str(clean_dir / f"frame_{clean_idx:04d}_{int(elapsed_main*10):04d}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            target_vp = None
            if act.slot != 0:
                slot_info = available.get(act.slot)
                if slot_info is not None:
                    sx, sy = slot_info["center"]
                    if act.kind == "hero_ability":
                        taps(adb, f"input tap {sx} {sy}")
                        if act.slot == SLOTS["dragon_duke"]:
                            hero_states[0] = 2
                        elif act.slot == SLOTS["archer_queen"]:
                            hero_states[1] = 2
                        elif act.slot == SLOTS["grand_warden"]:
                            hero_states[2] = 2
                            warden_tome_until = elapsed_main + 8.0
                        elif act.slot == SLOTS["royal_champion"]:
                            hero_states[3] = 2
                    elif act.kind == "revive_hud" and act.grid is not None:
                        hero_slot_id = int(act.grid[0])
                        hero_info = available.get(hero_slot_id)
                        if hero_info is not None:
                            hx, hy = hero_info["center"]
                            taps(adb, f"input tap {sx} {sy}; sleep 0.18; input tap {hx} {hy}")
                            last_revive_attempt_at = ts
                            revive_pending_hero = hero_slot_id
                            revive_attempts += 1
                    elif act.grid is not None:
                        target_vp = encoder.tile_to_viewport((act.grid[0] + 0.5, act.grid[1] + 0.5), transform=tr)
                        px, py = tile_to_screen(act.grid, transform=tr, deploy=(act.kind == "deploy"))
                        tap_gap = "0.08" if act.slot == SLOTS["totem_spell"] else "0.14"
                        taps(adb, f"input tap {sx} {sy}; sleep {tap_gap}; input tap {px} {py}")
                        card_counts[act.slot] = max(0, card_counts.get(act.slot, 0) - 1)
                    if video_recorder is not None:
                        video_recorder.add_decision(elapsed_main, act, target_px=target_vp)
                    report["actions"].append({"t": round(elapsed_main, 3), **act.to_dict()})
                    persist()

            if video_recorder is not None:
                video_recorder.write_step(
                    frame, elapsed_main, fsm.phase, groups, encoder,
                    transform=tr, active_spells=fsm.active_spells,
                    live_guardian_tile=live_guardian_tile,
                )

    # Fast result settlement: as soon as result screen appears, poll every 0.35s and lock immediately
    # once 2 consecutive reads agree (typically ~0.8-1.2s instead of blind 3.0s wait!).
    if result_image is None:
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            _, cand_img, cand_phase = read_frame(adb, templates)
            if cand_phase == "result":
                result_image = cand_img
                break
            time.sleep(0.5)
    if result_image is not None:
        # Wait 1.3s so the star fly-in and destruction counter animations finish BEFORE calling WinRT OCR!
        time.sleep(1.3)
        _, settled_img, settled_phase = read_frame(adb, templates)
        if settled_phase == "result":
            result_image = settled_img
        prev_pair = None
        final_stars = read_stars(result_image)
        final_dest = None
        settle_deadline = time.monotonic() + 5.5
        while time.monotonic() < settle_deadline:
            try:
                cur_dest = read_result(result_image, ROOT)
            except Exception as exc:
                report["final_destruction_error"] = str(exc)
                cur_dest = None
            cur_stars = read_stars(result_image)
            final_stars = max(final_stars or 0, cur_stars)
            if cur_dest is not None:
                final_dest = cur_dest
                cur_pair = (cur_stars, cur_dest)
                if prev_pair == cur_pair:
                    break
                prev_pair = cur_pair
            time.sleep(0.35)
            _, next_img, next_phase = read_frame(adb, templates)
            if next_phase == "result":
                result_image = next_img
            else:
                # User or game already left result screen -> keep the last valid result frame!
                break
        # Always re-read stars on the final saved result frame so late star pop-ins are never missed
        final_stars = max(final_stars or 0, read_stars(result_image))
        result_image.save(args.output / "result.png")
        live_dest_vals = [float(x["destruction"]) for x in army_hp_trace if x.get("destruction") is not None]
        live_max_dest = round(max(live_dest_vals) * 100.0) if live_dest_vals else None
        if final_stars is not None and final_stars >= 3 and (final_dest is None or final_dest < 100):
            print(f"[RESULT] OCR fallback: stars=3 dest={final_dest} -> 100%", flush=True)
            final_dest = 100
        elif live_max_dest is not None and (
            final_dest is None
            or (final_stars is not None and final_stars >= 1 and final_dest < 50 and live_max_dest >= 40)
            or (final_dest == 0 and live_max_dest >= 20)
        ):
            print(
                f"[RESULT] OCR fallback: stars={final_stars} ocr_dest={final_dest} -> live_max={live_max_dest}%",
                flush=True,
            )
            final_dest = int(np.clip(live_max_dest, 0, 100))
        report["final_stars"] = final_stars
        report["final_destruction"] = final_dest
        try:
            from result_audit import audit_result_screen

            audit_res = audit_result_screen(args.output / "result.png", threshold=0.75)
            report["result_audit"] = audit_res
            if audit_res["all_core_deployed"]:
                min_sc = min(audit_res["core_scores"].values()) if audit_res["core_scores"] else 0.0
                print(
                    f"[AUDIT] PASS ({audit_res['deployed_count']}/{audit_res['total_core']} core units deployed, min_score={min_sc:.3f})",
                    flush=True,
                )
            else:
                print(
                    f"[AUDIT] FAIL ({audit_res['deployed_count']}/{audit_res['total_core']}) missing={audit_res['missing_core']}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[AUDIT] Warning: result screen audit skipped: {exc}", flush=True)
        if video_recorder is not None:
            res_bgr = cv2.cvtColor(np.asarray(result_image.convert("RGB")), cv2.COLOR_RGB2BGR)
            video_recorder.write_still(res_bgr, seconds=2.5)
    if recorder is not None:
        saved = recorder.save(
            args.output / "bc-trajectory.npz",
            final_destruction=report.get("final_destruction"),
            final_stars=report.get("final_stars"),
        )
        report["bc_steps_recorded"] = saved
    if video_recorder is not None:
        video_recorder.close()
    if army_hp_trace:
        peak_army_mass = max(army_mass_raw) if army_mass_raw else 0.0
        if peak_army_mass > 1e-6:
            for pt, raw_m in zip(army_hp_trace, army_mass_raw):
                pt["army_ratio"] = round(raw_m / peak_army_mass, 3)
        report["army_hp_trace"] = army_hp_trace
    battle_total_dur_s = round(max(0.0, time.monotonic() - battle_started_at), 2)
    report["opening_telemetry"] = {
        "planner_mode": opening_meta.get("planner_mode", "heuristic"),
        "candidate_id": plan.get("candidate_id"),
        "side": plan.get("side"),
        "wing_swap": plan.get("wing_swap"),
        "dragon_shift": plan.get("dragon_shift"),
        "queen_shift": plan.get("queen_shift"),
        "dragon_total_alive_s": round(dragon_total_alive_s, 2),
        "dragon_first_death_t_s": dragon_first_death_t_s,
        "dragon_alive_at_main_wave": dragon_alive_at_main_wave,
        "dragon_final_alive": bool(dragon_still_alive),
        "dragon_ice_block_times": [c["t"] for c in ice_casts],
        "dragon_flank_cleared_ratio": dragon_flank_cleared_ratio,
        "queen_total_alive_s": round(queen_total_alive_s, 2),
        "queen_first_death_t_s": queen_first_death_t_s,
        "queen_alive_at_main_wave": queen_alive_at_main_wave,
        "queen_final_alive": bool(queen_still_alive),
        "queen_flank_cleared_ratio": queen_flank_cleared_ratio,
        "center_corridor_intact_ratio": center_corridor_intact_ratio,
        "army_compactness_15s": round(float(np.mean(army_compact_samples)), 3) if army_compact_samples else None,
        "funnel_dest_est": funnel_dest_est,
        "th_destroyed_t_s": th_destroyed_t_s,
        "battle_duration_s": battle_total_dur_s,
    }
    if flank_recorder is not None:
        n_flank = flank_recorder.save(
            args.output / "flank_micro.npz",
            final_destruction=report.get("final_destruction"),
            final_stars=report.get("final_stars"),
            dragon_final_alive=bool(dragon_still_alive),
            queen_final_alive=bool(queen_still_alive),
        )
        report["flank_micro_steps"] = n_flank
    persist()
    if army_hp_trace:
        try:
            from plot_army_hp import save_battle_hp_chart

            chart_path = save_battle_hp_chart(
                args.output,
                hp_trace=army_hp_trace,
                actions=report.get("actions"),
                title_meta={
                    "stars": report.get("final_stars"),
                    "destruction": report.get("final_destruction"),
                    "name": args.output.name,
                },
            )
            if chart_path is not None:
                print(f"[PLOT] Saved army HP curve -> {chart_path}", flush=True)
        except Exception as exc:
            print(f"[PLOT] Warning: failed to save army_hp_curve.png: {exc}", flush=True)
    print(report_path, flush=True)


def _load_user_config(config_path: Path | None) -> dict:
    path = config_path or (ROOT / "config.json")
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def main():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=None)
    pre_args, _ = pre_parser.parse_known_args()
    cfg = _load_user_config(pre_args.config)

    default_ref = Path(cfg["reference"]) if "reference" in cfg else (ROOT / "captures" / "yolo26s-self-loop")
    _full44_pt = ROOT / "models" / "prebattle-full44-yolo26m-20261129.pt"
    _legacy24_pt = ROOT / "models" / "realistic-defense24-yolo26m-self-20261125.pt"
    default_weights = Path(cfg["weights"]) if "weights" in cfg else (_full44_pt if _full44_pt.exists() else _legacy24_pt)
    _hero9_pt = ROOT / "models" / "hero-guardian9-yolo26s-20261129.pt"
    default_hero_weights = Path(cfg["hero_weights"]) if "hero_weights" in cfg else (_hero9_pt if _hero9_pt.exists() else None)
    default_adb = cfg.get("adb", "D:/MuMuPlayer/nx_main/adb.exe")
    default_serial = cfg.get("serial", "127.0.0.1:16384")
    default_device = cfg.get("device", "auto")

    parser = argparse.ArgumentParser(description=__doc__, parents=[pre_parser])
    parser.add_argument("reference", nargs="?", type=Path, default=default_ref, help="Calibration reference dir (default: captures/yolo26s-self-loop)")
    parser.add_argument("output", nargs="?", type=Path, default=None, help="Output directory (default: runs/battle-YYYYMMDD-HHMMSS)")
    parser.add_argument("--funnel-wait", type=float, default=12.0, help="Unused legacy arg kept for CLI compatibility")
    parser.add_argument("--queen-delay", type=float, default=6.0, help="Seconds after Dragon Duke to deploy 2x Ice Golem + Queen in parallel")
    parser.add_argument("--main-wave-at", type=float, default=34.0, help="Deploy main_wave at this elapsed battle time (34s = 2:26 left, matching 3-star template)")
    parser.add_argument("--dragon-window", type=float, default=30.0)
    parser.add_argument("--ice-block-cooldown", type=float, default=7.5)
    parser.add_argument("--warden-min-delay", type=float, default=10.0, help="Minimum seconds after main_wave before Warden Tome can trigger")
    parser.add_argument("--weights", type=Path, default=default_weights)
    parser.add_argument("--hero-weights", type=Path, default=default_hero_weights, help="Optional 9-class Hero+Guardian YOLO weights")
    parser.add_argument("--stage2-policy", type=Path, default=None, help="Optional Stage 2 FactorizedBattlePolicy .pt checkpoint for live micro")
    parser.add_argument("--stage2-temp", type=float, default=0.0, help="Sampling temperature for Stage 2 policy (0.0=greedy, >0 for RL exploration)")
    parser.add_argument("--micro-explore-bucket", type=int, default=-1, help="Training-only Rage/Tome timing bucket in 0..3 (-1=disabled for inference/val)")
    parser.add_argument("--flank-policy", type=Path, default=None, help="Optional FlankHeroMicroNet .pt checkpoint for Ice Block (14) & Queen Ability (8)")
    parser.add_argument("--flank-explore-ice", type=int, default=-1, help="Training-only Ice Block exploration bucket in 0..2 (-1=disabled)")
    parser.add_argument("--flank-explore-queen", type=int, default=-1, help="Training-only Queen Ability exploration bucket in 0..2 (-1=disabled)")
    parser.add_argument("--og-explore", action="store_true", help="Training-only Overgrowth (slot 18) top-K flank-cluster spatial exploration")
    parser.add_argument("--record-flank", action="store_true", help="Save 10Hz Stage 1+2 flank_micro.npz even without --record-bc")
    parser.add_argument("--opening-planner", type=Path, default=None, help="Optional Stage 1 OpeningPlannerNet .pt checkpoint (24-choose-1)")
    parser.add_argument("--opening-temp", type=float, default=0.0, help="Sampling temperature for Opening Planner (0.0=greedy)")
    parser.add_argument("--opening-candidate", type=int, default=-1, help="Fixed opening candidate ID in 0..23 (-1=disabled)")
    parser.add_argument("--opening-explore", choices=("none", "diverse", "ucb"), default="none", help="Opening exploration mode for paired A/B data collection")
    parser.add_argument("--opening-round", type=int, default=1, help="Round index for deterministic exploration diversity")
    parser.add_argument("--opening-visits-json", type=Path, default=None, help="Optional JSON file mapping candidate_id -> visit count for this base")
    parser.add_argument("--device", default=default_device, help="Inference device: auto, 0, cpu (default: auto)")
    parser.add_argument("--ready", action="store_true", help="Already in pre-deployment screen (skip auto-entering battle)")
    parser.add_argument("--commands-open", action="store_true")
    parser.add_argument("--full", action="store_true", help="Shorthand for --execute plus all spell/hero/cleanup flags")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--enable-freeze", action="store_true")
    parser.add_argument("--enable-totem", action="store_true")
    parser.add_argument("--enable-warden-ability", action="store_true")
    parser.add_argument("--enable-rc-ability", action="store_true")
    parser.add_argument("--enable-cleanup", action="store_true")
    parser.add_argument("--enable-revive", action="store_true")
    parser.add_argument("--record-bc", action="store_true", help="Save 10Hz Stage 2 dataset to bc-trajectory.npz")
    _bv_hero_r2 = ROOT / "models" / "battle-hero4-yolo26s-r2.pt"
    _bv_hero_r1 = ROOT / "models" / "battle-hero4-yolo26s-r1.pt"
    default_bv_hero = _bv_hero_r2 if _bv_hero_r2.exists() else (_bv_hero_r1 if _bv_hero_r1.exists() else None)
    _bv_army_r2 = ROOT / "models" / "main-army-heatmap-r2.pt"
    _bv_army_r1 = ROOT / "models" / "main-army-heatmap-r1.pt"
    default_bv_army = _bv_army_r2 if _bv_army_r2.exists() else (_bv_army_r1 if _bv_army_r1.exists() else None)
    parser.add_argument("--hero-vision-weights", type=Path, default=default_bv_hero, help="GPU 4-hero battle YOLO26s weights")
    parser.add_argument("--army-vision-weights", type=Path, default=default_bv_army, help="GPU Siamese-Diff main_army heatmap weights")
    parser.add_argument("--no-battle-vision", action="store_true", help="Disable GPU battle perception and use legacy HSV trackers")
    parser.add_argument("--save-clean-frames", action="store_true", help="Save clean unannotated frames every 1.5s and clean battle_raw.mp4 for battle vision")
    parser.add_argument("--save-raw-video", action="store_true", help="Save clean unannotated battle_raw.mp4 alongside battle_annotated.mp4")
    parser.add_argument("--no-record-video", action="store_true", help="Disable battle_annotated.mp4 recording")
    parser.add_argument("--zoom-result", type=Path, default=ROOT / "mumu-zoom-result.txt")
    parser.add_argument("--adb", default=default_adb, help="Path to MuMu adb executable")
    parser.add_argument("--serial", default=default_serial, help="MuMu ADB serial (e.g. 127.0.0.1:16384)")
    args = parser.parse_args()

    if args.full:
        args.execute = True
        args.enable_freeze = True
        args.enable_totem = True
        args.enable_warden_ability = True
        args.enable_rc_ability = True
        args.enable_cleanup = True
        args.enable_revive = True

    if args.output is None:
        out_root = Path(cfg["output_dir"]) if "output_dir" in cfg else (ROOT / "runs")
        args.output = out_root / time.strftime("battle-%Y%m%d-%H%M%S")

    args.device = _resolve_device(args.device)
    if not (Path(args.adb).exists() or shutil.which(args.adb)):
        raise SystemExit(
            f"ADB executable not found: {args.adb}\n"
            "Please copy config.example.json to config.json and set 'adb' & 'serial', "
            "or pass --adb <path-to-adb> --serial <host:port>."
        )

    subprocess.run([args.adb, "connect", args.serial], check=True, timeout=10)
    run_stage1([args.adb, "-s", args.serial], args)


if __name__ == "__main__":
    main()
