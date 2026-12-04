"""Full-building 40-channel egocentric encoder and 24-candidate opening generator.

Action space (24 candidates):
  4 entry sides (north, east, south, west)
  x 2 wing assignments (wing_swap=0: Dragon left/CCW, Queen right/CW; wing_swap=1: swapped)
  x 3 Dragon Duke drop offsets (dragon_shift in {-1: deep_wrap, 0: mid_wrap, +1: corner_near})

Every candidate is transformed via an exact D4 symmetry into a canonical egocentric frame where:
  - Main push ALWAYS enters from South (r' ~ 43) pushing North (-r')
  - Dragon Duke ALWAYS funnels on West / Left flank (small c', large r')
  - Queen + 2x Ice Golem + Siege Barracks ALWAYS funnel on East / Right flank (large c', large r')

This gives 8x exact geometric weight-sharing so a single scalar/multi-task evaluator learns
transferable opening principles (e.g. keeping Dragon Duke away from Monolith, Spiky Tower,
and dense Air Defenses) from dozens of real battles without memorizing specific base rotations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from battle_grid_state import (
    GUARDIAN_CLASSES,
    NON_DEFENSE_CLASSES,
    GridBuilding,
    _defense_range,
)
from dragon_ice_block import VIEWPORT
from export_yolo_layout import intersection_over_union
from grid_projection import GRID_SIZE

SIDES = ("north", "east", "south", "west")
DRAGON_SHIFTS = (-1, 0, 1)
DRAGON_SHIFT_NAMES = {-1: "deep_wrap", 0: "mid_wrap", 1: "corner_near"}
NUM_CANDIDATES = len(SIDES) * 2 * len(DRAGON_SHIFTS)  # 24

HIGH_HP_NON_DEFENSE = {
    "gold_storage",
    "elixir_storage",
    "dark_elixir_storage",
    "hero_hall",
    "clan_castle",
}

AIR_THREAT_CLASSES = {
    "air_defense",
    "inferno_tower",
    "monolith",
    "spiky_tower",
    "revenge_tower",
    "firespitter",
    "firecracker_tower",
    "scattershot",
    "multi_archer_tower",
    "multi_gear_tower",
    "super_wizard_tower",
    "wizard_tower",
    "builder_hut",
    "guardian_longshot",
    "guardian_log_thrower",
}

GROUND_SPLASH_CLASSES = {
    "firespitter",
    "firecracker_tower",
    "scattershot",
    "super_wizard_tower",
    "wizard_tower",
    "bomb_tower",
    "mortar",
    "multi_gear_tower",
    "guardian_smasher",
    "guardian_longshot",
    "guardian_log_thrower",
}

OPENING_CHANNEL_NAMES = (
    # 0..26: Individual building & hero semantic position channels (zero class conflation!)
    "town_hall",             # 0
    "monolith",              # 1  (% max-HP Dragon Duke killer!)
    "spiky_tower",           # 2  (% max-HP / heavy burst killer!)
    "revenge_tower",         # 3
    "firespitter",           # 4
    "inferno_tower",         # 5
    "scatter_firecracker",   # 6  (scattershot + firecracker_tower)
    "super_wizard_tower",    # 7
    "spell_tower",           # 8
    "guardian_smasher",      # 9
    "guardian_longshot",     # 10
    "guardian_log_thrower",  # 11
    "air_defense",           # 12
    "air_sweeper",           # 13
    "x_bow_air",             # 14 (ground_and_air or unknown mode)
    "x_bow_ground",          # 15 (confirmed ground-only)
    "multi_archer_tower",    # 16
    "ricochet_cannon",       # 17
    "multi_gear_tower",      # 18
    "wizard_tower",          # 19
    "bomb_tower",            # 20
    "mortar",                # 21
    "builder_hut",           # 22
    "clan_castle",           # 23
    "defending_heroes",      # 24
    "high_hp_storage",       # 25 (gold/elixir/DE storages + hero hall)
    "low_hp_trash",          # 26 (collectors, camps, barracks, labs, etc.)
    # 27..34: Explicit physical threat / coverage fields
    "monolith_range",        # 27 (exact Monolith threat disk)
    "spiky_tower_range",     # 28 (exact Spiky Tower threat disk)
    "air_threat_field",      # 29 (cumulative air defense + anti-air coverage)
    "ground_splash_field",   # 30 (cumulative ground splash coverage)
    "firespitter_cone",      # 31 (exact 150-deg Firespitter cone coverage)
    "guardian_threat_field", # 32 (Guardian wake/attack zone)
    "all_buildings_occ",     # 33 (total building footprint density)
    "deployable_mask",       # 34 (calibrated outer-lawn deployable mask)
    # 35..37: Exact candidate action geometry in canonical frame
    "cand_dragon_drop",      # 35 (exact Dragon Duke drop spot + funnel stub)
    "cand_queen_drop",       # 36 (exact Queen + 2xIG + Siege Barracks drop spots)
    "cand_main_corridor",    # 37 (exact main_line + corridor ray to TH)
    # 38..39: CoordConv canonical coordinates
    "coord_c",               # 38
    "coord_r",               # 39
)

OPENING_NUM_CHANNELS = len(OPENING_CHANNEL_NAMES)  # 40
OPENING_SCALAR_DIM = 16

_CH_IDX = {name: i for i, name in enumerate(OPENING_CHANNEL_NAMES)}

_CLASS_TO_CHANNEL = {
    "town_hall": "town_hall",
    "monolith": "monolith",
    "spiky_tower": "spiky_tower",
    "revenge_tower": "revenge_tower",
    "firespitter": "firespitter",
    "inferno_tower": "inferno_tower",
    "scattershot": "scatter_firecracker",
    "firecracker_tower": "scatter_firecracker",
    "super_wizard_tower": "super_wizard_tower",
    "spell_tower": "spell_tower",
    "guardian_smasher": "guardian_smasher",
    "guardian_longshot": "guardian_longshot",
    "guardian_log_thrower": "guardian_log_thrower",
    "air_defense": "air_defense",
    "air_sweeper": "air_sweeper",
    "multi_archer_tower": "multi_archer_tower",
    "ricochet_cannon": "ricochet_cannon",
    "multi_gear_tower": "multi_gear_tower",
    "multi_gear_tower_variant": "multi_gear_tower",
    "wizard_tower": "wizard_tower",
    "bomb_tower": "bomb_tower",
    "mortar": "mortar",
    "builder_hut": "builder_hut",
    "clan_castle": "clan_castle",
    "gold_storage": "high_hp_storage",
    "elixir_storage": "high_hp_storage",
    "dark_elixir_storage": "high_hp_storage",
    "hero_hall": "high_hp_storage",
}

_DEFAULT_RANGES = {
    "monolith": 11.0,
    "spiky_tower": 10.0,
    "revenge_tower": 10.5,
    "firespitter": 16.0,
    "inferno_tower": 9.0,
    "scattershot": 10.0,
    "firecracker_tower": 10.0,
    "super_wizard_tower": 8.0,
    "air_defense": 10.0,
    "air_sweeper": 15.0,
    "x_bow": 11.5,
    "multi_archer_tower": 10.0,
    "ricochet_cannon": 9.0,
    "multi_gear_tower": 10.0,
    "wizard_tower": 7.0,
    "bomb_tower": 6.0,
    "mortar": 11.0,
    "builder_hut": 6.0,
    "guardian_smasher": 9.5,
    "guardian_longshot": 11.5,
    "guardian_log_thrower": 11.0,
}

# Precomputed grid coordinates for fast vectorized Gaussian & disk stamping
_GRID_YY, _GRID_XX = np.mgrid[:GRID_SIZE, :GRID_SIZE]
_CELL_C = _GRID_XX.astype(np.float32) + 0.5
_CELL_R = _GRID_YY.astype(np.float32) + 0.5
_COORD_C = (_CELL_C - GRID_SIZE * 0.5) / (GRID_SIZE * 0.5)
_COORD_R = (_CELL_R - GRID_SIZE * 0.5) / (GRID_SIZE * 0.5)


def spec_to_candidate_id(side: str, wing_swap: int, dragon_shift: int) -> int:
    side_idx = SIDES.index(side)
    ws = 1 if int(wing_swap) else 0
    ds_idx = DRAGON_SHIFTS.index(int(dragon_shift))
    return side_idx * 6 + ws * 3 + ds_idx


def candidate_id_to_spec(cand_id: int) -> tuple[str, int, int]:
    cid = int(cand_id)
    if not (0 <= cid < NUM_CANDIDATES):
        raise ValueError(f"candidate_id out of range [0, {NUM_CANDIDATES}): {cand_id}")
    side_idx = cid // 6
    rem = cid % 6
    wing_swap = rem // 3
    dragon_shift = DRAGON_SHIFTS[rem % 3]
    return SIDES[side_idx], wing_swap, dragon_shift


# ---------------------------------------------------------------------------
# Exact D4 Dihedral Group Symmetry (World <-> Canonical Egocentric Frame)
# Canonical frame: entry = South (r'=43), Dragon = West/Left, Queen = East/Right
# ---------------------------------------------------------------------------

def world_to_canonical_tile(c: float, r: float, side: str, wing_swap: int) -> tuple[float, float]:
    """Transform continuous tile (c, r) in [0, 44] from world to canonical egocentric frame."""
    N = float(GRID_SIZE)
    if side == "south":
        cc, cr = c, r
    elif side == "east":
        cc, cr = N - r, c
    elif side == "north":
        cc, cr = N - c, N - r
    elif side == "west":
        cc, cr = r, N - c
    else:
        raise ValueError(f"Unknown side: {side}")
    if wing_swap:
        cc = N - cc
    return float(cc), float(cr)


def canonical_to_world_tile(cc: float, cr: float, side: str, wing_swap: int) -> tuple[float, float]:
    """Exact inverse of world_to_canonical_tile."""
    N = float(GRID_SIZE)
    if wing_swap:
        cc = N - cc
    if side == "south":
        c, r = cc, cr
    elif side == "east":
        c, r = cr, N - cc
    elif side == "north":
        c, r = N - cc, N - cr
    elif side == "west":
        c, r = N - cr, cc
    else:
        raise ValueError(f"Unknown side: {side}")
    return float(c), float(r)


def world_to_canonical_cell(col: int, row: int, side: str, wing_swap: int) -> tuple[int, int]:
    """Transform integer grid cell (col, row) in [0, 43] to canonical integer cell."""
    cc, cr = world_to_canonical_tile(col + 0.5, row + 0.5, side, wing_swap)
    return int(np.clip(math.floor(cc), 0, GRID_SIZE - 1)), int(np.clip(math.floor(cr), 0, GRID_SIZE - 1))


def canonical_to_world_cell(cc: int, cr: int, side: str, wing_swap: int) -> tuple[int, int]:
    """Exact inverse of world_to_canonical_cell."""
    c, r = canonical_to_world_tile(cc + 0.5, cr + 0.5, side, wing_swap)
    return int(np.clip(math.floor(c), 0, GRID_SIZE - 1)), int(np.clip(math.floor(r), 0, GRID_SIZE - 1))


def world_to_canonical_angle(rad: float, side: str, wing_swap: int) -> float:
    """Transform directional angle (radians, atan2(dr, dc)) from world to canonical frame."""
    if side == "south":
        ang = rad
    elif side == "east":
        ang = rad + math.pi * 0.5
    elif side == "north":
        ang = rad + math.pi
    elif side == "west":
        ang = rad - math.pi * 0.5
    else:
        raise ValueError(f"Unknown side: {side}")
    if wing_swap:
        ang = math.pi - ang
    # Wrap to (-pi, pi]
    return float((ang + math.pi) % (2.0 * math.pi) - math.pi)


def world_to_canonical_grid(arr: np.ndarray, side: str, wing_swap: int) -> np.ndarray:
    """Transform (H, W) or (C, H, W) array indexed as [..., row, col] into canonical frame."""
    axes = (-2, -1)
    if side == "south":
        out = arr
    elif side == "east":
        out = np.rot90(arr, k=-1, axes=axes)
    elif side == "north":
        out = np.rot90(arr, k=2, axes=axes)
    elif side == "west":
        out = np.rot90(arr, k=1, axes=axes)
    else:
        raise ValueError(f"Unknown side: {side}")
    if wing_swap:
        out = np.flip(out, axis=-1)
    return np.ascontiguousarray(out)


def infer_wing_swap_from_plan(plan: dict) -> int:
    """Infer wing_swap (0 or 1) from any plan dict containing side, dragon_flank, queen_flank."""
    if "wing_swap" in plan and plan["wing_swap"] is not None:
        return 1 if int(plan["wing_swap"]) else 0
    side = str(plan.get("side", "south"))
    df = plan.get("dragon_flank")
    qf = plan.get("queen_flank")
    if df is None or qf is None:
        return 0
    dc0, _ = world_to_canonical_tile(float(df[0]) + 0.5, float(df[1]) + 0.5, side, 0)
    qc0, _ = world_to_canonical_tile(float(qf[0]) + 0.5, float(qf[1]) + 0.5, side, 0)
    # In wing_swap=0, Dragon is on Left (dc0 < qc0); if dc0 > qc0 then wings are swapped!
    return 1 if dc0 > qc0 else 0


def infer_dragon_shift_from_plan(plan: dict) -> int:
    """Infer closest dragon_shift (-1, 0, +1) from any plan dict."""
    if "dragon_shift" in plan and plan["dragon_shift"] is not None:
        val = int(plan["dragon_shift"])
        if val in DRAGON_SHIFTS:
            return val
    side = str(plan.get("side", "south"))
    ws = infer_wing_swap_from_plan(plan)
    df = plan.get("dragon_flank")
    if df is None:
        return 0
    dc, dr = world_to_canonical_tile(float(df[0]) + 0.5, float(df[1]) + 0.5, side, ws)
    # Deep wrap has smaller r' (~29), mid wrap ~34, corner_near >= 39
    if dr <= 31.5:
        return -1
    if dr >= 38.5 or dc >= 4.0:
        return 1
    return 0


# ---------------------------------------------------------------------------
# Lightweight parsed pre-battle building representation (works both live & offline)
# ---------------------------------------------------------------------------

@dataclass
class StaticBuilding:
    name: str
    tile: tuple[float, float]  # (c, r) in [0, 44)
    outer_range: float = 0.0
    min_range: float = 0.0
    facing_rad: float | None = None
    cone_half_angle_rad: float | None = None
    mode: str | None = None
    is_hero: bool = False


def extract_static_buildings(
    layout: dict | None = None,
    *,
    encoder_buildings: Iterable[GridBuilding] | None = None,
    encoder_non_defense: Iterable[GridBuilding] | None = None,
    profiles: dict | None = None,
    norm_grid=None,
) -> list[StaticBuilding]:
    """Extract all static buildings + defending heroes from either a live encoder or an offline layout.json."""
    items: list[StaticBuilding] = []

    if encoder_buildings is not None:
        for b in encoder_buildings:
            items.append(StaticBuilding(
                name=b.name,
                tile=(float(b.tile[0]), float(b.tile[1])),
                outer_range=float(b.outer_range),
                min_range=float(b.min_range),
                facing_rad=b.facing_rad,
                cone_half_angle_rad=b.cone_half_angle_rad,
                mode=b.mode,
                is_hero=False,
            ))
        if encoder_non_defense is not None:
            for nb in encoder_non_defense:
                items.append(StaticBuilding(
                    name=nb.name,
                    tile=(float(nb.tile[0]), float(nb.tile[1])),
                    outer_range=0.0,
                    min_range=0.0,
                    is_hero=False,
                ))
        if layout is not None and norm_grid is not None:
            _append_defending_heroes(items, layout, norm_grid)
        return items

    if layout is None or norm_grid is None:
        raise ValueError("Must provide either (encoder_buildings) or (layout + norm_grid)")

    profiles = profiles or {}
    width = float(layout["viewport"]["width"])
    height = float(layout["viewport"]["height"])
    detections = sorted(layout.get("detections", []), key=lambda d: d.get("confidence", 0.0), reverse=True)
    seen = []
    has_guardian = False
    for d in detections:
        name = d["class"]
        box = d["bbox_xyxy"]
        if name not in GUARDIAN_CLASSES and d.get("confidence", 1.0) < 0.45:
            continue
        if name in GUARDIAN_CLASSES:
            if d.get("confidence", 1.0) < 0.30 or has_guardian:
                continue
        if any(
            (name == prev["class"] or (name in GUARDIAN_CLASSES and prev["class"] in GUARDIAN_CLASSES))
            and intersection_over_union(box, prev["bbox_xyxy"]) > 0.28
            for prev in seen
        ):
            continue
        seen.append(d)
        if name in GUARDIAN_CLASSES:
            has_guardian = True
        x1, y1, x2, y2 = box
        vx = (x1 + x2) * 0.5 * VIEWPORT[0] / width
        vy = y2 * VIEWPORT[1] / height - 8.0
        gx, gy = norm_grid.pixel_to_grid(vx * 1000.0 / VIEWPORT[0], vy * 800.0 / VIEWPORT[1])
        is_non_def = name in NON_DEFENSE_CLASSES
        pkey = "multi_gear_tower" if name == "multi_gear_tower_variant" else name
        prof = profiles.get(pkey, {})
        outer_r, min_r = _defense_range(prof) if prof else (_DEFAULT_RANGES.get(pkey, 0.0), 0.0)
        det_mode = d.get("mode")
        if det_mode and isinstance(prof.get("modes"), dict) and det_mode in prof["modes"]:
            m_cfg = prof["modes"][det_mode]
            outer_r = float(m_cfg.get("range", m_cfg.get("trigger_range", outer_r)))
        elif det_mode == "ground" and pkey == "x_bow":
            outer_r = 14.0
        elif det_mode == "ground_and_air" and pkey == "x_bow":
            outer_r = 11.5
        cone_deg = prof.get("cone_angle_deg")
        if cone_deg is None and name == "firespitter":
            cone_deg = 150.0
        cone_half = math.radians(float(cone_deg) * 0.5) if cone_deg is not None else None
        facing_rad = float(d["facing_rad"]) if d.get("facing_rad") is not None else None
        items.append(StaticBuilding(
            name=name,
            tile=(float(gx), float(gy)),
            outer_range=0.0 if is_non_def else float(outer_r),
            min_range=0.0 if is_non_def else float(min_r),
            facing_rad=None if is_non_def else facing_rad,
            cone_half_angle_rad=None if is_non_def else cone_half,
            mode=None if is_non_def else det_mode,
            is_hero=False,
        ))

    _append_defending_heroes(items, layout, norm_grid)
    return items


def _append_defending_heroes(items: list[StaticBuilding], layout: dict, norm_grid) -> None:
    width = float(layout["viewport"]["width"])
    height = float(layout["viewport"]["height"])
    for d in layout.get("defending_heroes", []) or []:
        if d.get("confidence", 1.0) < 0.35:
            continue
        x1, y1, x2, y2 = d["bbox_xyxy"]
        vx = (x1 + x2) * 0.5 * VIEWPORT[0] / width
        vy = y2 * VIEWPORT[1] / height - 6.0
        gx, gy = norm_grid.pixel_to_grid(vx * 1000.0 / VIEWPORT[0], vy * 800.0 / VIEWPORT[1])
        items.append(StaticBuilding(
            name=str(d.get("class", "hero_unknown")),
            tile=(float(gx), float(gy)),
            outer_range=9.0,
            min_range=0.0,
            is_hero=True,
        ))


# ---------------------------------------------------------------------------
# 24-Candidate Generator (exact calibrated outer-lawn legal points)
# ---------------------------------------------------------------------------

def _nearest_legal(cells: list[tuple[int, int]], target: tuple[float, float]) -> tuple[int, int]:
    return min(cells, key=lambda c: (c[0] - target[0]) ** 2 + (c[1] - target[1]) ** 2)


def enumerate_24_candidates(
    deployable_mask: np.ndarray,
    th_tile: tuple[float, float] | None = None,
    buildings: list[StaticBuilding] | None = None,
) -> list[dict]:
    """Generate all 24 structured opening candidates: 4 sides x 2 wing swaps x 3 Dragon shifts.

    Every candidate dict is directly drop-in compatible with `run_stage1_fsm.py`'s `plan` dict:
      side, wing_swap, dragon_shift, candidate_id, dragon_flank, queen_flank, siege_flank, center, main_line
    """
    if th_tile is None:
        if buildings:
            ths = [b.tile for b in buildings if b.name == "town_hall"]
            th_tile = ths[0] if ths else (GRID_SIZE * 0.5, GRID_SIZE * 0.5)
        else:
            th_tile = (GRID_SIZE * 0.5, GRID_SIZE * 0.5)

    mask_bool = np.asarray(deployable_mask) >= 0.5
    if not np.any(mask_bool):
        raise ValueError("deployable_mask has zero legal cells")

    candidates: list[dict] = []
    for side in SIDES:
        for wing_swap in (0, 1):
            can_mask = world_to_canonical_grid(mask_bool, side, wing_swap)
            rows, cols = np.where(can_mask)
            min_c, max_c = int(cols.min()), int(cols.max())
            min_r, max_r = int(rows.min()), int(rows.max())
            all_can_cells = [(int(c), int(r)) for r, c in zip(rows, cols)]

            south_cells = sorted(
                [(int(c), int(r)) for r, c in zip(rows, cols) if r >= max_r - 2],
                key=lambda cell: cell[0],
            )
            west_cells = sorted(
                [(int(c), int(r)) for r, c in zip(rows, cols) if c <= min_c + 2],
                key=lambda cell: cell[1],
            )
            if len(south_cells) < 10:
                south_cells = sorted(all_can_cells, key=lambda cell: (-cell[1], cell[0]))[:24]
            if len(west_cells) < 6:
                west_cells = sorted(all_can_cells, key=lambda cell: (cell[0], -cell[1]))[:20]

            th_cc, th_cr = world_to_canonical_tile(th_tile[0], th_tile[1], side, wing_swap)
            # Clamp main entry center inside [min_c + 10, max_c - 10] so both Dragon and Queen flanks have room
            target_center_c = float(np.clip(th_cc, min_c + 10.0, max_c - 10.0))
            center_can = _nearest_legal(south_cells, (target_center_c, float(max_r)))
            main_line_can = [
                min(south_cells, key=lambda cell: abs(cell[0] - (center_can[0] + off)))
                for off in (-2, -1, 1, 2)
            ]

            # Queen + 2x Ice Golem + Siege Barracks sit on the East / Right flank (high c')
            queen_target_c = min(float(max_c), float(center_can[0]) + 16.0)
            siege_target_c = min(float(max_c), float(center_can[0]) + 10.0)
            queen_can = _nearest_legal(south_cells, (queen_target_c, float(max_r)))
            siege_can = _nearest_legal(south_cells, (siege_target_c, float(max_r)))

            # 3 Dragon Duke drop offsets on West / Left flank:
            #   -1 (deep_wrap):   14 tiles up West adjacent edge -> avoids SW-corner Monolith/Spiky Tower
            #    0 (mid_wrap):     9 tiles up West adjacent edge -> standard wrap funnel
            #   +1 (corner_near): near SW corner / South edge (c' ~ center-12) -> avoids mid-West Monolith/Spiky Tower
            dragon_targets_can = {
                -1: (west_cells, (float(min_c), float(max(min_r + 6, max_r - 14)))),
                0:  (west_cells, (float(min_c), float(max(min_r + 10, max_r - 9)))),
                1:  (south_cells, (max(float(min_c + 2), float(center_can[0]) - 12.0), float(max_r))),
            }

            center_w = canonical_to_world_cell(center_can[0], center_can[1], side, wing_swap)
            queen_w = canonical_to_world_cell(queen_can[0], queen_can[1], side, wing_swap)
            siege_w = canonical_to_world_cell(siege_can[0], siege_can[1], side, wing_swap)
            main_line_w = [canonical_to_world_cell(c[0], c[1], side, wing_swap) for c in main_line_can]

            for d_shift in DRAGON_SHIFTS:
                pool, tgt = dragon_targets_can[d_shift]
                dragon_can = _nearest_legal(pool, tgt)
                dragon_w = canonical_to_world_cell(dragon_can[0], dragon_can[1], side, wing_swap)
                cid = spec_to_candidate_id(side, wing_swap, d_shift)
                dist_th = math.hypot(center_w[0] + 0.5 - th_tile[0], center_w[1] + 0.5 - th_tile[1])
                candidates.append({
                    "candidate_id": cid,
                    "side": side,
                    "wing_swap": wing_swap,
                    "dragon_shift": d_shift,
                    "dragon_shift_name": DRAGON_SHIFT_NAMES[d_shift],
                    "dragon_flank": dragon_w,
                    "queen_flank": queen_w,
                    "siege_flank": siege_w,
                    "center": center_w,
                    "main_line": main_line_w,
                    "dist_th": round(dist_th, 2),
                    "score": round(dist_th, 2),
                })

    candidates.sort(key=lambda item: item["candidate_id"])
    return candidates


# ---------------------------------------------------------------------------
# 40-Channel Full-Building Egocentric Tensor + 16-Dim Physics Summary
# ---------------------------------------------------------------------------

def _stamp_gaussian(buf: np.ndarray, c: float, r: float, sigma: float = 1.15, amp: float = 1.0) -> None:
    d2 = (_CELL_C - c) ** 2 + (_CELL_R - r) ** 2
    g = amp * np.exp(-0.5 * d2 / (sigma * sigma)).astype(np.float32)
    np.maximum(buf, g, out=buf)


def _add_disk(buf: np.ndarray, c: float, r: float, outer_r: float, min_r: float = 0.0, amp: float = 1.0) -> None:
    if outer_r <= 0.1:
        return
    d = np.hypot(_CELL_C - c, _CELL_R - r)
    inside = (d <= outer_r) & (d >= min_r)
    buf[inside] += amp


def _add_cone(buf: np.ndarray, c: float, r: float, outer_r: float, min_r: float, facing_rad: float, half_rad: float, amp: float = 1.0) -> None:
    if outer_r <= 0.1:
        return
    dx = _CELL_C - c
    dy = _CELL_R - r
    d = np.hypot(dx, dy)
    ang = np.abs((np.arctan2(dy, dx) - facing_rad + math.pi) % (2.0 * math.pi) - math.pi)
    inside = (d <= outer_r) & (d >= min_r) & (ang <= half_rad)
    buf[inside] += amp


def _stamp_segment(buf: np.ndarray, p0: tuple[float, float], p1: tuple[float, float], sigma: float = 1.4, amp: float = 0.6) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy
    if l2 < 1e-4:
        _stamp_gaussian(buf, x0, y0, sigma=sigma, amp=amp)
        return
    t = np.clip(((_CELL_C - x0) * dx + (_CELL_R - y0) * dy) / l2, 0.0, 1.0)
    px = x0 + t * dx
    py = y0 + t * dy
    d2 = (_CELL_C - px) ** 2 + (_CELL_R - py) ** 2
    g = amp * np.exp(-0.5 * d2 / (sigma * sigma)).astype(np.float32)
    np.maximum(buf, g, out=buf)


def encode_opening_candidate(
    buildings: list[StaticBuilding],
    deployable_mask: np.ndarray,
    plan: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a full-building layout + opening plan into canonical (40, 44, 44) spatial + (16,) scalars."""
    side = str(plan["side"])
    wing_swap = infer_wing_swap_from_plan(plan)
    dragon_shift = infer_dragon_shift_from_plan(plan)

    spatial = np.zeros((OPENING_NUM_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=np.float32)

    # Canonical deployable mask & CoordConv
    can_deploy = world_to_canonical_grid((np.asarray(deployable_mask) >= 0.5).astype(np.float32), side, wing_swap)
    spatial[_CH_IDX["deployable_mask"]] = can_deploy
    spatial[_CH_IDX["coord_c"]] = _COORD_C
    spatial[_CH_IDX["coord_r"]] = _COORD_R

    # Canonical candidate drop points
    df_w = plan["dragon_flank"]
    qf_w = plan["queen_flank"]
    sf_w = plan.get("siege_flank", qf_w)
    ct_w = plan["center"]
    ml_w = plan.get("main_line", [ct_w])

    dc, dr = world_to_canonical_tile(float(df_w[0]) + 0.5, float(df_w[1]) + 0.5, side, wing_swap)
    qc, qr = world_to_canonical_tile(float(qf_w[0]) + 0.5, float(qf_w[1]) + 0.5, side, wing_swap)
    sc, sr = world_to_canonical_tile(float(sf_w[0]) + 0.5, float(sf_w[1]) + 0.5, side, wing_swap)
    cc, cr = world_to_canonical_tile(float(ct_w[0]) + 0.5, float(ct_w[1]) + 0.5, side, wing_swap)
    ml_can = [world_to_canonical_tile(float(p[0]) + 0.5, float(p[1]) + 0.5, side, wing_swap) for p in ml_w]

    # Transform all buildings into canonical frame and stamp every single one!
    th_can = (GRID_SIZE * 0.5, GRID_SIZE * 0.5)
    monolith_pts: list[tuple[float, float, float]] = []
    spiky_pts: list[tuple[float, float, float]] = []
    ad_pts: list[tuple[float, float, float]] = []
    xbow_air_pts: list[tuple[float, float, float]] = []
    guardian_pts: list[tuple[float, float]] = []
    fs_cones: list[tuple[float, float, float, float, float, float]] = []
    high_hp_pts: list[tuple[float, float]] = []
    trash_pts: list[tuple[float, float]] = []

    for b in buildings:
        bc, br = world_to_canonical_tile(b.tile[0], b.tile[1], side, wing_swap)
        if b.is_hero:
            _stamp_gaussian(spatial[_CH_IDX["defending_heroes"]], bc, br, sigma=1.1, amp=1.0)
            continue

        # 1. Exact building class channel
        if b.name == "x_bow":
            ch_name = "x_bow_ground" if b.mode == "ground" else "x_bow_air"
            if ch_name == "x_bow_air":
                xbow_air_pts.append((bc, br, b.outer_range or 11.5))
        elif b.name in _CLASS_TO_CHANNEL:
            ch_name = _CLASS_TO_CHANNEL[b.name]
        else:
            ch_name = "low_hp_trash"

        sigma = 1.6 if b.name == "town_hall" else (1.3 if b.name in HIGH_HP_NON_DEFENSE else 1.15)
        _stamp_gaussian(spatial[_CH_IDX[ch_name]], bc, br, sigma=sigma, amp=1.0)
        _stamp_gaussian(spatial[_CH_IDX["all_buildings_occ"]], bc, br, sigma=1.35, amp=1.0)

        if b.name == "town_hall":
            th_can = (bc, br)
        if ch_name == "high_hp_storage":
            high_hp_pts.append((bc, br))
        elif ch_name == "low_hp_trash":
            trash_pts.append((bc, br))

        # 2. Explicit threat / coverage fields
        rng = b.outer_range if b.outer_range > 0.0 else _DEFAULT_RANGES.get(b.name, 0.0)
        if b.name == "monolith":
            monolith_pts.append((bc, br, rng))
            _add_disk(spatial[_CH_IDX["monolith_range"]], bc, br, rng, 0.0, amp=1.0)
        elif b.name == "spiky_tower":
            spiky_pts.append((bc, br, rng))
            _add_disk(spatial[_CH_IDX["spiky_tower_range"]], bc, br, rng, 0.0, amp=1.0)
        elif b.name == "air_defense":
            ad_pts.append((bc, br, rng))

        if b.name in GUARDIAN_CLASSES:
            guardian_pts.append((bc, br))
            _add_disk(spatial[_CH_IDX["guardian_threat_field"]], bc, br, rng or 10.5, 0.0, amp=1.0)

        if b.name == "firespitter":
            if b.facing_rad is not None and b.cone_half_angle_rad is not None:
                f_can = world_to_canonical_angle(b.facing_rad, side, wing_swap)
                fs_cones.append((bc, br, rng or 16.0, b.min_range, f_can, b.cone_half_angle_rad))
                _add_cone(spatial[_CH_IDX["firespitter_cone"]], bc, br, rng or 16.0, b.min_range, f_can, b.cone_half_angle_rad, amp=1.0)
                _add_cone(spatial[_CH_IDX["air_threat_field"]], bc, br, rng or 16.0, b.min_range, f_can, b.cone_half_angle_rad, amp=0.55)
                _add_cone(spatial[_CH_IDX["ground_splash_field"]], bc, br, rng or 16.0, b.min_range, f_can, b.cone_half_angle_rad, amp=0.70)
            else:
                _add_disk(spatial[_CH_IDX["firespitter_cone"]], bc, br, 12.0, 0.0, amp=0.35)
                _add_disk(spatial[_CH_IDX["ground_splash_field"]], bc, br, 12.0, 0.0, amp=0.35)
        else:
            if b.name in AIR_THREAT_CLASSES or (b.name == "x_bow" and b.mode != "ground"):
                w_air = 1.0 if b.name in ("monolith", "spiky_tower", "air_defense", "inferno_tower") else 0.45
                _add_disk(spatial[_CH_IDX["air_threat_field"]], bc, br, rng, b.min_range, amp=w_air)
            if b.name in GROUND_SPLASH_CLASSES:
                w_sp = 0.85 if b.name in ("firecracker_tower", "scattershot", "super_wizard_tower", *GUARDIAN_CLASSES) else 0.45
                _add_disk(spatial[_CH_IDX["ground_splash_field"]], bc, br, rng, b.min_range, amp=w_sp)

    # Normalize additive threat fields softly into [0, 1]
    spatial[_CH_IDX["monolith_range"]] = np.clip(spatial[_CH_IDX["monolith_range"]], 0.0, 1.0)
    spatial[_CH_IDX["spiky_tower_range"]] = np.clip(spatial[_CH_IDX["spiky_tower_range"]], 0.0, 1.0)
    spatial[_CH_IDX["air_threat_field"]] = np.clip(spatial[_CH_IDX["air_threat_field"]] / 3.0, 0.0, 1.0)
    spatial[_CH_IDX["ground_splash_field"]] = np.clip(spatial[_CH_IDX["ground_splash_field"]] / 3.0, 0.0, 1.0)
    spatial[_CH_IDX["firespitter_cone"]] = np.clip(spatial[_CH_IDX["firespitter_cone"]], 0.0, 1.0)
    spatial[_CH_IDX["guardian_threat_field"]] = np.clip(spatial[_CH_IDX["guardian_threat_field"]], 0.0, 1.0)

    # 3. Stamp exact candidate action geometry in canonical frame
    _stamp_gaussian(spatial[_CH_IDX["cand_dragon_drop"]], dc, dr, sigma=1.6, amp=1.0)
    # Short inward funnel stub for Dragon Duke (toward base interior ~7 tiles)
    in_dx, in_dy = 22.0 - dc, 22.0 - dr
    in_n = max(1.0, math.hypot(in_dx, in_dy))
    d_in = (dc + 7.5 * in_dx / in_n, dr + 7.5 * in_dy / in_n)
    _stamp_segment(spatial[_CH_IDX["cand_dragon_drop"]], (dc, dr), d_in, sigma=1.8, amp=0.50)

    _stamp_gaussian(spatial[_CH_IDX["cand_queen_drop"]], qc, qr, sigma=1.6, amp=1.0)
    _stamp_gaussian(spatial[_CH_IDX["cand_queen_drop"]], sc, sr, sigma=1.4, amp=0.65)

    for mc, mr in ml_can:
        _stamp_gaussian(spatial[_CH_IDX["cand_main_corridor"]], mc, mr, sigma=1.4, amp=1.0)
    _stamp_segment(spatial[_CH_IDX["cand_main_corridor"]], (cc, cr), th_can, sigma=2.2, amp=0.55)

    # 4. Structured 16-dim scalar physics summary (all learned weights in NN; zero hand-tuned scoring!)
    # Measure Dragon danger both at drop point AND 5 tiles inward (where Dragon engages outer/2nd-layer defenses!)
    d_probe = (dc + 5.0 * in_dx / in_n, dr + 5.0 * in_dy / in_n)
    q_in_dx, q_in_dy = 22.0 - qc, 22.0 - qr
    q_in_n = max(1.0, math.hypot(q_in_dx, q_in_dy))
    q_probe = (qc + 5.0 * q_in_dx / q_in_n, qr + 5.0 * q_in_dy / q_in_n)

    def _min_dist(pts, p, default=35.0):
        if not pts:
            return default
        return min(math.hypot(pt[0] - p[0], pt[1] - p[1]) for pt in pts)

    def _in_range_count(pts_r, p, pad=0.0):
        return sum(1 for x, y, r in pts_r if math.hypot(x - p[0], y - p[1]) <= r + pad)

    d_mono = _min_dist(monolith_pts, d_probe)
    d_spiky = _min_dist(spiky_pts, d_probe)
    d_guard = _min_dist(guardian_pts, d_probe)
    q_mono = _min_dist(monolith_pts, q_probe)
    q_guard = _min_dist(guardian_pts, q_probe)
    dist_th = math.hypot(cc - th_can[0], cr - th_can[1])

    # Corridor Firespitter head-on exposure & Dragon Firespitter exposure
    fs_corridor = 0.0
    for alpha in np.linspace(0.0, 1.0, 12):
        sx = cc + alpha * (th_can[0] - cc)
        sy = cr + alpha * (th_can[1] - cr)
        for fx, fy, fr, fmin, fang, fhalf in fs_cones:
            dd = math.hypot(sx - fx, sy - fy)
            if fmin <= dd <= fr:
                aa = abs((math.atan2(sy - fy, sx - fx) - fang + math.pi) % (2.0 * math.pi) - math.pi)
                if aa <= fhalf:
                    fs_corridor += 1.0 / 12.0

    dragon_in_fs = 0.0
    for fx, fy, fr, fmin, fang, fhalf in fs_cones:
        dd = math.hypot(d_probe[0] - fx, d_probe[1] - fy)
        if fmin <= dd <= fr:
            aa = abs((math.atan2(d_probe[1] - fy, d_probe[0] - fx) - fang + math.pi) % (2.0 * math.pi) - math.pi)
            if aa <= fhalf:
                dragon_in_fs = 1.0

    scalars = np.array([
        min(d_mono / 30.0, 1.0),                                   # 0: Dragon probe -> nearest Monolith dist
        float(_in_range_count(monolith_pts, d_probe, pad=1.5) > 0),# 1: Dragon probe inside Monolith threat
        min(d_spiky / 30.0, 1.0),                                  # 2: Dragon probe -> nearest Spiky Tower dist
        min(_in_range_count(spiky_pts, d_probe, pad=1.5) / 2.0, 1.0), # 3: Spiky Towers covering Dragon probe
        min(_in_range_count(ad_pts, d_probe, pad=2.0) / 3.0, 1.0), # 4: Air Defenses covering Dragon probe
        min(_in_range_count(xbow_air_pts, d_probe, pad=1.5) / 3.0, 1.0), # 5: Air X-Bows covering Dragon probe
        dragon_in_fs,                                              # 6: Dragon probe inside Firespitter cone
        min(d_guard / 30.0, 1.0),                                  # 7: Dragon probe -> Guardian dist
        min(q_mono / 30.0, 1.0),                                   # 8: Queen probe -> Monolith dist
        min(q_guard / 30.0, 1.0),                                  # 9: Queen probe -> Guardian dist
        min(dist_th / 40.0, 1.0),                                  # 10: Main center -> Town Hall dist
        min(fs_corridor, 1.0),                                     # 11: Main corridor Firespitter exposure
        (th_can[0] - 22.0) / 22.0,                                 # 12: Canonical TH lateral offset
        (th_can[1] - 22.0) / 22.0,                                 # 13: Canonical TH depth
        min(sum(1 for x, y in high_hp_pts if math.hypot(x - d_probe[0], y - d_probe[1]) <= 9.0) / 4.0, 1.0), # 14: High-HP storages near Dragon
        float(dragon_shift),                                       # 15: Dragon shift (-1, 0, +1)
    ], dtype=np.float32)

    return spatial, scalars


def encode_all_24_candidates(
    buildings: list[StaticBuilding],
    deployable_mask: np.ndarray,
    th_tile: tuple[float, float] | None = None,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Enumerate and encode all 24 candidates into batched (24, 40, 44, 44) and (24, 16) tensors."""
    cands = enumerate_24_candidates(deployable_mask, th_tile=th_tile, buildings=buildings)
    sp_list, sc_list = [], []
    for cand in cands:
        sp, sc = encode_opening_candidate(buildings, deployable_mask, cand)
        sp_list.append(sp)
        sc_list.append(sc)
    return cands, np.stack(sp_list, axis=0), np.stack(sc_list, axis=0)
