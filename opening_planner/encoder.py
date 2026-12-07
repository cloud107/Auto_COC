"""Full-building 40-channel egocentric encoder and 72-candidate anti-inward flank-wrap generator.

Action space (72 candidates):
  4 entry sides (north, east, south, west)
  x 2 wing assignments (wing_swap=0: Dragon left/CCW, Queen right/CW; wing_swap=1: swapped)
  x 3 Dragon Duke adjacent-flank offsets (dragon_shift in {-1: deep_wrap, 0: mid_wrap, +1: corner_wrap})
  x 3 Queen+Siege adjacent-flank offsets (queen_shift  in {-1: deep_wrap, 0: mid_wrap, +1: corner_wrap})

CRITICAL FUNNELING DESIGN:
  BOTH Dragon Duke (West adjacent edge) and Queen+2xIG+Siege (East adjacent edge) wrap PAST their
  respective corners onto the two adjacent perpendicular edges instead of dropping on the main entry
  edge. In addition, we simulate each candidate's exact 4-step nearest-neighbor building targeting
  chain from all ~88 YOLO buildings and paint both chains directly into the canonical (40, 44, 44)
  spatial tensor + inward-drift scalar features so the CNN directly sees whether Dragon or Queen
  rides cleanly along the outside edge ("溜边") or hooks inward into the center corridor.

Every candidate is transformed via an exact D4 symmetry into a canonical egocentric frame where:
  - Main push ALWAYS enters from South (r' ~ 43) pushing North (-r')
  - Dragon Duke ALWAYS funnels on West / Left adjacent edge (c' ~ 0, moving upward along flank)
  - Queen + 2x Ice Golem + Siege Barracks ALWAYS funnel on East / Right adjacent edge (c' ~ 43)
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
FLANK_SHIFTS = (-1, 0, 1)
DRAGON_SHIFTS = FLANK_SHIFTS
QUEEN_SHIFTS = FLANK_SHIFTS
SHIFT_NAMES = {-1: "deep_wrap", 0: "mid_wrap", 1: "corner_wrap"}
NUM_CANDIDATES = len(SIDES) * 2 * len(DRAGON_SHIFTS) * len(QUEEN_SHIFTS)  # 72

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
    # 35..37: Exact candidate action geometry + simulated 4-step funnel pathing chains!
    "cand_dragon_path",      # 35 (exact Dragon drop spot + 4-step nearest-neighbor clear chain!)
    "cand_queen_path",       # 36 (exact Queen+Siege drop spot + 4-step nearest-neighbor clear chain!)
    "cand_main_corridor",    # 37 (exact main_line + corridor ray to TH)
    # 38..39: CoordConv canonical coordinates
    "coord_c",               # 38
    "coord_r",               # 39
)

OPENING_NUM_CHANNELS = len(OPENING_CHANNEL_NAMES)  # 40
OPENING_SCALAR_DIM = 21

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


def spec_to_candidate_id(side: str, wing_swap: int, dragon_shift: int, queen_shift: int = 0) -> int:
    side_idx = SIDES.index(side)
    ws = 1 if int(wing_swap) else 0
    ds_idx = DRAGON_SHIFTS.index(int(dragon_shift))
    qs_idx = QUEEN_SHIFTS.index(int(queen_shift))
    return side_idx * 18 + ws * 9 + ds_idx * 3 + qs_idx


def candidate_id_to_spec(cand_id: int) -> tuple[str, int, int, int]:
    cid = int(cand_id)
    if not (0 <= cid < NUM_CANDIDATES):
        raise ValueError(f"candidate_id out of range [0, {NUM_CANDIDATES}): {cand_id}")
    side_idx = cid // 18
    rem = cid % 18
    wing_swap = rem // 9
    rem2 = rem % 9
    dragon_shift = DRAGON_SHIFTS[rem2 // 3]
    queen_shift = QUEEN_SHIFTS[rem2 % 3]
    return SIDES[side_idx], wing_swap, dragon_shift, queen_shift


# ---------------------------------------------------------------------------
# Exact D4 Dihedral Group Symmetry (World <-> Canonical Egocentric Frame)
# Canonical frame: entry = South (r'=43), Dragon = West/Left, Queen = East/Right
# ---------------------------------------------------------------------------

def world_to_canonical_tile(c: float, r: float, side: str, wing_swap: int) -> tuple[float, float]:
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
    cc, cr = world_to_canonical_tile(col + 0.5, row + 0.5, side, wing_swap)
    return int(np.clip(math.floor(cc), 0, GRID_SIZE - 1)), int(np.clip(math.floor(cr), 0, GRID_SIZE - 1))


def canonical_to_world_cell(cc: int, cr: int, side: str, wing_swap: int) -> tuple[int, int]:
    c, r = canonical_to_world_tile(cc + 0.5, cr + 0.5, side, wing_swap)
    return int(np.clip(math.floor(c), 0, GRID_SIZE - 1)), int(np.clip(math.floor(r), 0, GRID_SIZE - 1))


def world_to_canonical_angle(rad: float, side: str, wing_swap: int) -> float:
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
    return float((ang + math.pi) % (2.0 * math.pi) - math.pi)


def world_to_canonical_grid(arr: np.ndarray, side: str, wing_swap: int) -> np.ndarray:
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
    if "wing_swap" in plan and plan["wing_swap"] is not None:
        return 1 if int(plan["wing_swap"]) else 0
    side = str(plan.get("side", "south"))
    df = plan.get("dragon_flank")
    qf = plan.get("queen_flank")
    if df is None or qf is None:
        return 0
    dc0, _ = world_to_canonical_tile(float(df[0]) + 0.5, float(df[1]) + 0.5, side, 0)
    qc0, _ = world_to_canonical_tile(float(qf[0]) + 0.5, float(qf[1]) + 0.5, side, 0)
    return 1 if dc0 > qc0 else 0


def infer_dragon_shift_from_plan(plan: dict) -> int:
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
    if dr <= 30.5:
        return -1
    if dr >= 37.5 or dc >= 4.0:
        return 1
    return 0


def infer_queen_shift_from_plan(plan: dict) -> int:
    if "queen_shift" in plan and plan["queen_shift"] is not None:
        val = int(plan["queen_shift"])
        if val in QUEEN_SHIFTS:
            return val
    side = str(plan.get("side", "south"))
    ws = infer_wing_swap_from_plan(plan)
    qf = plan.get("queen_flank")
    if qf is None:
        return 1
    qc, qr = world_to_canonical_tile(float(qf[0]) + 0.5, float(qf[1]) + 0.5, side, ws)
    if qr <= 31.5:
        return -1
    if qr >= 37.5 or qc <= 40.0:
        return 1
    return 0


# ---------------------------------------------------------------------------
# Exact 4-Step Nearest-Neighbor Funnel Pathing Simulation
# ---------------------------------------------------------------------------

def simulate_funnel_chain(
    start_can: tuple[float, float],
    building_pts_can: list[tuple[float, float]],
    steps: int = 4,
) -> list[tuple[float, float]]:
    """Simulate a troop/hero's greedy nearest-neighbor building targeting chain from `start_can`."""
    rem = list(building_pts_can)
    cur = (float(start_can[0]), float(start_can[1]))
    path = [cur]
    for _ in range(steps):
        if not rem:
            break
        best_i = min(range(len(rem)), key=lambda i: (rem[i][0] - cur[0]) ** 2 + (rem[i][1] - cur[1]) ** 2)
        cur = rem.pop(best_i)
        path.append(cur)
    return path


def _path_inward_metrics(
    path: list[tuple[float, float]],
    center_c: float,
    flank_side: str,  # "left" (Dragon) or "right" (Queen)
) -> tuple[float, float]:
    """Return (inward_drift_norm, min_center_gap_norm) for a simulated funnel chain.

    inward_drift_norm in [0, 1]: how far the path hooks toward `center_c` relative to its starting c'.
      - For Left flank (Dragon, small c'): moving RIGHT (+c') into center_c is bad inward drift!
      - For Right flank (Queen, large c'): moving LEFT (-c') into center_c is bad inward drift!
    min_center_gap_norm in [0, 1]: closest horizontal distance between any targeted building and `center_c` (/20).
    """
    if len(path) <= 1:
        return 0.0, 1.0
    c0 = path[0][0]
    targets = path[1:]
    if flank_side == "left":
        # Only penalize moving PAST c0+3 toward center_c (normal 1st-building entry from edge c=0.5 -> ~5.0 is ~4.5t)
        max_c = max(p[0] for p in targets)
        # Check whether target 2..4 move FURTHER right than target 1 (hooking inward instead of riding edge!)
        c1 = targets[0][0]
        hook = max(0.0, max(p[0] for p in targets[1:]) - c1) if len(targets) > 1 else 0.0
        # Also penalize if any target enters the center corridor (|c - center_c| < 8)
        inward_pen = max(0.0, hook) + max(0.0, (max_c - (center_c - 7.0)))
    else:
        min_c = min(p[0] for p in targets)
        c1 = targets[0][0]
        hook = max(0.0, c1 - min(p[0] for p in targets[1:])) if len(targets) > 1 else 0.0
        inward_pen = max(0.0, hook) + max(0.0, ((center_c + 7.0) - min_c))
    min_gap = min(abs(p[0] - center_c) for p in targets)
    return float(np.clip(inward_pen / 14.0, 0.0, 1.0)), float(np.clip(min_gap / 20.0, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Static Building Parser (works both live from encoder and offline from layout.json)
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
# 72-Candidate Anti-Inward Flank-Wrap Generator
# ---------------------------------------------------------------------------

def _nearest_legal(cells: list[tuple[int, int]], target: tuple[float, float]) -> tuple[int, int]:
    return min(cells, key=lambda c: (c[0] - target[0]) ** 2 + (c[1] - target[1]) ** 2)


def enumerate_72_candidates(
    deployable_mask: np.ndarray,
    th_tile: tuple[float, float] | None = None,
    buildings: list[StaticBuilding] | None = None,
) -> list[dict]:
    """Generate all 72 structured flank-wrap opening candidates:
      4 sides x 2 wing swaps x 3 Dragon adjacent-edge shifts x 3 Queen adjacent-edge shifts.

    Both Dragon Duke (West adjacent edge) and Queen+2xIG+Siege (East adjacent edge) wrap cleanly
    past the two corners onto the adjacent perpendicular edges so neither walks into `main_line`!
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
            east_cells = sorted(
                [(int(c), int(r)) for r, c in zip(rows, cols) if c >= max_c - 2],
                key=lambda cell: cell[1],
            )
            if len(south_cells) < 10:
                south_cells = sorted(all_can_cells, key=lambda cell: (-cell[1], cell[0]))[:24]
            if len(west_cells) < 6:
                west_cells = sorted(all_can_cells, key=lambda cell: (cell[0], -cell[1]))[:20]
            if len(east_cells) < 6:
                east_cells = sorted(all_can_cells, key=lambda cell: (-cell[0], -cell[1]))[:20]

            th_cc, th_cr = world_to_canonical_tile(th_tile[0], th_tile[1], side, wing_swap)
            # Keep main_line strictly centered between both corners ([min_c+12, max_c-12]) so it never clips a flank
            target_center_c = float(np.clip(th_cc, min_c + 12.0, max_c - 12.0))
            center_can = _nearest_legal(south_cells, (target_center_c, float(max_r)))
            # Spread default Miner line 12 tiles wide (-6,-2,+2,+6) so Miners clear wide outer rims rapidly
            main_line_can = [
                min(south_cells, key=lambda cell: abs(cell[0] - (center_can[0] + off)))
                for off in (-6, -2, 2, 6)
            ]

            # ALL 3 Dragon shifts sit on the West adjacent edge (past SW corner -> rides outer flank!)
            dragon_targets_can = {
                -1: (float(min_c), float(max(min_r + 6, max_r - 16))),  # deep_wrap:   16t up West edge
                0:  (float(min_c), float(max(min_r + 10, max_r - 10))), # mid_wrap:    10t up West edge
                1:  (float(min_c), float(max(min_r + 14, max_r - 4))),  # corner_wrap:  4t up West edge
            }
            # ALL 3 Queen+2xIG+Siege shifts sit on the East adjacent edge (past SE corner -> rides outer flank!)
            queen_targets_can = {
                -1: (float(max_c), float(max(min_r + 6, max_r - 14))),  # deep_wrap:   14t up East edge
                0:  (float(max_c), float(max(min_r + 10, max_r - 9))),  # mid_wrap:     9t up East edge
                1:  (float(max_c), float(max(min_r + 14, max_r - 4))),  # corner_wrap:  4t up East edge
            }

            center_w = canonical_to_world_cell(center_can[0], center_can[1], side, wing_swap)
            main_line_w = [canonical_to_world_cell(c[0], c[1], side, wing_swap) for c in main_line_can]
            dist_th = math.hypot(center_w[0] + 0.5 - th_tile[0], center_w[1] + 0.5 - th_tile[1])

            for d_shift in DRAGON_SHIFTS:
                dragon_can = _nearest_legal(west_cells, dragon_targets_can[d_shift])
                dragon_w = canonical_to_world_cell(dragon_can[0], dragon_can[1], side, wing_swap)
                for q_shift in QUEEN_SHIFTS:
                    queen_can = _nearest_legal(east_cells, queen_targets_can[q_shift])
                    # Siege Barracks drops 1 tile closer to SE corner on the same East flank so PEKKA+Wizards push with Queen
                    siege_can = _nearest_legal(east_cells, (float(max_c), min(float(max_r - 2), float(queen_can[1]) + 1.5)))
                    queen_w = canonical_to_world_cell(queen_can[0], queen_can[1], side, wing_swap)
                    siege_w = canonical_to_world_cell(siege_can[0], siege_can[1], side, wing_swap)
                    cid = spec_to_candidate_id(side, wing_swap, d_shift, q_shift)
                    candidates.append({
                        "candidate_id": cid,
                        "side": side,
                        "wing_swap": wing_swap,
                        "dragon_shift": d_shift,
                        "dragon_shift_name": SHIFT_NAMES[d_shift],
                        "queen_shift": q_shift,
                        "queen_shift_name": SHIFT_NAMES[q_shift],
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
# 40-Channel Full-Building Egocentric Tensor + 21-Dim Physics & Pathing Summary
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
    """Encode full-building layout + candidate plan + 4-step funnel chains into (40, 44, 44) + (21,)."""
    side = str(plan["side"])
    wing_swap = infer_wing_swap_from_plan(plan)
    dragon_shift = infer_dragon_shift_from_plan(plan)
    queen_shift = infer_queen_shift_from_plan(plan)

    spatial = np.zeros((OPENING_NUM_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=np.float32)

    can_deploy = world_to_canonical_grid((np.asarray(deployable_mask) >= 0.5).astype(np.float32), side, wing_swap)
    spatial[_CH_IDX["deployable_mask"]] = can_deploy
    spatial[_CH_IDX["coord_c"]] = _COORD_C
    spatial[_CH_IDX["coord_r"]] = _COORD_R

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

    th_can = (GRID_SIZE * 0.5, GRID_SIZE * 0.5)
    all_bld_pts_can: list[tuple[float, float]] = []
    monolith_pts: list[tuple[float, float, float]] = []
    spiky_pts: list[tuple[float, float, float]] = []
    ad_pts: list[tuple[float, float, float]] = []
    xbow_air_pts: list[tuple[float, float, float]] = []
    guardian_pts: list[tuple[float, float]] = []
    fs_cones: list[tuple[float, float, float, float, float, float]] = []
    high_hp_pts: list[tuple[float, float]] = []

    for b in buildings:
        bc, br = world_to_canonical_tile(b.tile[0], b.tile[1], side, wing_swap)
        if b.is_hero:
            _stamp_gaussian(spatial[_CH_IDX["defending_heroes"]], bc, br, sigma=1.1, amp=1.0)
            continue

        all_bld_pts_can.append((bc, br))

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

    spatial[_CH_IDX["monolith_range"]] = np.clip(spatial[_CH_IDX["monolith_range"]], 0.0, 1.0)
    spatial[_CH_IDX["spiky_tower_range"]] = np.clip(spatial[_CH_IDX["spiky_tower_range"]], 0.0, 1.0)
    spatial[_CH_IDX["air_threat_field"]] = np.clip(spatial[_CH_IDX["air_threat_field"]] / 3.0, 0.0, 1.0)
    spatial[_CH_IDX["ground_splash_field"]] = np.clip(spatial[_CH_IDX["ground_splash_field"]] / 3.0, 0.0, 1.0)
    spatial[_CH_IDX["firespitter_cone"]] = np.clip(spatial[_CH_IDX["firespitter_cone"]], 0.0, 1.0)
    spatial[_CH_IDX["guardian_threat_field"]] = np.clip(spatial[_CH_IDX["guardian_threat_field"]], 0.0, 1.0)

    # Simulate exact 4-step nearest-neighbor funnel paths for Dragon Duke & Queen+Siege!
    dragon_path = simulate_funnel_chain((dc, dr), all_bld_pts_can, steps=4)
    queen_path = simulate_funnel_chain((qc, qr), all_bld_pts_can, steps=4)
    d_inward_drift, d_min_cgap = _path_inward_metrics(dragon_path, cc, "left")
    q_inward_drift, q_min_cgap = _path_inward_metrics(queen_path, cc, "right")

    # Paint drop spots AND exact 4-step targeting chains (with decaying amplitude along steps 1..4)
    _stamp_gaussian(spatial[_CH_IDX["cand_dragon_path"]], dc, dr, sigma=1.5, amp=1.0)
    for k in range(len(dragon_path) - 1):
        amp_k = max(0.35, 0.85 - 0.14 * k)
        _stamp_segment(spatial[_CH_IDX["cand_dragon_path"]], dragon_path[k], dragon_path[k + 1], sigma=1.35, amp=amp_k)

    _stamp_gaussian(spatial[_CH_IDX["cand_queen_path"]], qc, qr, sigma=1.5, amp=1.0)
    _stamp_gaussian(spatial[_CH_IDX["cand_queen_path"]], sc, sr, sigma=1.25, amp=0.70)
    for k in range(len(queen_path) - 1):
        amp_k = max(0.35, 0.85 - 0.14 * k)
        _stamp_segment(spatial[_CH_IDX["cand_queen_path"]], queen_path[k], queen_path[k + 1], sigma=1.35, amp=amp_k)

    for mc, mr in ml_can:
        _stamp_gaussian(spatial[_CH_IDX["cand_main_corridor"]], mc, mr, sigma=1.4, amp=1.0)
    _stamp_segment(spatial[_CH_IDX["cand_main_corridor"]], (cc, cr), th_can, sigma=2.2, amp=0.55)

    # Evaluate Dragon & Queen exposure along their REAL simulated 4-step paths (not just a single heuristic probe!)
    d_eval_pts = dragon_path[1:4] if len(dragon_path) > 1 else [(dc, dr)]
    q_eval_pts = queen_path[1:4] if len(queen_path) > 1 else [(qc, qr)]

    def _min_dist_path(def_pts, path_pts, default=30.0):
        if not def_pts:
            return default
        return min(math.hypot(dx - px, dy - py) for dx, dy, *_ in def_pts for px, py in path_pts)

    def _in_range_path_count(pts_r, path_pts, pad=0.0):
        return sum(
            1 for x, y, r in pts_r
            if any(math.hypot(x - px, y - py) <= r + pad for px, py in path_pts)
        )

    d_mono = _min_dist_path(monolith_pts, d_eval_pts)
    d_spiky = _min_dist_path(spiky_pts, d_eval_pts)
    d_guard = _min_dist_path(guardian_pts, d_eval_pts)
    q_mono = _min_dist_path(monolith_pts, q_eval_pts)
    q_guard = _min_dist_path(guardian_pts, q_eval_pts)
    dist_th = math.hypot(cc - th_can[0], cr - th_can[1])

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
    for px, py in d_eval_pts:
        for fx, fy, fr, fmin, fang, fhalf in fs_cones:
            dd = math.hypot(px - fx, py - fy)
            if fmin <= dd <= fr:
                aa = abs((math.atan2(py - fy, px - fx) - fang + math.pi) % (2.0 * math.pi) - math.pi)
                if aa <= fhalf:
                    dragon_in_fs = 1.0

    # CRITICAL: saturate Monolith & Spiky safe distances at 16.0 tiles (beyond 16t = safely out of range;
    # prevents chasing 30t Monolith distance at the expense of attacking 34t away from the Town Hall!)
    scalars = np.array([
        min(d_mono / 16.0, 1.0),                                      # 0: Dragon path -> Monolith (saturated @ 16t!)
        float(_in_range_path_count(monolith_pts, d_eval_pts, 1.0) > 0), # 1: Dragon path enters Monolith range
        min(d_spiky / 16.0, 1.0),                                     # 2: Dragon path -> Spiky (saturated @ 16t!)
        min(_in_range_path_count(spiky_pts, d_eval_pts, 1.0) / 2.0, 1.0), # 3: Spiky Towers covering Dragon path
        min(_in_range_path_count(ad_pts, d_eval_pts, 1.5) / 3.0, 1.0),# 4: Air Defenses covering Dragon path
        min(_in_range_path_count(xbow_air_pts, d_eval_pts, 1.0) / 3.0, 1.0), # 5: Air X-Bows covering Dragon path
        dragon_in_fs,                                                 # 6: Dragon path enters Firespitter cone
        min(d_guard / 18.0, 1.0),                                     # 7: Dragon path -> Guardian dist
        min(q_mono / 16.0, 1.0),                                      # 8: Queen path -> Monolith dist
        min(q_guard / 18.0, 1.0),                                     # 9: Queen path -> Guardian dist
        min(dist_th / 38.0, 1.0),                                     # 10: Main center -> Town Hall dist
        min(fs_corridor, 1.0),                                        # 11: Main corridor Firespitter exposure
        (th_can[0] - 22.0) / 22.0,                                    # 12: Canonical TH lateral offset
        (th_can[1] - 22.0) / 22.0,                                    # 13: Canonical TH depth
        min(sum(1 for x, y in high_hp_pts if any(math.hypot(x - px, y - py) <= 6.5 for px, py in d_eval_pts)) / 4.0, 1.0), # 14: High-HP storages on Dragon path
        float(dragon_shift),                                          # 15: Dragon shift (-1, 0, +1)
        float(queen_shift),                                           # 16: Queen shift (-1, 0, +1)
        d_inward_drift,                                               # 17: Dragon inward hook toward center (0=clean edge wrap!)
        d_min_cgap,                                                   # 18: Dragon path min gap from center corridor
        q_inward_drift,                                               # 19: Queen inward hook toward center (0=clean edge wrap!)
        q_min_cgap,                                                   # 20: Queen path min gap from center corridor
    ], dtype=np.float32)

    return spatial, scalars


def encode_all_candidates(
    buildings: list[StaticBuilding],
    deployable_mask: np.ndarray,
    th_tile: tuple[float, float] | None = None,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Enumerate and encode all 72 candidates into batched (72, 40, 44, 44) and (72, 21) tensors."""
    cands = enumerate_72_candidates(deployable_mask, th_tile=th_tile, buildings=buildings)
    sp_list, sc_list = [], []
    for cand in cands:
        sp, sc = encode_opening_candidate(buildings, deployable_mask, cand)
        sp_list.append(sp)
        sc_list.append(sc)
    return cands, np.stack(sp_list, axis=0), np.stack(sc_list, axis=0)


# ---------------------------------------------------------------------------
# TH19 Dragon Duke + 2x Ice Block Reflect-Equipment Flank Physics
# ---------------------------------------------------------------------------
# Defending heroes capable of attacking air troops (Dragon Duke):
_AIR_TARGETING_HEROES = frozenset({
    "hero_dd", "hero_mp", "hero_aq", "hero_rc", "hero_gw", "hero_unknown",
})
# Incoming air attack frequency (hits/sec) for Dragon Duke's Reflect/Counter-Attack equipment:
# Fast-firing multi-hit defenses (Air X-Bow 7.8/s, Multi-Inferno 7.8/s, Multi-Archer 5.0/s)
# melt entire compartments via reflect during Ice Block, whereas slow chunk defenses
# (Firecracker Tower 0.3/s, Air Defense 0.5/s, Scattershot 0.3/s) yield minimal reflect value!
_REFLECT_AIR_HITS_PER_SEC = {
    "multi_archer_tower": 5.0,
    "archer_tower": 2.0,
    "hidden_tesla": 1.8,
    "multi_gear_tower": 2.0,
    "firespitter": 2.0,
    "firecracker_tower": 0.3,
    "air_defense": 0.5,
    "scattershot": 0.3,
    "super_wizard_tower": 0.6,
    "wizard_tower": 0.6,
}


# High-threat splash defenses for the Main Army (Miners + Hogs) that deal low threat to Dragon Duke
# and are prime targets for Stage 1 flanks (Dragon Duke & Queen+Siege) to clear early:
_MAIN_ARMY_SPLASH_TARGETS = {
    "bomb_tower": 1.0,
    "super_wizard_tower": 1.1,
    "firecracker_tower": 1.1,
    "scattershot": 0.9,
    "wizard_tower": 0.5,
}


def compute_dragon_flank_physics(
    buildings: list[StaticBuilding],
    cand: dict,
) -> dict[str, float | int]:
    """Evaluate TH19 Stage 1 flank physics:
      1) Dragon Duke survivability vs high-threat anti-Dragon single-target killers
         (Spiky Tower, Monolith, Single Inferno, enemy air-targeting heroes -> DODGE)
      2) Dragon Duke Reflect-Equipment fuel (fast-attack air hit-rate: Air X-Bow, Multi-Inferno, Multi-Archer)
      3) Flank value for the Main Army: clearing AOE splash killers (Bomb Tower, Super Wizard Tower,
         Firecracker Tower, Scattershot) along Dragon Duke's and Queen+Siege's 4-step paths -> HUNT!
    """
    side = cand["side"]
    wing_swap = int(cand["wing_swap"])
    dc, dr = world_to_canonical_tile(cand["dragon_flank"][0] + 0.5, cand["dragon_flank"][1] + 0.5, side, wing_swap)
    qc, qr = world_to_canonical_tile(cand["queen_flank"][0] + 0.5, cand["queen_flank"][1] + 0.5, side, wing_swap)

    pts_all: list[tuple[float, float]] = []
    spiky: list[tuple[float, float, float]] = []
    mono: list[tuple[float, float, float]] = []
    sinf: list[tuple[float, float, float]] = []
    ahero: list[tuple[float, float]] = []
    refl: list[tuple[float, float, float, float]] = []
    fs_cones: list[tuple[float, float, float, float, float, float]] = []
    splash_targets: list[tuple[float, float, float]] = []

    for b in buildings:
        bc, br = world_to_canonical_tile(b.tile[0], b.tile[1], side, wing_swap)
        if b.is_hero:
            if b.name in _AIR_TARGETING_HEROES:
                ahero.append((bc, br))
            continue
        pts_all.append((bc, br))
        rng = b.outer_range if b.outer_range > 0.0 else _DEFAULT_RANGES.get(b.name, 9.0)
        if b.name in _MAIN_ARMY_SPLASH_TARGETS:
            splash_targets.append((bc, br, _MAIN_ARMY_SPLASH_TARGETS[b.name]))
        if b.name == "spiky_tower":
            spiky.append((bc, br, rng))
        elif b.name == "monolith":
            mono.append((bc, br, rng))
        elif b.name == "inferno_tower":
            if b.mode == "multi":
                refl.append((bc, br, rng, 7.8))
            else:
                sinf.append((bc, br, rng))
        elif b.name == "x_bow":
            if b.mode != "ground":
                refl.append((bc, br, rng or 11.5, 7.8))
        elif b.name == "firespitter":
            if b.facing_rad is not None and b.cone_half_angle_rad is not None:
                f_can = world_to_canonical_angle(b.facing_rad, side, wing_swap)
                fs_cones.append((bc, br, rng or 16.0, b.min_range, f_can, b.cone_half_angle_rad))
            else:
                refl.append((bc, br, 12.0, 1.0))
        elif b.name in _REFLECT_AIR_HITS_PER_SEC:
            refl.append((bc, br, rng, _REFLECT_AIR_HITS_PER_SEC[b.name]))

    dpath = simulate_funnel_chain((dc, dr), pts_all, steps=4)
    qpath = simulate_funnel_chain((qc, qr), pts_all, steps=4)
    eval_pts = dpath[1:4] if len(dpath) > 1 else [(dc, dr)]
    q_eval_pts = qpath[1:4] if len(qpath) > 1 else [(qc, qr)]

    in_spiky = sum(1 for x, y, r in spiky if any(math.hypot(x - px, y - py) <= r + 1.0 for px, py in eval_pts))
    in_mono = sum(1 for x, y, r in mono if any(math.hypot(x - px, y - py) <= r + 1.0 for px, py in eval_pts))
    in_sinf = sum(1 for x, y, r in sinf if any(math.hypot(x - px, y - py) <= r + 0.5 for px, py in eval_pts))
    in_ahero = sum(1 for x, y in ahero if any(math.hypot(x - px, y - py) <= 9.5 for px, py in eval_pts))

    # Count main-army splash killers (Bomb Tower, Super Wizard, Firecracker, Scattershot) cleared by flanks!
    flank_splash_val = 0.0
    for sx, sy, sw_val in splash_targets:
        d_reaches = any(math.hypot(sx - px, sy - py) <= 4.8 for px, py in eval_pts)
        q_reaches = any(math.hypot(sx - px, sy - py) <= 5.5 for px, py in q_eval_pts)
        if d_reaches:
            flank_splash_val += sw_val
        elif q_reaches:
            flank_splash_val += 0.85 * sw_val

    step_rates: list[float] = []
    for px, py in eval_pts:
        r_sum = sum(rate for x, y, rng, rate in refl if math.hypot(x - px, y - py) <= rng + 1.0)
        for fx, fy, fr, fmin, fang, fhalf in fs_cones:
            dd = math.hypot(px - fx, py - fy)
            if fmin <= dd <= fr:
                aa = abs((math.atan2(py - fy, px - fx) - fang + math.pi) % (2.0 * math.pi) - math.pi)
                if aa <= fhalf:
                    r_sum += 2.0
        step_rates.append(r_sum)

    refl_hps = float(np.mean(step_rates)) if step_rates else 0.0
    return {
        "d_in_spiky": int(in_spiky),
        "d_in_mono": int(in_mono),
        "d_in_sinf": int(in_sinf),
        "d_in_ahero": int(in_ahero),
        "d_refl_hps": round(refl_hps, 1),
        "flank_splash_val": round(flank_splash_val, 2),
    }
