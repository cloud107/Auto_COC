"""Stage 1 Potential-Field FSM outputting factorized (a_slot, a_grid) actions with legal masking."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from battle_grid_state import GRID_SIZE, NUM_SLOTS
from healing_spell import HEAL_DURATION, HEAL_RADIUS

SLOTS = {
    "miner_squad": 1,
    "hog_squad": 2,
    "ice_golem": 3,
    "archer": 4,
    "druid": 5,
    "siege_barracks": 6,
    "dragon_duke": 7,
    "archer_queen": 8,
    "grand_warden": 9,
    "royal_champion": 10,
    "healing_spell": 11,
    "freeze_spell": 12,
    "totem_spell": 13,
    "ice_block": 14,
    "poison_spell": 15,
    "revive_spell": 16,
    "rage_spell": 17,        # Clan Castle Rage Spell
    "overgrowth_spell": 18,  # Clan Castle Overgrowth Spell
}

SPELL_SLOTS = {11, 12, 13, 14, 15, 16, 17, 18}
HERO_SLOTS = {7, 8, 9, 10}


@dataclass
class FactorizedAction:
    """Factorized action contract: slot in 0..16 (0=No-Op), grid in 44x44."""

    slot: int
    grid: tuple[int, int] | None  # (col, row) in 0..43
    kind: str  # "noop" | "deploy" | "spell" | "hero_ability"
    reason: str
    phase: str
    slot_mask: np.ndarray | None = None   # bool[17]
    grid_mask: np.ndarray | None = None   # bool[44, 44]

    def to_dict(self) -> dict:
        return {
            "slot": self.slot,
            "grid": list(self.grid) if self.grid is not None else None,
            "kind": self.kind,
            "reason": self.reason,
            "phase": self.phase,
        }


def compute_action_masks(
    card_counts: dict[int, int],
    hero_states: list[int],
    deployable_mask: np.ndarray,
    selected_slot: int | None = None,
    *,
    th_channel: np.ndarray | None = None,
    overgrowth_th_exclusion_radius: float = 9.0,
    army_channel: np.ndarray | None = None,
    hero_channel: np.ndarray | None = None,
    army_tile: np.ndarray | tuple[float, float] | None = None,
    army_vel: np.ndarray | tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute legal slot mask (19,) and spatial grid mask (44, 44) for BC/RL compatibility.

    Spatial physical guardrails:
      - Overgrowth (18): while TH is alive (`th_channel.max() > 0.25`), exclude `<= 9.0t` around TH.
      - Buff spells (Heal 11, Rage 17): restrict legal placement to within `<= 6.0t` of visible friendly
        troops/heroes (`Ch4 + 0.5*Ch5 >= 0.25`) or `army_tile` (+1s velocity lead), physically preventing
        empty-core casts 15 tiles ahead of the army (NO d_edge penalty, NO hardcoded Heal cooldown!).
      - Disruption spells (Freeze 12, Totem 13, Poison 15): restrict to engagement range `<= 11.0t` of
        visible friendly troops/heroes or `army_tile`.
    """
    slot_mask = np.zeros(NUM_SLOTS + 1, dtype=bool)
    slot_mask[0] = True  # No-Op is always legal
    hero_slot_order = (7, 8, 9, 10)
    for slot in range(1, NUM_SLOTS + 1):
        if slot in hero_slot_order:
            h_idx = hero_slot_order.index(slot)
            # Legal to deploy (state==0) or trigger ability (state==1)
            slot_mask[slot] = hero_states[h_idx] in (0, 1)
        else:
            slot_mask[slot] = card_counts.get(slot, 0) > 0

    if selected_slot is None or selected_slot == 0 or selected_slot in SPELL_SLOTS:
        grid_mask = np.ones((GRID_SIZE, GRID_SIZE), dtype=bool)
        if (
            selected_slot == SLOTS["overgrowth_spell"]
            and th_channel is not None
            and float(th_channel.max()) > 0.25
        ):
            # Locate live Town Hall center from spatial[0] Gaussian peak
            r_th, c_th = np.unravel_index(int(np.argmax(th_channel)), th_channel.shape)
            th_c, th_r = float(c_th) + 0.5, float(r_th) + 0.5
            yy, xx = np.mgrid[:GRID_SIZE, :GRID_SIZE]
            dist_sq = (xx.astype(np.float32) + 0.5 - th_c) ** 2 + (yy.astype(np.float32) + 0.5 - th_r) ** 2
            grid_mask[dist_sq <= (overgrowth_th_exclusion_radius ** 2)] = False
        elif selected_slot in (
            SLOTS["healing_spell"],
            SLOTS["rage_spell"],
            SLOTS["freeze_spell"],
            SLOTS["totem_spell"],
            SLOTS["poison_spell"],
        ):
            is_buff = selected_slot in (SLOTS["healing_spell"], SLOTS["rage_spell"])
            # For Buff spells (Heal/Rage, radius=5.0t): NEVER double-dilate the already-5t-wide Ch4 Gaussian
            # tail (>=0.25 + 6t = 11t off-army!) and NEVER let Ch5 solo Queen/Dragon flank steal main-army Heal!
            # Anchor strictly to live main `army_tile` (+ velocity lead) & high-density Ch4 peaks within 7.5t
            # of main army, dilated by rad=4.5t so EVERY Heal/Rage circle physically covers the main army!
            rad = 4.5 if is_buff else 10.5
            rad_i = int(round(rad))
            friendly_seed = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
            has_info = False
            has_army_anchor = (army_tile is not None and len(army_tile) >= 2)
            if has_army_anchor:
                has_info = True
                ac = float(army_tile[0])
                ar = float(army_tile[1])
                c0 = int(np.clip(round(ac - 0.5), 0, GRID_SIZE - 1))
                r0 = int(np.clip(round(ar - 0.5), 0, GRID_SIZE - 1))
                friendly_seed[r0, c0] = 1
                if army_vel is not None and len(army_vel) >= 2:
                    vx = float(np.clip(army_vel[0], -2.2, 2.2))
                    vy = float(np.clip(army_vel[1], -2.2, 2.2))
                    c1 = int(np.clip(round(ac + 0.85 * vx - 0.5), 0, GRID_SIZE - 1))
                    r1 = int(np.clip(round(ar + 0.85 * vy - 0.5), 0, GRID_SIZE - 1))
                    friendly_seed[r1, c1] = 1
            if army_channel is not None:
                ac_arr = army_channel.astype(np.float32)
                if is_buff:
                    # Only include genuine high-density main-army peaks (NOT 5t Gaussian tails or far flank Pekkas!)
                    peak_mask = ac_arr >= 0.72
                    if has_army_anchor and peak_mask.any():
                        yy_p, xx_p = np.mgrid[:GRID_SIZE, :GRID_SIZE]
                        near_main = ((xx_p.astype(np.float32) + 0.5 - float(army_tile[0])) ** 2 +
                                     (yy_p.astype(np.float32) + 0.5 - float(army_tile[1])) ** 2) <= (7.5 ** 2)
                        peak_mask &= near_main
                    friendly_seed[peak_mask] = 1
                else:
                    friendly_seed[ac_arr >= 0.60] = 1
                has_info = True
            elif (not has_army_anchor) and (not is_buff) and hero_channel is not None:
                friendly_seed[hero_channel.astype(np.float32) >= 0.55] = 1
                has_info = True
            if has_info and friendly_seed.any():
                ky, kx = np.mgrid[-rad_i:rad_i + 1, -rad_i:rad_i + 1]
                kernel = ((kx * kx + ky * ky) <= (rad * rad)).astype(np.uint8)
                import cv2
                troop_env = cv2.dilate(friendly_seed, kernel) > 0
                if troop_env.any():
                    grid_mask &= troop_env
    else:
        grid_mask = deployable_mask >= 0.5
    return slot_mask, grid_mask


def score_entry_sides(spatial: np.ndarray, buildings: list | None = None) -> dict:
    """Evaluate all 4 outer edges using potential-field cost (TH proximity, Firespitter cones, Monolith safety)."""
    th_ch = spatial[0]
    core_ch = spatial[1]
    deploy_ch = spatial[7]
    if th_ch.max() <= 0:
        th_pos = np.array([GRID_SIZE / 2.0, GRID_SIZE / 2.0])
    else:
        r, c = np.unravel_index(int(np.argmax(th_ch)), th_ch.shape)
        th_pos = np.array([float(c) + 0.5, float(r) + 0.5])

    deploy_rows, deploy_cols = np.where(deploy_ch >= 0.5)
    if len(deploy_rows) == 0:
        raise ValueError("No legal deployable cells in Ch 7")

    min_c, max_c = int(deploy_cols.min()), int(deploy_cols.max())
    min_r, max_r = int(deploy_rows.min()), int(deploy_rows.max())
    candidates = []
    # Define 4 sides by proximity to outer deployable bounds
    side_specs = (
        ("north", [(int(c), int(r)) for r, c in zip(deploy_rows, deploy_cols) if r <= min_r + 2], 0),
        ("south", [(int(c), int(r)) for r, c in zip(deploy_rows, deploy_cols) if r >= max_r - 2], 0),
        ("west",  [(int(c), int(r)) for r, c in zip(deploy_rows, deploy_cols) if c <= min_c + 2], 1),
        ("east",  [(int(c), int(r)) for r, c in zip(deploy_rows, deploy_cols) if c >= max_c - 2], 1),
    )

    side_map = {name: cells for name, cells, _ in side_specs}
    # Adjacent perpendicular edge on the OPPOSITE side from queen_flank (flanks[1] is +axis, flanks[0] is -axis),
    # placed ~11 tiles down the adjacent edge (e.g. 11 o'clock for north entry) so Dragon Duke clears
    # along the flank AWAY from the main push instead of merging into the main army.
    wrap_specs = {
        "east":  ("north", 0, max_c - 10),  # flanks[0] is north (-row), flanks[1] is south (+row)
        "west":  ("north", 0, min_c + 3),   # 12 o'clock corner so Dragon clears north side cleanly before west push!
        "north": ("west",  1, min_r + 12),  # 11 o'clock on west edge -> clears downward away from north main wave!
        "south": ("west",  1, max_r - 12),  # flanks[0] is west  (-col), flanks[1] is east  (+col)
    }

    monoliths = [b for b in (buildings or []) if b.alive and b.name == "monolith"]
    guardians = [b for b in (buildings or []) if b.alive and b.name.startswith("guardian_")]
    firespitters = [
        b for b in (buildings or [])
        if b.alive and b.name == "firespitter" and b.facing_rad is not None
    ]

    for side_name, cells, axis in side_specs:
        by_axis = sorted(cells, key=lambda cell: cell[axis])
        if len(by_axis) < 12 or by_axis[-1][axis] - by_axis[0][axis] < 15:
            continue
        center_idx = min(
            range(5, len(by_axis) - 5),
            key=lambda i: math.hypot(by_axis[i][0] + 0.5 - th_pos[0], by_axis[i][1] + 0.5 - th_pos[1]),
        )
        center = by_axis[center_idx]
        flanks = [
            min(by_axis, key=lambda cell: abs(cell[axis] - (center[axis] + off)))
            for off in (-7, 17)  # push queen_flank far out to the opposite corner
        ]
        siege_cell = min(by_axis, key=lambda cell: abs(cell[axis] - (center[axis] + 10)))
        if min(abs(cell[axis] - center[axis]) for cell in flanks) < 5:
            continue
        # Wrap Dragon flank past its corner onto the adjacent perpendicular edge when available
        dragon_cell = flanks[0]
        queen_cell = flanks[1]
        adj_name, adj_axis, adj_target = wrap_specs[side_name]
        adj_cells = side_map.get(adj_name, [])
        if adj_cells:
            dragon_cell = min(adj_cells, key=lambda cell: abs(cell[adj_axis] - adj_target))

        # Monolith safety for Dragon Duke: Monolith deals % max-HP single-target damage that melts Dragon Duke.
        # If an exterior/offset Monolith sits near dragon_cell, swap Dragon <-> Queen flanks so 2x Ice Golem + Queen
        # tank the Monolith side and Dragon funnels the Monolith-free corner!
        monolith_penalty = 0.0
        if monoliths:
            d_dragon_mono = min(math.hypot(dragon_cell[0] - m.tile[0], dragon_cell[1] - m.tile[1]) for m in monoliths)
            d_queen_mono = min(math.hypot(queen_cell[0] - m.tile[0], queen_cell[1] - m.tile[1]) for m in monoliths)
            if d_dragon_mono <= 13.5 and d_queen_mono > d_dragon_mono + 2.5:
                dragon_cell, queen_cell = queen_cell, dragon_cell
                d_dragon_mono = d_queen_mono
            if d_dragon_mono <= 12.5:
                monolith_penalty = 8.0 * (1.0 - d_dragon_mono / 12.5) + 3.0

        # Guardian flank safety: if the Guardian is offset/exterior, NEVER send solo Dragon Duke or Queen
        # to funnel into the Guardian's corner (they can't tank the Guardian alone).
        guardian_flank_penalty = 0.0
        if guardians:
            d_dragon_g = min(math.hypot(dragon_cell[0] - g.tile[0], dragon_cell[1] - g.tile[1]) for g in guardians)
            d_queen_g = min(math.hypot(queen_cell[0] - g.tile[0], queen_cell[1] - g.tile[1]) for g in guardians)
            min_flank_g = min(d_dragon_g, d_queen_g)
            if min_flank_g <= 22.0:
                guardian_flank_penalty = 12.0 * (1.0 - min_flank_g / 22.0) + 4.0

        main_line = [
            min(by_axis, key=lambda cell: abs(cell[axis] - (center[axis] + off)))
            for off in (-2, -1, 1, 2)
        ]
        # Sample core defense potential & head-on Firespitter cone exposure along center -> Town Hall
        dist_th = math.hypot(center[0] + 0.5 - th_pos[0], center[1] + 0.5 - th_pos[1])
        corridor_threat = 0.0
        firespitter_headon = 0.0
        for alpha in np.linspace(0.0, 1.0, 12):
            sx = center[0] + alpha * (th_pos[0] - center[0])
            sy = center[1] + alpha * (th_pos[1] - center[1])
            gx = int(np.clip(round(sx), 0, GRID_SIZE - 1))
            gy = int(np.clip(round(sy), 0, GRID_SIZE - 1))
            corridor_threat += float(core_ch[gy, gx])
            for fs in firespitters:
                if fs.covers_tile((sx, sy)):
                    firespitter_headon += 0.70

        # Lower score is better: closer to TH, flanking behind Firespitter cones, and keeping flanks away from Monolith/Guardian
        score = dist_th + 0.35 * corridor_threat + firespitter_headon + monolith_penalty + guardian_flank_penalty
        candidates.append({
            "side": side_name,
            "score": round(score, 2),
            "dist_th": round(dist_th, 2),
            "corridor_threat": round(corridor_threat, 2),
            "firespitter_headon": round(firespitter_headon, 2),
            "monolith_penalty": round(monolith_penalty, 2),
            "guardian_flank_penalty": round(guardian_flank_penalty, 2),
            "dragon_flank": dragon_cell,
            "queen_flank": queen_cell,
            "siege_flank": siege_cell,
            "center": center,
            "main_line": main_line,
        })
    if not candidates:
        raise ValueError("No outer side offers two flanks and a main entry corridor")
    return min(candidates, key=lambda item: item["score"])


HEAVY_OUTER_BUILDINGS = {
    "gold_storage",
    "elixir_storage",
    "dark_elixir_storage",
    "pet_house",
    "blacksmith",
    "workshop",
    "clan_castle",
    "hero_hall",
    "town_hall",
    "x_bow",
    "inferno_tower",
    "scattershot",
    "monolith",
    "firespitter",
    "multi_archer_tower",
    "ricochet_cannon",
    "multi_gear_tower_variant",
}


def retarget_main_line_to_outer_buildings(
    plan: dict,
    deployable_mask: np.ndarray,
    buildings: list | None = None,
    non_defense_buildings: list | None = None,
    *,
    dragon_tile: np.ndarray | tuple[float, float] | None = None,
    dragon_trail: list | None = None,
    queen_tile: np.ndarray | tuple[float, float] | None = None,
    dragon_alive: bool = False,
    dragon_frozen: bool = False,
    queen_alive: bool = False,
) -> dict:
    """Dynamically align main-wave deployment onto remaining alive outer buildings along the entry side.

    Analyzes the FULL entry edge (not just the clipped corridor) via connected-chain pathing physics
    (adjacent outer buildings within <= 6.5 tiles pull Miners/Hogs sideways) to:
      1. Report exact funnel readiness (`funnel_clean`, `full_chain_span`, `left_leak_cnt`,
         `right_leak_cnt`, `dragon_can_help`, `queen_can_help`) for Stage 1's dynamic launch gate.
      2. Select one of 3 synchronized main-wave launch modes so all remaining outer buildings fall
         together and the entire army enters the core as ONE pack under Grand Warden's aura:
           - `clean_sync`: bilateral clean funnel gaps; spread 4 Miners evenly across outer mouth +
             HP-weighted headstart before Druids/Hogs/RC.
           - `asym_shoulder_cut`: one flank still leaks connected outer buildings; pre-cut leaking
             shoulder with 1–2 Archers + 1 (or 2) shoulder Miner(s) ~2.1s early, then drop remaining
             3 (or 2) Miners + Warden + core pack synchronously.
           - `bilateral_pinch`: both sides leak OR wide connected rim (>= 11.5t); pre-cut both
             shoulders with up to 2 Archers + 2 shoulder Miners ~2.2s early, then drop 2 inner
             Miners + Warden + core pack tightly in center.
    """
    side = plan["side"]
    deploy_rows, deploy_cols = np.where(deployable_mask >= 0.5)
    if len(deploy_rows) == 0:
        return {
            "main_line": list(plan["main_line"]),
            "center": tuple(plan["center"]),
            "retargeted": False,
            "outer_targets": [],
            "funnel_clean": True,
            "launch_mode": "fallback",
            "full_chain_span": 0.0,
            "left_leak_cnt": 0,
            "right_leak_cnt": 0,
            "dragon_can_help": False,
            "queen_can_help": False,
            "total_edge_rim_cnt": 0,
        }

    min_c, max_c = int(deploy_cols.min()), int(deploy_cols.max())
    min_r, max_r = int(deploy_rows.min()), int(deploy_rows.max())
    if side == "north":
        side_cells = sorted([(int(c), int(r)) for r, c in zip(deploy_rows, deploy_cols) if r <= min_r + 2], key=lambda x: x[0])
        axis, edge_coord, inward_sign = 0, float(min_r), 1.0
    elif side == "south":
        side_cells = sorted([(int(c), int(r)) for r, c in zip(deploy_rows, deploy_cols) if r >= max_r - 2], key=lambda x: x[0])
        axis, edge_coord, inward_sign = 0, float(max_r), -1.0
    elif side == "west":
        side_cells = sorted([(int(c), int(r)) for r, c in zip(deploy_rows, deploy_cols) if c <= min_c + 2], key=lambda x: x[1])
        axis, edge_coord, inward_sign = 1, float(min_c), 1.0
    else:  # east
        side_cells = sorted([(int(c), int(r)) for r, c in zip(deploy_rows, deploy_cols) if c >= max_c - 2], key=lambda x: x[1])
        axis, edge_coord, inward_sign = 1, float(max_c), -1.0

    if len(side_cells) < 4:
        return {
            "main_line": list(plan["main_line"]),
            "center": tuple(plan["center"]),
            "retargeted": False,
            "outer_targets": [],
            "funnel_clean": True,
            "launch_mode": "fallback",
            "full_chain_span": 0.0,
            "left_leak_cnt": 0,
            "right_leak_cnt": 0,
            "dragon_can_help": False,
            "queen_can_help": False,
            "total_edge_rim_cnt": 0,
        }

    map_min = 0.0
    map_max = float(GRID_SIZE - 1)
    map_mid = 0.5 * map_max
    edge_min = float(side_cells[0][axis])
    edge_max = float(side_cells[-1][axis])
    center_ax = float(plan["center"][axis])

    # Start across the FULL deployable entry edge (do NOT clamp to center_ax +/- 14 when orig_center is offset to one corner!)
    lo_ax = max(edge_min, map_min + 2.0)
    hi_ax = min(edge_max, map_max - 2.0)

    # Stay clear of funnel corners on BOTH the same entry edge AND perpendicular wrapped adjacent edges.
    # Measure corner exclusions from TRUE map corners [0, 43] (not HUD-clipped side_cells edge_max, which stops ~32 near 6 o'clock!).
    flank_corners: dict[str, str] = {}
    for fk in ("dragon_flank", "queen_flank"):
        fcell = plan.get(fk)
        if fcell is None:
            continue
        is_dragon = fk == "dragon_flank"
        fax = float(fcell[axis])
        f_perp = float(fcell[1 - axis])
        if abs(f_perp - edge_coord) <= 3.0:
            if fax > map_mid or (abs(fax - map_mid) < 1.0 and fax > center_ax):
                hi_ax = min(hi_ax, fax - 4.0)
                flank_corners[fk] = "max"
            else:
                lo_ax = max(lo_ax, fax + 4.0)
                flank_corners[fk] = "min"
        else:
            excl = 12.0 if is_dragon else 10.5
            if fax <= map_min + 5.5:
                lo_ax = max(lo_ax, map_min + excl)
                flank_corners[fk] = "min"
            elif fax >= map_max - 5.5:
                hi_ax = min(hi_ax, map_max - excl)
                flank_corners[fk] = "max"

    # Incorporate live Dragon Duke swept trail & current position (near the entry side, depth <= 16t)
    # so main wave NEVER drops onto the corner Dragon already cleared!
    d_pts: list[tuple[float, float]] = []
    for pt in (dragon_trail or ()):
        if pt is not None and len(pt) >= 2:
            d_pts.append((float(pt[0]), float(pt[1])))
    if dragon_tile is not None and len(dragon_tile) >= 2:
        d_pts.append((float(dragon_tile[0]), float(dragon_tile[1])))
    d_near_rim_ax = [
        pt[axis] for pt in d_pts
        if 0.0 <= (pt[1 - axis] - edge_coord) * inward_sign <= 16.0
    ]
    d_corner = flank_corners.get("dragon_flank")
    q_corner = flank_corners.get("queen_flank")
    if d_near_rim_ax and d_corner == "min":
        d_max_ax = max(d_near_rim_ax)
        lo_ax = max(lo_ax, min(d_max_ax + 7.5, map_mid - 2.0))
    elif d_near_rim_ax and d_corner == "max":
        d_min_ax = min(d_near_rim_ax)
        hi_ax = min(hi_ax, max(d_min_ax - 7.5, map_mid + 2.0))

    if queen_tile is not None and len(queen_tile) >= 2:
        q_depth = (float(queen_tile[1 - axis]) - edge_coord) * inward_sign
        q_ax = float(queen_tile[axis])
        if 0.0 <= q_depth <= 14.0:
            if q_corner == "min":
                lo_ax = max(lo_ax, min(q_ax + 6.0, map_mid - 2.0))
            elif q_corner == "max":
                hi_ax = min(hi_ax, max(q_ax - 6.0, map_mid + 2.0))

    if hi_ax < lo_ax + 6.0:
        mid_fb = float(np.clip(0.5 * (lo_ax + hi_ax), max(edge_min + 4.0, 10.0), min(edge_max - 4.0, map_max - 10.0)))
        lo_ax, hi_ax = mid_fb - 5.0, mid_fb + 5.0

    # Gather ALL still-alive outer-rim buildings along the entire entry edge (for full-edge connected-chain
    # funnel analysis!) AND the filtered uncleared-corridor candidates inside [lo_ax, hi_ax].
    all_edge_candidates = []
    candidates = []
    d_live_xy = (
        (float(dragon_tile[0]), float(dragon_tile[1]))
        if (dragon_alive and dragon_tile is not None and len(dragon_tile) >= 2)
        else None
    )
    # Only treat Dragon as actively burning nearby rim buildings when he is NOT frozen in an Ice Block!
    d_burning_xy = d_live_xy if (d_live_xy is not None and not dragon_frozen) else None

    for b in (*(non_defense_buildings or ()), *(buildings or ())):
        if not getattr(b, "alive", True):
            continue
        bname = getattr(b, "name", "")
        if bname == "hidden_tesla" or bname.startswith("guardian_"):
            continue
        pos_ax = float(b.tile[axis])
        depth = (float(b.tile[1 - axis]) - edge_coord) * inward_sign
        if not (1.0 <= depth <= 11.0):
            continue
        all_edge_candidates.append((depth, pos_ax, b))
        if not (lo_ax <= pos_ax <= hi_ax):
            continue
        if d_burning_xy is not None and math.hypot(float(b.tile[0]) - d_burning_xy[0], float(b.tile[1]) - d_burning_xy[1]) <= 6.0:
            continue
        candidates.append((depth, pos_ax, b))

    def _cell_at(ax_target: float, *, clamp_corridor: bool = True) -> tuple[int, int]:
        if clamp_corridor:
            clamped = float(np.clip(ax_target, lo_ax, hi_ax))
        else:
            clamped = float(np.clip(ax_target, max(edge_min, map_min + 1.0), min(edge_max, map_max - 1.0)))
        return min(side_cells, key=lambda cell: abs(cell[axis] - clamped))

    def _dedup_cells(cells_in: list[tuple[int, int]], min_gap: int = 1) -> list[tuple[int, int]]:
        """Prevent multiple Miner taps from collapsing onto a single tile when distinct rim cells exist."""
        if len(cells_in) <= 1 or len(side_cells) < len(cells_in):
            return cells_in
        out_cells: list[tuple[int, int]] = []
        used: set[tuple[int, int]] = set()
        for c0 in cells_in:
            if c0 not in used:
                out_cells.append(c0)
                used.add(c0)
                continue
            avail = [sc for sc in side_cells if sc not in used and all(abs(sc[axis] - u[axis]) >= min_gap for u in used)]
            if not avail:
                avail = [sc for sc in side_cells if sc not in used]
            if avail:
                best_alt = min(avail, key=lambda sc: abs(sc[axis] - c0[axis]))
                out_cells.append(best_alt)
                used.add(best_alt)
            else:
                out_cells.append(c0)
        return out_cells

    if not candidates:
        corridor_mid = 0.5 * (lo_ax + hi_ax)
        fb_line = _dedup_cells([_cell_at(corridor_mid + off) for off in (-3.0, -1.0, 1.0, 3.0)])
        return {
            "main_line": fb_line,
            "core_line": [_cell_at(corridor_mid - 1.5), _cell_at(corridor_mid + 1.5)],
            "center": _cell_at(corridor_mid),
            "retargeted": True,
            "corridor_bounds": [round(lo_ax, 1), round(hi_ax, 1)],
            "raw_rim_span": 0.0,
            "rim_span": 6.0,
            "full_chain_span": 0.0,
            "left_leak_cnt": 0,
            "right_leak_cnt": 0,
            "left_gap_t": 15.0,
            "right_gap_t": 15.0,
            "funnel_clean": True,
            "dragon_can_help": False,
            "queen_can_help": False,
            "total_edge_rim_cnt": len(all_edge_candidates),
            "launch_mode": "clean_sync",
            "pinch_mode": False,
            "shoulder_line": [],
            "inner_miner_line": [],
            "pinch_archers": [],
            "pinch_pause_s": 0.0,
            "miner_headstart_s": 1.0,
            "outer_targets": [],
        }

    min_depth = min(item[0] for item in candidates)
    # Outermost surviving layer inside corridor (min_depth .. min_depth + 4.5t; fallback if min_depth > 9.0t)
    rim = [item for item in candidates if item[0] <= min(min_depth + 4.5, 9.0)]
    if not rim:
        rim = [item for item in candidates if item[0] <= min_depth + 4.5]
    rim.sort(key=lambda item: item[1])
    # True OUTER RING across the entire entry edge (depth <= min_depth + 3.8, capped at 7.5t) so
    # second-row behind-wall defenses at depth 8..10.5t NEVER falsely bridge an already-cleared outer gap!
    outer_depth_cap = min(min_depth + 3.8, 7.5)
    all_edge_rim = sorted(
        [item for item in all_edge_candidates if item[0] <= outer_depth_cap],
        key=lambda item: item[1],
    )
    all_edge_rim_axes = [item[1] for item in all_edge_rim]

    non_def_rim = [item for item in rim if getattr(item[2], "is_non_defense", False)]
    anchor_rim = non_def_rim if len(non_def_rim) >= 2 else rim
    ax_vals = [item[1] for item in anchor_rim]
    all_rim_axes = [item[1] for item in rim]
    med_ax = float(np.median(ax_vals))
    raw_rim_span = max(0.0, max(all_rim_axes) - min(all_rim_axes))

    # Town Hall corridor alignment anchor (stay centered on uncleared corridor when TH is far off-axis)
    th_ax = None
    for b in (buildings or ()):
        if getattr(b, "name", "") == "town_hall" and getattr(b, "alive", True):
            th_ax = float(b.tile[axis])
            break
    corridor_mid = 0.5 * (lo_ax + hi_ax)
    if th_ax is not None:
        if (lo_ax + 3.0) <= th_ax <= (hi_ax - 3.0):
            anchor_ax = 0.55 * th_ax + 0.45 * corridor_mid
        else:
            anchor_ax = 0.75 * corridor_mid + 0.25 * float(np.clip(th_ax, lo_ax + 4.5, hi_ax - 4.5))
    else:
        anchor_ax = corridor_mid

    # 1. Pick optimal tight entry center `best_c` inside [lo_ax, hi_ax] using unclipped outer-ring rim
    win_half = 4.5  # 9.0-tile mouth = 100% inside Grand Warden's aura
    if raw_rim_span <= 10.0:
        best_c = float(np.clip(med_ax, lo_ax + 2.0, hi_ax - 2.0))
    else:
        search_lo = max(lo_ax + win_half, min(all_rim_axes) + 2.0)
        search_hi = min(hi_ax - win_half, max(all_rim_axes) - 2.0)
        if search_hi < search_lo:
            cand_centers = [float(np.clip(anchor_ax, lo_ax + win_half, hi_ax - win_half))]
        else:
            n_steps = max(3, int(round(search_hi - search_lo)) + 1)
            cand_centers = [float(v) for v in np.linspace(search_lo, search_hi, n_steps)]
        best_c = anchor_ax
        best_score = -1e9
        for wc in cand_centers:
            inside_cnt = sum(1 for v in all_rim_axes if (wc - win_half) <= v <= (wc + win_half))
            left_out = sum(1 for v in all_edge_rim_axes if (wc - 10.5) <= v < (wc - win_half))
            right_out = sum(1 for v in all_edge_rim_axes if (wc + win_half) < v <= (wc + 10.5))
            outside_near = left_out + right_out
            left_overhang = max(0.0, (map_min + 2.0) - (wc - 10.5))
            right_overhang = max(0.0, (wc + 10.5) - (map_max - 2.0))
            edge_pen = 0.18 * (left_overhang + right_overhang)
            anchor_pen = 0.10 * abs(wc - anchor_ax)
            score_w = -0.42 * outside_near - edge_pen - anchor_pen + 0.18 * min(inside_cnt, 3)
            if score_w > best_score:
                best_score = score_w
                best_c = wc

    # 2. Connected-Chain Funnel Physics across the TRUE OUTER RING (`CHAIN_GAP_T = 5.8` tiles):
    #    Outer-ring buildings NOT currently being burned right under a non-frozen Dragon form sideways-pull
    #    chains whenever consecutive outer-ring buildings are <= 5.8 tiles apart along the entry edge.
    CHAIN_GAP_T = 5.8
    chain_pool = [
        item for item in all_edge_rim
        if not (
            d_burning_xy is not None
            and math.hypot(float(item[2].tile[0]) - d_burning_xy[0], float(item[2].tile[1]) - d_burning_xy[1]) <= 5.5
        )
    ]
    chain_pool.sort(key=lambda item: item[1])
    seed_idxs = [i for i, item in enumerate(chain_pool) if (best_c - win_half - 0.5) <= item[1] <= (best_c + win_half + 0.5)]
    if not seed_idxs and chain_pool:
        nearest_i = min(range(len(chain_pool)), key=lambda i: abs(chain_pool[i][1] - best_c))
        if abs(chain_pool[nearest_i][1] - best_c) <= CHAIN_GAP_T:
            seed_idxs = [nearest_i]

    chain_items: list = []
    if seed_idxs:
        lo_i, hi_i = min(seed_idxs), max(seed_idxs)
        while lo_i > 0 and (chain_pool[lo_i][1] - chain_pool[lo_i - 1][1]) <= CHAIN_GAP_T:
            lo_i -= 1
        while hi_i < len(chain_pool) - 1 and (chain_pool[hi_i + 1][1] - chain_pool[hi_i][1]) <= CHAIN_GAP_T:
            hi_i += 1
        chain_items = chain_pool[lo_i : hi_i + 1]

    chain_axes = [item[1] for item in chain_items]
    full_chain_span = max(0.0, max(chain_axes) - min(chain_axes)) if len(chain_axes) >= 2 else 0.0

    mouth_lo = best_c - win_half
    mouth_hi = best_c + win_half
    # Protruding connected outer-ring buildings outside the 9t entry mouth that threaten to drag Miners/Hogs sideways
    left_leak = [item for item in chain_items if (best_c - 12.0) <= item[1] < (mouth_lo - 0.4)]
    right_leak = [item for item in chain_items if (mouth_hi + 0.4) < item[1] <= (best_c + 12.0)]

    left_out_all = [item[1] for item in chain_pool if item[1] < mouth_lo]
    right_out_all = [item[1] for item in chain_pool if item[1] > mouth_hi]
    left_gap_t = round(min(15.0, mouth_lo - max(left_out_all)) if left_out_all else 15.0, 1)
    right_gap_t = round(min(15.0, min(right_out_all) - mouth_hi) if right_out_all else 15.0, 1)

    funnel_clean = (len(left_leak) == 0) and (len(right_leak) == 0) and (full_chain_span <= 10.8)

    # Determine whether live flank heroes can productively cut the currently leaking side(s)
    d_side_leaks = left_leak if d_corner == "min" else (right_leak if d_corner == "max" else [])
    q_side_leaks = left_leak if q_corner == "min" else (right_leak if q_corner == "max" else [])
    dragon_can_help = False
    if dragon_alive and (not dragon_frozen) and d_side_leaks and d_live_xy is not None:
        min_d_to_leak = min(
            math.hypot(float(item[2].tile[0]) - d_live_xy[0], float(item[2].tile[1]) - d_live_xy[1])
            for item in d_side_leaks
        )
        d_depth_now = (d_live_xy[1 - axis] - edge_coord) * inward_sign
        if min_d_to_leak <= 16.5 and -2.0 <= d_depth_now <= 18.0:
            dragon_can_help = True
    queen_can_help = bool(queen_alive and len(q_side_leaks) >= 1)

    # Helper to compute HP-weighted headstart so heavy storages/pet house finish before Hogs/RC jump in
    def _hp_weighted_headstart(target_items: list, span_val: float, base: float = 0.90, cap: float = 1.85) -> float:
        eff_cnt = sum(1.45 if getattr(it[2], "name", "") in HEAVY_OUTER_BUILDINGS else 1.0 for it in target_items)
        return round(float(np.clip(base + 0.13 * eff_cnt + 0.025 * span_val, 0.95, cap)), 2)

    # 3. Select Synchronized 3-Mode Main-Wave Deployment:
    #    - bilateral_pinch: BOTH shoulders leak (true bilateral wide rim)
    #    - asym_shoulder_cut: EXACTLY ONE shoulder leaks (surgical 1-or-2 Miner pre-cut ONLY on leaking side!)
    #    - clean_sync: funnel is cleanly severed on both sides (all 4 Miners sweep mouth simultaneously)
    has_left_leak = len(left_leak) >= 1
    has_right_leak = len(right_leak) >= 1
    bilateral = (has_left_leak and has_right_leak)
    asymmetric = (not bilateral) and (has_left_leak or has_right_leak)

    shoulder_line: list[tuple[int, int]] = []
    inner_miner_line: list[tuple[int, int]] = []
    pinch_archers: list[tuple[int, int]] = []
    pinch_pause_s = 0.0

    mouth_items = [it for it in rim if (mouth_lo - 1.0) <= it[1] <= (mouth_hi + 1.0)] or rim

    if bilateral:
        launch_mode = "bilateral_pinch"
        pinch_mode = True
        # Aim shoulder Miners directly onto the closest leaking shoulder buildings (clamped within +/- 5.8t of best_c)
        sh_lo = max(left_leak, key=lambda x: x[1])[1] if left_leak else max(lo_ax, best_c - win_half)
        sh_hi = min(right_leak, key=lambda x: x[1])[1] if right_leak else min(hi_ax, best_c + win_half)
        sh_lo = float(np.clip(sh_lo, max(edge_min + 1.0, best_c - 5.8), best_c - 3.5))
        sh_hi = float(np.clip(sh_hi, best_c + 3.5, min(edge_max - 1.0, best_c + 5.8)))
        shoulder_line = _dedup_cells([_cell_at(sh_lo, clamp_corridor=False), _cell_at(sh_hi, clamp_corridor=False)])
        inner_miner_line = _dedup_cells([_cell_at(best_c - 1.8), _cell_at(best_c + 1.8)])
        new_main_line = [shoulder_line[0], inner_miner_line[0], inner_miner_line[1], shoulder_line[1]]
        new_center = _cell_at(best_c)
        core_line = _dedup_cells([_cell_at(best_c - 1.8), _cell_at(best_c + 1.8)])
        deployed_span = max(0.0, sh_hi - sh_lo)
        heavy_sh = any(getattr(it[2], "name", "") in HEAVY_OUTER_BUILDINGS for it in (left_leak[-1:] + right_leak[:1]))
        pinch_pause_s = 2.35 if (full_chain_span >= 16.0 or heavy_sh) else 2.05
        miner_headstart_s = _hp_weighted_headstart(mouth_items, 3.6, base=1.05, cap=1.55)

        # Deploy up to 2 Archers on protruding non-defense outer trash just outside BOTH shoulders
        left_trash = [
            it for it in all_edge_rim
            if getattr(it[2], "is_non_defense", False) and (best_c - 10.5) <= it[1] < (sh_lo - 0.8)
        ]
        right_trash = [
            it for it in all_edge_rim
            if getattr(it[2], "is_non_defense", False) and (sh_hi + 0.8) < it[1] <= (best_c + 10.5)
        ]
        if left_trash:
            lt = max(left_trash, key=lambda x: x[1])
            pinch_archers.append(_cell_at(lt[1], clamp_corridor=False))
        if right_trash:
            rt_b = min(right_trash, key=lambda x: x[1])
            pinch_archers.append(_cell_at(rt_b[1], clamp_corridor=False))

    elif asymmetric:
        launch_mode = "asym_shoulder_cut"
        pinch_mode = True
        leak_items = left_leak if has_left_leak else right_leak
        # Closest leaking building to our entry mouth severs the sideways chain immediately!
        near_leak = max(leak_items, key=lambda x: x[1]) if has_left_leak else min(leak_items, key=lambda x: x[1])
        leak_span = (max(it[1] for it in leak_items) - min(it[1] for it in leak_items)) if len(leak_items) >= 2 else 0.0
        use_two_sh = (len(leak_items) >= 3) and (leak_span >= 5.5)

        if use_two_sh:
            # 2 shoulder Miners on the long leaking side + 2 inner Miners across the center mouth
            far_leak_ax = min(it[1] for it in leak_items) if has_left_leak else max(it[1] for it in leak_items)
            sh_a = float(np.clip(near_leak[1], max(edge_min + 1.0, best_c - 6.5), min(edge_max - 1.0, best_c + 6.5)))
            sh_b = float(np.clip(0.5 * (sh_a + far_leak_ax), max(edge_min + 1.0, best_c - 8.5), min(edge_max - 1.0, best_c + 8.5)))
            shoulder_line = _dedup_cells([_cell_at(sh_a, clamp_corridor=False), _cell_at(sh_b, clamp_corridor=False)])
            inner_axes = [best_c - 1.8, best_c + 1.8]
            inner_miner_line = _dedup_cells([_cell_at(ax) for ax in inner_axes])
        else:
            # 1 surgical shoulder Miner directly on the leaking shoulder + 3 inner Miners evenly sweeping the mouth!
            sh_a = float(np.clip(near_leak[1], max(edge_min + 1.0, best_c - 6.8), min(edge_max - 1.0, best_c + 6.8)))
            shoulder_line = [_cell_at(sh_a, clamp_corridor=False)]
            inner_lo = max(lo_ax, min(ax_vals), best_c - 3.8)
            inner_hi = min(hi_ax, max(ax_vals), best_c + 3.8)
            if inner_hi - inner_lo < 2.5:
                inner_axes = [best_c - 2.0, best_c, best_c + 2.0]
            else:
                inner_axes = [float(v) for v in np.linspace(inner_lo, inner_hi, 3)]
            inner_miner_line = _dedup_cells([_cell_at(ax) for ax in inner_axes])

        new_main_line = shoulder_line + inner_miner_line
        new_center = _cell_at(best_c)
        core_line = _dedup_cells([_cell_at(best_c - 1.8), _cell_at(best_c + 1.8)])
        all_drop_ax = [c[axis] for c in new_main_line]
        deployed_span = max(0.0, float(max(all_drop_ax) - min(all_drop_ax)))
        heavy_sh = getattr(near_leak[2], "name", "") in HEAVY_OUTER_BUILDINGS
        pinch_pause_s = 2.25 if (heavy_sh or use_two_sh) else 2.00
        miner_headstart_s = _hp_weighted_headstart(mouth_items, 4.5, base=1.05, cap=1.60)

        # Use 1 Archer on protruding non-defense trash on the leaking flank (leaving 1 Archer for endgame cleanup!)
        leak_trash = [it for it in leak_items if getattr(it[2], "is_non_defense", False)]
        if leak_trash:
            # Prefer a trash building just past the shoulder Miner to sever the outer chain cleanly
            outer_t = min(leak_trash, key=lambda x: x[1]) if has_left_leak else max(leak_trash, key=lambda x: x[1])
            pinch_archers.append(_cell_at(outer_t[1], clamp_corridor=False))

    else:
        launch_mode = "clean_sync"
        pinch_mode = False
        raw_lo = max(lo_ax, min(ax_vals), best_c - 5.5)
        raw_hi = min(hi_ax, max(ax_vals), best_c + 5.5)
        tight_span = max(0.0, raw_hi - raw_lo)
        if tight_span < 3.5:
            target_axes = [best_c - 2.2, best_c - 0.7, best_c + 0.7, best_c + 2.2]
        else:
            clamped_vals = [float(np.clip(v, raw_lo, raw_hi)) for v in ax_vals]
            q_axes = [float(v) for v in np.quantile(clamped_vals, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])]
            lin_axes = [float(v) for v in np.linspace(raw_lo, raw_hi, 4)]
            target_axes = [0.55 * q + 0.45 * l for q, l in zip(q_axes, lin_axes)]
        new_main_line = _dedup_cells([_cell_at(tax) for tax in target_axes])
        new_center = _cell_at(best_c)
        core_line = _dedup_cells([_cell_at(best_c - 1.8), _cell_at(best_c + 1.8)])
        deployed_span = max(0.0, float(max(c[axis] for c in new_main_line) - min(c[axis] for c in new_main_line)))
        miner_headstart_s = _hp_weighted_headstart(mouth_items, deployed_span, base=0.90, cap=1.80)

    return {
        "main_line": new_main_line,
        "core_line": core_line,
        "center": new_center,
        "retargeted": True,
        "corridor_bounds": [round(lo_ax, 1), round(hi_ax, 1)],
        "raw_rim_span": round(raw_rim_span, 1),
        "rim_span": round(deployed_span, 1),
        "full_chain_span": round(full_chain_span, 1),
        "left_leak_cnt": len(left_leak),
        "right_leak_cnt": len(right_leak),
        "left_gap_t": left_gap_t,
        "right_gap_t": right_gap_t,
        "funnel_clean": bool(funnel_clean),
        "dragon_can_help": bool(dragon_can_help),
        "queen_can_help": bool(queen_can_help),
        "total_edge_rim_cnt": len(all_edge_rim),
        "launch_mode": launch_mode,
        "pinch_mode": pinch_mode,
        "shoulder_line": shoulder_line,
        "inner_miner_line": inner_miner_line,
        "pinch_archers": pinch_archers,
        "pinch_pause_s": pinch_pause_s,
        "miner_headstart_s": miner_headstart_s,
        "outer_targets": [
            {
                "name": item[2].name,
                "tile": [round(float(item[2].tile[0]), 1), round(float(item[2].tile[1]), 1)],
                "depth": round(float(item[0]), 1),
                "non_defense": bool(getattr(item[2], "is_non_defense", False)),
            }
            for item in anchor_rim[:10]
        ],
    }


FREEZE_PRIORITY_DEFENSES = {
    "monolith": 4.0,
    "scattershot": 3.5,
    "inferno_tower": 3.5,
    "firespitter": 3.0,
    "revenge_tower": 2.8,
    "town_hall": 2.5,
    "firecracker_tower": 2.2,
    "super_wizard_tower": 2.0,
}

# Additive splash-threat weights for Healing Spell placement (summed over alive unfrozen defenses actively covering army_tile).
# True AOE swarm-melters carry high weight; Spiky Tower deals %-HP damage (low threat to low-HP Miner/Hog) so excluded.
HEAL_SPLASH_WEIGHTS = {
    "firespitter": 2.2,         # uses real 150° directional cone when detected
    "scattershot": 2.2,
    "firecracker_tower": 2.0,
    "super_wizard_tower": 2.0,
    "inferno_tower": 1.6,
    "bomb_tower": 1.4,
    "wizard_tower": 1.0,
    "mortar": 0.4,
}

# Defense threat weights for CC Overgrowth Spell pocket selection (7-tile radius, ~26s silence).
OVERGROWTH_THREAT_WEIGHTS = {
    "monolith": 5.0,
    "scattershot": 4.2,
    "spell_tower": 4.2,
    "inferno_tower": 4.0,
    "multi_gear_tower": 3.8,
    "ricochet_cannon": 3.6,
    "firespitter": 3.5,
    "revenge_tower": 3.2,
    "multi_archer_tower": 3.0,
    "firecracker_tower": 2.8,
    "x_bow": 2.5,
    "super_wizard_tower": 2.5,
    "spiky_tower": 2.0,
    "bomb_tower": 1.6,
    "wizard_tower": 1.5,
}


@dataclass
class PotentialFieldFSM:
    """4-state potential-field FSM emitting factorized (slot, grid) actions at 10Hz."""

    funnel_wait_s: float = 12.0
    warden_min_delay_s: float = 10.0
    warden_min_push_tiles: float = 8.0
    enable_freeze: bool = False
    enable_totem: bool = False
    enable_warden_ability: bool = False
    enable_rc_ability: bool = False
    enable_cleanup: bool = False
    enable_revive: bool = False
    enable_rage: bool = True
    enable_overgrowth: bool = True
    phase: str = field(default="SCOUT_AND_FUNNEL", init=False)
    plan: dict | None = field(default=None, init=False)
    entry_center: tuple[float, float] | None = field(default=None, init=False)
    funnel_started_at: float | None = field(default=None, init=False)
    main_pushed_at: float | None = field(default=None, init=False)
    warden_tome_end: float = field(default=-1.0, init=False)
    rc_ability_end: float = field(default=-1.0, init=False)
    freeze_active_end: float = field(default=-1.0, init=False)
    last_heal_at: float = field(default=-99.0, init=False)
    last_endgame_dump_at: float = field(default=-99.0, init=False)
    active_spells: list[dict] = field(default_factory=list, init=False)
    yellow_seen_at: float | None = field(default=None, init=False)
    yellow_last_at: float = field(default=-99.0, init=False)
    bar_history: list[tuple[float, int]] = field(default_factory=list, init=False)
    hero_hp_history: dict[int, list[tuple[float, float]]] = field(default_factory=dict, init=False)
    pending_queue: list[tuple[int, tuple[int, int], str]] = field(default_factory=list, init=False)

    def _enqueue_opening(self, spatial: np.ndarray, now: float):
        self.plan = score_entry_sides(spatial)
        self.pending_queue = [
            (SLOTS["dragon_duke"], self.plan["dragon_flank"], "funnel_dragon"),
            (SLOTS["ice_golem"], self.plan["queen_flank"], "funnel_queen_tank"),
            (SLOTS["archer_queen"], self.plan["queen_flank"], "funnel_queen"),
            (SLOTS["siege_barracks"], self.plan["queen_flank"], "funnel_siege"),
        ]
        self.funnel_started_at = now

    def _enqueue_main_push(self, now: float):
        assert self.plan is not None
        line = self.plan["main_line"]
        center = self.plan["center"]
        # Drop Miners first onto outer buildings, then Warden + Druids, then Hogs + RC so Miners clear outer rim
        # and enter the core synchronized with Hogs under Grand Warden's aura!
        self.pending_queue = [
            *((SLOTS["miner_squad"], cell, "main_miner") for cell in line),
            (SLOTS["grand_warden"], center, "main_warden"),
            (SLOTS["druid"], line[1], "main_druid"),
            (SLOTS["druid"], line[2], "main_druid"),
            (SLOTS["hog_squad"], line[1], "main_hog"),
            (SLOTS["hog_squad"], line[2], "main_hog"),
            (SLOTS["royal_champion"], center, "main_rc"),
        ]
        self.main_pushed_at = now

    def record_spell(self, now: float, slot: int, tile: tuple[int, int]):
        if slot == SLOTS["healing_spell"]:
            self.active_spells.append({
                "slot": slot, "tile": np.asarray(tile, dtype=float),
                "radius": HEAL_RADIUS, "duration": HEAL_DURATION, "end": now + HEAL_DURATION,
            })
        elif slot == SLOTS["freeze_spell"]:
            self.freeze_active_end = max(self.freeze_active_end, now + 5.5)
            self.active_spells.append({
                "slot": slot, "tile": np.asarray(tile, dtype=float),
                "radius": 3.5, "duration": 5.5, "end": now + 5.5,
            })
        elif slot == SLOTS["rage_spell"]:
            self.active_spells.append({
                "slot": slot, "tile": np.asarray(tile, dtype=float),
                "radius": 5.0, "duration": 18.0, "end": now + 18.0,
            })
        elif slot == SLOTS["overgrowth_spell"]:
            self.active_spells.append({
                "slot": slot, "tile": np.asarray(tile, dtype=float),
                "radius": 7.0, "duration": 26.0, "end": now + 26.0,
            })

    def _is_overgrown(self, tile: np.ndarray, now: float) -> bool:
        """Return True if `tile` is currently silenced/invisible inside an active CC Overgrowth Spell."""
        og_slot = SLOTS["overgrowth_spell"]
        return any(
            sp["slot"] == og_slot
            and now < sp["end"]
            and math.hypot(float(tile[0]) - float(sp["tile"][0]), float(tile[1]) - float(sp["tile"][1])) <= 7.2
            for sp in self.active_spells
        )

    def _update_hero_hp_drop(self, now: float, slot: int, hp: float | None) -> tuple[float | None, float]:
        """Track rolling 1.6s HUD HP history for a hero and return (current_hp, recent_drop)."""
        if hp is None or hp <= 0.0:
            return None, 0.0
        hist = self.hero_hp_history.setdefault(slot, [])
        hist.append((now, hp))
        hist[:] = [(ts, val) for ts, val in hist if now - ts <= 1.6]
        peak = max((val for _, val in hist), default=hp)
        return hp, max(0.0, peak - hp)

    def step(
        self,
        state: dict,
        card_counts: dict[int, int],
        hero_states: list[int],
        army_groups: list[dict] | None = None,
        enemy_hero_tiles: list[np.ndarray] | None = None,
        fallen_hero_tile: np.ndarray | None = None,
        live_guardian_tile: np.ndarray | None = None,
        guardian_awake: bool = False,
        hero_hps: dict[int, float] | None = None,
    ) -> FactorizedAction:
        now = state["time"]
        spatial = state["spatial"]
        self.active_spells = [sp for sp in self.active_spells if now < sp["end"]]
        slot_mask, _ = compute_action_masks(card_counts, hero_states, spatial[7])

        def noop(reason: str) -> FactorizedAction:
            return FactorizedAction(0, None, "noop", reason, self.phase, slot_mask, None)

        # Drain queued opening / main-push taps one per tick
        if self.pending_queue:
            slot, cell, reason = self.pending_queue.pop(0)
            _, gmask = compute_action_masks(card_counts, hero_states, spatial[7], slot, th_channel=spatial[0])
            if slot_mask[slot] and gmask[cell[1], cell[0]]:
                return FactorizedAction(slot, cell, "deploy", reason, self.phase, slot_mask, gmask)
            return noop(f"skipped_illegal_{reason}")

        # State 1: SCOUT_AND_FUNNEL
        if self.phase == "SCOUT_AND_FUNNEL":
            if self.plan is None:
                self._enqueue_opening(spatial, now)
                return self.step(state, card_counts, hero_states, army_groups, enemy_hero_tiles, fallen_hero_tile)
            if now - (self.funnel_started_at or now) >= self.funnel_wait_s:
                self.phase = "MAIN_PUSH"
                self._enqueue_main_push(now)
                return self.step(state, card_counts, hero_states, army_groups, enemy_hero_tiles, fallen_hero_tile)
            return noop("waiting_funnel_timer")

        # State 2: MAIN_PUSH
        if self.phase == "MAIN_PUSH":
            self.phase = "CLOSED_LOOP_MICRO"
            return noop("main_push_complete")

        # State 3 & 4: CLOSED_LOOP_MICRO -> CLEANUP
        destruction = float(state["global"][1])
        alive_defs = state.get("alive_buildings", [])
        is_endgame = (
            (now >= 30.0 and len(alive_defs) <= 5)
            or (now >= 35.0 and destruction >= 0.72)
            or (now >= 65.0)
        )
        if self.enable_cleanup and (destruction >= 0.70 or is_endgame) and card_counts.get(SLOTS["archer"], 0) > 0:
            self.phase = "CLEANUP"

        army_tile = state.get("army_tile")
        army_vel = state.get("army_vel_tile", np.zeros(2))
        primary = army_groups[0] if army_groups else None
        bars = primary.get("bars", []) if primary else []
        yellow_cnt = sum(1 for b in bars if b.get("yellow"))

        # Track short-term bar count history (0.7s window), sustained yellow HP, and hero HUD HP drops (1.6s window)
        if primary and primary.get("source") == "health_bars":
            self.bar_history.append((now, len(bars)))
        self.bar_history = [(ts, cnt) for ts, cnt in self.bar_history if now - ts <= 0.7]
        # Track sustained yellow/red damage using BOTH discrete bar counts AND anti-stacking weighted pixel mass
        # (w_green=1.0, w_yellow=2.2, w_red=4.5) so vertically stacked Miner/Hog bars never vanish!
        hp_mass = primary.get("hp_mass", {}) if primary else {}
        hurt_mass = float(hp_mass.get("hurt_mass", 0.0))
        hurt_ratio = float(hp_mass.get("hurt_ratio", 0.0))
        bar_low_hp = (
            primary is not None
            and primary.get("source") == "health_bars"
            and len(bars) >= 3
            and yellow_cnt >= 3
            and (yellow_cnt / len(bars)) >= 0.40
        )
        mass_low_hp = (
            primary is not None
            and primary.get("source") in ("health_bars", "single_bar", "warden_anchor")
            and yellow_cnt >= 2
            and hurt_mass >= 280.0
            and hurt_ratio >= 0.48
        )
        low_hp_now = bar_low_hp or mass_low_hp
        # Burrow-proof sustain timer: Miners briefly dip underground (1-2 frames) so keep yellow_seen_at alive
        # across <=0.30s gaps instead of resetting to zero, and trigger cleanly after >=0.22s sustained damage!
        if low_hp_now:
            if self.yellow_seen_at is None:
                self.yellow_seen_at = now
            self.yellow_last_at = now
        elif (now - self.yellow_last_at) > 0.30:
            self.yellow_seen_at = None
        sustained_low_hp = (
            low_hp_now
            and (self.yellow_seen_at is not None)
            and ((now - self.yellow_seen_at) >= 0.22)
        )
        warden_hp, warden_hp_drop = self._update_hero_hp_drop(
            now, SLOTS["grand_warden"], (hero_hps or {}).get(SLOTS["grand_warden"])
        )
        rc_hp, rc_hp_drop = self._update_hero_hp_drop(
            now, SLOTS["royal_champion"], (hero_hps or {}).get(SLOTS["royal_champion"])
        )

        # Locate the Guardian accurately using continuous shrine-seeded badge tracking (only while alive!)
        guardian = state.get("guardian")
        if guardian is not None and not guardian.alive:
            guardian = None
        guardian_tile = live_guardian_tile if (guardian is not None and live_guardian_tile is not None) else (
            guardian.tile if guardian is not None else None
        )

        # --- 1. Totem Spell (EARLY intercept for Smasher; pull any Guardian away from main army) ---
        totem_slot = SLOTS["totem_spell"]
        if (
            self.enable_totem
            and slot_mask[totem_slot]
            and army_tile is not None
            and now >= 4.0
        ):
            totem_anchor = None
            totem_reason = None
            if guardian is not None and guardian_tile is not None:
                dist_g = math.hypot(army_tile[0] - guardian_tile[0], army_tile[1] - guardian_tile[1])
                if guardian.name == "guardian_smasher":
                    # Smasher one-shots Miner/Hog clumps on contact: intercept EARLY before he ever locks onto army!
                    if (guardian_awake and dist_g <= 15.5) or dist_g <= 11.5:
                        totem_anchor = guardian_tile
                        totem_reason = f"totem_pull_{guardian.name}"
                elif guardian.name == "guardian_log_thrower":
                    # Log Thrower has shorter range (7t): wait until army is closer (<=9.0t awake / <=8.0t) so Totem
                    # lands right beside him while he's engaging and guarantees aggro pull!
                    if (guardian_awake and dist_g <= 9.0) or dist_g <= 8.0:
                        totem_anchor = guardian_tile
                        totem_reason = f"totem_pull_{guardian.name}"
                elif (guardian_awake and dist_g <= 10.5) or dist_g <= 8.5:
                    totem_anchor = guardian_tile
                    totem_reason = f"totem_pull_{guardian.name}"
            elif now >= 10.0:
                # Fallback when no Guardian detected: drop Totem behind the closest healthy (>=25% HP) heavy core defense
                heavy = [
                    b for b in state.get("alive_buildings", [])
                    if b.name in ("monolith", "inferno_tower", "firespitter", "scattershot", "revenge_tower")
                    and getattr(b, "hp_frac", 1.0) >= 0.25
                    and math.hypot(army_tile[0] - b.tile[0], army_tile[1] - b.tile[1]) <= 8.5
                ]
                if heavy:
                    tgt_b = min(heavy, key=lambda b: math.hypot(army_tile[0] - b.tile[0], army_tile[1] - b.tile[1]))
                    totem_anchor = tgt_b.tile
                    totem_reason = f"totem_tank_{tgt_b.name}"
            if totem_anchor is not None:
                to_army = army_tile - totem_anchor
                norm = float(np.linalg.norm(to_army))
                dir_to_army = to_army / norm if norm > 0.5 else np.array([1.0, 0.0])
                perp = np.array([-dir_to_army[1], dir_to_army[0]])
                if guardian is not None and guardian.name == "guardian_smasher" and norm > 2.5:
                    # Drop Totem directly in front of charging Smasher along his path toward the army (~2.2t ahead)
                    # so he immediately aggros the Totem during drop windup instead of reaching our troops!
                    lead_dist = min(2.4, norm * 0.38)
                    target = np.clip(totem_anchor + lead_dist * dir_to_army + 0.5 * perp, 2.0, GRID_SIZE - 3.0)
                elif guardian is not None and guardian.name == "guardian_log_thrower":
                    # Drop Totem VERY CLOSE (<1t) beside Log Thrower at 90° off-axis (+0.45 forward if awake):
                    # guaranteed closest-target aggro AND turns his piercing log 90° away from our main army!
                    fwd = 0.45 if guardian_awake else 0.0
                    target = np.clip(totem_anchor + fwd * dir_to_army + 0.85 * perp, 2.0, GRID_SIZE - 3.0)
                elif guardian is not None and guardian.name == "guardian_longshot":
                    # Drop Totem right beside Longshot (0.9t perpendicular) for reliable aggro pull
                    target = np.clip(totem_anchor + 0.9 * perp, 2.0, GRID_SIZE - 3.0)
                else:
                    # Stationary core defense fallback: drop 1.0 tile behind defense
                    target = np.clip(totem_anchor - 1.0 * dir_to_army, 2.0, GRID_SIZE - 3.0)
                gx, gy = int(round(target[0])), int(round(target[1]))
                _, gmask = compute_action_masks(card_counts, hero_states, spatial[7], totem_slot)
                return FactorizedAction(
                    totem_slot, (gx, gy), "spell", totem_reason, self.phase, slot_mask, gmask
                )

        # --- 1b. Royal Champion Ability (Frost Flake: priority 1st-wave core freeze; staggered from Tome AND Freeze!) ---
        rc_slot = SLOTS["royal_champion"]
        tome_active = now < self.warden_tome_end
        freeze_recent = now < (self.freeze_active_end + 1.5)
        rc_low_or_dropping = (rc_hp is not None) and ((rc_hp <= 0.62) or (rc_hp_drop >= 0.16))
        rc_dying = (rc_hp is not None) and (rc_hp <= 0.30)
        if self.enable_rc_ability and hero_states[3] == 1 and army_tile is not None and now >= 6.0:
            gx = int(np.clip(round(army_tile[0]), 0, GRID_SIZE - 1))
            gy = int(np.clip(round(army_tile[1]), 0, GRID_SIZE - 1))
            core_threat = float(spatial[1, gy, gx])
            nearby_core = sum(
                1 for b in alive_defs
                if b.is_core and math.hypot(army_tile[0] - b.tile[0], army_tile[1] - b.tile[1]) <= 8.5
            )
            # While Warden Eternal Tome OR a recent Freeze Spell is active, strictly HOLD RC Frost Flake
            # unless RC herself is critically dying (<=30% HP) — prevents double-freezing the same core defenses!
            blocked_by_stagger = tome_active or freeze_recent
            if (not blocked_by_stagger and (core_threat >= 0.80 or nearby_core >= 2 or rc_low_or_dropping)) or (
                blocked_by_stagger and rc_dying
            ):
                self.rc_ability_end = now + 7.0
                reason = "rc_dying_save" if (blocked_by_stagger and rc_dying) else ("rc_proactive_hp_save" if rc_low_or_dropping else "rc_heavy_fire")
                return FactorizedAction(rc_slot, None, "hero_ability", reason, self.phase, slot_mask, None)

        # --- 2. Grand Warden Eternal Tome (staggered with BOTH RC freeze AND active Healing Spells!) ---
        warden_slot = SLOTS["grand_warden"]
        warden_tile = state.get("warden_tile")
        pushed_deep = True
        if self.entry_center is not None and army_tile is not None:
            pushed_deep = math.hypot(army_tile[0] - self.entry_center[0], army_tile[1] - self.entry_center[1]) >= self.warden_min_push_tiles
        warden_covers_army = False
        if warden_tile is not None and army_tile is not None:
            # Warden Tome radius is ~8.5 tiles: require main army centroid to be <= 6.8 tiles from Warden
            # so Eternal Tome actually protects the bulk of the army (not popped while Warden lags far behind!).
            warden_covers_army = math.hypot(warden_tile[0] - army_tile[0], warden_tile[1] - army_tile[1]) <= 6.8
        elif now >= 26.0 and army_tile is not None:
            # Late emergency fallback only if Warden aura couldn't be visually locked
            warden_covers_army = True
        in_active_heal = (
            army_tile is not None
            and any(
                sp["slot"] == SLOTS["healing_spell"]
                and (now - (sp["end"] - sp["duration"])) <= 7.0
                and math.hypot(army_tile[0] - sp["tile"][0], army_tile[1] - sp["tile"][1]) <= (HEAL_RADIUS + 1.5)
                for sp in self.active_spells
            )
        )
        if (
            self.enable_warden_ability
            and hero_states[2] == 1
            and army_tile is not None
            and now >= self.warden_min_delay_s
            and pushed_deep
            and warden_covers_army
        ):
            gx = int(np.clip(round(army_tile[0]), 0, GRID_SIZE - 1))
            gy = int(np.clip(round(army_tile[1]), 0, GRID_SIZE - 1))
            core_threat = float(spatial[1, gy, gx])
            if guardian_tile is not None:
                guardian_near = math.hypot(army_tile[0] - guardian_tile[0], army_tile[1] - guardian_tile[1]) <= 7.0
            else:
                guardian_near = any(
                    math.hypot(army_tile[0] - et[0], army_tile[1] - et[1]) <= 6.0
                    for et in (enemy_hero_tiles or [])
                )
            peak_bars = max((cnt for _, cnt in self.bar_history), default=0)
            sharp_drop = peak_bars >= 4 and len(bars) > 0 and len(bars) <= peak_bars * 0.65
            # Real HP-loss override during RC's 7s freeze: NEVER trigger on bar-count dip alone (Miners burrow
            # underground and healed troops hide full-HP bars!). Require sustained yellow/red troop damage OR Warden HP drop!
            real_hp_dropping = (
                (sustained_low_hp and (
                    (yellow_cnt >= 4 and (yellow_cnt / max(1, len(bars))) >= 0.45)
                    or (hurt_mass >= 240.0 and hurt_ratio >= 0.45)
                ))
                or ((warden_hp is not None) and (warden_hp <= 0.45 or warden_hp_drop >= 0.22))
            )
            warden_critical = (warden_hp is not None) and (warden_hp <= 0.35)
            warden_dying = (warden_hp is not None) and (warden_hp <= 0.30)
            hold_tome_for_smasher = (guardian is not None and guardian.name == "guardian_smasher")
            smasher_dist = (
                math.hypot(army_tile[0] - guardian_tile[0], army_tile[1] - guardian_tile[1])
                if (hold_tome_for_smasher and guardian_tile is not None)
                else 99.0
            )
            smasher_imminent = hold_tome_for_smasher and smasher_dist <= 7.0
            rc_freeze_active = now < self.rc_ability_end
            if hold_tome_for_smasher:
                # On Smasher bases, strictly SAVE Grand Warden Eternal Tome for Smasher while he is alive!
                # Pop immediately when Smasher engages (<=7.0t, even through Heal/RC freeze) or if Warden is dying.
                if smasher_imminent or warden_dying:
                    self.warden_tome_end = now + 7.5
                    reason = "guardian_smasher_save_tome" if smasher_imminent else "warden_dying_emergency"
                    return FactorizedAction(warden_slot, None, "hero_ability", reason, self.phase, slot_mask, None)
            elif in_active_heal:
                # Army is ALREADY inside an active Healing Spell: do NOT overlap Eternal Tome on top of Heal
                # unless Warden himself is critically low!
                if warden_critical:
                    self.warden_tome_end = now + 7.5
                    return FactorizedAction(
                        warden_slot, None, "hero_ability", "override_heal_warden_low", self.phase, slot_mask, None
                    )
            elif rc_freeze_active:
                # Defenses are frozen by RC's 7s ability: STRICTLY hold Warden Eternal Tome (never override on
                # pre-existing yellow troop bars!) unless Warden himself is critically dying (<=30% HP)!
                if warden_dying:
                    self.warden_tome_end = now + 7.5
                    return FactorizedAction(
                        warden_slot, None, "hero_ability", "override_rc_freeze_warden_dying", self.phase, slot_mask, None
                    )
            elif (
                (guardian_near and (yellow_cnt >= 1 or sharp_drop or len(bars) >= 3))
                or (core_threat >= 0.90 and (sharp_drop or yellow_cnt >= 2 or (now >= 18.0 and len(bars) >= 2)))
                or (now >= 26.0 and len(bars) >= 2)
                or real_hp_dropping
            ):
                self.warden_tome_end = now + 7.5
                if guardian_near:
                    reason = f"guardian_{guardian.name}" if guardian is not None else "guardian_engagement"
                elif sharp_drop or real_hp_dropping:
                    reason = "burst_bar_drop"
                elif core_threat >= 0.90:
                    reason = "core_heavy_fire"
                else:
                    reason = "core_timely_tome"
                return FactorizedAction(warden_slot, None, "hero_ability", reason, self.phase, slot_mask, None)

        # --- 2b. CC Rage Spell (Slot 17): pair with Grand Warden Eternal Tome in the core to melt heavy defenses! ---
        rage_slot = SLOTS["rage_spell"]
        if self.enable_rage and slot_mask[rage_slot] and army_tile is not None:
            tome_just_fired = (now < self.warden_tome_end) and ((now - (self.warden_tome_end - 7.5)) <= 4.5)
            core_near = [
                b for b in alive_defs
                if (b.is_core or b.name == "town_hall")
                and not self._is_overgrown(b.tile, now)
                and math.hypot(army_tile[0] - b.tile[0], army_tile[1] - b.tile[1]) <= 8.5
            ]
            th_or_heavy_near = any(
                b.name in ("town_hall", "monolith", "scattershot", "inferno_tower", "firespitter")
                for b in core_near
            )
            rage_reason = None
            if tome_just_fired and (len(core_near) >= 1 or now >= 8.0):
                rage_reason = "rage_with_warden_tome"
            elif now >= 15.0 and (
                len(core_near) >= 3
                or (th_or_heavy_near and len(core_near) >= 2 and hero_states[2] != 1)
            ):
                rage_reason = "rage_core_push"
            if rage_reason is not None:
                # Lead strongly toward alive Town Hall (or core cluster centroid) so the 5-tile Rage ring covers both
                # the pushing army AND the Town Hall / core defenses rather than trailing behind the army!
                th_alive = next((b for b in alive_defs if b.name == "town_hall"), None)
                if th_alive is not None and math.hypot(
                    float(army_tile[0] - th_alive.tile[0]), float(army_tile[1] - th_alive.tile[1])
                ) <= 12.5:
                    if core_near:
                        core_c = np.mean([b.tile for b in core_near], axis=0)
                        anchor = 0.65 * th_alive.tile + 0.35 * core_c
                    else:
                        anchor = th_alive.tile
                elif core_near:
                    anchor = np.mean([b.tile for b in core_near], axis=0)
                elif guardian_tile is not None:
                    anchor = np.asarray(guardian_tile, dtype=float)
                else:
                    anchor = np.array([22.0, 22.0], dtype=float)
                dv = anchor - army_tile
                dn = float(np.linalg.norm(dv))
                lead = (dv / dn) * min(3.0, max(0.0, dn - 0.5)) if dn > 0.5 else np.zeros(2)
                gx = int(np.clip(round(float(army_tile[0] + lead[0])), 2, GRID_SIZE - 3))
                gy = int(np.clip(round(float(army_tile[1] + lead[1])), 2, GRID_SIZE - 3))
                _, gmask = compute_action_masks(card_counts, hero_states, spatial[7], rage_slot)
                self.record_spell(now, rage_slot, (gx, gy))
                return FactorizedAction(rage_slot, (gx, gy), "spell", rage_reason, self.phase, slot_mask, gmask)

        # --- 2c. CC Overgrowth Spell (Slot 18): isolate a SIDE/BACK-END defense pocket, NEVER the core itself! ---
        og_slot = SLOTS["overgrowth_spell"]
        if (
            self.enable_overgrowth
            and slot_mask[og_slot]
            and army_tile is not None
            and 14.0 <= now <= 46.0
            and len(alive_defs) >= 7
        ):
            base_center = np.array([22.0, 22.0], dtype=float)
            th_b = next((b for b in alive_defs if b.name == "town_hall"), None)
            th_tile = th_b.tile if th_b is not None else None
            core_anchor = th_tile if th_tile is not None else base_center
            # Wait until main army is actually entering/engaging the core (<=12.0t from TH/center), never on the outer rim!
            near_core = math.hypot(float(army_tile[0] - core_anchor[0]), float(army_tile[1] - core_anchor[1])) <= 12.0
            if near_core:
                fwd = core_anchor - army_tile
                fn = float(np.linalg.norm(fwd))
                fwd = (fwd / fn) if fn > 1.0 else np.array([0.0, -1.0], dtype=float)
                perp = np.array([-fwd[1], fwd[0]], dtype=float)

                # Only consider outer/flank/back-end defenses WELL OUTSIDE the core (>=8.5t from army AND >=7.5t from core_anchor)
                # so Overgrowth NEVER freezes the core that Warden Tome + CC Rage should burst through!
                dist_defs = [
                    b for b in alive_defs
                    if b.name != "town_hall"
                    and not self._is_overgrown(b.tile, now)
                    and math.hypot(float(b.tile[0] - army_tile[0]), float(b.tile[1] - army_tile[1])) >= 8.5
                    and math.hypot(float(b.tile[0] - core_anchor[0]), float(b.tile[1] - core_anchor[1])) >= 7.5
                ]
                left_defs = [b for b in dist_defs if float(np.dot(b.tile - core_anchor, perp)) >= 4.0]
                right_defs = [b for b in dist_defs if float(np.dot(b.tile - core_anchor, perp)) <= -4.0]
                left_w = sum(OVERGROWTH_THREAT_WEIGHTS.get(b.name, 1.0) for b in left_defs)
                right_w = sum(OVERGROWTH_THREAT_WEIGHTS.get(b.name, 1.0) for b in right_defs)
                two_pockets = (len(left_defs) >= 2 and len(right_defs) >= 2 and min(left_w, right_w) >= 4.0)

                chosen_pocket = None
                og_reason = None
                if two_pockets:
                    # Silence the deadlier / slightly further side pocket so the army finishes core + closer pocket without crossfire
                    left_dist = sum(math.hypot(float(b.tile[0] - army_tile[0]), float(b.tile[1] - army_tile[1])) for b in left_defs) / len(left_defs)
                    right_dist = sum(math.hypot(float(b.tile[0] - army_tile[0]), float(b.tile[1] - army_tile[1])) for b in right_defs) / len(right_defs)
                    if (left_w + 0.15 * left_dist) >= (right_w + 0.15 * right_dist):
                        chosen_pocket = left_defs
                        og_reason = "overgrowth_flank_left_pocket"
                    else:
                        chosen_pocket = right_defs
                        og_reason = "overgrowth_flank_right_pocket"
                elif now >= 20.0 and len(dist_defs) >= 4:
                    chosen_pocket = dist_defs
                    og_reason = "overgrowth_outer_cluster"

                if chosen_pocket:
                    cands: list[np.ndarray] = [b.tile for b in chosen_pocket]
                    ws = np.array([OVERGROWTH_THREAT_WEIGHTS.get(b.name, 1.0) for b in chosen_pocket], dtype=float)
                    cands.append(np.average([b.tile for b in chosen_pocket], axis=0, weights=ws))
                    for i in range(min(len(chosen_pocket), 8)):
                        for j in range(i + 1, min(len(chosen_pocket), 8)):
                            if math.hypot(
                                float(chosen_pocket[i].tile[0] - chosen_pocket[j].tile[0]),
                                float(chosen_pocket[i].tile[1] - chosen_pocket[j].tile[1]),
                            ) <= 13.0:
                                cands.append(0.5 * (chosen_pocket[i].tile + chosen_pocket[j].tile))

                    best_cand = None
                    best_score = 0.0
                    best_cnt = 0
                    best_covered: list = []
                    for cand in cands:
                        # Strict anti-core-block safety:
                        # 1) >= 9.0t from army (never lock current fight)
                        # 2) >= 8.5t from core_anchor / alive Town Hall (NEVER lock the core we should burst with Rage+Tome!)
                        # 3) Off to the side (|perp| >= 6.5t) OR far behind core (fwd_proj >= 9.0t) so it never blocks forward pathing!
                        if math.hypot(float(cand[0] - army_tile[0]), float(cand[1] - army_tile[1])) < 9.0:
                            continue
                        # Also reject any candidate that overlaps a spread-out wing of our own army in Ch 4 (main_army)!
                        cx_i = int(np.clip(round(float(cand[0])), 0, GRID_SIZE - 1))
                        cy_i = int(np.clip(round(float(cand[1])), 0, GRID_SIZE - 1))
                        if float(spatial[4, max(0, cy_i - 5) : cy_i + 6, max(0, cx_i - 5) : cx_i + 6].max()) >= 0.35:
                            continue
                        if math.hypot(float(cand[0] - core_anchor[0]), float(cand[1] - core_anchor[1])) < 8.5:
                            continue
                        if th_tile is not None and math.hypot(float(cand[0] - th_tile[0]), float(cand[1] - th_tile[1])) < 8.5:
                            continue
                        rel_core = cand - core_anchor
                        perp_off = abs(float(np.dot(rel_core, perp)))
                        fwd_off = float(np.dot(rel_core, fwd))
                        if perp_off < 6.5 and fwd_off < 9.0:
                            continue
                        cov_w = 0.0
                        cov_defs = []
                        core_overlap_penalty = 0.0
                        for b in alive_defs:
                            if math.hypot(float(b.tile[0] - cand[0]), float(b.tile[1] - cand[1])) <= 6.8:
                                cov_w += OVERGROWTH_THREAT_WEIGHTS.get(b.name, 1.0)
                                cov_defs.append(b)
                                if math.hypot(float(b.tile[0] - core_anchor[0]), float(b.tile[1] - core_anchor[1])) <= 5.5:
                                    core_overlap_penalty += 5.0
                                if math.hypot(float(b.tile[0] - army_tile[0]), float(b.tile[1] - army_tile[1])) <= 7.8:
                                    core_overlap_penalty += 4.0
                        sc = cov_w - core_overlap_penalty
                        if len(cov_defs) >= 3 and sc > best_score:
                            best_score = sc
                            best_cnt = len(cov_defs)
                            best_cand = cand
                            best_covered = cov_defs

                    min_threat = 6.5 if two_pockets else 9.0
                    if best_cand is not None and best_score >= min_threat and best_covered:
                        # Timing gate: wait until the army is actually about to enter the covered pocket's firing range
                        # (within eff_range + 3.5t) so we don't burn half of Overgrowth's 26s while still far away!
                        min_range_margin = min(
                            math.hypot(float(army_tile[0] - b.tile[0]), float(army_tile[1] - b.tile[1]))
                            - max(8.0, min(float(b.outer_range) if b.outer_range > 0 else 9.5, 13.0))
                            for b in best_covered
                        )
                        if min_range_margin <= 3.5:
                            gx = int(np.clip(round(float(best_cand[0])), 2, GRID_SIZE - 3))
                            gy = int(np.clip(round(float(best_cand[1])), 2, GRID_SIZE - 3))
                            _, gmask = compute_action_masks(card_counts, hero_states, spatial[7], og_slot, th_channel=spatial[0])
                            self.record_spell(now, og_slot, (gx, gy))
                            return FactorizedAction(
                                og_slot, (gx, gy), "spell", f"{og_reason}_n{best_cnt}", self.phase, slot_mask, gmask
                            )

        # --- 3a. Closed-loop Freeze Spell: strictly staggered AFTER RC Frost Flake (~7s) to chain-freeze 2nd wave! ---
        freeze_slot = SLOTS["freeze_spell"]
        rc_freeze_stagger = (now < self.rc_ability_end + 0.5) or (
            self.enable_rc_ability and hero_states[3] == 1 and now < 9.5
        )
        if self.enable_freeze and slot_mask[freeze_slot] and army_tile is not None and not rc_freeze_stagger:
            best_target = None
            best_prio = 0.0
            for b in state.get("alive_buildings", []):
                prio = FREEZE_PRIORITY_DEFENSES.get(b.name, 0.0)
                if prio <= 0 or float(getattr(b, "hp_frac", 1.0)) < 0.25 or self._is_overgrown(b.tile, now):
                    continue
                dist = math.hypot(army_tile[0] - b.tile[0], army_tile[1] - b.tile[1])
                eff_range = b.outer_range if b.outer_range > 0 else 8.0
                max_r = eff_range if b.facing_rad is not None else min(eff_range, 9.5)
                if not b.covers_tile(army_tile, max_range=max_r):
                    continue
                already_frozen = any(
                    sp["slot"] == freeze_slot and math.hypot(b.tile[0] - sp["tile"][0], b.tile[1] - sp["tile"][1]) < 3.2
                    for sp in self.active_spells
                )
                if already_frozen:
                    continue
                score = prio - 0.15 * dist
                if score > best_prio:
                    best_prio = score
                    best_target = b
            if best_target is not None:
                gx = int(np.clip(round(best_target.tile[0]), 0, GRID_SIZE - 1))
                gy = int(np.clip(round(best_target.tile[1]), 0, GRID_SIZE - 1))
                _, gmask = compute_action_masks(card_counts, hero_states, spatial[7], freeze_slot)
                self.record_spell(now, freeze_slot, (gx, gy))
                return FactorizedAction(
                    freeze_slot, (gx, gy), "spell", f"freeze_{best_target.name}", self.phase, slot_mask, gmask
                )

        # --- 3b. Closed-loop Healing Spell (pure splash-lock + swarm-HP driven; zero artificial time/depth caps!) ---
        heal_slot = SLOTS["healing_spell"]
        heal_cd = now - self.last_heal_at
        if (
            slot_mask[heal_slot]
            and army_tile is not None
            and primary is not None
            and now >= self.warden_tome_end
            and heal_cd >= 5.5
        ):
            if primary.get("source") == "health_bars" and len(bars) >= 3:
                alive = alive_defs
                freeze_slot_id = SLOTS["freeze_spell"]
                # Exclude defenses currently frozen by an active Freeze or Overgrowth Spell from splash_score!
                unfrozen_alive = [
                    b for b in alive
                    if not self._is_overgrown(b.tile, now)
                    and not any(
                        sp["slot"] == freeze_slot_id
                        and math.hypot(b.tile[0] - sp["tile"][0], b.tile[1] - sp["tile"][1]) <= 3.6
                        for sp in self.active_spells
                    )
                ]
                splash_score = 0.0
                for b in unfrozen_alive:
                    w = HEAL_SPLASH_WEIGHTS.get(b.name, 0.0)
                    if w <= 0.0:
                        continue
                    max_r = b.outer_range - 0.3 if b.facing_rad is not None else min(b.outer_range - 0.3, 10.0)
                    if b.covers_tile(army_tile, max_range=max_r, margin=0.3):
                        dist_b = math.hypot(army_tile[0] - b.tile[0], army_tile[1] - b.tile[1])
                        # Discount defenses barely grazing the outer 15% edge of their range (often locked elsewhere)
                        edge_f = 0.55 if (max_r > 0 and dist_b > 0.85 * max_r) else 1.0
                        # Discount nearly-dead defenses (e.g. 10% HP tower about to die in <1s!)
                        hp_f = min(1.0, max(0.0, float(getattr(b, "hp_frac", 1.0))) / 0.35)
                        splash_score += w * hp_f * edge_f

                # Only count HEALTHY (hp_frac >= 0.30) unfrozen defenses as stay anchors:
                # if the troops are only finishing off a sliver-HP building, they will immediately move on!
                stay_defs = [
                    b for b in unfrozen_alive
                    if float(getattr(b, "hp_frac", 1.0)) >= 0.30
                    and math.hypot(army_tile[0] - b.tile[0], army_tile[1] - b.tile[1]) <= 6.0
                ]
                has_stay_pocket = len(stay_defs) >= 2 or splash_score >= 2.4
                # Even if current target is dying (<30% HP), allow critical yellow-HP Heal if a healthy next target is nearby!
                next_healthy_defs = [
                    b for b in alive
                    if float(getattr(b, "hp_frac", 1.0)) >= 0.35
                    and math.hypot(army_tile[0] - b.tile[0], army_tile[1] - b.tile[1]) <= 8.5
                ]
                # Balanced Goldilocks splash-lock + swarm-HP decision (burrow-proof, never holds Heals while army dies):
                # 1) Under ANY real unfrozen splash tower (splash_score >= 2.0): trigger on >=3 yellow/red bars (>=40%)
                #    or stacked >=2 yellow/red + hurt_mass >= 280 (>=48%), OR sharp troop drop under splash!
                # 2) Without heavy splash (<2.0, e.g. Giant Bomb / death bomb): trigger on >=4 yellow/red bars (>=48%)
                #    or stacked >=3 yellow/red + hurt_mass >= 320 (>=52%).
                # 3) Heavy unfrozen multi-splash killzone (splash_score >= 3.2, >=3 active bars): proactive Heal!
                peak_b_heal = max((cnt for _, cnt in self.bar_history), default=0)
                sudden_drop_under_splash = (
                    splash_score >= 1.8 and peak_b_heal >= 6 and len(bars) <= peak_b_heal * 0.60 and yellow_cnt >= 2
                )
                splash_damaged = (
                    sustained_low_hp
                    and (
                        (yellow_cnt >= 3 and (yellow_cnt / max(1, len(bars))) >= 0.40)
                        or (yellow_cnt >= 2 and hurt_mass >= 280.0 and hurt_ratio >= 0.48)
                    )
                ) or sudden_drop_under_splash
                burst_damaged = sustained_low_hp and (
                    (yellow_cnt >= 4 and (yellow_cnt / max(1, len(bars))) >= 0.48)
                    or (yellow_cnt >= 3 and hurt_mass >= 320.0 and hurt_ratio >= 0.52)
                )
                hp_trigger = (
                    (has_stay_pocket and splash_score >= 2.0 and splash_damaged)
                    or (burst_damaged and (has_stay_pocket or len(next_healthy_defs) >= 1))
                )

                # Heal placement with dying-building lookahead:
                # Exclude sliver-HP (<30%) defenses from pocket centroid; if current target is nearly dead,
                # lead Heal toward the NEXT healthy compartment (<=8.5t) so troops walk right into the Heal!
                lead = np.zeros(2, dtype=float)
                healthy_close = [
                    b for b in alive
                    if float(getattr(b, "hp_frac", 1.0)) >= 0.30
                    and math.hypot(army_tile[0] - b.tile[0], army_tile[1] - b.tile[1]) <= 5.5
                ]
                if healthy_close:
                    max_lead = 1.5 if hp_trigger else 1.7
                    lead_frac = 0.50 if hp_trigger else 0.58
                    pocket = healthy_close
                elif next_healthy_defs:
                    # Current defense is dying (<30% HP) -> look ahead toward the next healthy compartment!
                    max_lead = 2.4
                    lead_frac = 0.62
                    pocket = next_healthy_defs
                else:
                    max_lead = 1.4
                    lead_frac = 0.45
                    pocket = []

                if pocket:
                    weights = np.array([
                        float(getattr(b, "hp_frac", 1.0))
                        * (2.5 if b.is_splash else (1.8 if b.is_core else 0.8))
                        / max(1.5, math.hypot(army_tile[0] - b.tile[0], army_tile[1] - b.tile[1]))
                        for b in pocket
                    ], dtype=float)
                    pocket_center = sum(w * b.tile for w, b in zip(weights, pocket)) / float(weights.sum())
                    vec = pocket_center - army_tile
                    d_next = float(np.linalg.norm(vec))
                    if d_next > 0.5:
                        lead = vec * (min(max_lead, d_next * lead_frac) / d_next)
                elif float(np.linalg.norm(army_vel)) > 0.3:
                    speed = float(np.linalg.norm(army_vel))
                    lead = army_vel * min(1.2, max_lead / max(speed, 1e-3))
                target_tile = np.clip(army_tile + lead, 0.0, GRID_SIZE - 1.0)
                gx, gy = int(round(target_tile[0])), int(round(target_tile[1]))

                already_healing = any(
                    sp["slot"] == heal_slot and math.hypot(army_tile[0] - sp["tile"][0], army_tile[1] - sp["tile"][1]) < (HEAL_RADIUS + 1.5)
                    for sp in self.active_spells
                )
                rc_freeze_now = now < self.rc_ability_end
                in_splash = (
                    not rc_freeze_now
                    and heal_cd >= 5.5
                    and len(bars) >= 3
                    and has_stay_pocket
                    and splash_score >= 3.2
                )
                if not already_healing and (hp_trigger or in_splash):
                    reason = "yellow_health" if hp_trigger else f"splash_score_{splash_score:.1f}"
                    _, gmask = compute_action_masks(card_counts, hero_states, spatial[7], heal_slot)
                    self.record_spell(now, heal_slot, (gx, gy))
                    self.last_heal_at = now
                    return FactorizedAction(heal_slot, (gx, gy), "spell", reason, self.phase, slot_mask, gmask)

        # --- 3c. Poison Spell on Guardian (earlier for Smasher) or defending enemy heroes engaging the army ---
        poison_slot = SLOTS["poison_spell"]
        if slot_mask[poison_slot] and army_tile is not None and now >= 4.0:
            poison_target = None
            poison_reason = None
            if guardian is not None and guardian_tile is not None:
                p_rng = 12.5 if (guardian.name == "guardian_smasher" and guardian_awake) else 9.5
                if math.hypot(army_tile[0] - guardian_tile[0], army_tile[1] - guardian_tile[1]) <= p_rng:
                    poison_target = guardian_tile
                    poison_reason = f"poison_{guardian.name}"
            elif enemy_hero_tiles:
                near_enemy = min(
                    enemy_hero_tiles,
                    key=lambda et: math.hypot(army_tile[0] - et[0], army_tile[1] - et[1]),
                )
                if math.hypot(army_tile[0] - near_enemy[0], army_tile[1] - near_enemy[1]) <= 8.5:
                    poison_target = near_enemy
                    poison_reason = "poison_enemy_hero"
            if poison_target is not None:
                gx = int(np.clip(round(poison_target[0]), 0, GRID_SIZE - 1))
                gy = int(np.clip(round(poison_target[1]), 0, GRID_SIZE - 1))
                _, gmask = compute_action_masks(card_counts, hero_states, spatial[7], poison_slot)
                return FactorizedAction(poison_slot, (gx, gy), "spell", poison_reason, self.phase, slot_mask, gmask)

        # --- 4. Optional Revive Spell (via HUD hero portrait tap for 100% accuracy, or map tile fallback) ---
        revive_slot = SLOTS["revive_spell"]
        if self.enable_revive and slot_mask[revive_slot] and fallen_hero_tile is not None:
            if isinstance(fallen_hero_tile, int):
                # HUD-card revive: select Revive Spell then tap the fallen hero's HUD portrait directly!
                return FactorizedAction(
                    revive_slot, (fallen_hero_tile, -1), "revive_hud", f"revive_hero_slot_{fallen_hero_tile}",
                    self.phase, slot_mask, None,
                )
            gx = int(np.clip(round(fallen_hero_tile[0]), 0, GRID_SIZE - 1))
            gy = int(np.clip(round(fallen_hero_tile[1]), 0, GRID_SIZE - 1))
            _, gmask = compute_action_masks(card_counts, hero_states, spatial[7], revive_slot)
            return FactorizedAction(revive_slot, (gx, gy), "spell", "revive_hero", self.phase, slot_mask, gmask)

        # --- 5. Optional Cleanup (includes zero-label non-defense trash buildings!) ---
        if self.phase == "CLEANUP" and slot_mask[SLOTS["archer"]] and army_tile is not None:
            alive = [*alive_defs, *state.get("alive_non_defense", [])]
            if alive:
                farthest = max(alive, key=lambda b: math.hypot(b.tile[0] - army_tile[0], b.tile[1] - army_tile[1]))
                deploy_rows, deploy_cols = np.where(spatial[7] >= 0.5)
                if len(deploy_rows) > 0:
                    idx = int(np.argmin((deploy_cols - farthest.tile[0]) ** 2 + (deploy_rows - farthest.tile[1]) ** 2))
                    cell = (int(deploy_cols[idx]), int(deploy_rows[idx]))
                    _, gmask = compute_action_masks(card_counts, hero_states, spatial[7], SLOTS["archer"])
                    return FactorizedAction(SLOTS["archer"], cell, "deploy", "cleanup_farthest", self.phase, slot_mask, gmask)

        # --- 6. Endgame Value Maximization: spend remaining beneficial spells & hero abilities before battle ends ---
        # Note: Ice Block (slot 14) is intentionally excluded because freezing healthy cleanup troops reduces DPS.
        if is_endgame and (now - self.last_endgame_dump_at) >= 1.2:
            # 6a. Leftover Healing Spell on active army approaching remaining defenses (or low-HP cleanup)
            already_healing_end = army_tile is not None and any(
                sp["slot"] == heal_slot and math.hypot(army_tile[0] - sp["tile"][0], army_tile[1] - sp["tile"][1]) < (HEAL_RADIUS + 1.5)
                for sp in self.active_spells
            )
            if (
                slot_mask[heal_slot]
                and army_tile is not None
                and now >= self.warden_tome_end
                and heal_cd >= 4.0
                and not already_healing_end
                and (len(alive_defs) >= 1 or yellow_cnt >= 1 or now >= 70.0)
            ):
                target_tile = army_tile.copy()
                if alive_defs:
                    nearest_d = min(alive_defs, key=lambda b: math.hypot(army_tile[0] - b.tile[0], army_tile[1] - b.tile[1]))
                    vec = nearest_d.tile - army_tile
                    dn = float(np.linalg.norm(vec))
                    if dn > 0.5:
                        target_tile = np.clip(army_tile + vec * (min(2.0, dn * 0.6) / dn), 0.0, GRID_SIZE - 1.0)
                gx, gy = int(round(target_tile[0])), int(round(target_tile[1]))
                _, gmask = compute_action_masks(card_counts, hero_states, spatial[7], heal_slot)
                self.record_spell(now, heal_slot, (gx, gy))
                self.last_heal_at = now
                self.last_endgame_dump_at = now
                return FactorizedAction(heal_slot, (gx, gy), "spell", "endgame_heal", self.phase, slot_mask, gmask)

            # 6b. Leftover Freeze Spell on any highest-value remaining defense, Guardian, or enemy hero
            if self.enable_freeze and slot_mask[freeze_slot]:
                best_tile = None
                best_label = None
                best_score = -1e9
                for b in alive_defs:
                    if any(
                        sp["slot"] == freeze_slot and math.hypot(b.tile[0] - sp["tile"][0], b.tile[1] - sp["tile"][1]) < 3.2
                        for sp in self.active_spells
                    ):
                        continue
                    dist = math.hypot(army_tile[0] - b.tile[0], army_tile[1] - b.tile[1]) if army_tile is not None else 0.0
                    base = FREEZE_PRIORITY_DEFENSES.get(b.name, 1.5 if b.is_core else (1.0 if b.is_splash else 0.6))
                    sc = base - 0.08 * dist
                    if sc > best_score:
                        best_score = sc
                        best_tile = b.tile
                        best_label = b.name
                if best_tile is None and guardian is not None and guardian_tile is not None:
                    best_tile, best_label = guardian_tile, guardian.name
                elif best_tile is None and enemy_hero_tiles:
                    best_tile, best_label = enemy_hero_tiles[0], "enemy_hero"
                if best_tile is not None:
                    gx = int(np.clip(round(best_tile[0]), 0, GRID_SIZE - 1))
                    gy = int(np.clip(round(best_tile[1]), 0, GRID_SIZE - 1))
                    _, gmask = compute_action_masks(card_counts, hero_states, spatial[7], freeze_slot)
                    self.record_spell(now, freeze_slot, (gx, gy))
                    self.last_endgame_dump_at = now
                    return FactorizedAction(
                        freeze_slot, (gx, gy), "spell", f"endgame_freeze_{best_label}", self.phase, slot_mask, gmask
                    )

            # 6c. Leftover Totem Spell to tank/distract remaining defense, Guardian, or nearest building
            if self.enable_totem and slot_mask[totem_slot]:
                totem_pt = None
                totem_lbl = None
                if guardian is not None and guardian_tile is not None:
                    totem_pt, totem_lbl = guardian_tile, guardian.name
                elif alive_defs:
                    tgt_b = min(
                        alive_defs,
                        key=lambda b: (
                            -(2.0 if b.is_core else (1.0 if b.is_splash else 0.0)),
                            math.hypot(army_tile[0] - b.tile[0], army_tile[1] - b.tile[1]) if army_tile is not None else 0.0,
                        ),
                    )
                    totem_pt, totem_lbl = tgt_b.tile, tgt_b.name
                elif state.get("alive_non_defense"):
                    nb = min(
                        state["alive_non_defense"],
                        key=lambda b: math.hypot(army_tile[0] - b.tile[0], army_tile[1] - b.tile[1]) if army_tile is not None else 0.0,
                    )
                    totem_pt, totem_lbl = nb.tile, "cleanup_building"
                if totem_pt is not None:
                    gx = int(np.clip(round(totem_pt[0]), 2, GRID_SIZE - 3))
                    gy = int(np.clip(round(totem_pt[1]), 2, GRID_SIZE - 3))
                    _, gmask = compute_action_masks(card_counts, hero_states, spatial[7], totem_slot)
                    self.last_endgame_dump_at = now
                    return FactorizedAction(
                        totem_slot, (gx, gy), "spell", f"endgame_totem_{totem_lbl}", self.phase, slot_mask, gmask
                    )

            # 6d. Leftover Poison Spell on Guardian / enemy hero / army engagement zone
            if slot_mask[poison_slot]:
                p_pt = None
                p_lbl = None
                if guardian is not None and guardian_tile is not None:
                    p_pt, p_lbl = guardian_tile, guardian.name
                elif enemy_hero_tiles:
                    p_pt, p_lbl = enemy_hero_tiles[0], "enemy_hero"
                elif army_tile is not None and (len(alive_defs) >= 1 or now >= 65.0):
                    p_pt, p_lbl = army_tile, "army_zone"
                if p_pt is not None:
                    gx = int(np.clip(round(p_pt[0]), 0, GRID_SIZE - 1))
                    gy = int(np.clip(round(p_pt[1]), 0, GRID_SIZE - 1))
                    _, gmask = compute_action_masks(card_counts, hero_states, spatial[7], poison_slot)
                    self.last_endgame_dump_at = now
                    return FactorizedAction(
                        poison_slot, (gx, gy), "spell", f"endgame_poison_{p_lbl}", self.phase, slot_mask, gmask
                    )

            # 6d2. Leftover CC Rage Spell near endgame (never dump Overgrowth late — freezing last buildings causes time-fail!)
            if self.enable_rage and slot_mask[rage_slot] and army_tile is not None and (len(alive_defs) >= 1 or now >= 55.0):
                gx = int(np.clip(round(float(army_tile[0])), 2, GRID_SIZE - 3))
                gy = int(np.clip(round(float(army_tile[1])), 2, GRID_SIZE - 3))
                _, gmask = compute_action_masks(card_counts, hero_states, spatial[7], rage_slot)
                self.record_spell(now, rage_slot, (gx, gy))
                self.last_endgame_dump_at = now
                return FactorizedAction(rage_slot, (gx, gy), "spell", "endgame_rage", self.phase, slot_mask, gmask)

            # 6e. Unspent RC / Warden abilities near endgame (still respecting stagger!)
            if self.enable_rc_ability and hero_states[3] == 1 and now >= self.warden_tome_end and (len(alive_defs) >= 1 or now >= 55.0):
                self.rc_ability_end = now + 7.0
                self.last_endgame_dump_at = now
                return FactorizedAction(rc_slot, None, "hero_ability", "endgame_rc_ability", self.phase, slot_mask, None)

            if self.enable_warden_ability and hero_states[2] == 1 and now >= self.rc_ability_end and (len(alive_defs) >= 1 or now >= 60.0):
                self.warden_tome_end = now + 7.5
                self.last_endgame_dump_at = now
                return FactorizedAction(warden_slot, None, "hero_ability", "endgame_warden_tome", self.phase, slot_mask, None)

        return noop("monitoring")
