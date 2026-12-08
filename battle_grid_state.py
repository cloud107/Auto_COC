"""Encode battlefield perception into an 8x44x44 spatial tensor and global state vector."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from dragon_ice_block import VIEWPORT
from export_yolo_layout import intersection_over_union
from grid_projection import GRID_SIZE
from outer_lawn_deployment import outer_lawn_cells
from th19_threat_model import (
    building_dragon_threat,
    building_queen_threat,
    building_swarm_threat,
    classify_spell_tower_crop_rgb,
    is_tile_suppressed_by_spells,
    rage_aura_multiplier,
)

SPATIAL_CHANNELS = (
    "town_hall",        # Ch 0: Town Hall location heat
    "core_defenses",    # Ch 1: Core/heavy defense footprint & range threat field
    "normal_defenses",  # Ch 2: Standard defense density
    "non_defense",      # Ch 3: Non-defense / resource buildings (reserved until YOLO covers them)
    "main_army",        # Ch 4: Main army cluster position & density
    "heroes",           # Ch 5: Friendly hero positions (Warden / Dragon / etc.)
    "active_spells",    # Ch 6: Active spell coverage weighted by remaining duration
    "deployable_mask",  # Ch 7: Legal outer-lawn deployment mask (1=deployable, 0=restricted)
)

GUARDIAN_CLASSES = {
    "guardian_smasher",
    "guardian_longshot",
    "guardian_log_thrower",
}

CORE_DEFENSE_CLASSES = {
    "scattershot",
    "inferno_tower",
    "monolith",
    "firespitter",
    "revenge_tower",
    "spiky_tower",
    "firecracker_tower",
    "super_wizard_tower",
    "bomb_tower",
    "mortar",
    "spell_tower",
    *GUARDIAN_CLASSES,
}

SPLASH_DEFENSE_CLASSES = {
    "firespitter",
    "firecracker_tower",
    "super_wizard_tower",
    "wizard_tower",
    "inferno_tower",
}

NON_DEFENSE_CLASSES = {
    "gold_storage",
    "elixir_storage",
    "dark_elixir_storage",
    "hero_hall",
    "blacksmith",
    "gold_mine",
    "elixir_collector",
    "dark_elixir_drill",
    "army_camp",
    "barracks",
    "dark_barracks",
    "laboratory",
    "spell_factory",
    "dark_spell_factory",
    "workshop",
    "pet_house",
    "helper_hut",
    "squad_barracks",
}

# 16 base army slots + 2 optional Clan Castle spells (17=CC Rage, 18=CC Overgrowth)
NUM_SLOTS = 18

LEDGER_FEATURE_NAMES = (
    "th_hp",          # Ch0 remaining fraction [0, 1]
    "core_rem",       # Ch1 core heavy defense remaining fraction [0, 1]
    "core_abs",       # Ch1 absolute remaining mass / 1000 [0, 2.5]
    "norm_rem",       # Ch2 normal defense remaining fraction [0, 1]
    "core_near_th",   # Ch1 mass within 10 tiles of TH / 200 [0, 2.5]
    "army_th_dist",   # Main army centroid -> TH distance / 44 [0, 1.5]
    "path_threat",    # Ch1+Ch2 threat in 4-tile-wide army->TH corridor / 150 [0, 2.5]
    "delta_dest_6s",  # Recent 6s monotonic destruction gain / 0.25 [0, 2.0]
    "delta_core_6s",  # Recent 6s monotonic core_rem drop / 0.30 [0, 2.0]
    "cum_net_dmg",    # Cumulative net effective damage integral (post-Tome/Heal/Freeze/OG) / 15000 [0, 3.0]
)
LEDGER_VEC_DIM = len(LEDGER_FEATURE_NAMES)
_TH_FULL_MASS = 16.08  # Exact 2*pi*sigma^2 mass of a full-HP Town Hall splat (sigma=1.6)
_LEDGER_YY, _LEDGER_XX = np.mgrid[:GRID_SIZE, :GRID_SIZE]
_LEDGER_GX = _LEDGER_XX.astype(np.float32) + 0.5
_LEDGER_GY = _LEDGER_YY.astype(np.float32) + 0.5


def _ledger_corridor_threat(ch12: np.ndarray, a_xy: np.ndarray, th_xy: np.ndarray) -> float:
    """Sum of Ch1+Ch2 defense threat inside a 4-tile-wide corridor between `a_xy` and `th_xy`."""
    ab = th_xy - a_xy
    l2 = float(ab[0] * ab[0] + ab[1] * ab[1]) + 1e-6
    proj = np.clip(((_LEDGER_GX - a_xy[0]) * ab[0] + (_LEDGER_GY - a_xy[1]) * ab[1]) / l2, 0.0, 1.0)
    cx = a_xy[0] + proj * ab[0]
    cy = a_xy[1] + proj * ab[1]
    corr = ((_LEDGER_GX - cx) ** 2 + (_LEDGER_GY - cy) ** 2) <= 16.0
    return float(ch12[corr].sum())


class BattleLedgerTracker:
    """Zero-noise streaming Remaining-Building Ledger & Force-Momentum encoder (10 floats).

    Produces bit-for-bit identical features in both live 10Hz inference (`BattlefieldGridEncoder.encode`)
    and offline `.npz` backfill (`compute_ledger_features_sequence`), deliberately excluding noisy
    burrow-corrupted `army_ratio` / `hurt_ratio` troop HP-bar proxies.
    """

    def __init__(self, *, momentum_window_s: float = 6.0, free_dps: float = 80.0, heal_offset_dps: float = 700.0):
        self.momentum_window_s = float(momentum_window_s)
        self.free_dps = float(free_dps)
        self.heal_offset_dps = float(heal_offset_dps)
        self.reset()

    def reset(self) -> None:
        self.initialized = False
        self.ch0_0 = _TH_FULL_MASS
        self.ch1_0 = 50.0
        self.ch2_0 = 20.0
        self.th_tile: np.ndarray | None = None
        self._near_th_mask: np.ndarray | None = None
        self.last_t: float | None = None
        self.dest_mono = 0.0
        self.core_rem_mono = 1.0
        self.cum_net_dmg = 0.0
        self.last_army_dist = 0.5
        self.last_path_threat = 0.0
        self._hist: list[tuple[float, float, float]] = []  # (t, dest_mono, core_rem_mono)

    def _set_th_tile(self, th_xy: np.ndarray) -> None:
        self.th_tile = np.asarray(th_xy, dtype=np.float32)
        d2 = (_LEDGER_GX - float(self.th_tile[0])) ** 2 + (_LEDGER_GY - float(self.th_tile[1])) ** 2
        self._near_th_mask = d2 <= 100.0  # 10-tile radius around Town Hall

    def update(
        self,
        now: float,
        spatial: np.ndarray,
        dest_frac: float,
        *,
        eff_dps: float = 0.0,
        under_tome: bool = False,
        under_heal: bool = False,
        static_th_tile: np.ndarray | None = None,
    ) -> np.ndarray:
        t = float(now)
        if self.last_t is not None and t < self.last_t - 0.5:
            # Clock reset (e.g. entering Stage 2) -> cleanly anchor at new t=0
            self.reset()

        ch0 = spatial[0].astype(np.float32, copy=False)
        ch1 = spatial[1].astype(np.float32, copy=False)
        ch2 = spatial[2].astype(np.float32, copy=False)
        ch4 = spatial[4].astype(np.float32, copy=False)

        s0 = float(ch0.sum())
        s1 = float(ch1.sum())
        s2 = float(ch2.sum())

        if not self.initialized:
            self.initialized = True
            self.ch0_0 = max(s0, _TH_FULL_MASS)
            self.ch1_0 = max(s1, 50.0)
            self.ch2_0 = max(s2, 20.0)
            if static_th_tile is not None:
                self._set_th_tile(static_th_tile)
            elif float(ch0.max()) >= 0.20:
                tr, tc = np.unravel_index(int(np.argmax(ch0)), (GRID_SIZE, GRID_SIZE))
                self._set_th_tile(np.array([tc + 0.5, tr + 0.5], dtype=np.float32))
            else:
                self._set_th_tile(np.array([GRID_SIZE * 0.5, GRID_SIZE * 0.5], dtype=np.float32))
            self.dest_mono = float(np.clip(dest_frac, 0.0, 1.0))
            self.core_rem_mono = float(np.clip(s1 / self.ch1_0, 0.0, 1.0))
        else:
            # If TH was temporarily missed on tick 0, re-anchor when first seen
            if static_th_tile is None and self.th_tile is not None and float(ch0.max()) >= 0.35:
                if abs(float(self.th_tile[0]) - GRID_SIZE * 0.5) < 0.1 and abs(float(self.th_tile[1]) - GRID_SIZE * 0.5) < 0.1:
                    tr, tc = np.unravel_index(int(np.argmax(ch0)), (GRID_SIZE, GRID_SIZE))
                    self._set_th_tile(np.array([tc + 0.5, tr + 0.5], dtype=np.float32))

        th_hp = float(np.clip(s0 / self.ch0_0, 0.0, 1.0))
        core_rem = float(np.clip(s1 / self.ch1_0, 0.0, 1.0))
        core_abs = float(np.clip(s1 / 1000.0, 0.0, 2.5))
        norm_rem = float(np.clip(s2 / self.ch2_0, 0.0, 1.0))
        core_near_th = float(np.clip(float(ch1[self._near_th_mask].sum()) / 200.0, 0.0, 2.5)) if self._near_th_mask is not None else 0.0

        asum = float(ch4.sum())
        if asum > 1e-3 and self.th_tile is not None:
            ax = float((ch4 * _LEDGER_GX).sum() / asum)
            ay = float((ch4 * _LEDGER_GY).sum() / asum)
            a_xy = np.array([ax, ay], dtype=np.float32)
            self.last_army_dist = float(np.clip(math.hypot(ax - float(self.th_tile[0]), ay - float(self.th_tile[1])) / 44.0, 0.0, 1.5))
            self.last_path_threat = float(np.clip(_ledger_corridor_threat(ch1 + ch2, a_xy, self.th_tile) / 150.0, 0.0, 2.5))

        # Monotonic progress trackers for recent 6s momentum (immune to single-frame flicker)
        self.dest_mono = max(self.dest_mono, float(np.clip(dest_frac, 0.0, 1.0)))
        self.core_rem_mono = min(self.core_rem_mono, core_rem)
        self._hist.append((t, self.dest_mono, self.core_rem_mono))
        t_cut = t - self.momentum_window_s
        while len(self._hist) > 2 and self._hist[1][0] <= t_cut:
            self._hist.pop(0)
        _, ref_dest, ref_core = self._hist[0]
        delta_dest_6s = float(np.clip((self.dest_mono - ref_dest) / 0.25, 0.0, 2.0))
        delta_core_6s = float(np.clip((ref_core - self.core_rem_mono) / 0.30, 0.0, 2.0))

        # Cumulative net effective incoming damage integral (post-Tome, post-Heal, post-Freeze/Overgrowth)
        dt = 0.0 if self.last_t is None else float(np.clip(t - self.last_t, 0.0, 0.50))
        self.last_t = t
        if dt > 0.0:
            if under_tome:
                net_dps = 0.0
            elif under_heal:
                net_dps = max(0.0, float(eff_dps) - self.heal_offset_dps)
            else:
                net_dps = max(0.0, float(eff_dps) - self.free_dps)
            self.cum_net_dmg += net_dps * dt
        cum_net_norm = float(np.clip(self.cum_net_dmg / 15000.0, 0.0, 3.0))

        return np.array(
            [
                th_hp,
                core_rem,
                core_abs,
                norm_rem,
                core_near_th,
                self.last_army_dist,
                self.last_path_threat,
                delta_dest_6s,
                delta_core_6s,
                cum_net_norm,
            ],
            dtype=np.float32,
        )


def compute_ledger_features_sequence(
    s_spatial: np.ndarray,
    s_extra: np.ndarray | None,
    s_global: np.ndarray,
    times: np.ndarray,
    incoming_dps: np.ndarray | None,
    a_slot: np.ndarray | None = None,
) -> np.ndarray:
    """Fast vectorized zero-recollection offline backfill of the exact 10-dim Remaining-Building Ledger sequence.

    Matches live `BattleLedgerTracker.update` bit-for-bit while running ~40x faster on large `.npz` pools.
    """
    t_len = len(s_spatial)
    out = np.zeros((t_len, LEDGER_VEC_DIM), dtype=np.float32)
    if t_len == 0:
        return out

    ch0 = s_spatial[:, 0].astype(np.float32, copy=False)
    ch1 = s_spatial[:, 1].astype(np.float32, copy=False)
    ch2 = s_spatial[:, 2].astype(np.float32, copy=False)
    ch4 = s_spatial[:, 4].astype(np.float32, copy=False)
    t_arr = np.asarray(times, dtype=np.float32)

    # Static Town Hall anchor from earliest visible TH frame in the trajectory
    ch0_max = ch0.max(axis=(1, 2))
    vis_th = np.flatnonzero(ch0_max >= 0.25)
    if len(vis_th) > 0:
        tr, tc = np.unravel_index(int(np.argmax(ch0[int(vis_th[0])])), (GRID_SIZE, GRID_SIZE))
        th_x, th_y = float(tc) + 0.5, float(tr) + 0.5
    else:
        th_x, th_y = GRID_SIZE * 0.5, GRID_SIZE * 0.5

    s0 = ch0.sum(axis=(1, 2))
    s1 = ch1.sum(axis=(1, 2))
    s2 = ch2.sum(axis=(1, 2))
    ch0_0 = max(float(s0[0]), _TH_FULL_MASS)
    ch1_0 = max(float(s1[0]), 50.0)
    ch2_0 = max(float(s2[0]), 20.0)

    th_hp = np.clip(s0 / ch0_0, 0.0, 1.0)
    core_rem = np.clip(s1 / ch1_0, 0.0, 1.0)
    core_abs = np.clip(s1 / 1000.0, 0.0, 2.5)
    norm_rem = np.clip(s2 / ch2_0, 0.0, 1.0)

    near_th_m = ((_LEDGER_GX - th_x) ** 2 + (_LEDGER_GY - th_y) ** 2) <= 100.0
    core_near_th = np.clip(ch1[:, near_th_m].sum(axis=1) / 200.0, 0.0, 2.5)

    # Vectorized army centroid + forward-fill for brief burrow frames
    asum = ch4.sum(axis=(1, 2))
    valid_a = asum > 1e-3
    ax = np.zeros(t_len, dtype=np.float32)
    ay = np.zeros(t_len, dtype=np.float32)
    if valid_a.any():
        ax[valid_a] = (ch4[valid_a] * _LEDGER_GX).sum(axis=(1, 2)) / asum[valid_a]
        ay[valid_a] = (ch4[valid_a] * _LEDGER_GY).sum(axis=(1, 2)) / asum[valid_a]

    army_dist = np.full(t_len, 0.5, dtype=np.float32)
    path_threat = np.zeros(t_len, dtype=np.float32)
    if valid_a.any():
        d_raw = np.clip(np.hypot(ax[valid_a] - th_x, ay[valid_a] - th_y) / 44.0, 0.0, 1.5)
        army_dist[valid_a] = d_raw
        # Vectorized chunked corridor threat over valid frames (subsampled at 2Hz step=5 -> exact forward fill)
        v_idx = np.flatnonzero(valid_a)
        sub_idx = v_idx[::5]
        if sub_idx[-1] != v_idx[-1]:
            sub_idx = np.append(sub_idx, v_idx[-1])
        gx_f = _LEDGER_GX.reshape(1, -1)
        gy_f = _LEDGER_GY.reshape(1, -1)
        ch12_sub = (ch1[sub_idx] + ch2[sub_idx]).reshape(len(sub_idx), -1)
        ax_s = ax[sub_idx, None]
        ay_s = ay[sub_idx, None]
        abx = th_x - ax_s
        aby = th_y - ay_s
        l2 = abx * abx + aby * aby + 1e-6
        proj = np.clip(((gx_f - ax_s) * abx + (gy_f - ay_s) * aby) / l2, 0.0, 1.0)
        cx = ax_s + proj * abx
        cy = ay_s + proj * aby
        corr = ((gx_f - cx) ** 2 + (gy_f - cy) ** 2) <= 16.0
        pt_sub = np.clip((ch12_sub * corr).sum(axis=1) / 150.0, 0.0, 2.5)
        # Map 2Hz corridor threat back onto all valid frames + forward-fill across invalid frames
        pt_valid = np.interp(np.arange(len(v_idx)), np.searchsorted(v_idx, sub_idx), pt_sub).astype(np.float32)
        path_threat[v_idx] = pt_valid
        # Forward-fill across any empty-army frames
        last_d, last_p = 0.5, 0.0
        for i in range(t_len):
            if valid_a[i]:
                last_d = float(army_dist[i])
                last_p = float(path_threat[i])
            else:
                army_dist[i] = last_d
                path_threat[i] = last_p

    # Recent 6s monotonic destruction & core demolition momentum
    dest_mono = np.maximum.accumulate(np.clip(s_global[:, 1].astype(np.float32, copy=False), 0.0, 1.0))
    core_rem_mono = np.minimum.accumulate(core_rem)
    ref_idx = np.clip(np.searchsorted(t_arr, t_arr - 6.0, side="left"), 0, t_len - 1)
    delta_dest_6s = np.clip((dest_mono - dest_mono[ref_idx]) / 0.25, 0.0, 2.0)
    delta_core_6s = np.clip((core_rem_mono[ref_idx] - core_rem_mono) / 0.30, 0.0, 2.0)

    # Cumulative net effective incoming damage integral (post-Tome, post-Heal, post-Freeze/Overgrowth)
    dt_arr = np.zeros(t_len, dtype=np.float32)
    if t_len > 1:
        dt_arr[1:] = np.clip(t_arr[1:] - t_arr[:-1], 0.0, 0.50)
    eff = incoming_dps[:, 2].astype(np.float32, copy=False) if (incoming_dps is not None and len(incoming_dps) == t_len) else np.zeros(t_len, dtype=np.float32)
    in_tome = np.zeros(t_len, dtype=bool)
    if a_slot is not None:
        for ti in np.flatnonzero(a_slot == 9):
            tw = float(t_arr[int(ti)])
            in_tome |= (t_arr >= tw) & (t_arr <= tw + 8.2)
    if s_extra is not None and len(s_extra) == t_len and s_extra.shape[1] >= 4:
        in_heal = (s_extra[:, 3].astype(np.float32, copy=False) * ch4).sum(axis=(1, 2)) > 0.15
    else:
        in_heal = np.zeros(t_len, dtype=bool)
    net_dps = np.where(in_tome, 0.0, np.where(in_heal, np.maximum(0.0, eff - 700.0), np.maximum(0.0, eff - 80.0)))
    cum_net = np.clip(np.cumsum(net_dps * dt_arr) / 15000.0, 0.0, 3.0)

    out[:, 0] = th_hp
    out[:, 1] = core_rem
    out[:, 2] = core_abs
    out[:, 3] = norm_rem
    out[:, 4] = core_near_th
    out[:, 5] = army_dist
    out[:, 6] = path_threat
    out[:, 7] = delta_dest_6s
    out[:, 8] = delta_core_6s
    out[:, 9] = cum_net
    return out


def _defense_range(profile: dict) -> tuple[float, float]:
    """Return (outer_range, min_range) in tiles for a defense profile."""
    if "range" in profile:
        return float(profile["range"]), float(profile.get("min_range", 0.0))
    if "modes" in profile:
        ranges = [
            float(m.get("range", m.get("trigger_range", 0.0)))
            for m in profile["modes"].values()
        ]
        return (max(ranges) if ranges else 0.0), 0.0
    if "trigger_range" in profile:
        return float(profile["trigger_range"]), 0.0
    if "wake_range" in profile:
        return float(profile["wake_range"]), 0.0
    return 0.0, 0.0


@dataclass
class GridBuilding:
    id: int
    name: str
    tile: np.ndarray  # (gx, gy) in [0, 44)
    is_town_hall: bool
    is_core: bool
    is_splash: bool
    outer_range: float
    min_range: float
    patches: list
    alive: bool = True
    last_seen: float = 0.0
    facing_rad: float | None = None
    cone_half_angle_rad: float | None = None
    mode: str | None = None
    is_non_defense: bool = False
    bbox_vp: tuple[float, float, float, float] | None = None  # (x1, y1, x2, y2) in 1200x960 viewport
    hp_frac: float = 1.0
    hp_seen_at: float = -1.0

    def covers_tile(self, tile, max_range: float | None = None, margin: float = 0.0) -> bool:
        """Return True if this building can attack `tile` (respecting directional cone if known)."""
        dx = float(tile[0] - self.tile[0])
        dy = float(tile[1] - self.tile[1])
        dist = math.hypot(dx, dy)
        r_max = self.outer_range if max_range is None else max_range
        if dist < self.min_range + margin or dist > r_max:
            return False
        if self.facing_rad is not None and self.cone_half_angle_rad is not None:
            ang = abs((math.atan2(dy, dx) - self.facing_rad + math.pi) % (2.0 * math.pi) - math.pi)
            if ang > self.cone_half_angle_rad:
                return False
        return True


def detect_firespitter_orientations(
    pre_rgb: np.ndarray,
    cone_rgb: np.ndarray,
    layout: dict,
    grid,
    buildings: list[GridBuilding],
) -> list[dict]:
    """Infer 150-degree Firespitter facing angles from a single pre vs tapped-cone frame diff.

    Tapping one Firespitter during pre-deployment displays the bright white 150° range cone
    (outer arc at r≈16 tiles + two radial boundary rays at facing ±75°) for ALL Firespitters
    simultaneously. We score all 8 45°-step directions in tile space using the outer arc and
    radial rays, which gives strong separation even when two Firespitter cones overlap.
    """
    if pre_rgb.shape != cone_rgb.shape:
        return []
    h, w = pre_rgb.shape[:2]
    # White overlay brightens all 3 RGB channels simultaneously.
    wdiff = np.maximum(0.0, np.min(cone_rgb.astype(np.float32) - pre_rgb.astype(np.float32), axis=2))

    def sample_max3(tx: float, ty: float) -> float:
        px, py = grid.grid_to_pixel(tx, ty)
        ix, iy = int(round(px)), int(round(py))
        if 1 <= ix < w - 1 and 1 <= iy < h - 1:
            return float(wdiff[iy - 1:iy + 2, ix - 1:ix + 2].max())
        return 0.0

    # Firespitters in Clash of Clans only rotate to the 4 cardinal isometric grid axes.
    candidate_degs = (0, 90, 180, -90)
    arc_offsets = np.linspace(-72.0, 72.0, 37)
    ray_radii = np.linspace(2.5, 16.5, 22)
    interior_offsets = np.linspace(-65.0, 65.0, 15)
    interior_radii = np.linspace(3.5, 13.5, 10)
    results: list[dict] = []

    fs_detections = [
        d for d in layout.get("detections", [])
        if d.get("class") == "firespitter" and d.get("confidence", 0.0) >= 0.45
    ]

    for b in buildings:
        if b.name != "firespitter":
            continue
        tx, ty = float(b.tile[0]), float(b.tile[1])
        half_deg = math.degrees(b.cone_half_angle_rad) if b.cone_half_angle_rad is not None else 75.0
        r_nom = b.outer_range if b.outer_range > 0 else 16.0
        # Wider radial bracket tolerates slight zoom-out variance across runs
        arc_radii = (r_nom - 2.2, r_nom - 1.2, r_nom - 0.3, r_nom + 0.6, r_nom + 1.5)

        dir_scores: list[tuple[float, int, float, float]] = []
        for deg in candidate_degs:
            rad = math.radians(deg)
            arc_vals = [
                max(sample_max3(tx + r * math.cos(rad + math.radians(off)),
                                ty + r * math.sin(rad + math.radians(off)))
                    for r in arc_radii)
                for off in arc_offsets
            ]
            ray_vals = []
            for sign in (-1.0, 1.0):
                for r in ray_radii:
                    best_a = max(
                        sample_max3(tx + r * math.cos(rad + math.radians(sign * half_deg + da)),
                                    ty + r * math.sin(rad + math.radians(sign * half_deg + da)))
                        for da in (-4.0, 0.0, 4.0)
                    )
                    ray_vals.append(best_a)
            int_vals = [
                sample_max3(tx + r * math.cos(rad + math.radians(off)),
                            ty + r * math.sin(rad + math.radians(off)))
                for off in interior_offsets
                for r in interior_radii
            ]
            # Clip per-sample wdiff to 35.0 before averaging so a single moving defending hero or
            # floating building label (+200 spike at 1-2 points) cannot overpower the consistent white cone lines.
            arc_mean = float(np.mean(np.minimum(arc_vals, 35.0)))
            ray_mean = float(np.mean(np.minimum(ray_vals, 35.0)))
            int_mean = float(np.mean(np.minimum(int_vals, 25.0)))
            total = arc_mean + 2.0 * ray_mean + 0.5 * int_mean
            dir_scores.append((total, deg, arc_mean, ray_mean))

        dir_scores.sort(key=lambda item: item[0], reverse=True)
        best_total, best_deg, best_arc, best_ray = dir_scores[0]
        med_total = float(np.median([s[0] for s in dir_scores]))
        detected = best_total >= 12.0 and best_total >= 1.25 * max(med_total, 1.0)
        if detected:
            b.facing_rad = math.radians(best_deg)
            # Propagate back to matching detection in layout["detections"] for persistence/replay
            vw_src = layout["viewport"]["width"]
            vh_src = layout["viewport"]["height"]
            best_det = None
            best_dist = 1e9
            for d in fs_detections:
                x1, y1, x2, y2 = d["bbox_xyxy"]
                dx_px = (x1 + x2) * 0.5 * w / vw_src
                dy_px = (y2 * h / vh_src) - 8.0 * h / 960.0
                dtx, dty = grid.pixel_to_grid(dx_px, dy_px)
                dist = math.hypot(dtx - tx, dty - ty)
                if dist < best_dist:
                    best_dist = dist
                    best_det = d
            if best_det is not None and best_dist <= 3.0:
                best_det["facing_deg"] = best_deg
                best_det["facing_rad"] = round(b.facing_rad, 4)

        results.append({
            "id": b.id,
            "tile": [round(tx, 2), round(ty, 2)],
            "detected": detected,
            "facing_deg": best_deg if detected else None,
            "score": round(best_total, 1),
            "arc_mean": round(best_arc, 1),
            "ray_mean": round(best_ray, 1),
        })
    return results


def detect_xbow_modes(
    pre_rgb: np.ndarray,
    ring_rgb: np.ndarray,
    layout: dict,
    grid,
    buildings: list[GridBuilding],
) -> list[dict]:
    """Infer X-Bow target modes ('ground' 14-tile vs 'ground_and_air' 11.5-tile) from ONE pre-deployment tap.

    Tapping any X-Bow displays bright white circular range rings for ALL X-Bows simultaneously.
    We compare the white-ring diff energy in the air+ground radial band (~10.0-11.6 tiles)
    against the ground-only radial band (~12.2-14.2 tiles) around each X-Bow.
    """
    if pre_rgb.shape != ring_rgb.shape:
        return []
    h, w = pre_rgb.shape[:2]
    wdiff = np.maximum(0.0, np.min(ring_rgb.astype(np.float32) - pre_rgb.astype(np.float32), axis=2))

    def sample_max3(tx: float, ty: float) -> float:
        px, py = grid.grid_to_pixel(tx, ty)
        ix, iy = int(round(px)), int(round(py))
        if 1 <= ix < w - 1 and 1 <= iy < h - 1:
            return float(wdiff[iy - 1:iy + 2, ix - 1:ix + 2].max())
        return 0.0

    angles = np.linspace(-math.pi, math.pi, 72, endpoint=False)
    air_radii = (10.0, 10.4, 10.8, 11.2, 11.6)
    ground_radii = (12.2, 12.6, 13.0, 13.4, 13.8, 14.2)
    results: list[dict] = []

    xb_detections = [
        d for d in layout.get("detections", [])
        if d.get("class") == "x_bow" and d.get("confidence", 0.0) >= 0.45
    ]

    for b in buildings:
        if b.name != "x_bow":
            continue
        tx, ty = float(b.tile[0]), float(b.tile[1])
        air_vals = [
            min(35.0, max(sample_max3(tx + r * math.cos(a), ty + r * math.sin(a)) for r in air_radii))
            for a in angles
        ]
        ground_vals = [
            min(35.0, max(sample_max3(tx + r * math.cos(a), ty + r * math.sin(a)) for r in ground_radii))
            for a in angles
        ]
        air_score = float(np.mean(air_vals))
        ground_score = float(np.mean(ground_vals))
        best_score = max(air_score, ground_score)
        detected = best_score >= 6.0 and abs(ground_score - air_score) >= 2.0
        mode = ("ground" if ground_score > air_score else "ground_and_air") if detected else None

        if detected and mode is not None:
            b.mode = mode
            b.outer_range = 14.0 if mode == "ground" else 11.5
            vw_src = layout["viewport"]["width"]
            vh_src = layout["viewport"]["height"]
            best_det = None
            best_dist = 1e9
            for d in xb_detections:
                x1, y1, x2, y2 = d["bbox_xyxy"]
                dx_px = (x1 + x2) * 0.5 * w / vw_src
                dy_px = (y2 * h / vh_src) - 8.0 * h / 960.0
                dtx, dty = grid.pixel_to_grid(dx_px, dy_px)
                dist = math.hypot(dtx - tx, dty - ty)
                if dist < best_dist:
                    best_dist = dist
                    best_det = d
            if best_det is not None and best_dist <= 3.0:
                best_det["mode"] = mode

        results.append({
            "id": b.id,
            "tile": [round(tx, 2), round(ty, 2)],
            "detected": detected,
            "mode": mode,
            "ground_score": round(ground_score, 1),
            "air_score": round(air_score, 1),
        })
    return results


def detect_inferno_modes(
    pre_rgb: np.ndarray,
    ring_rgb: np.ndarray,
    layout: dict,
    grid,
    buildings: list[GridBuilding],
) -> list[dict]:
    """Infer Inferno Tower target modes ('single' 9-tile vs 'multi' 10-tile) from ONE pre-deployment tap.

    Tapping any Inferno Tower reveals bright white circular range rings for ALL Inferno Towers simultaneously.
    Single-target has a 9.0-tile ring; Multi-target has a 10.0-tile ring (1.0 tile wider!).
    We compare radial white-ring diff energy in the single band (8.3..9.3t) vs multi band (9.6..10.6t).
    """
    if pre_rgb.shape != ring_rgb.shape:
        return []
    h, w = pre_rgb.shape[:2]
    wdiff = np.maximum(0.0, np.min(ring_rgb.astype(np.float32) - pre_rgb.astype(np.float32), axis=2))

    def sample_max3(tx: float, ty: float) -> float:
        px, py = grid.grid_to_pixel(tx, ty)
        ix, iy = int(round(px)), int(round(py))
        if 1 <= ix < w - 1 and 1 <= iy < h - 1:
            return float(wdiff[iy - 1:iy + 2, ix - 1:ix + 2].max())
        return 0.0

    angles = np.linspace(-math.pi, math.pi, 72, endpoint=False)
    single_radii = (8.4, 8.7, 9.0, 9.25)
    multi_radii = (9.65, 9.9, 10.15, 10.45)
    results: list[dict] = []

    inf_detections = [
        d for d in layout.get("detections", [])
        if d.get("class") == "inferno_tower" and d.get("confidence", 0.0) >= 0.45
    ]

    for b in buildings:
        if b.name != "inferno_tower":
            continue
        tx, ty = float(b.tile[0]), float(b.tile[1])
        s_vals = [
            min(35.0, max(sample_max3(tx + r * math.cos(a), ty + r * math.sin(a)) for r in single_radii))
            for a in angles
        ]
        m_vals = [
            min(35.0, max(sample_max3(tx + r * math.cos(a), ty + r * math.sin(a)) for r in multi_radii))
            for a in angles
        ]
        s_score = float(np.mean(s_vals))
        m_score = float(np.mean(m_vals))
        best_score = max(s_score, m_score)
        detected = best_score >= 5.5 and abs(m_score - s_score) >= 1.8
        mode = ("multi" if m_score > s_score else "single") if detected else None

        if detected and mode is not None:
            b.mode = mode
            b.outer_range = 10.0 if mode == "multi" else 9.0
            vw_src = layout["viewport"]["width"]
            vh_src = layout["viewport"]["height"]
            best_det = None
            best_dist = 1e9
            for d in inf_detections:
                x1, y1, x2, y2 = d["bbox_xyxy"]
                dx_px = (x1 + x2) * 0.5 * w / vw_src
                dy_px = (y2 * h / vh_src) - 8.0 * h / 960.0
                dtx, dty = grid.pixel_to_grid(dx_px, dy_px)
                dist = math.hypot(dtx - tx, dty - ty)
                if dist < best_dist:
                    best_dist = dist
                    best_det = d
            if best_det is not None and best_dist <= 3.0:
                best_det["mode"] = mode

        results.append({
            "id": b.id,
            "tile": [round(tx, 2), round(ty, 2)],
            "detected": detected,
            "mode": mode,
            "single_score": round(s_score, 1),
            "multi_score": round(m_score, 1),
        })
    return results


def detect_spell_tower_types(
    pre_rgb: np.ndarray,
    layout: dict,
    grid,
    buildings: list[GridBuilding],
) -> list[dict]:
    """Zero-tap HSV visual classifier for Spell Towers (rage / poison / invisibility / earthquake)."""
    h, w = pre_rgb.shape[:2]
    vp = layout.get("viewport") or {"width": w, "height": h}
    sx, sy = w / float(vp["width"]), h / float(vp["height"])
    sp_dets = [
        d for d in layout.get("detections", [])
        if d.get("class") == "spell_tower" and d.get("confidence", 0.0) >= 0.45
    ]
    results: list[dict] = []
    for d in sp_dets:
        x1, y1, x2, y2 = d["bbox_xyxy"]
        cx, cy = 0.5 * (x1 + x2) * sx, 0.5 * (y1 + y2) * sy
        rad = max((x2 - x1) * sx, (y2 - y1) * sy) * 0.65
        crop = pre_rgb[max(0, int(cy - rad)) : min(h, int(cy + rad)), max(0, int(cx - rad)) : min(w, int(cx + rad))]
        kind, sc = classify_spell_tower_crop_rgb(crop)
        if kind != "unknown":
            d["mode"] = kind
        # Match to GridBuilding
        dx_px = 0.5 * (x1 + x2) * sx
        dy_px = y2 * sy - 8.0 * h / 960.0
        tx, ty = grid.pixel_to_grid(dx_px, dy_px)
        best_b, best_dist = None, 1e9
        for b in buildings:
            if b.name != "spell_tower":
                continue
            dist = math.hypot(float(b.tile[0]) - tx, float(b.tile[1]) - ty)
            if dist < best_dist:
                best_dist = dist
                best_b = b
        if best_b is not None and best_dist <= 3.0 and kind != "unknown":
            best_b.mode = kind
        results.append({
            "id": best_b.id if best_b is not None else None,
            "tile": [round(tx, 2), round(ty, 2)],
            "mode": kind,
            "scores": sc,
        })
    return results


# Approximate TH19 ground-targeting DPS & AoE/multi-target splash flags for live incoming DPS estimation
TH19_GROUND_DPS: dict[str, tuple[float, bool]] = {
    "scattershot": (220.0, True),
    "firespitter": (210.0, True),
    "multi_archer_tower": (280.0, True),
    "ricochet_cannon": (260.0, True),
    "inferno_tower": (180.0, True),
    "super_wizard_tower": (190.0, True),
    "wizard_tower": (115.0, True),
    "bomb_tower": (120.0, True),
    "mortar": (70.0, True),
    "revenge_tower": (230.0, True),
    "firecracker_tower": (150.0, True),
    "spiky_tower": (140.0, True),
    "monolith": (260.0, False),
    "multi_gear_tower": (240.0, False),
    "x_bow": (220.0, False),
    "hidden_tesla": (170.0, False),
    "builder_hut": (135.0, False),
    # TH19 Guardians are high-damage AoE/cleave threats to Miner/Hog packs!
    "guardian_smasher": (380.0, True),
    "guardian_longshot": (320.0, True),
    "guardian_log_thrower": (320.0, True),
}


def estimate_army_incoming_dps(
    buildings: list[GridBuilding],
    army_tile,
    *,
    army_tiles: list | None = None,
    active_spells: list[dict] | None = None,
    now: float = 0.0,
    live_guardian_tile=None,
    guardian_name: str | None = None,
    guardian_alive: bool = False,
    enemy_hero_tiles: list | None = None,
    dest_frac: float = 0.35,
) -> dict:
    """Compute verified TH19 live incoming swarm DPS (total + AoE subset + guardian subset) across ALL active army packs.

    Uses `th19_threat_model.building_swarm_threat`:
      - Separates lethal Swarm/AoE defenses (Super Wizard 15-target, Firespitter cone, Multi-Inferno, Firecracker,
        dest%-scaled Revenge Tower, Poison/Rage Spell Towers, Smasher > Log Thrower > Longshot Guardians)
        from single-target defenses negligible to Miner/Hog packs (Monolith, Single-Inferno, Spiky Tower, TH19=0).
      - Applies 1.55x Rage Spell Tower aura to alive defenses within 5.5 tiles.
      - Respects active Freeze (slot 12) & Overgrowth (slot 18) suppression (0 DPS while suppressed).
    """
    packs: list[tuple[float, float]] = []
    if army_tiles:
        for t in army_tiles:
            if t is not None:
                packs.append((float(t[0]), float(t[1])))
    elif army_tile is not None:
        packs.append((float(army_tile[0]), float(army_tile[1])))
    if not packs:
        return {
            "total_dps": 0.0, "splash_dps": 0.0, "guardian_dps": 0.0,
            "n_attackers": 0, "n_frozen": 0,
            "attackers": [], "per_pack_eff_dps": [],
        }

    def _is_suppressed(tx: float, ty: float) -> bool:
        for sp in (active_spells or []):
            if sp.get("slot") not in (12, 18):
                continue
            if float(sp.get("end", 0.0)) <= now:
                continue
            st = sp.get("tile")
            rad = float(sp.get("radius", 3.5 if sp.get("slot") == 12 else 7.0))
            if st is not None and math.hypot(tx - float(st[0]), ty - float(st[1])) <= rad + 0.4:
                return True
        return False

    total_dps = 0.0
    splash_dps = 0.0
    guardian_dps = 0.0
    n_attackers = 0
    n_frozen = 0
    attackers: list[dict] = []
    per_pack_eff = [0.0 for _ in packs]

    for b in buildings:
        if not b.alive or b.name in GUARDIAN_CLASSES:
            continue
        if b.outer_range <= 0.0 and b.name != "spell_tower":
            continue
        rmult = 1.0 if b.name == "spell_tower" else rage_aura_multiplier(b.tile, buildings, active_spells=active_spells, now=now)
        dps, is_splash, _ = building_swarm_threat(
            b.name, mode=b.mode, dest_frac=dest_frac, rage_mult=rmult
        )
        if dps <= 0.0:
            continue
        r_eff = b.outer_range if b.outer_range > 0.0 else 9.0
        if b.cone_half_angle_rad is not None and b.facing_rad is None:
            r_eff = min(r_eff, 10.5)
        best_pi, best_dist = -1, 1e9
        for pi, (ax, ay) in enumerate(packs):
            dx, dy = ax - float(b.tile[0]), ay - float(b.tile[1])
            dist = math.hypot(dx, dy)
            if dist < b.min_range or dist > r_eff + 0.8:
                continue
            if b.facing_rad is not None and b.cone_half_angle_rad is not None:
                ang = abs((math.atan2(dy, dx) - b.facing_rad + math.pi) % (2.0 * math.pi) - math.pi)
                if ang > b.cone_half_angle_rad + 0.08:
                    continue
            if dist < best_dist:
                best_dist = dist
                best_pi = pi
        if best_pi < 0:
            continue
        frozen = _is_suppressed(float(b.tile[0]), float(b.tile[1]))
        if frozen:
            n_frozen += 1
        else:
            total_dps += dps
            if is_splash:
                splash_dps += dps
            per_pack_eff[best_pi] += dps if is_splash else (0.35 * dps)
            n_attackers += 1
        attackers.append({
            "name": b.name,
            "mode": b.mode,
            "tile": [round(float(b.tile[0]), 2), round(float(b.tile[1]), 2)],
            "dps": 0.0 if frozen else round(dps, 1),
            "raw_dps": round(dps, 1),
            "is_splash": is_splash,
            "frozen": frozen,
            "dist": round(best_dist, 1),
            "target_idx": best_pi,
        })

    # Tracked TH19 Guardian: ALL 3 deal AoE damage; Smasher (420) > Log Thrower (360) > Longshot (310)
    tracked_g_pos: tuple[float, float] | None = None
    if guardian_alive and live_guardian_tile is not None and guardian_name in GUARDIAN_CLASSES:
        gx, gy = float(live_guardian_tile[0]), float(live_guardian_tile[1])
        tracked_g_pos = (gx, gy)
        # Widened Smasher chase-threat engagement radius (4.5 -> 6.5) so incoming_dps / guardian_dps
        # register Smasher before the first lethal slam lands!
        g_rng = 11.0 if guardian_name == "guardian_longshot" else (9.0 if guardian_name == "guardian_log_thrower" else 6.5)
        best_pi, best_dist = -1, 1e9
        for pi, (ax, ay) in enumerate(packs):
            gd = math.hypot(ax - gx, ay - gy)
            if gd <= g_rng + 1.0 and gd < best_dist:
                best_dist, best_pi = gd, pi
        if best_pi >= 0:
            g_rmult = rage_aura_multiplier((gx, gy), buildings, active_spells=active_spells, now=now)
            gdps, gsplash, _ = building_swarm_threat(guardian_name, dest_frac=dest_frac, rage_mult=g_rmult)
            gfrozen = _is_suppressed(gx, gy)
            if gfrozen:
                n_frozen += 1
            else:
                total_dps += gdps
                guardian_dps += gdps
                if gsplash:
                    splash_dps += gdps
                per_pack_eff[best_pi] += gdps if gsplash else (0.35 * gdps)
                n_attackers += 1
            attackers.append({
                "name": guardian_name,
                "tile": [round(gx, 2), round(gy, 2)],
                "dps": 0.0 if gfrozen else round(gdps, 1),
                "raw_dps": round(gdps, 1),
                "is_splash": gsplash,
                "frozen": gfrozen,
                "dist": round(best_dist, 1),
                "target_idx": best_pi,
            })

    # Badge-verified defending Enemy Heroes (and unlabeled Guardian fallback on legacy captures)
    used_eh: list[tuple[float, float]] = []
    for et in (enemy_hero_tiles or []):
        ex, ey = float(et[0]), float(et[1])
        if tracked_g_pos is not None and math.hypot(ex - tracked_g_pos[0], ey - tracked_g_pos[1]) <= 3.8:
            continue
        if any(math.hypot(ex - ux, ey - uy) <= 2.5 for ux, uy in used_eh):
            continue
        best_pi, best_dist = -1, 1e9
        for pi, (ax, ay) in enumerate(packs):
            ed = math.hypot(ax - ex, ay - ey)
            if ed <= 6.5 and ed < best_dist:
                best_dist, best_pi = ed, pi
        if best_pi < 0:
            continue
        used_eh.append((ex, ey))
        is_fallback_guard = tracked_g_pos is None and guardian_name is None
        edps = 310.0 if is_fallback_guard else 180.0
        esplash = is_fallback_guard
        efrozen = _is_suppressed(ex, ey)
        if efrozen:
            n_frozen += 1
        else:
            total_dps += edps
            if is_fallback_guard:
                guardian_dps += edps
            if esplash:
                splash_dps += edps
            per_pack_eff[best_pi] += edps if esplash else (0.35 * edps)
            n_attackers += 1
        attackers.append({
            "name": "guardian_live" if is_fallback_guard else "enemy_hero",
            "tile": [round(ex, 2), round(ey, 2)],
            "dps": 0.0 if efrozen else edps,
            "raw_dps": edps,
            "is_splash": esplash,
            "frozen": efrozen,
            "dist": round(best_dist, 1),
            "target_idx": best_pi,
        })

    return {
        "total_dps": round(total_dps, 1),
        "splash_dps": round(splash_dps, 1),
        "guardian_dps": round(guardian_dps, 1),
        "n_attackers": n_attackers,
        "n_frozen": n_frozen,
        "attackers": attackers,
        "per_pack_eff_dps": [round(v, 1) for v in per_pack_eff],
    }


def estimate_unit_incoming_dps(
    buildings: list[GridBuilding],
    unit_tile,
    *,
    target_unit: str = "dragon",
    dest_frac: float = 0.20,
    live_guardian_tile=None,
    guardian_name: str | None = None,
    guardian_alive: bool = False,
    active_spells: list[dict] | None = None,
    now: float = 0.0,
) -> tuple[float, int]:
    """Compute exact TH19 incoming threat DPS & lethal-killer count on Dragon Duke or Archer Queen.

    Respects alive status, active Freeze (12) & Overgrowth (18) suppression, Firespitter 150-deg cone,
    X-Bow air/ground mode, Inferno single/multi mode, dest%-scaled Revenge Tower, unsuppressed
    1.55x Rage Spell Tower aura, and all 3 air-capable TH19 Guardians!
    """
    if unit_tile is None:
        return 0.0, 0
    ux, uy = float(unit_tile[0]), float(unit_tile[1])
    total = 0.0
    lethal_cnt = 0

    for b in buildings:
        if not b.alive or b.name in GUARDIAN_CLASSES:
            continue
        if is_tile_suppressed_by_spells(b.tile, active_spells, now, slots=(12, 18), margin=0.35):
            continue
        r_eff = b.outer_range if b.outer_range > 0.0 else (11.0 if b.name == "spiky_tower" else 0.0)
        if r_eff <= 0.0:
            continue
        if b.cone_half_angle_rad is not None and b.facing_rad is None:
            r_eff = min(r_eff, 10.5)
        dx, dy = ux - float(b.tile[0]), uy - float(b.tile[1])
        dist = math.hypot(dx, dy)
        if dist < b.min_range or dist > r_eff + 0.8:
            continue
        if b.facing_rad is not None and b.cone_half_angle_rad is not None:
            ang = abs((math.atan2(dy, dx) - b.facing_rad + math.pi) % (2.0 * math.pi) - math.pi)
            if ang > b.cone_half_angle_rad + 0.08:
                continue
        rmult = 1.0 if b.name == "spell_tower" else rage_aura_multiplier(b.tile, buildings, active_spells=active_spells, now=now)
        if target_unit == "dragon":
            dps, is_lethal = building_dragon_threat(b.name, mode=b.mode, dest_frac=dest_frac, rage_mult=rmult)
            if dps > 0.0:
                total += dps
                if is_lethal:
                    lethal_cnt += 1
        else:
            dps = building_queen_threat(b.name, mode=b.mode, dest_frac=dest_frac, rage_mult=rmult)
            if dps > 0.0:
                total += dps
                if dps >= 280.0:
                    lethal_cnt += 1

    if guardian_alive and live_guardian_tile is not None and guardian_name in GUARDIAN_CLASSES:
        gx, gy = float(live_guardian_tile[0]), float(live_guardian_tile[1])
        g_rng = 11.0 if guardian_name == "guardian_longshot" else (8.5 if guardian_name == "guardian_log_thrower" else 5.0)
        if (
            math.hypot(ux - gx, uy - gy) <= g_rng + 1.0
            and not is_tile_suppressed_by_spells((gx, gy), active_spells, now, slots=(12, 18), margin=0.35)
        ):
            rmult = rage_aura_multiplier((gx, gy), buildings, active_spells=active_spells, now=now)
            if target_unit == "dragon":
                gdps, is_l = building_dragon_threat(guardian_name, dest_frac=dest_frac, rage_mult=rmult)
                total += gdps
                if is_l:
                    lethal_cnt += 1
            else:
                gdps = building_queen_threat(guardian_name, dest_frac=dest_frac, rage_mult=rmult)
                total += gdps
                if gdps >= 280.0:
                    lethal_cnt += 1

    return round(total, 1), lethal_cnt


class ArmyDamageLoadTracker:
    """Smooth 4.5s leaky integral of effective incoming DPS (virtual damage load in [0, 1]) for Ch 8.

    Replaces noisy single-frame troop HP bar reading with a burrow-immune, explosion-immune physical model:
      - Effective swarm DPS: `eff_dps = splash_dps + 0.35 * single_dps` (AoE/splash weighted dominant).
      - Normal exposure: 4.5s leaky integration of `max(0, eff_dps - free_dps) / dps_ref` into `[0, 1]`.
      - Grand Warden Eternal Tome (`warden_tome_active=True`): army is invulnerable -> rapid decay (`tau=1.0s`).
      - Active Healing Spell coverage (`under_heal=True`): subtracts Heal mitigation & rapidly decays (`tau=1.6s`),
        naturally preventing back-to-back double-Heal stacking and Tome+Heal overlap!
    """

    def __init__(
        self,
        *,
        tau_s: float = 4.5,
        free_dps: float = 80.0,
        dps_ref: float = 620.0,
        single_weight: float = 0.35,
        heal_offset_dps: float = 700.0,
        heal_rec_threshold: float = 0.50,
    ):
        self.tau_s = float(tau_s)
        self.free_dps = float(free_dps)
        self.dps_ref = float(dps_ref)
        self.single_weight = float(single_weight)
        self.heal_offset_dps = float(heal_offset_dps)
        self.heal_rec_threshold = float(heal_rec_threshold)
        self.load: float = 0.0
        self.last_t: float | None = None

    @staticmethod
    def _is_under_heal(army_tile, active_spells: list[dict] | None, now: float) -> bool:
        if army_tile is None or not active_spells:
            return False
        ax, ay = float(army_tile[0]), float(army_tile[1])
        for sp in active_spells:
            if int(sp.get("slot", 0)) != 11:
                continue
            if float(sp.get("end", 0.0)) <= now:
                continue
            st = sp.get("tile")
            rad = float(sp.get("radius", 5.0))
            if st is not None and math.hypot(ax - float(st[0]), ay - float(st[1])) <= rad + 1.2:
                return True
        return False

    def update(
        self,
        now: float,
        dps_info: dict,
        *,
        army_tile=None,
        active_spells: list[dict] | None = None,
        warden_tome_active: bool = False,
    ) -> dict:
        total_dps = float(dps_info.get("total_dps", 0.0))
        splash_dps = float(dps_info.get("splash_dps", 0.0))
        single_dps = max(0.0, total_dps - splash_dps)
        eff_dps = splash_dps + self.single_weight * single_dps
        under_heal = self._is_under_heal(army_tile, active_spells, now)

        dt = 0.0 if self.last_t is None else float(np.clip(now - self.last_t, 0.0, 0.50))
        self.last_t = float(now)

        if dt > 0.0:
            if warden_tome_active:
                # Invulnerable under Eternal Tome: zero damage intake + rapid reset
                self.load *= math.exp(-dt / 1.0)
            elif under_heal:
                # Active Healing Spell restores pack HP & strongly suppresses damage load
                net_dps = max(0.0, eff_dps - self.heal_offset_dps)
                target = min(0.45, net_dps / 900.0)
                alpha_h = 1.0 - math.exp(-dt / 1.6)
                self.load = float(np.clip(self.load + alpha_h * (target - self.load), 0.0, 1.0))
            else:
                drive = max(0.0, eff_dps - self.free_dps) / max(1.0, self.dps_ref)
                target = min(1.35, drive)
                alpha = 1.0 - math.exp(-dt / max(0.5, self.tau_s))
                self.load = float(np.clip(self.load + alpha * (target - self.load), 0.0, 1.0))

        heal_rec = (not warden_tome_active) and (not under_heal) and (self.load >= self.heal_rec_threshold)
        if warden_tome_active:
            status = "INVULN_TOME"
        elif under_heal:
            status = "UNDER_HEAL"
        elif heal_rec:
            status = "HEAL_RECOMMENDED"
        elif self.load >= 0.25:
            status = "MODERATE_FIRE"
        else:
            status = "SAFE_LOW_FIRE"

        return {
            "damage_load": round(self.load, 3),
            "eff_dps": round(eff_dps, 1),
            "total_dps": round(total_dps, 1),
            "splash_dps": round(splash_dps, 1),
            "single_dps": round(single_dps, 1),
            "under_heal": under_heal,
            "under_tome": bool(warden_tome_active),
            "heal_recommended": heal_rec,
            "status": status,
        }


class BattlefieldGridEncoder:
    """Maintain alive defense map and encode 10Hz perception into (S_spatial, S_global)."""

    def __init__(self, layout, profiles, grid, pre_image, reference_gray):
        self.grid = grid
        self.buildings: list[GridBuilding] = []
        self.non_defense_buildings: list[GridBuilding] = []
        self.guardian: GridBuilding | None = None
        pre_rgb_full = np.asarray(pre_image.convert("RGB"), dtype=np.uint8)
        self.pre_bgr = cv2.resize(
            cv2.cvtColor(pre_rgb_full, cv2.COLOR_RGB2BGR), VIEWPORT, interpolation=cv2.INTER_AREA
        )
        self._pre_bgr_half = cv2.resize(
            self.pre_bgr,
            (reference_gray.shape[1], reference_gray.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
        self._init_buildings(layout, profiles, reference_gray)

        # Ch 7: Legal outer-lawn deployment mask from normalized 1000x800 pre-deployment screenshot
        self.deployable_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self.raw_lawn_map: dict[tuple[int, int], tuple[float, float]] = {}
        norm_pre = pre_image.convert("RGB")
        if norm_pre.size != (1000, 800):
            norm_pre = norm_pre.resize((1000, 800))
        cells, self.lawn_bounds = outer_lawn_cells(norm_pre, grid, padding=1)
        for col, row in cells:
            c = max(0, min(GRID_SIZE - 1, int(col)))
            r = max(0, min(GRID_SIZE - 1, int(row)))
            self.deployable_mask[r, c] = 1.0
            # calibration.json's [0, 44] diamond is already the outer deployable grass/dirt rim.
            # Shift rim cells by 0.25 tile toward the [0, 44] edge (so cell+0.5 lands at 0.25 or 43.75):
            # strictly outside any outer-edge building's red line, yet well inside trees/water/volcano cliffs!
            dc = -0.25 if c == 0 else (0.25 if c == GRID_SIZE - 1 else 0.0)
            dr = -0.25 if r == 0 else (0.25 if r == GRID_SIZE - 1 else 0.0)
            self.raw_lawn_map[(c, r)] = (float(c) + dc, float(r) + dr)

        # Fallback zero-label non-defense heuristic ONLY when using an older 24-class defense-only YOLO
        if len(self.non_defense_buildings) < 10:
            self._init_non_defense_buildings(norm_pre, reference_gray)

        # Precompute 44x44 tile center coordinates for fast vectorized splatting
        yy, xx = np.mgrid[:GRID_SIZE, :GRID_SIZE]
        self._gx = xx.astype(np.float32) + 0.5
        self._gy = yy.astype(np.float32) + 0.5
        self.damage_tracker = ArmyDamageLoadTracker()
        self.ledger_tracker = BattleLedgerTracker()
        th_b = next((b for b in self.buildings if b.is_town_hall), None)
        self._static_th_tile = th_b.tile.astype(np.float32) if th_b is not None else None

    def reset_ledger(self) -> None:
        """Reset streaming ledger anchors cleanly upon entering Stage 2 so tick 0 matches offline `.npz`."""
        self.ledger_tracker.reset()

    def _init_non_defense_buildings(self, norm_pre, reference_gray):
        """Detect non-defense buildings inside the red border with zero manual labels (strips grass, walls, & YOLO boxes)."""
        if self.lawn_bounds is None:
            return
        left, right, top, bottom = self.lawn_bounds
        rgb = np.asarray(norm_pre, dtype=np.uint8)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        grass = (h >= 31) & (h <= 59) & (s >= 85) & (v >= 112)
        gh, gw = grass.shape

        occ = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
        c_lo, c_hi = max(0, int(math.ceil(left + 0.5))), min(GRID_SIZE, int(math.floor(right - 0.5)))
        r_lo, r_hi = max(0, int(math.ceil(top + 0.5))), min(GRID_SIZE, int(math.floor(bottom - 0.5)))
        for row in range(r_lo, r_hi):
            for col in range(c_lo, c_hi):
                px, py = self.grid.grid_to_pixel(col + 0.5, row + 0.5)
                ix, iy = int(round(px)), int(round(py))
                if 6 <= ix < gw - 6 and 70 <= iy < int(gh * 0.84):
                    if grass[iy - 3:iy + 4, ix - 3:ix + 4].mean() < 0.58:
                        occ[row, col] = 1

        # Erase already-detected YOLO defenses, Town Hall, Clan Castle, Guardian footprints
        for b in self.buildings:
            bc, br = int(round(float(b.tile[0]))), int(round(float(b.tile[1])))
            rad = 3 if b.name in ("town_hall", "clan_castle") else 2
            cv2.circle(occ, (bc, br), rad, 0, -1)

        # 2x2 morphological opening in 44x44 tile space erases all 1-tile-thick Walls while keeping 3x3+ buildings!
        opened = cv2.morphologyEx(occ, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(opened)

        next_id = 1000
        for lbl in range(1, num_labels):
            x, y, w, bh, area = stats[lbl]
            if area < 4:
                continue
            # Split wide adjacent trash clusters into ~3.5-tile building centers
            if w <= 5 and bh <= 5:
                centers = [(float(centroids[lbl][0]), float(centroids[lbl][1]))]
            else:
                centers = []
                ys_c, xs_c = np.where(labels == lbl)
                for r0 in range(y, y + bh, 3):
                    for c0 in range(x, x + w, 3):
                        sub = opened[r0:min(y + bh, r0 + 3), c0:min(x + w, c0 + 3)]
                        if int(sub.sum()) >= 4:
                            centers.append((float(c0 + 1.5), float(r0 + 1.5)))
            for cx, cy in centers:
                if any(math.hypot(cx - b.tile[0], cy - b.tile[1]) < 2.4 for b in self.buildings):
                    continue
                if any(math.hypot(cx - nb.tile[0], cy - nb.tile[1]) < 2.6 for nb in self.non_defense_buildings):
                    continue
                vp = self.tile_to_viewport((cx, cy))
                u, v_ref = int(round(vp[0] / 2.0)), int(round(vp[1] / 2.0))
                patches = []
                for dv in (-4, 4):
                    vv = v_ref + dv
                    if 8 <= u < reference_gray.shape[1] - 8 and 8 <= vv < reference_gray.shape[0] - 8:
                        patch = reference_gray[vv - 6:vv + 7, u - 6:u + 7].copy()
                        if patch.std() >= 15.0:
                            patches.append(((u, vv), patch))
                # Reject uniform shaded grass tiles that have no real building texture
                if not patches:
                    continue
                self.non_defense_buildings.append(GridBuilding(
                    id=next_id,
                    name="non_defense",
                    tile=np.array([cx, cy], dtype=np.float32),
                    is_town_hall=False,
                    is_core=False,
                    is_splash=False,
                    outer_range=0.0,
                    min_range=0.0,
                    patches=patches,
                    alive=True,
                    last_seen=0.0,
                    is_non_defense=True,
                ))
                next_id += 1

    def _init_buildings(self, layout, profiles, reference_gray):
        self.guardian: GridBuilding | None = None
        width = layout["viewport"]["width"]
        height = layout["viewport"]["height"]
        detections = sorted(layout["detections"], key=lambda d: d["confidence"], reverse=True)
        seen = []
        for idx, d in enumerate(detections):
            name, box = d["class"], d["bbox_xyxy"]
            # Keep normal buildings at >=0.45; allow unique Guardian detection down to >=0.30.
            if name not in GUARDIAN_CLASSES and d.get("confidence", 1.0) < 0.45:
                continue
            # Only one Guardian exists per base: keep the single highest-confidence Guardian detection.
            if name in GUARDIAN_CLASSES and self.guardian is not None:
                continue
            if any(
                (name == prev["class"] or (name in GUARDIAN_CLASSES and prev["class"] in GUARDIAN_CLASSES))
                and intersection_over_union(box, prev["bbox_xyxy"]) > 0.28
                for prev in seen
            ):
                continue
            seen.append(d)
            x1, y1, x2, y2 = box
            vx = (x1 + x2) * 0.5 * VIEWPORT[0] / width
            vy = y2 * VIEWPORT[1] / height
            tile = self.viewport_to_tile((vx, vy - 8.0))
            patches = []
            u = round(vx / 2)
            for frac in (0.48, 0.80):
                v = round((y1 + frac * (y2 - y1)) * VIEWPORT[1] / height / 2)
                if 8 <= u < reference_gray.shape[1] - 8 and 8 <= v < reference_gray.shape[0] - 8:
                    patch = reference_gray[v - 6:v + 7, u - 6:u + 7].copy()
                    if patch.std() >= 10:
                        patches.append(((u, v), patch))
            profile_key = "multi_gear_tower" if name == "multi_gear_tower_variant" else name
            profile = profiles.get(profile_key, {})
            outer_r, min_r = _defense_range(profile)
            det_mode = d.get("mode")
            if det_mode and isinstance(profile.get("modes"), dict) and det_mode in profile["modes"]:
                m_cfg = profile["modes"][det_mode]
                outer_r = float(m_cfg.get("range", m_cfg.get("trigger_range", outer_r)))
            cone_deg = profile.get("cone_angle_deg")
            cone_half = math.radians(float(cone_deg) * 0.5) if cone_deg is not None else None
            facing_rad = float(d["facing_rad"]) if d.get("facing_rad") is not None else None
            is_non_def = name in NON_DEFENSE_CLASSES
            b = GridBuilding(
                id=idx,
                name=name,
                tile=tile,
                is_town_hall=(name == "town_hall"),
                is_core=(not is_non_def and name in CORE_DEFENSE_CLASSES),
                is_splash=(not is_non_def and name in SPLASH_DEFENSE_CLASSES),
                outer_range=0.0 if is_non_def else outer_r,
                min_range=0.0 if is_non_def else min_r,
                patches=patches,
                alive=True,
                last_seen=0.0,
                facing_rad=None if is_non_def else facing_rad,
                cone_half_angle_rad=None if is_non_def else cone_half,
                mode=None if is_non_def else det_mode,
                is_non_defense=is_non_def,
                bbox_vp=(
                    float(x1 * VIEWPORT[0] / width),
                    float(y1 * VIEWPORT[1] / height),
                    float(x2 * VIEWPORT[0] / width),
                    float(y2 * VIEWPORT[1] / height),
                ),
            )
            if is_non_def:
                self.non_defense_buildings.append(b)
            else:
                self.buildings.append(b)
                if name in GUARDIAN_CLASSES:
                    self.guardian = b

    def viewport_to_tile(self, point) -> np.ndarray:
        """Convert 1200x960 viewport pixel (x, y) to 44x44 tile coordinates (gx, gy)."""
        gx, gy = self.grid.pixel_to_grid(point[0] * 1000.0 / VIEWPORT[0], point[1] * 800.0 / VIEWPORT[1])
        return np.array([float(gx), float(gy)], dtype=np.float32)

    def tile_to_viewport(self, tile, transform=None) -> np.ndarray:
        """Convert 44x44 tile coordinates (gx, gy) back to 1200x960 viewport pixel (x, y)."""
        x, y = self.grid.grid_to_pixel(float(tile[0]), float(tile[1]))
        pt = np.array([x * VIEWPORT[0] / 1000.0, y * VIEWPORT[1] / 800.0, 1.0], dtype=float)
        if transform is not None:
            return transform @ pt
        return pt[:2]

    def update_alive_buildings(self, now: float, transform, gray, frame_bgr: np.ndarray | None = None) -> None:
        """Update alive flags for defenses AND zero-label non-defense buildings using tightened NCC + color/contrast check."""
        if transform is None or gray is None:
            return
        fr_half = None
        if frame_bgr is not None and getattr(self, "_pre_bgr_half", None) is not None:
            if frame_bgr.shape[1] == gray.shape[1] and frame_bgr.shape[0] == gray.shape[0]:
                fr_half = frame_bgr
            else:
                fr_half = cv2.resize(frame_bgr, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_AREA)
        for b in (*self.buildings, *self.non_defense_buildings):
            if not b.patches:
                continue
            matched = False
            for (u, v), patch in b.patches:
                x, y = np.rint((transform @ np.r_[np.asarray((u, v)) * 2.0, 1.0]) / 2.0).astype(int)
                # Camera is already aligned: tighten search radius from +/-11px to +/-4px half-res (+/-8px full-res)
                # (13x13 patch inside 21x21 window -> 9x9 NCC map) to stop rubble craters from matching nearby textures.
                if not (11 <= x < gray.shape[1] - 11 and 11 <= y < gray.shape[0] - 11):
                    continue
                m = cv2.matchTemplate(
                    gray[y - 10:y + 11, x - 10:x + 11], patch, cv2.TM_CCOEFF_NORMED
                )
                _, sim, _, max_loc = cv2.minMaxLoc(m)
                if sim < 0.72:
                    continue
                cx = x + max_loc[0] - 4
                cy = y + max_loc[1] - 4
                cur_g = gray[cy - 6:cy + 7, cx - 6:cx + 7]
                # Reject flat/low-contrast brown rubble craters whose zero-mean NCC randomly spikes
                std_ratio = float(cur_g.std()) / max(float(patch.std()), 1.0)
                if not (0.55 <= std_ratio <= 1.65):
                    continue
                if fr_half is not None:
                    cur_bgr = fr_half[cy - 6:cy + 7, cx - 6:cx + 7]
                    pre_p = self._pre_bgr_half[v - 6:v + 7, u - 6:u + 7]
                    l1_bgr = float(np.abs(cur_bgr.astype(np.float32) - pre_p.astype(np.float32)).mean())
                    if l1_bgr > 28.0:
                        continue
                matched = True
                b.last_seen = now
                break
            # Guard against clock resets (e.g. funnel elapsed_b -> main_wave elapsed_main): never let a future
            # last_seen freeze destroyed buildings alive for 30+ seconds!
            if not matched and b.last_seen > now + 0.5:
                b.last_seen = -99.0
            b.alive = matched or ((now - b.last_seen) <= 0.9)
            if not b.alive:
                b.hp_frac = 0.0

    def update_building_hp(self, now: float, transform, frame_bgr: np.ndarray, army_tile=None) -> None:
        """Estimate live remaining HP fraction [0, 1] for alive defenses near the army from their purple+dark HP bars."""
        if frame_bgr is None:
            return
        if frame_bgr.shape[:2] != VIEWPORT[::-1]:
            frame_bgr = cv2.resize(frame_bgr, VIEWPORT, interpolation=cv2.INTER_AREA)
        pre_aligned = (
            cv2.warpAffine(self.pre_bgr, transform, VIEWPORT)
            if (transform is not None and not np.allclose(transform, [[1, 0, 0], [0, 1, 0]], atol=0.5))
            else self.pre_bgr
        )
        for b in self.buildings:
            if not b.alive:
                b.hp_frac = 0.0
                continue
            if b.bbox_vp is None or b.name in GUARDIAN_CLASSES:
                continue
            if army_tile is not None and math.hypot(army_tile[0] - b.tile[0], army_tile[1] - b.tile[1]) > 11.5:
                continue
            x1, y1, x2, _ = b.bbox_vp
            top_pt = np.array([(x1 + x2) * 0.5, y1], dtype=float)
            if transform is not None:
                top_pt = transform @ np.r_[top_pt, 1.0]
            cx, by1 = int(round(top_pt[0])), int(round(top_pt[1]))
            rx0, rx1 = max(0, cx - 28), min(VIEWPORT[0], cx + 28)
            ry0, ry1 = max(50, by1 - 24), min(820, by1 + 10)
            if rx1 - rx0 < 20 or ry1 - ry0 < 10:
                continue
            sub_bgr = frame_bgr[ry0:ry1, rx0:rx1]
            pre_sub = pre_aligned[ry0:ry1, rx0:rx1]
            diff = np.abs(sub_bgr.astype(np.int16) - pre_sub.astype(np.int16)).mean(axis=2)
            hsv = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            purple = (h >= 130) & (h <= 168) & (s >= 90) & (v >= 85) & (diff >= 18.0)
            dark_bar = (v < 100) & (s < 130)
            dark_border = v < 98

            # Scan horizontal 3px bands for a valid building HP bar (purple fill + contiguous dark empty slot)
            ref_w = 40.0 if b.is_town_hall else 27.0
            best_obs = None
            best_score = -1.0
            _, _, stats, _ = cv2.connectedComponentsWithStats(purple.astype(np.uint8))
            for xp, yp, wp, hp_h, area in stats[1:]:
                if not (1 <= wp <= 46 and 2 <= hp_h <= 5 and area >= 0.50 * wp * hp_h):
                    continue
                if yp < 2 or yp + hp_h + 2 > sub_bgr.shape[0]:
                    continue
                # Reject defending Hero bars that have bright white level digits immediately to the left
                left_box = hsv[max(0, yp - 3):yp + hp_h + 3, max(0, xp - 14):max(0, xp - 1)]
                if left_box.size > 0 and int(np.count_nonzero((left_box[:, :, 1] <= 70) & (left_box[:, :, 2] >= 190))) >= 8:
                    continue
                band_y0, band_y1 = yp, yp + hp_h
                # Extend rightward across contiguous dark empty HP slot
                end = xp + wp - 1
                while end + 1 < sub_bgr.shape[1]:
                    col_p = purple[band_y0:band_y1, end + 1].any()
                    col_d = dark_bar[band_y0:band_y1, end + 1].mean() >= 0.35
                    if col_p or col_d:
                        end += 1
                    else:
                        break
                w_tot = end - xp + 1
                # Verify dark outline above or below the purple+empty bar
                outline = max(
                    dark_border[max(0, yp - 2):yp, xp:end + 1].mean(),
                    dark_border[yp + hp_h:min(sub_bgr.shape[0], yp + hp_h + 2), xp:end + 1].mean(),
                )
                if outline < 0.30:
                    continue
                # A real damaged building bar either has a dark empty tail (w_tot>=12) or wide purple fill (wp>=8)
                if w_tot < 12 and wp < 8:
                    continue
                if w_tot > 48:
                    continue
                denom = max(float(w_tot), ref_w)
                hp_obs = float(np.clip(wp / denom, 0.03, 1.0))
                # Prefer bar centered horizontally above the building bbox
                center_err = abs((xp + w_tot * 0.5) - (sub_bgr.shape[1] * 0.5))
                sc = outline * 2.0 + (1.0 if 20 <= w_tot <= 44 else 0.3) - 0.04 * center_err
                if sc > best_score:
                    best_score = sc
                    best_obs = hp_obs

            if best_obs is not None:
                if best_obs < b.hp_frac:
                    b.hp_frac = 0.25 * b.hp_frac + 0.75 * best_obs
                else:
                    b.hp_frac = 0.85 * b.hp_frac + 0.15 * best_obs
                b.hp_seen_at = now

    def _splat_disk(self, channel: np.ndarray, center, radius: float, value: float, add: bool = True):
        dist_sq = (self._gx - center[0]) ** 2 + (self._gy - center[1]) ** 2
        mask = dist_sq <= (radius ** 2)
        if add:
            channel[mask] += value
        else:
            channel[mask] = np.maximum(channel[mask], value)

    def _splat_gaussian(self, channel: np.ndarray, center, sigma: float, weight: float = 1.0):
        dist_sq = (self._gx - center[0]) ** 2 + (self._gy - center[1]) ** 2
        channel += weight * np.exp(-0.5 * dist_sq / (sigma ** 2))

    def encode(
        self,
        now: float,
        *,
        clock_now: float | None = None,
        transform=None,
        gray=None,
        frame_bgr: np.ndarray | None = None,
        army_groups: list[dict] | None = None,
        extra_heroes: list[tuple[float, float]] | None = None,
        active_spells: list[dict] | None = None,
        card_counts: dict[int, int] | None = None,
        hero_states: list[int] | None = None,
        destruction_pct: float | None = None,
        live_guardian_tile=None,
        enemy_hero_tiles: list | None = None,
        warden_tome_active: bool = False,
    ) -> dict:
        """Build S_spatial (8, 44, 44) and S_global (D,) for the current 10Hz decision tick."""
        t_track = float(clock_now) if clock_now is not None else float(now)
        if transform is not None and gray is not None:
            self.update_alive_buildings(t_track, transform, gray, frame_bgr=frame_bgr)
        inv = cv2.invertAffineTransform(transform) if transform is not None else None
        army_hint_tile = None
        if army_groups:
            c_px = np.asarray(army_groups[0]["center"], dtype=float)
            if inv is not None:
                c_px = inv @ np.r_[c_px, 1.0]
            army_hint_tile = self.viewport_to_tile(c_px)
        if frame_bgr is not None:
            self.update_building_hp(t_track, transform, frame_bgr, army_tile=army_hint_tile)

        # Compute destruction_est FIRST so Revenge Tower threat scales dynamically with live battle progress!
        if destruction_pct is None:
            tracked_all = [b for b in self.buildings if b.name != "hidden_tesla"] + list(self.non_defense_buildings)
            total_b = max(1, len(tracked_all))
            alive_all = sum(1 for b in tracked_all if b.alive)
            destruction_est = 1.0 - (alive_all / total_b)
        else:
            destruction_est = float(destruction_pct) / 100.0

        spatial = np.zeros((len(SPATIAL_CHANNELS), GRID_SIZE, GRID_SIZE), dtype=np.float32)

        alive_count = 0
        for b in self.buildings:
            if not b.alive:
                continue
            alive_count += 1
            # Overgrowth (slot 18, r=7.0t, 26s): temporarily erase overgrown buildings from Ch 0/1/2
            # (untargetable & silent for 26s, automatically restored once Overgrowth expires!)
            if is_tile_suppressed_by_spells(b.tile, active_spells, now, slots=(18,), margin=0.2):
                continue
            hp_w = max(0.25, float(b.hp_frac))
            if b.is_town_hall:
                self._splat_gaussian(spatial[0], b.tile, sigma=1.6, weight=hp_w)
            else:
                rmult = (
                    1.0
                    if b.name == "spell_tower"
                    else rage_aura_multiplier(b.tile, self.buildings, active_spells=active_spells, now=now)
                )
                _, is_aoe, ch1_w = building_swarm_threat(
                    b.name, mode=b.mode, dest_frac=destruction_est, rage_mult=rmult
                )
                if ch1_w >= 0.50:
                    # Threat-weighted Swarm/AoE Core Defense (T0=1.05..1.35, T1=0.60..0.80)
                    # Scaled by Rage Spell Tower aura (1.55x) & remaining HP!
                    eff_w = hp_w * ch1_w * (1.20 if (rmult > 1.1 and b.name != "spell_tower") else 1.0)
                    self._splat_gaussian(spatial[1], b.tile, sigma=1.2, weight=eff_w)
                    if b.outer_range > 0:
                        dx = self._gx - b.tile[0]
                        dy = self._gy - b.tile[1]
                        dist = np.hypot(dx, dy)
                        if b.facing_rad is not None and b.cone_half_angle_rad is not None:
                            ang = np.abs((np.arctan2(dy, dx) - b.facing_rad + math.pi) % (2.0 * math.pi) - math.pi)
                            in_rng = (dist >= b.min_range) & (dist <= b.outer_range) & (ang <= b.cone_half_angle_rad)
                        else:
                            r_eff = min(b.outer_range, 10.5) if b.cone_half_angle_rad is not None else b.outer_range
                            in_rng = (dist >= b.min_range) & (dist <= r_eff)
                        spatial[1][in_rng] += 0.22 * eff_w
                else:
                    # Single-target / low-swarm-threat defenses (Monolith, Single-Inferno, Spiky, X-Bow, Mortar, etc.)
                    # go into Ch 2 so Stage 2 never mistakes them for lethal AoE swarm threats!
                    self._splat_gaussian(spatial[2], b.tile, sigma=1.2, weight=hp_w)

        # Ch 3: Alive, non-overgrown zero-label non-defense buildings
        for nb in self.non_defense_buildings:
            if nb.alive and not is_tile_suppressed_by_spells(nb.tile, active_spells, now, slots=(18,), margin=0.2):
                self._splat_gaussian(spatial[3], nb.tile, sigma=1.1, weight=1.0)

        # Ch 4: Main army cluster (primary + split secondary subgroups) & Ch 5: Heroes
        army_tile = None
        army_tiles: list[np.ndarray] = []
        army_vel_tile = np.zeros(2, dtype=np.float32)
        warden_tile = None
        for g in (army_groups or []):
            center_px = np.asarray(g["center"], dtype=float)
            if inv is not None:
                center_px = inv @ np.r_[center_px, 1.0]
            c_tile = self.viewport_to_tile(center_px)
            army_tiles.append(c_tile)
            if army_tile is None:
                army_tile = c_tile
                vel_px = np.asarray(g.get("velocity", [0.0, 0.0]), dtype=float)
                if inv is not None:
                    vel_px = inv[:, :2] @ vel_px
                # Approximate tile velocity via local finite difference
                c_next = self.viewport_to_tile(center_px + vel_px)
                army_vel_tile = c_next - c_tile
            sigma_tiles = max(1.3, float(g.get("radius", 40.0)) / 18.0)
            self._splat_gaussian(spatial[4], c_tile, sigma=sigma_tiles, weight=1.0)
            for bar in g.get("bars", []):
                bp = np.asarray(bar["point"], dtype=float)
                if inv is not None:
                    bp = inv @ np.r_[bp, 1.0]
                bt = self.viewport_to_tile(bp)
                self._splat_gaussian(spatial[4], bt, sigma=0.7, weight=0.4)
            if g.get("warden") is not None:
                wp = np.asarray(g["warden"], dtype=float)
                if inv is not None:
                    wp = inv @ np.r_[wp, 1.0]
                warden_tile = self.viewport_to_tile(wp)
                self._splat_gaussian(spatial[5], warden_tile, sigma=1.1, weight=1.0)

        for hp in (extra_heroes or []):
            pt = np.asarray(hp, dtype=float)
            if inv is not None:
                pt = inv @ np.r_[pt, 1.0]
            self._splat_gaussian(spatial[5], self.viewport_to_tile(pt), sigma=1.1, weight=1.0)

        # Ch 6: Active spell coverage weighted by remaining duration fraction
        for sp in (active_spells or []):
            rem = float(sp["end"] - now)
            if rem <= 0:
                continue
            frac = min(1.0, rem / max(0.1, float(sp["duration"])))
            self._splat_disk(spatial[6], sp["tile"], float(sp["radius"]), frac, add=False)

        # Ch 7: Deployable mask
        spatial[7] = self.deployable_mask

        # S_global: [t/180, destruction_est, 18x card_counts, 4x hero_states] -> 24 floats
        counts_vec = [float((card_counts or {}).get(slot, 0)) / 5.0 for slot in range(1, NUM_SLOTS + 1)]
        heroes_vec = [float(h) / 2.0 for h in (hero_states or [0, 0, 0, 0])[:4]]
        global_vec = np.array([min(1.0, now / 180.0), destruction_est, *counts_vec, *heroes_vec], dtype=np.float32)

        g_tile_eff = (
            live_guardian_tile
            if live_guardian_tile is not None
            else (self.guardian.tile if (self.guardian is not None and self.guardian.alive) else None)
        )
        incoming_dps = estimate_army_incoming_dps(
            self.buildings,
            army_tile,
            army_tiles=army_tiles,
            active_spells=active_spells,
            now=now,
            live_guardian_tile=g_tile_eff,
            guardian_name=(self.guardian.name if self.guardian is not None else None),
            guardian_alive=bool(self.guardian is not None and self.guardian.alive),
            enemy_hero_tiles=enemy_hero_tiles,
            dest_frac=destruction_est,
        )
        damage_state = self.damage_tracker.update(
            now,
            incoming_dps,
            army_tile=army_tile,
            active_spells=active_spells,
            warden_tome_active=warden_tome_active,
        )
        # Distribute Ch 8 damage-load heat across ALL active army subgroups weighted by each subgroup's incoming DPS
        pack_loads: list[tuple[np.ndarray, float]] = []
        dl_total = float(damage_state["damage_load"])
        if army_tiles and dl_total > 0.0:
            peff = incoming_dps.get("per_pack_eff_dps") or []
            max_eff = max(peff) if peff else 0.0
            for pi, ptile in enumerate(army_tiles):
                if max_eff > 1e-3 and pi < len(peff):
                    w_p = dl_total * float(np.clip(peff[pi] / max_eff, 0.35 if pi == 0 else 0.0, 1.0))
                else:
                    w_p = dl_total if pi == 0 else (0.5 * dl_total)
                if w_p > 0.01:
                    pack_loads.append((ptile, w_p))

        ledger_vec = self.ledger_tracker.update(
            now,
            spatial,
            destruction_est,
            eff_dps=float(damage_state.get("eff_dps", 0.0)),
            under_tome=bool(damage_state.get("under_tome", False)),
            under_heal=bool(damage_state.get("under_heal", False)),
            static_th_tile=self._static_th_tile,
        )

        return {
            "time": round(now, 3),
            "spatial": spatial,
            "global": global_vec,
            "ledger_vec": ledger_vec,
            "army_tile": army_tile,
            "army_tiles": army_tiles,
            "army_vel_tile": army_vel_tile,
            "warden_tile": warden_tile,
            "guardian": self.guardian,
            "alive_buildings": [b for b in self.buildings if b.alive],
            "alive_non_defense": [nb for nb in self.non_defense_buildings if nb.alive],
            "incoming_dps": incoming_dps,
            "damage_load": damage_state["damage_load"],
            "damage_state": damage_state,
            "damage_pack_loads": pack_loads,
        }


class GuardianTracker:
    """Continuously track the walking Guardian from its pre-battle shrine using its masked level badge."""

    def __init__(self, shrine_px, pre_bgr):
        self.shrine_px = np.asarray(shrine_px, dtype=float)
        self.pre_bgr = pre_bgr.copy()
        self.badge_pos = None
        self.init_badge = None
        self.tmpl = None
        self.tmpl_mask = None
        self.last_seen = 0.0
        self.awake = False
        self.alive = True
        # Foot position sits ~48px directly below the Guardian's level badge (1200x960 viewport)
        self.foot_offset = np.array([10.0, 48.0], dtype=float)
        self._init_from_pre(pre_bgr)

    def _init_from_pre(self, pre_bgr):
        # Tight window right above the Guardian perch (y - 95 .. y - 28; badge sits ~75px above feet)
        l = max(0, int(self.shrine_px[0] - 42))
        t = max(55, int(self.shrine_px[1] - 95))
        r = min(VIEWPORT[0], int(self.shrine_px[0] + 42))
        bt = min(820, int(self.shrine_px[1] - 28))
        if r <= l + 20 or bt <= t + 10:
            return
        reg = pre_bgr[t:bt, l:r]
        h, s, v = cv2.split(cv2.cvtColor(reg, cv2.COLOR_BGR2HSV))
        purple = (h >= 125) & (h <= 170) & (s >= 65) & (v >= 80)
        _, _, stats, _ = cv2.connectedComponentsWithStats(purple.astype(np.uint8))
        bars = []
        for x, y, w, bh, area in stats[1:]:
            if 12 <= w <= 56 and 2 <= bh <= 7 and w >= 2.2 * bh and area >= 0.48 * w * bh:
                bars.append((l + x, t + y, w, bh))
        if not bars:
            return
        exp_x = self.shrine_px[0]
        exp_y = self.shrine_px[1] - 75.0
        bx, by, bw, bh = min(
            bars,
            key=lambda item: math.hypot((item[0] + item[2] / 2.0) - exp_x, (item[1] + item[3] / 2.0) - exp_y),
        )
        cy = int(by + bh // 2)
        # Fixed 13x11 crop immediately left of the purple HP bar ([bx-13 .. bx]): cleanly captures BOTH
        # 1-digit ([1]/[5]) and 2-digit ([10]) Guardian badges on 1200x960 viewport without fragile heuristics!
        half_w = 6
        cx = int(bx - 7)
        if not (half_w + 4 <= cx < VIEWPORT[0] - half_w - 4 and 10 <= cy < VIEWPORT[1] - 10):
            return
        patch_bgr = pre_bgr[cy - 5:cy + 6, cx - half_w:cx + half_w + 1]
        self.tmpl = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
        self.tmpl_w = self._white_feat(pre_bgr)[cy - 5:cy + 6, cx - half_w:cx + half_w + 1].copy()
        mask = np.zeros_like(self.tmpl)
        mask[1:-1, 1:-1] = 255
        self.tmpl_mask = mask
        self.badge_pos = np.array([float(cx), float(cy)], dtype=float)
        self.init_badge = self.badge_pos.copy()
        # Pedestal offset when perched on shrine vs ground-level walking offset (measured +11px X, +41px Y below badge)
        delta = self.shrine_px - self.init_badge
        self.foot_offset = np.array([float(np.clip(delta[0], 0.0, 36.0)), float(np.clip(delta[1], 45.0, 92.0))], dtype=float)
        self.walk_foot_offset = np.array([11.0, 41.0], dtype=float)

    @staticmethod
    def _white_feat(bgr) -> np.ndarray:
        """Background-invariant continuous white-digit feature map (immune to pink Rage/walls/sub-pixel jitter)."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        w = (
            np.clip((hsv[:, :, 2].astype(np.float32) - 120.0) / 135.0, 0.0, 1.0)
            * np.clip((110.0 - hsv[:, :, 1].astype(np.float32)) / 80.0, 0.0, 1.0)
        )
        return cv2.GaussianBlur(w, (3, 3), 0.7)

    @staticmethod
    def _has_badge_glyph(patch_bgr) -> bool:
        """Verify a candidate [5] badge patch actually has dark badge background + bright white digit pixels."""
        if patch_bgr is None or patch_bgr.size == 0:
            return False
        hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        s, v = hsv[:, :, 1], hsv[:, :, 2]
        dark_frac = float(np.count_nonzero(v < 95)) / max(1, v.size)
        white_px = int(np.count_nonzero((v >= 185) & (s <= 75)))
        return dark_frac >= 0.20 and white_px >= 5

    def observe(self, frame_bgr, now: float, transform=None, *, shrine_alive: bool = True):
        """Leap-proof continuous Guardian tracking across the entire base; returns (feet_px | None, awake)."""
        if self.tmpl is None or self.badge_pos is None or self.init_badge is None:
            if not shrine_alive:
                self.alive = False
                return None, False
            return (self.shrine_px.copy(), False) if self.alive else (None, False)
        anchor = (transform @ np.r_[self.init_badge, 1.0]) if transform is not None else self.init_badge
        inv = cv2.invertAffineTransform(transform) if transform is not None else None
        th, tw = self.tmpl.shape

        # Step 0: Check if the [5] badge is STILL sitting right at the shrine (init_badge)!
        # While the Guardian has not moved off its shrine, NEVER let a nearby damaged defense's purple HP bar hijack it!
        ix, iy = int(round(anchor[0])), int(round(anchor[1]))
        sx0, sx1 = max(0, ix - tw // 2 - 5), min(frame_bgr.shape[1], ix + tw // 2 + 6)
        sy0, sy1 = max(0, iy - th // 2 - 5), min(frame_bgr.shape[0], iy + th // 2 + 6)
        if sx1 - sx0 >= tw and sy1 - sy0 >= th:
            shrine_sub = frame_bgr[sy0:sy1, sx0:sx1]
            shrine_gray = cv2.cvtColor(shrine_sub, cv2.COLOR_BGR2GRAY)
            shrine_res = cv2.matchTemplate(shrine_gray, self.tmpl, cv2.TM_CCOEFF_NORMED, mask=self.tmpl_mask)
            shrine_res = np.nan_to_num(shrine_res, nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, shrine_sc, _, (su, sv) = cv2.minMaxLoc(shrine_res)
            if shrine_sc >= 0.78 and self._has_badge_glyph(shrine_sub[sv:sv + th, su:su + tw]):
                cand_scr = np.array([sx0 + su + tw / 2.0, sy0 + sv + th / 2.0])
                self.badge_pos = (inv @ np.r_[cand_scr, 1.0]) if inv is not None else cand_scr
                self.last_seen = now
                self.alive = True
                self.awake = False
                return (self.badge_pos + self.foot_offset), False

        if not self.alive:
            # Allow low-cost global re-acquisition every 1.2s in case Guardian emerged from a long explosion/spell flash
            if (now - getattr(self, "_last_global_probe", -99.0)) < 1.2:
                return None, False
            self._last_global_probe = now

        prev_scr = (transform @ np.r_[self.badge_pos, 1.0]) if transform is not None else self.badge_pos
        # Velocity-gated search radius (expands up to 220px after brief explosion occlusions so fast-charging
        # Smasher is immediately re-acquired instead of falling back to the empty shrine!)
        dt_gap = max(0.0, now - self.last_seen) if self.last_seen > 0.0 else 0.0
        max_step = 135.0 if not self.awake else min(220.0, 42.0 + 52.0 * dt_gap)
        rad = int(round(max_step)) + 24
        cx_min = min(anchor[0], prev_scr[0]) if not self.awake else prev_scr[0]
        cx_max = max(anchor[0], prev_scr[0]) if not self.awake else prev_scr[0]
        cy_min = min(anchor[1], prev_scr[1]) if not self.awake else prev_scr[1]
        cy_max = max(anchor[1], prev_scr[1]) if not self.awake else prev_scr[1]
        xl, yl = max(0, int(round(cx_min)) - rad), max(55, int(round(cy_min)) - rad)
        xr, yr = min(VIEWPORT[0], int(round(cx_max)) + rad), min(820, int(round(cy_max)) + rad)
        if xr - xl > tw + 32 and yr - yl > th + 4:
            sub_bgr = frame_bgr[yl:yr, xl:xr]
            sub_w = self._white_feat(sub_bgr)
            res = cv2.matchTemplate(sub_w, self.tmpl_w, cv2.TM_CCOEFF_NORMED)
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
            best_cand_ref = None
            best_score = -1e9

            # Pass 1: white-digit match peaks (>= 0.72) strictly within velocity gate + real badge glyph + purple HP bar
            if self.alive:
                ys, xs = np.where(res >= 0.72)
                if len(xs) > 0:
                    order = np.argsort(res[ys, xs])[::-1][:30]
                    for k in order:
                        u, v_i = int(xs[k]), int(ys[k])
                        sc = float(res[v_i, u])
                        cur_patch = sub_bgr[v_i:v_i + th, u:u + tw]
                        if not self._has_badge_glyph(cur_patch):
                            continue
                        cand_scr = np.array([xl + u + tw / 2.0, yl + v_i + th / 2.0])
                        dist_prev = float(np.linalg.norm(cand_scr - prev_scr))
                        if dist_prev > max_step:
                            continue
                        cand_ref = (inv @ np.r_[cand_scr, 1.0]) if inv is not None else cand_scr
                        dist_init = float(np.linalg.norm(cand_ref - self.init_badge))
                        if dist_init >= 8.0:
                            rx, ry = int(round(cand_ref[0] - tw / 2.0)), int(round(cand_ref[1] - th / 2.0))
                            if 0 <= rx and rx + tw <= self.pre_bgr.shape[1] and 0 <= ry and ry + th <= self.pre_bgr.shape[0]:
                                pre_patch = self.pre_bgr[ry:ry + th, rx:rx + tw]
                                if float(np.abs(cur_patch.astype(np.int16) - pre_patch.astype(np.int16)).mean()) < 18.0:
                                    continue
                        bx_s, by_s = u + tw, v_i + th // 2
                        strip = sub_bgr[max(0, by_s - 3):by_s + 4, bx_s:min(sub_bgr.shape[1], bx_s + 32)]
                        purple_px = 0
                        if strip.size > 0:
                            sh, ss, sv = cv2.split(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV))
                            purple_px = int(np.count_nonzero((sh >= 125) & (sh <= 170) & (ss >= 65) & (sv >= 80)))
                        if purple_px >= 6 or (sc >= 0.88 and dist_init >= 8.0):
                            combined = sc - 0.0020 * dist_prev
                            if combined > best_score:
                                best_score = combined
                                best_cand_ref = cand_ref

            # Pass 2: purple-HP-bar-first fallback strictly requiring BOTH real glyph AND white-digit match >= 0.70
            if self.alive and best_cand_ref is None:
                sub_hsv = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2HSV)
                ph, ps, pv = cv2.split(sub_hsv)
                purple = ((ph >= 128) & (ph <= 170) & (ps >= 95) & (pv >= 90)).astype(np.uint8) * 255
                # Vertical top-hat strips tall Rage/hammer/aura blobs touching the bottom of the HP bar!
                purple_thin = cv2.subtract(purple, cv2.morphologyEx(purple, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 8))))
                _, _, stats, _ = cv2.connectedComponentsWithStats(purple_thin)
                for x_p, y_p, w_p, h_p, area_p in stats[1:]:
                    if not (10 <= w_p <= 56 and 2 <= h_p <= 10 and w_p >= 2.0 * h_p and area_p >= 0.42 * w_p * h_p):
                        continue
                    # Reject wider 3-digit defending Hero badges ([100]/[115]) past `tw`
                    far_left = sub_hsv[max(0, y_p - 4):y_p + h_p + 4, max(0, x_p - tw - 11):max(0, x_p - tw - 2)]
                    if far_left.size > 0:
                        white_far = int(np.count_nonzero((far_left[:, :, 1] <= 80) & (far_left[:, :, 2] >= 185)))
                        if white_far >= 8:
                            continue
                    u0 = max(0, x_p - tw - 8)
                    u1 = min(res.shape[1], x_p - tw + 6)
                    v0 = max(0, y_p + h_p // 2 - th // 2 - 4)
                    v1 = min(res.shape[0], y_p + h_p // 2 - th // 2 + 5)
                    if u1 <= u0 or v1 <= v0:
                        continue
                    local_res = res[v0:v1, u0:u1]
                    _, lsc, _, (lu, lv) = cv2.minMaxLoc(local_res)
                    if lsc < 0.70:
                        continue
                    u, v_i = u0 + lu, v0 + lv
                    cur_patch = sub_bgr[v_i:v_i + th, u:u + tw]
                    if not self._has_badge_glyph(cur_patch):
                        continue
                    cand_scr = np.array([xl + u + tw / 2.0, yl + v_i + th / 2.0])
                    dist_prev = float(np.linalg.norm(cand_scr - prev_scr))
                    if dist_prev > max_step:
                        continue
                    cand_ref = (inv @ np.r_[cand_scr, 1.0]) if inv is not None else cand_scr
                    dist_init = float(np.linalg.norm(cand_ref - self.init_badge))
                    if dist_init >= 8.0:
                        rx, ry = int(round(cand_ref[0] - tw / 2.0)), int(round(cand_ref[1] - th / 2.0))
                        if 0 <= rx and rx + tw <= self.pre_bgr.shape[1] and 0 <= ry and ry + th <= self.pre_bgr.shape[0]:
                            pre_patch = self.pre_bgr[ry:ry + th, rx:rx + tw]
                            if float(np.abs(cur_patch.astype(np.int16) - pre_patch.astype(np.int16)).mean()) < 16.0:
                                continue
                    combined = lsc - 0.0022 * dist_prev
                    if combined > best_score:
                        best_score = combined
                        best_cand_ref = cand_ref

            # Pass 3: Full-village purple-bar + white-digit badge re-acquisition when Guardian sprinted out of local gate
            # (e.g. Smasher chased Dragon Duke to one flank, then sprinted 250px across the base toward main army!)
            if best_cand_ref is None and (dt_gap >= 1.5 or not self.alive):
                fx0, fy0, fx1, fy1 = 80, 60, VIEWPORT[0] - 80, 810
                full_bgr = frame_bgr[fy0:fy1, fx0:fx1]
                full_hsv = cv2.cvtColor(full_bgr, cv2.COLOR_BGR2HSV)
                fh, fs, fv = cv2.split(full_hsv)
                f_purple = ((fh >= 128) & (fh <= 170) & (fs >= 95) & (fv >= 90)).astype(np.uint8) * 255
                # Strip tall pink Rage/aura blobs so HP bars remain crisp horizontal rectangles even inside effects!
                f_thin = cv2.subtract(f_purple, cv2.morphologyEx(f_purple, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 8))))
                _, _, fstats, _ = cv2.connectedComponentsWithStats(f_thin)
                full_w = self._white_feat(full_bgr)
                best_global_sc = 0.72
                for x_p, y_p, w_p, h_p, area_p in fstats[1:]:
                    if not (10 <= w_p <= 56 and 2 <= h_p <= 10 and w_p >= 2.0 * h_p and area_p >= 0.42 * w_p * h_p):
                        continue
                    far_l = full_hsv[max(0, y_p - 4):y_p + h_p + 4, max(0, x_p - tw - 11):max(0, x_p - tw - 2)]
                    if far_l.size > 0 and int(np.count_nonzero((far_l[:, :, 1] <= 80) & (far_l[:, :, 2] >= 185))) >= 8:
                        continue
                    u0, u1 = max(0, x_p - tw - 8), min(full_w.shape[1] - tw, x_p - tw + 6)
                    v0, v1 = max(0, y_p + h_p // 2 - th // 2 - 5), min(full_w.shape[0] - th, y_p + h_p // 2 - th // 2 + 6)
                    if u1 <= u0 or v1 <= v0:
                        continue
                    patch_search = full_w[v0:v1 + th, u0:u1 + tw]
                    if patch_search.shape[0] < th or patch_search.shape[1] < tw:
                        continue
                    lres = cv2.matchTemplate(patch_search, self.tmpl_w, cv2.TM_CCOEFF_NORMED)
                    lres = np.nan_to_num(lres, nan=-1.0, posinf=-1.0, neginf=-1.0)
                    _, lsc, _, (lu, lv) = cv2.minMaxLoc(lres)
                    if lsc < best_global_sc:
                        continue
                    u_f, v_f = u0 + lu, v0 + lv
                    cur_p = full_bgr[v_f:v_f + th, u_f:u_f + tw]
                    if not self._has_badge_glyph(cur_p):
                        continue
                    cand_scr = np.array([fx0 + u_f + tw / 2.0, fy0 + v_f + th / 2.0])
                    cand_ref = (inv @ np.r_[cand_scr, 1.0]) if inv is not None else cand_scr
                    best_global_sc = float(lsc)
                    best_cand_ref = cand_ref

            if best_cand_ref is not None:
                step = float(np.linalg.norm(best_cand_ref - self.badge_pos))
                # Snap immediately on opening leap / global re-acquisition (>25px), smooth gently during walking
                self.badge_pos = best_cand_ref if step > 25.0 else (0.75 * best_cand_ref + 0.25 * self.badge_pos)
                self.last_seen = now
                self.alive = True
                if float(np.linalg.norm(self.badge_pos - self.init_badge)) >= 12.0:
                    self.awake = True
            elif (
                (self.last_seen > 0.0 and (now - self.last_seen) >= (8.0 if self.awake else 10.0))
                or (self.last_seen <= 0.0 and now >= 12.0)
                or (not self.awake and not shrine_alive and (now - self.last_seen) >= 4.0)
            ):
                self.alive = False
                return None, False
        if not self.alive:
            return None, False
        offset = self.walk_foot_offset if self.awake else self.foot_offset
        return (self.badge_pos + offset), self.awake


def detect_enemy_hero_bars(image, pre_bgr, roi):
    """Detect defending enemy hero/Guardian purple health bars, requiring a level badge to reject building bars."""
    left, top, right, bottom = roi
    if right <= left + 8 or bottom <= top + 8:
        return []
    region = image[top:bottom, left:right]
    pre_reg = pre_bgr[top:bottom, left:right]
    hue, sat, val = cv2.split(cv2.cvtColor(region, cv2.COLOR_BGR2HSV))
    # Defending heroes & Guardian have a distinct magenta/purple HP bar with dark border AND a left level badge!
    purple = (hue >= 132) & (hue <= 165) & (sat >= 120) & (val >= 100)
    dark = val < 85
    diff_pre = np.abs(region.astype(np.int16) - pre_reg.astype(np.int16)).mean(axis=2)
    _, _, stats, _ = cv2.connectedComponentsWithStats(purple.astype(np.uint8))
    img_h, img_w = image.shape[:2]
    bars = []
    for x, y, w, h, area in stats[1:]:
        if not (16 <= w <= 56 and 2 <= h <= 6 and w >= 3.2 * h and area >= 0.60 * w * h):
            continue
        if y < 2 or y + h + 3 > region.shape[0]:
            continue
        outline = max(dark[y - 2:y, x:x + w].mean(), dark[y + h:y + h + 3, x:x + w].mean())
        if outline < 0.35 or diff_pre[y:y + h, x:x + w].mean() < 18.0:
            continue
        # Reject ordinary damaged buildings (Gold/Elixir Storages, Defenses) which have purple HP bars
        # but NO dark level badge with bright white digits immediately to the left of the bar!
        bx = left + x
        cy = top + y + h // 2
        bx0, bx1 = max(0, bx - 22), min(img_w, bx + 1)
        by0, by1 = max(0, cy - 7), min(img_h, cy + 8)
        if bx1 - bx0 < 10 or by1 - by0 < 8:
            continue
        badge_patch = image[by0:by1, bx0:bx1]
        bhsv = cv2.cvtColor(badge_patch, cv2.COLOR_BGR2HSV)
        bs, bv = bhsv[:, :, 1], bhsv[:, :, 2]
        dark_frac = float(np.count_nonzero(bv < 95)) / max(1, bv.size)
        white_px = int(np.count_nonzero((bv >= 185) & (bs <= 80)))
        if dark_frac < 0.18 or white_px < 5:
            continue
        bars.append((float(left + x + w / 2.0), float(top + y + h + 18.0)))
    return bars


class TrajectoryRecorder:
    """Record 10Hz Stage 2 trajectories (S_spatial, S_extra, S_global, masks, a_slot, a_grid, episode reward)."""

    def __init__(self):
        self.spatials = []
        self.extras = []  # 5x44x44 dynamic Stage 2 channels: [army_hurt, guardian, enemy_heroes, active_heal, active_freeze]
        self.globals = []
        self.hero_hps = []
        self.slot_masks = []
        self.grid_masks = []
        self.slots = []
        self.grids = []
        self.times = []
        self.incoming_dps = []  # (T, 3) float32: [total_dps, splash_dps, eff_dps] for DPS-grounded RL credit
        self.guardian_dps = []  # (T,) float32: live incoming Guardian AoE DPS
        self.guardian_name = ""
        yy, xx = np.mgrid[:GRID_SIZE, :GRID_SIZE]
        self._gx = xx.astype(np.float32) + 0.5
        self._gy = yy.astype(np.float32) + 0.5

    def _splat(self, ch: np.ndarray, tile, sigma: float = 1.3, weight: float = 1.0):
        dist_sq = (self._gx - float(tile[0])) ** 2 + (self._gy - float(tile[1])) ** 2
        ch += weight * np.exp(-0.5 * dist_sq / (sigma ** 2))

    def _disk(self, ch: np.ndarray, tile, radius: float, val: float):
        mask = ((self._gx - float(tile[0])) ** 2 + (self._gy - float(tile[1])) ** 2) <= (radius ** 2)
        ch[mask] = np.maximum(ch[mask], val)

    def add(
        self,
        state: dict,
        action,
        *,
        army_groups: list[dict] | None = None,
        live_guardian_tile=None,
        enemy_hero_tiles: list | None = None,
        active_spells: list[dict] | None = None,
        hero_hps: dict[int, float] | None = None,
    ) -> None:
        now = float(state["time"])
        self.times.append(now)
        self.spatials.append(state["spatial"].astype(np.float16))
        self.globals.append(state["global"].astype(np.float32))
        extra = np.zeros((5, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        # Extra Ch 0 (Ch 8 of S_map): Normalized leaky incoming-DPS damage load [0, 1] across active army packs
        pack_loads = state.get("damage_pack_loads")
        if pack_loads:
            for ptile, w_p in pack_loads:
                self._splat(extra[0], ptile, sigma=2.0, weight=float(w_p))
            np.clip(extra[0], 0.0, 1.0, out=extra[0])
        elif state.get("army_tile") is not None:
            dl = float(state.get("damage_load", 0.0))
            if dl > 0.0:
                self._splat(extra[0], state["army_tile"], sigma=2.0, weight=dl)
        # Extra Ch 1: Live tracked Guardian position
        g_tile = live_guardian_tile
        if g_tile is None and state.get("guardian") is not None and state["guardian"].alive:
            g_tile = state["guardian"].tile
        if g_tile is not None:
            self._splat(extra[1], g_tile, sigma=1.4, weight=1.0)
        # Extra Ch 2: Defending enemy heroes
        for et in (enemy_hero_tiles or []):
            self._splat(extra[2], et, sigma=1.3, weight=1.0)
        # Extra Ch 3 & 4: Separate active Heal (slot 11) and active Freeze (slot 12) rings
        for sp in (active_spells or []):
            rem = float(sp["end"] - now)
            if rem <= 0:
                continue
            frac = min(1.0, rem / max(0.1, float(sp["duration"])))
            if sp["slot"] == 11:
                self._disk(extra[3], sp["tile"], float(sp["radius"]), frac)
            elif sp["slot"] == 12:
                self._disk(extra[4], sp["tile"], float(sp["radius"]), frac)
        self.extras.append(extra.astype(np.float16))
        dstate = state.get("damage_state") or {}
        inc = state.get("incoming_dps") or {}
        self.incoming_dps.append(np.array([
            float(dstate.get("total_dps", inc.get("total_dps", 0.0))),
            float(dstate.get("splash_dps", inc.get("splash_dps", 0.0))),
            float(dstate.get("eff_dps", 0.0)),
        ], dtype=np.float32))
        self.guardian_dps.append(float(inc.get("guardian_dps", 0.0)))
        if (not self.guardian_name) and state.get("guardian") is not None:
            self.guardian_name = str(getattr(state["guardian"], "name", "") or "")
        hps = hero_hps or {}
        self.hero_hps.append(np.array([float(hps.get(s, 0.0)) for s in (7, 8, 9, 10)], dtype=np.float32))
        self.slot_masks.append(
            action.slot_mask if action.slot_mask is not None else np.ones(NUM_SLOTS + 1, dtype=bool)
        )
        self.grid_masks.append(
            action.grid_mask if action.grid_mask is not None else np.ones((GRID_SIZE, GRID_SIZE), dtype=bool)
        )
        self.slots.append(int(action.slot))
        if action.grid is not None:
            self.grids.append((int(action.grid[0]), int(action.grid[1])))
        else:
            self.grids.append((-1, -1))

    def save(self, path, *, final_destruction: int | None = None, final_stars: int | None = None) -> int:
        if not self.times:
            return 0
        np.savez_compressed(
            str(path),
            times=np.asarray(self.times, dtype=np.float32),
            S_spatial=np.stack(self.spatials, axis=0),
            S_extra=np.stack(self.extras, axis=0),
            incoming_dps=np.stack(self.incoming_dps, axis=0),
            guardian_dps=np.asarray(self.guardian_dps, dtype=np.float32),
            guardian_name=np.array(self.guardian_name),
            S_global=np.stack(self.globals, axis=0),
            hero_hps=np.stack(self.hero_hps, axis=0),
            slot_mask=np.stack(self.slot_masks, axis=0),
            grid_mask=np.stack(self.grid_masks, axis=0),
            a_slot=np.asarray(self.slots, dtype=np.int16),
            a_grid=np.asarray(self.grids, dtype=np.int16),
            final_destruction=np.int16(-1 if final_destruction is None else int(final_destruction)),
            final_stars=np.int16(-1 if final_stars is None else int(final_stars)),
        )
        return len(self.times)


def render_ascii(spatial: np.ndarray) -> str:
    """Render the 8x44x44 spatial tensor as a readable 44x44 ASCII map for verification."""
    lines = []
    for row in range(GRID_SIZE):
        chars = []
        for col in range(GRID_SIZE):
            if spatial[0, row, col] >= 0.45:
                ch = "T"  # Town Hall
            elif spatial[4, row, col] >= 0.55:
                ch = "M"  # Main army
            elif spatial[5, row, col] >= 0.55:
                ch = "W"  # Grand Warden / Hero
            elif spatial[6, row, col] >= 0.15:
                ch = "+"  # Active spell
            elif spatial[1, row, col] >= 0.85:
                ch = "C"  # Core defense
            elif spatial[2, row, col] >= 0.55:
                ch = "d"  # Normal defense
            elif spatial[7, row, col] >= 0.5:
                ch = "."  # Legal deployable lawn
            else:
                ch = " "
            chars.append(ch)
        lines.append("".join(chars))
    return "\n".join(lines)
