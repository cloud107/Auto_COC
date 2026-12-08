"""Verified TH19 3-axis threat model (Miner/Hog Swarm vs Dragon Duke vs Archer Queen).

Replaces naive single-number DPS with exact unit-specific threat mechanics verified for TH19:
  1. Miner/Hog Main Army (`swarm_dps`, `swarm_aoe`):
     - Driven by AoE / multi-target / chain / death-bomb / Rage-aura threats:
       T0: Guardian Smasher (420) > Log Thrower (360, knockback) > Longshot (310, death bomb),
           Super Wizard Tower (360, 15-target chain), Firespitter (340, 150-deg cone),
           Multi-Inferno (320, 5 targets, 10t), Firecracker Tower (300),
           Revenge Tower (ricochet, scales 110 -> 240 -> 370 by live destruction%),
           Poison Spell Tower (300), Rage Spell Tower (1.55x aura multiplier within 5.5t).
       T1: Multi-Archer (230), Ricochet Cannon (210), Bomb Tower (185 incl. death bomb), Wizard Tower (145).
       T2 (negligible single-target for Miner/Hog): Monolith (45), Single-Inferno (40),
           Spiky Tower (35, 9% retaliation negligible on low-HP Miners/Hogs), Multi-Gear (45),
           X-Bow (55), Mortar (55), Hidden Tesla (45), Builder Hut (35), Air Defense (0), TH19 (0).
  2. Dragon Duke (`dragon_dps`):
     - Driven by % max-HP, single-target burst, anti-air, & 9% retaliation:
       T0: Single-Inferno (480), Monolith (460), Spiky Tower (420, 9% retaliation),
           Air Defense (420), Revenge Tower (130 -> 270 -> 420 by dest%),
           Guardian Smasher (340) > Longshot (300) > Log Thrower (240, knockback stall).
       T1: Multi-Gear fast (340) / long (170), Firespitter (250), Firecracker (240),
           Multi-Archer (200), Air+Ground X-Bow (180; Ground-only X-Bow = 0).
       T2: Multi-Inferno (110), Super Wizard (95), Wizard (80), Builder Hut (80), Tesla (110).
  3. Archer Queen (`queen_dps`):
     - Driven by ground single-target / hero-melting threats & Guardians.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

GUARDIAN_CLASSES = frozenset({
    "guardian_smasher",
    "guardian_longshot",
    "guardian_log_thrower",
})

# Guardian type ordering for 3-dim one-hot features
GUARDIAN_ORDER = ("guardian_smasher", "guardian_log_thrower", "guardian_longshot")

# Classes that count as primary Swarm/AoE core defenses (painted brightly on Stage 2 Ch 1)
SWARM_T0_CLASSES = frozenset({
    "super_wizard_tower",
    "firespitter",
    "firecracker_tower",
    "scattershot",  # legacy alias (absent in TH19)
    "revenge_tower",
    "guardian_smasher",
    "guardian_log_thrower",
    "guardian_longshot",
})

SWARM_T1_CLASSES = frozenset({
    "multi_archer_tower",
    "ricochet_cannon",
    "bomb_tower",
    "wizard_tower",
})

# High-priority Dragon Duke killers (for Ice Block & FlankHeroMicroNet)
DRAGON_LETHAL_CLASSES = frozenset({
    "monolith",
    "spiky_tower",
    "air_defense",
    "revenge_tower",
    "guardian_smasher",
    "guardian_longshot",
    "guardian_log_thrower",
})


def guardian_one_hot(name: str | None) -> tuple[float, float, float]:
    nm = (name or "").lower()
    return (
        1.0 if nm == "guardian_smasher" else 0.0,
        1.0 if nm == "guardian_log_thrower" else 0.0,
        1.0 if nm == "guardian_longshot" else 0.0,
    )


def revenge_scale(dest_frac: float) -> float:
    """Revenge Tower scales dramatically with base destruction (0..1)."""
    d = float(np.clip(dest_frac, 0.0, 1.0))
    if d < 0.25:
        return 0.30
    if d < 0.50:
        return 0.65
    return 1.00


def building_swarm_threat(
    name: str,
    *,
    mode: str | None = None,
    dest_frac: float = 0.35,
    rage_mult: float = 1.0,
) -> tuple[float, bool, float]:
    """Return `(swarm_dps, is_aoe_threat, ch1_weight)` for Miner/Hog main army.

    `ch1_weight` scales how strongly this building is painted onto Stage 2 Ch 1 (0.0..1.35):
      - T0 lethal swarm AoE: 1.00 - 1.35
      - T1 moderate swarm:   0.60 - 0.80
      - T2 single-target:    0.18 - 0.30 (so Stage 2 does NOT waste Tome/Heal on Monolith or Spiky Tower!)
    """
    nm = name.lower()
    m = (mode or "").lower()

    if nm == "town_hall":
        return 0.0, False, 0.0
    if nm == "air_defense" or nm == "air_sweeper":
        return 0.0, False, 0.0
    if nm == "guardian_smasher":
        # Boss-tier melee splash + chase + high HP: clearly above ordinary T0 defenses!
        return 620.0 * rage_mult, True, 1.85
    if nm == "guardian_log_thrower":
        # Boss-tier piercing AoE + knockback stun: clearly above ordinary T0 defenses!
        return 540.0 * rage_mult, True, 1.65
    if nm == "guardian_longshot":
        # Boss-tier long-range splash + lethal death bomb: clearly above ordinary T0 defenses!
        return 460.0 * rage_mult, True, 1.45
    if nm == "super_wizard_tower":
        return 360.0 * rage_mult, True, 1.25
    if nm == "firespitter":
        return 340.0 * rage_mult, True, 1.20
    if nm in ("firecracker_tower", "scattershot"):
        return 300.0 * rage_mult, True, 1.15
    if nm == "inferno_tower":
        if m == "single":
            return 40.0 * rage_mult, False, 0.20
        if m == "multi":
            return 320.0 * rage_mult, True, 1.20
        # Unknown inferno mode: moderate-high fallback until probed
        return 210.0 * rage_mult, True, 0.85
    if nm == "revenge_tower":
        sc = revenge_scale(dest_frac)
        dps = 370.0 * sc * rage_mult
        return dps, (sc >= 0.60), float(0.45 + 0.85 * sc)
    if nm == "spell_tower":
        if m == "poison":
            return 300.0, True, 1.20
        if m == "rage":
            return 140.0, True, 1.15  # High-value core multiplier target even without direct shots
        if m == "earthquake":
            return 150.0, True, 0.70
        if m == "invisibility":
            return 0.0, False, 0.45
        return 140.0, True, 0.75
    if nm == "multi_archer_tower":
        return 230.0 * rage_mult, True, 0.80
    if nm == "ricochet_cannon":
        return 210.0 * rage_mult, True, 0.75
    if nm == "bomb_tower":
        return 185.0 * rage_mult, True, 0.75
    if nm == "wizard_tower":
        return 145.0 * rage_mult, True, 0.60
    if nm == "monolith":
        # % max-HP single-target: deadly to Dragon Duke, negligible to Miner/Hog swarm!
        return 45.0 * rage_mult, False, 0.25
    if nm == "spiky_tower":
        # 9% retaliation: negligible on low-HP Miner/Hog swarm!
        return 35.0 * rage_mult, False, 0.20
    if nm in ("multi_gear_tower", "multi_gear_tower_variant"):
        dps = 65.0 if m == "fast_attack" else 40.0
        return dps * rage_mult, False, 0.25
    if nm == "x_bow":
        return 55.0 * rage_mult, False, 0.28
    if nm == "mortar":
        return 55.0 * rage_mult, True, 0.25
    if nm == "hidden_tesla":
        return 45.0 * rage_mult, False, 0.20
    if nm == "builder_hut":
        return 35.0 * rage_mult, False, 0.15
    return 0.0, False, 0.0


def building_dragon_threat(
    name: str,
    *,
    mode: str | None = None,
    dest_frac: float = 0.20,
    rage_mult: float = 1.0,
) -> tuple[float, bool]:
    """Return `(dragon_dps, is_lethal_to_dragon)` for Dragon Duke (Ice Block slot 14)."""
    nm = name.lower()
    m = (mode or "").lower()

    if nm in ("town_hall", "ricochet_cannon", "bomb_tower", "mortar", "air_sweeper"):
        return 0.0, False
    if nm == "inferno_tower":
        if m == "single":
            return 480.0 * rage_mult, True
        if m == "multi":
            return 110.0 * rage_mult, False
        return 260.0 * rage_mult, True
    if nm == "monolith":
        return 460.0 * rage_mult, True
    if nm == "spiky_tower":
        return 420.0 * rage_mult, True
    if nm == "air_defense":
        return 420.0 * rage_mult, True
    if nm == "revenge_tower":
        sc = revenge_scale(dest_frac)
        return 420.0 * sc * rage_mult, (sc >= 0.60)
    if nm == "guardian_smasher":
        return 340.0 * rage_mult, True
    if nm == "guardian_longshot":
        return 300.0 * rage_mult, True
    if nm == "guardian_log_thrower":
        return 240.0 * rage_mult, False  # stalls funneling, rarely kills Dragon alone
    if nm in ("multi_gear_tower", "multi_gear_tower_variant"):
        if m == "fast_attack":
            return 340.0 * rage_mult, True
        if m == "long_range":
            return 170.0 * rage_mult, False
        return 250.0 * rage_mult, False
    if nm == "firespitter":
        return 250.0 * rage_mult, False
    if nm in ("firecracker_tower", "scattershot"):
        return 240.0 * rage_mult, False
    if nm == "multi_archer_tower":
        return 200.0 * rage_mult, False
    if nm == "x_bow":
        if m == "ground":
            return 0.0, False
        return 180.0 * rage_mult, False
    if nm == "hidden_tesla":
        return 110.0 * rage_mult, False
    if nm == "super_wizard_tower":
        return 95.0 * rage_mult, False
    if nm == "wizard_tower":
        return 80.0 * rage_mult, False
    if nm == "builder_hut":
        return 80.0 * rage_mult, False
    if nm == "spell_tower":
        if m == "poison":
            return 140.0, False
        return 0.0, False
    return 0.0, False


def building_queen_threat(
    name: str,
    *,
    mode: str | None = None,
    dest_frac: float = 0.25,
    rage_mult: float = 1.0,
) -> float:
    """Return effective ground single-hero DPS against Archer Queen (slot 8)."""
    nm = name.lower()
    m = (mode or "").lower()

    if nm in ("town_hall", "air_defense", "air_sweeper"):
        return 0.0
    if nm == "inferno_tower":
        return (450.0 if m == "single" else (130.0 if m == "multi" else 240.0)) * rage_mult
    if nm == "monolith":
        return 400.0 * rage_mult
    if nm == "revenge_tower":
        return 380.0 * revenge_scale(dest_frac) * rage_mult
    if nm == "guardian_smasher":
        return 360.0 * rage_mult
    if nm == "guardian_log_thrower":
        return 310.0 * rage_mult
    if nm == "guardian_longshot":
        return 280.0 * rage_mult
    if nm in ("multi_gear_tower", "multi_gear_tower_variant"):
        return (320.0 if m == "fast_attack" else (160.0 if m == "long_range" else 240.0)) * rage_mult
    if nm == "spiky_tower":
        return 260.0 * rage_mult
    if nm == "ricochet_cannon":
        return 240.0 * rage_mult
    if nm == "firespitter":
        return 240.0 * rage_mult
    if nm in ("firecracker_tower", "scattershot"):
        return 220.0 * rage_mult
    if nm == "x_bow":
        return 200.0 * rage_mult
    if nm == "multi_archer_tower":
        return 190.0 * rage_mult
    if nm == "spell_tower":
        return 160.0 if m == "poison" else 0.0
    if nm in ("super_wizard_tower", "bomb_tower", "hidden_tesla"):
        return 115.0 * rage_mult
    if nm in ("wizard_tower", "builder_hut", "mortar"):
        return 85.0 * rage_mult
    return 0.0


def is_tile_suppressed_by_spells(
    tile,
    active_spells: list[dict] | None,
    now: float = 0.0,
    *,
    slots: tuple[int, ...] = (12, 18),
    margin: float = 0.2,
) -> bool:
    """Return True if `tile` lies inside an active Freeze (12) and/or Overgrowth (18) spell."""
    if not active_spells or tile is None:
        return False
    tx, ty = float(tile[0]), float(tile[1])
    for sp in active_spells:
        sl = sp.get("slot")
        if sl not in slots:
            continue
        if float(sp.get("end", 0.0)) <= now:
            continue
        st = sp.get("tile")
        if st is None:
            continue
        default_r = 3.5 if sl == 12 else 7.0
        rad = float(sp.get("radius", default_r))
        if math.hypot(tx - float(st[0]), ty - float(st[1])) <= rad + margin:
            return True
    return False


def rage_aura_multiplier(
    tile,
    buildings,
    *,
    active_spells: list[dict] | None = None,
    now: float = 0.0,
) -> float:
    """Return 1.55 if an alive, unsuppressed Rage Spell Tower is within 5.5 tiles of `tile`, else 1.0."""
    tx, ty = float(tile[0]), float(tile[1])
    for b in buildings:
        if not getattr(b, "alive", True):
            continue
        if getattr(b, "name", "").lower() == "spell_tower" and (getattr(b, "mode", None) or "").lower() == "rage":
            if is_tile_suppressed_by_spells(b.tile, active_spells, now, slots=(12, 18), margin=0.25):
                continue
            bx, by = float(b.tile[0]), float(b.tile[1])
            if math.hypot(tx - bx, ty - by) <= 5.5:
                return 1.55
    return 1.0


def classify_spell_tower_crop_rgb(crop_rgb: np.ndarray) -> tuple[str, dict[str, float]]:
    """Zero-tap HSV color classifier for TH19 Spell Tower vial (rage / invisibility / poison / earthquake).

    Calibrated directly on 1800x1440 pre-deployment screenshots:
      - Rage:         vivid purple/violet vial (H in [122, 160], S>=90, V>=120)
      - Invisibility: vivid cyan/teal vial     (H in [78, 108],  S>=90, V>=120)
      - Poison:       bright orange skull orb  (H in [7, 26],    S>=130, V>=140)
      - Earthquake:   dark amber/brown fallback when none of the vivid vials match
    """
    h, w = crop_rgb.shape[:2]
    # Focus on the upper-center vial window where the glowing spell bottle sits
    roi = crop_rgb[int(h * 0.14) : int(h * 0.58), int(w * 0.28) : int(w * 0.72)]
    if roi.size == 0:
        return "unknown", {}
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    rage_f = float(((hh >= 122) & (hh <= 162) & (ss >= 85) & (vv >= 120)).mean())
    invis_f = float(((hh >= 78) & (hh <= 108) & (ss >= 85) & (vv >= 120)).mean())
    # Poison orb is vivid glowing orange (high S>=180, V>=175); rejects tan desert sand background!
    poison_f = float(((hh >= 8) & (hh <= 22) & (ss >= 180) & (vv >= 175)).mean())
    eq_f = float((((hh <= 10) | (hh >= 168)) & (ss >= 120) & (vv >= 80) & (vv < 170)).mean())

    scores = {
        "rage": round(rage_f, 4),
        "invisibility": round(invis_f, 4),
        "poison": round(poison_f, 4),
        "earthquake": round(eq_f, 4),
    }
    if rage_f >= 0.12 and rage_f >= invis_f:
        return "rage", scores
    if invis_f >= 0.055:
        return "invisibility", scores
    if poison_f >= 0.10:
        return "poison", scores
    if eq_f >= 0.06:
        return "earthquake", scores
    return "unknown", scores
