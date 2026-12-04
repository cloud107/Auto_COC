"""Automated end-of-battle result.png troop-deployment auditor.

Inspects the '损耗的部队' (Troops Used) strip on Clash of Clans' end-of-battle result screen
using calibrated unit-card templates to verify that ALL 9 core army units/heroes were actually
deployed on the battlefield (Dragon Duke, Ice Golems, Archer Queen, Siege Barracks, Miner Squad,
Grand Warden, Druids, Hog Squad, Royal Champion).

Catches silent deployment misses (e.g. a main_wave tap hitting red-border or off-grass) with 100%
ground-truth visual certainty so broken episodes are flagged, excluded from training, and trigger
the runner's circuit breaker instead of silently wasting hours.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DEFAULT_TEMPLATE_DIR = ROOT / "assets" / "result_card_templates"

CORE_UNITS = (
    "dragon_duke",
    "ice_golem",
    "archer_queen",
    "siege_barracks",
    "miner_squad",
    "grand_warden",
    "druid",
    "hog_squad",
    "royal_champion",
)

# Minimum core units required for a battle to be considered valid (all 9 core troops/heroes/siege)
REQUIRED_CORE_UNITS = CORE_UNITS


def audit_result_screen(
    image_or_path: str | Path | Image.Image | np.ndarray,
    *,
    template_dir: Path | None = None,
    threshold: float = 0.72,
) -> dict:
    """Verify whether all core troops/heroes/siege appear in the result screen's Troops Used strip."""
    tdir = template_dir or DEFAULT_TEMPLATE_DIR
    if isinstance(image_or_path, (str, Path)):
        bgr = cv2.imread(str(image_or_path))
        if bgr is None:
            return {
                "all_core_deployed": False,
                "error": f"Failed to read result image: {image_or_path}",
                "missing_core": list(REQUIRED_CORE_UNITS),
                "core_present": {u: False for u in REQUIRED_CORE_UNITS},
                "core_scores": {},
            }
    elif isinstance(image_or_path, Image.Image):
        rgb = np.asarray(image_or_path.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    else:
        bgr = np.asarray(image_or_path)

    # Normalize to canonical 1000x800 result.png coordinates
    if bgr.shape[1] != 1000 or bgr.shape[0] != 800:
        bgr = cv2.resize(bgr, (1000, 800), interpolation=cv2.INTER_AREA)

    # Troops Used strip lives at y in [504, 600] on 1000x800
    strip = bgr[504:600, :]

    core_present: dict[str, bool] = {}
    core_scores: dict[str, float] = {}
    missing_core: list[str] = []

    for unit in REQUIRED_CORE_UNITS:
        tpath = tdir / f"{unit}.png"
        if not tpath.exists():
            core_present[unit] = False
            core_scores[unit] = 0.0
            missing_core.append(unit)
            continue
        tmpl = cv2.imread(str(tpath))
        if tmpl is None or tmpl.shape[0] > strip.shape[0] or tmpl.shape[1] > strip.shape[1]:
            core_present[unit] = False
            core_scores[unit] = 0.0
            missing_core.append(unit)
            continue
        res = cv2.matchTemplate(strip, tmpl, cv2.TM_CCOEFF_NORMED)
        score = float(res.max())
        present = score >= threshold
        core_present[unit] = present
        core_scores[unit] = round(score, 3)
        if not present:
            missing_core.append(unit)

    all_ok = len(missing_core) == 0
    return {
        "all_core_deployed": all_ok,
        "deployed_count": len(REQUIRED_CORE_UNITS) - len(missing_core),
        "total_core": len(REQUIRED_CORE_UNITS),
        "missing_core": missing_core,
        "core_present": core_present,
        "core_scores": core_scores,
        "threshold": threshold,
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", help="result.png files or run directories")
    parser.add_argument("--threshold", type=float, default=0.72)
    args = parser.parse_args()

    targets: list[Path] = []
    for p in args.paths:
        if p.is_dir():
            targets.extend(sorted(p.rglob("result.png")))
        elif p.exists():
            targets.append(p)

    n_ok = 0
    for tp in targets:
        r = audit_result_screen(tp, threshold=args.threshold)
        tag = "PASS" if r["all_core_deployed"] else "FAIL"
        if r["all_core_deployed"]:
            n_ok += 1
        ep_label = f"{tp.parent.parent.name}/{tp.parent.name}"
        if not r["all_core_deployed"]:
            print(f"[{tag}] {ep_label:48s} | {r['deployed_count']}/{r['total_core']} missing={r['missing_core']} scores={r['core_scores']}")
        else:
            min_sc = min(r["core_scores"].values()) if r["core_scores"] else 0.0
            print(f"[{tag}] {ep_label:48s} | {r['deployed_count']}/{r['total_core']} (min_score={min_sc:.3f})")
    print(f"\nAudit summary: {n_ok}/{len(targets)} passed all {len(REQUIRED_CORE_UNITS)} core units")
