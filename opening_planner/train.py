"""Train the 72-choose-1 Multi-Task Opening Planner v2 on verified A/B battle episodes.

Strictly enforces:
  1. Device 4 holdout: refuses any 'val-dev4*' directory unless `--allow-val-dirs` is explicitly set.
  2. Result-screen troop-deployment audit: automatically drops any episode whose `result.png` shows
     missing core troops/heroes (e.g. undeployed main_wave) so broken runs NEVER pollute training!
  3. Base-grouped CV split: validation strictly measures generalization to UNSEEN base layouts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from grid_projection import GRID_SIZE, GridProjection
from result_audit import audit_result_screen

from .encoder import (
    OPENING_NUM_CHANNELS,
    OPENING_SCALAR_DIM,
    encode_opening_candidate,
    extract_static_buildings,
    infer_dragon_shift_from_plan,
    infer_queen_shift_from_plan,
    infer_wing_swap_from_plan,
    spec_to_candidate_id,
)
from .model import OpeningPlannerNet

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class OpeningEpisodeSample:
    ep_dir: str
    base_key: str
    candidate_id: int
    side: str
    wing_swap: int
    dragon_shift: int
    queen_shift: int
    spatial: np.ndarray        # (40, 44, 44)
    scalars: np.ndarray        # (21,)
    destruction: float         # [0, 1]
    two_star: float            # 0.0 or 1.0 (TH secured!)
    three_star: float          # 0.0 or 1.0
    dragon_surv: float         # [0, 1]
    has_dragon_surv: float
    funnel_quality: float      # [0, 1]
    has_funnel_quality: float
    dragon_clear: float        # [0, 1]
    has_dragon_clear: float
    queen_surv: float          # [0, 1]
    has_queen_surv: float


def _default_deployable_mask(norm_grid: GridProjection) -> np.ndarray:
    mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            if not (col == 0 or col == GRID_SIZE - 1 or row == 0 or row == GRID_SIZE - 1):
                continue
            x, y = norm_grid.grid_to_pixel(col + 0.5, row + 0.5)
            if 18.0 <= x < 982.0 and 75.0 <= y < 656.0:
                mask[row, col] = 1.0
    return mask


def _compute_base_key(buildings, ep_dir: Path | None = None) -> str:
    """Group episodes by physical base layout for leak-free CV and same-base pairwise ranking."""
    if ep_dir is not None:
        nm = ep_dir.name.lower()
        if "layout-" in nm:
            slot_part = nm.split("layout-")[1].split("-")[0]
            if nm.startswith("acc") and "-layout-" in nm:
                acc_part = nm.split("-layout-")[0]
                return f"{acc_part}-l{slot_part}"
            parent = ep_dir.parent.name.lower()
            if "dev3" in parent:
                return f"dev3-l{slot_part}"
            if "dev2" in parent:
                return f"dev2-l{slot_part}"
    anchors = []
    for b in buildings:
        if b.name in ("town_hall", "monolith", "firespitter"):
            anchors.append((b.name, int(round(b.tile[0] / 3.0)), int(round(b.tile[1] / 3.0))))
    anchors.sort()
    raw = json.dumps(anchors, sort_keys=True)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:10]


def _extract_targets(run_data: dict) -> tuple[float, float, float, float, float, float, float, float, float, float, float]:
    dest = float(run_data["final_destruction"]) / 100.0
    stars = int(run_data.get("final_stars") or 0)
    two_star = 1.0 if stars >= 2 else 0.0
    three_star = 1.0 if stars >= 3 else 0.0

    telem = run_data.get("opening_telemetry") or {}
    if telem and telem.get("dragon_total_alive_s") is not None:
        d_alive_s = float(telem["dragon_total_alive_s"])
        d_end = 1.0 if telem.get("dragon_final_alive") else 0.0
        dragon_surv = float(np.clip(0.55 * min(d_alive_s / 95.0, 1.0) + 0.45 * d_end, 0.0, 1.0))
        has_d_surv = 1.0
    else:
        dragon_surv = 0.5
        has_d_surv = 0.0

    if telem and telem.get("dragon_flank_cleared_ratio") is not None:
        dragon_clear = float(np.clip(telem["dragon_flank_cleared_ratio"], 0.0, 1.0))
        has_d_clear = 1.0
    else:
        dragon_clear = 0.5
        has_d_clear = 0.0

    if telem and telem.get("queen_total_alive_s") is not None:
        q_alive_s = float(telem["queen_total_alive_s"])
        q_end = 1.0 if telem.get("queen_final_alive") else 0.0
        queen_surv = float(np.clip(0.65 * min(q_alive_s / 80.0, 1.0) + 0.35 * q_end, 0.0, 1.0))
        has_q_surv = 1.0
    else:
        queen_surv = 0.5
        has_q_surv = 0.0

    # Funnel quality target: combines flank clearance + intact center corridor + army compactness (or fallback to flanks)
    fq_parts = []
    if telem.get("dragon_flank_cleared_ratio") is not None:
        fq_parts.append(float(telem["dragon_flank_cleared_ratio"]))
    if telem.get("queen_flank_cleared_ratio") is not None:
        fq_parts.append(float(telem["queen_flank_cleared_ratio"]))
    if telem.get("center_corridor_intact_ratio") is not None:
        fq_parts.append(float(telem["center_corridor_intact_ratio"]))
    if telem.get("army_compactness_15s") is not None:
        fq_parts.append(float(telem["army_compactness_15s"]))
    if fq_parts:
        funnel_q = float(np.clip(np.mean(fq_parts), 0.0, 1.0))
        has_fq = 1.0
    else:
        funnel_q = 0.5
        has_fq = 0.0

    return dest, two_star, three_star, dragon_surv, has_d_surv, funnel_q, has_fq, dragon_clear, has_d_clear, queen_surv, has_q_surv


def _is_broken_or_ghost_run(ep_dir: Path, run_data: dict) -> tuple[bool, str]:
    """Reject any episode with undeployed core troops via result.png audit OR card_changes fallback."""
    # 1. Ground-truth visual audit from cached run_data or live result.png
    ra = run_data.get("result_audit")
    if isinstance(ra, dict) and "all_core_deployed" in ra:
        if not ra["all_core_deployed"]:
            return True, f"result_audit missing={ra.get('missing_core')}"
    else:
        rpng = ep_dir / "result.png"
        if rpng.exists():
            res = audit_result_screen(rpng, threshold=0.75)
            if not res["all_core_deployed"]:
                return True, f"result.png missing={res['missing_core']}"

    # 2. Fallback check on card_changes if result.png was absent
    for st in run_data.get("stages") or []:
        if isinstance(st, dict) and st.get("name") == "main_wave":
            cc = st.get("card_changes") or {}
            miner = cc.get("miner_squad") or {}
            rem = miner.get("remaining")
            delta = miner.get("appearance_delta")
            if rem is not None and int(rem) >= 3:
                return True, f"miner remaining={rem}"
            if delta is not None and float(delta) < 18.0 and not st.get("retried_units"):
                return True, f"miner delta={delta}"
    return False, ""


def load_opening_episodes(
    data_dirs: list[Path],
    *,
    calibration_path: Path | None = None,
    profiles_path: Path | None = None,
    allow_val_dirs: bool = False,
) -> list[OpeningEpisodeSample]:
    cal_path = calibration_path or (ROOT / "grid-calibration.self-attack.json")
    if not cal_path.exists():
        cal_path = ROOT / "captures" / "yolo26s-self-loop" / "calibration.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    cal_w = float(cal.get("width", 1.0))
    cal_h = float(cal.get("height", 1.0))
    scale = (1000.0, 800.0) if (cal_w <= 2.0 and cal_h <= 2.0) else (1000.0 / cal_w, 800.0 / cal_h)
    norm_grid = GridProjection.from_corners(
        (cal["origin"][0] * scale[0], cal["origin"][1] * scale[1]),
        (cal["column_end"][0] * scale[0], cal["column_end"][1] * scale[1]),
        (cal["row_end"][0] * scale[0], cal["row_end"][1] * scale[1]),
    )

    prof_path = profiles_path or (ROOT / "defense_profiles.json")
    profiles = json.loads(prof_path.read_text(encoding="utf-8")) if prof_path.exists() else {}
    deploy_mask = _default_deployable_mask(norm_grid)

    samples: list[OpeningEpisodeSample] = []
    dropped: list[str] = []
    for d in data_dirs:
        if not d.exists():
            print(f"[OPENING-DATA] Skip missing dir: {d}")
            continue
        if (not allow_val_dirs) and ("val-dev4" in d.name.lower() or "val_dev4" in d.name.lower()):
            raise RuntimeError(f"Refusing to load strictly held-out Device 4 validation dir into training: {d}")
        ep_dirs = sorted(p.parent for p in d.rglob("run.json"))
        for ep_dir in ep_dirs:
            lj_path = ep_dir / "layout.json"
            rj_path = ep_dir / "run.json"
            if not lj_path.exists():
                continue
            try:
                rj = json.loads(rj_path.read_text(encoding="utf-8"))
                lj = json.loads(lj_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if rj.get("final_destruction") is None or not rj.get("plan"):
                continue
            broken, why = _is_broken_or_ghost_run(ep_dir, rj)
            if broken:
                dropped.append(f"{ep_dir.parent.name}/{ep_dir.name}({why})")
                continue

            buildings = extract_static_buildings(lj, profiles=profiles, norm_grid=norm_grid)
            if not buildings:
                continue

            plan = rj["plan"]
            side = str(plan["side"])
            ws = infer_wing_swap_from_plan(plan)
            ds = infer_dragon_shift_from_plan(plan)
            qs = infer_queen_shift_from_plan(plan)
            cid = spec_to_candidate_id(side, ws, ds, qs)

            spatial, scalars = encode_opening_candidate(buildings, deploy_mask, plan)
            dest, s2, s3, d_surv, has_ds, fq, has_fq, d_clr, has_dc, q_surv, has_qs = _extract_targets(rj)

            samples.append(OpeningEpisodeSample(
                ep_dir=str(ep_dir),
                base_key=_compute_base_key(buildings, ep_dir=ep_dir),
                candidate_id=cid,
                side=side,
                wing_swap=ws,
                dragon_shift=ds,
                queen_shift=qs,
                spatial=spatial,
                scalars=scalars,
                destruction=dest,
                two_star=s2,
                three_star=s3,
                dragon_surv=d_surv,
                has_dragon_surv=has_ds,
                funnel_quality=fq,
                has_funnel_quality=has_fq,
                dragon_clear=d_clr,
                has_dragon_clear=has_dc,
                queen_surv=q_surv,
                has_queen_surv=has_qs,
            ))
    if dropped:
        print(f"[OPENING-DATA] Filtered {len(dropped)} broken/undeployed episodes: {', '.join(dropped[:6])}{' ...' if len(dropped) > 6 else ''}")
    return samples


class OpeningDataset(Dataset):
    def __init__(self, samples: list[OpeningEpisodeSample], augment: bool = False):
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        sp = s.spatial.copy()
        sc = s.scalars.copy()
        if self.augment:
            if random.random() < 0.25:
                dc = random.choice((-1, 0, 1))
                dr = random.choice((-1, 0, 1))
                if dc != 0 or dr != 0:
                    sp[:-2] = np.roll(sp[:-2], shift=(dr, dc), axis=(-2, -1))
            if random.random() < 0.30:
                sc = np.clip(sc + np.random.normal(0.0, 0.015, size=sc.shape).astype(np.float32), -1.0, 1.0)
        return {
            "spatial": torch.from_numpy(sp),
            "scalars": torch.from_numpy(sc),
            "destruction": torch.tensor(s.destruction, dtype=torch.float32),
            "two_star": torch.tensor(s.two_star, dtype=torch.float32),
            "three_star": torch.tensor(s.three_star, dtype=torch.float32),
            "dragon_surv": torch.tensor(s.dragon_surv, dtype=torch.float32),
            "has_dragon_surv": torch.tensor(s.has_dragon_surv, dtype=torch.float32),
            "funnel_quality": torch.tensor(s.funnel_quality, dtype=torch.float32),
            "has_funnel_quality": torch.tensor(s.has_funnel_quality, dtype=torch.float32),
            "dragon_clear": torch.tensor(s.dragon_clear, dtype=torch.float32),
            "has_dragon_clear": torch.tensor(s.has_dragon_clear, dtype=torch.float32),
            "queen_surv": torch.tensor(s.queen_surv, dtype=torch.float32),
            "has_queen_surv": torch.tensor(s.has_queen_surv, dtype=torch.float32),
            "base_key": s.base_key,
        }


def _masked_huber(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum().clamp_min(1.0)
    loss = F.smooth_l1_loss(pred, target, reduction="none", beta=0.10)
    return (loss * mask).sum() / denom


def _pairwise_ranking_loss(
    scores: torch.Tensor,
    outcomes: torch.Tensor,
    base_keys: list[str],
    margin: float = 0.05,
    tau: float = 0.14,
) -> torch.Tensor:
    losses = []
    n = len(base_keys)
    for i in range(n):
        for j in range(i + 1, n):
            if base_keys[i] != base_keys[j]:
                continue
            diff = outcomes[i] - outcomes[j]
            if abs(float(diff.item())) < margin:
                continue
            sign = 1.0 if diff > 0 else -1.0
            logit = sign * (scores[i] - scores[j]) / tau
            losses.append(F.softplus(-logit))
    if not losses:
        return scores.new_tensor(0.0)
    return torch.stack(losses).mean()


def print_feature_diagnostics(samples: list[OpeningEpisodeSample]) -> None:
    if len(samples) < 5:
        return
    sc = np.stack([s.scalars for s in samples], axis=0)
    dest = np.array([s.destruction for s in samples])
    s2 = np.array([s.two_star for s in samples])
    s3 = np.array([s.three_star for s in samples])
    has_ds = np.array([s.has_dragon_surv > 0.5 for s in samples])
    d_surv = np.array([s.dragon_surv for s in samples])
    names = [
        "d_mono_sat16", "d_in_mono", "d_spiky_sat16", "d_in_spiky", "d_ad_cnt", "d_xbow_air",
        "d_in_fs", "d_guard_dist", "q_mono_sat16", "q_guard_dist", "dist_th", "fs_corridor",
        "th_can_c", "th_can_r", "d_high_hp", "dragon_shift", "queen_shift",
        "d_inward_drift", "d_min_cgap", "q_inward_drift", "q_min_cgap",
    ]
    print(f"\n[DIAG] Loaded {len(samples)} valid episodes across {len({s.base_key for s in samples})} distinct base layouts "
          f"| mean_dest={dest.mean()*100:.1f}% | >=2*={int(s2.sum())}/{len(samples)} ({s2.mean()*100:.1f}%) "
          f"| 3*={int(s3.sum())}/{len(samples)} ({s3.mean()*100:.1f}%) | telemetry={int(has_ds.sum())}/{len(samples)}")
    print("  Feature          | corr(dest) | corr(2*)   | corr(3*)   | corr(dragon_surv)")
    for i, nm in enumerate(names):
        col = sc[:, i]
        if col.std() < 1e-6:
            continue
        cd = float(np.corrcoef(col, dest)[0, 1]) if dest.std() > 1e-6 else 0.0
        c2 = float(np.corrcoef(col, s2)[0, 1]) if s2.std() > 1e-6 else 0.0
        c3 = float(np.corrcoef(col, s3)[0, 1]) if s3.std() > 1e-6 else 0.0
        cs = (
            float(np.corrcoef(col[has_ds], d_surv[has_ds])[0, 1])
            if has_ds.sum() >= 6 and col[has_ds].std() > 1e-6 and d_surv[has_ds].std() > 1e-6
            else float("nan")
        )
        cs_str = f"{cs:+.3f}" if not math.isnan(cs) else "  n/a "
        print(f"  {nm:16s} |   {cd:+.3f}    |   {c2:+.3f}    |   {c3:+.3f}    |   {cs_str}")


def train_opening_planner(
    samples: list[OpeningEpisodeSample],
    out_path: Path,
    *,
    epochs: int = 40,
    batch_size: int = 48,
    lr: float = 3e-4,
    weight_decay: float = 2e-3,
    val_frac: float = 0.20,
    seed: int = 42,
    base_ch: int = 24,
    init_ckpt: Path | None = None,
    freeze_backbone: bool = False,
    reweight_qshift: bool = False,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_keys = sorted({s.base_key for s in samples})
    rng = random.Random(seed)
    rng.shuffle(base_keys)
    n_val_bases = max(1, int(round(len(base_keys) * val_frac))) if len(base_keys) >= 4 else 0
    val_bases = set(base_keys[:n_val_bases])
    train_samples = [s for s in samples if s.base_key not in val_bases]
    val_samples = [s for s in samples if s.base_key in val_bases]
    if not val_samples:
        val_samples = train_samples[-max(1, len(train_samples) // 5):]

    print(
        f"[OPENING-TRAIN] Device={device} | Train={len(train_samples)} eps ({len(base_keys)-len(val_bases)} bases) "
        f"| Val={len(val_samples)} eps ({len(val_bases)} unseen bases)"
    )

    tr_ds = OpeningDataset(train_samples, augment=True)
    if reweight_qshift:
        q_counts: dict[int, int] = {}
        for s in train_samples:
            q_counts[s.queen_shift] = q_counts.get(s.queen_shift, 0) + 1
        # Sqrt inverse-frequency reweighting balances q=-1/0/+1 without over-amplifying tiny buckets
        sw = [1.0 / math.sqrt(max(1, q_counts[s.queen_shift])) for s in train_samples]
        tr_sampler = WeightedRandomSampler(sw, num_samples=max(len(train_samples) * 2, batch_size), replacement=True)
        print(f"[OPENING-TRAIN] q_shift reweight enabled: counts={q_counts}")
        tr_loader = DataLoader(tr_ds, batch_size=min(batch_size, len(train_samples)), sampler=tr_sampler)
    else:
        tr_loader = DataLoader(tr_ds, batch_size=min(batch_size, len(train_samples)), shuffle=True)
    va_loader = DataLoader(OpeningDataset(val_samples, augment=False), batch_size=max(1, len(val_samples)), shuffle=False)

    model_cfg = {
        "in_channels": OPENING_NUM_CHANNELS,
        "scalar_dim": OPENING_SCALAR_DIM,
        "base_ch": base_ch,
        "dropout": 0.30,
    }
    if init_ckpt is not None:
        ck = torch.load(str(init_ckpt), map_location=device, weights_only=False)
        if isinstance(ck, dict) and "model_cfg" in ck:
            model_cfg.update(ck["model_cfg"])
        model = OpeningPlannerNet(**model_cfg).to(device)
        model.load_state_dict(ck["model_state"])
        print(f"[OPENING-TRAIN] Warm-started from {init_ckpt} (freeze_backbone={freeze_backbone})")
    else:
        model = OpeningPlannerNet(**model_cfg).to(device)

    if freeze_backbone:
        for name, p in model.named_parameters():
            if name.startswith(("stem.", "stage1.", "stage2.", "stage3.", "stage4.", "quad_proj.")):
                p.requires_grad_(False)
        trainable = [p for p in model.parameters() if p.requires_grad]
        print(
            f"[OPENING-TRAIN] Frozen spatial backbone; trainable head params="
            f"{sum(p.numel() for p in trainable):,}/{sum(p.numel() for p in model.parameters()):,}"
        )
    else:
        trainable = list(model.parameters())
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[OPENING-TRAIN] OpeningPlannerNet v2 params={n_params:,}")

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_val_loss = float("inf")
    best_state = None
    best_metrics = {}

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for batch in tr_loader:
            sp = batch["spatial"].to(device)
            sc = batch["scalars"].to(device)
            y_dest = batch["destruction"].to(device)
            y_2s = batch["two_star"].to(device)
            y_3s = batch["three_star"].to(device)
            y_ds = batch["dragon_surv"].to(device)
            m_ds = batch["has_dragon_surv"].to(device)
            y_fq = batch["funnel_quality"].to(device)
            m_fq = batch["has_funnel_quality"].to(device)
            y_dc = batch["dragon_clear"].to(device)
            m_dc = batch["has_dragon_clear"].to(device)
            y_qs = batch["queen_surv"].to(device)
            m_qs = batch["has_queen_surv"].to(device)
            bkeys = list(batch["base_key"])

            preds = model(sp, sc)
            l_dest = F.smooth_l1_loss(preds["destruction"], y_dest, beta=0.08)
            l_2s = F.binary_cross_entropy_with_logits(preds["two_star_logit"], y_2s)
            l_3s = F.binary_cross_entropy_with_logits(preds["three_star_logit"], y_3s)
            l_ds = _masked_huber(preds["dragon_surv"], y_ds, m_ds)
            l_fq = _masked_huber(preds["funnel_quality"], y_fq, m_fq)
            l_dc = _masked_huber(preds["dragon_clear"], y_dc, m_dc)
            l_qs = _masked_huber(preds["queen_surv"], y_qs, m_qs)

            comp_pred = OpeningPlannerNet.composite_score(preds)
            comp_true = (
                y_dest
                + 0.35 * y_2s
                + 0.30 * y_3s
                + 0.18 * (y_ds * m_ds + 0.5 * (1.0 - m_ds))
                + 0.12 * (y_fq * m_fq + 0.5 * (1.0 - m_fq))
            )
            l_rank = _pairwise_ranking_loss(comp_pred, comp_true, bkeys)

            loss = (
                l_dest
                + 0.55 * l_2s
                + 0.40 * l_3s
                + 0.60 * l_ds
                + 0.35 * l_fq
                + 0.15 * l_dc
                + 0.15 * l_qs
                + 0.45 * l_rank
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tr_loss_sum += float(loss.item()) * len(y_dest)
            tr_n += len(y_dest)
        sched.step()

        model.eval()
        with torch.no_grad():
            va_losses, va_dest_mae, va_2s_acc, va_3s_acc, va_ds_mae = [], [], [], [], []
            va_pair_ok, va_pair_tot = 0, 0
            for batch in va_loader:
                sp = batch["spatial"].to(device)
                sc = batch["scalars"].to(device)
                y_dest = batch["destruction"].to(device)
                y_2s = batch["two_star"].to(device)
                y_3s = batch["three_star"].to(device)
                y_ds = batch["dragon_surv"].to(device)
                m_ds = batch["has_dragon_surv"].to(device)
                y_fq = batch["funnel_quality"].to(device)
                m_fq = batch["has_funnel_quality"].to(device)
                bkeys = list(batch["base_key"])
                preds = model(sp, sc)
                l_dest = F.smooth_l1_loss(preds["destruction"], y_dest, beta=0.08)
                l_2s = F.binary_cross_entropy_with_logits(preds["two_star_logit"], y_2s)
                l_3s = F.binary_cross_entropy_with_logits(preds["three_star_logit"], y_3s)
                l_ds = _masked_huber(preds["dragon_surv"], y_ds, m_ds)
                l_fq = _masked_huber(preds["funnel_quality"], y_fq, m_fq)
                comp_p = OpeningPlannerNet.composite_score(preds)
                comp_t = (
                    y_dest
                    + 0.35 * y_2s
                    + 0.30 * y_3s
                    + 0.18 * (y_ds * m_ds + 0.5 * (1.0 - m_ds))
                    + 0.12 * (y_fq * m_fq + 0.5 * (1.0 - m_fq))
                )
                l_rank = _pairwise_ranking_loss(comp_p, comp_t, bkeys)
                va_losses.append(float((l_dest + 0.55 * l_2s + 0.40 * l_3s + 0.60 * l_ds + 0.35 * l_fq + 0.45 * l_rank).item()))
                va_dest_mae.append(float((preds["destruction"] - y_dest).abs().mean().item()))
                va_2s_acc.append(float(((torch.sigmoid(preds["two_star_logit"]) >= 0.5).float() == y_2s).float().mean().item()))
                va_3s_acc.append(float(((torch.sigmoid(preds["three_star_logit"]) >= 0.5).float() == y_3s).float().mean().item()))
                if m_ds.sum() > 0:
                    va_ds_mae.append(float((((preds["dragon_surv"] - y_ds).abs() * m_ds).sum() / m_ds.sum()).item()))
                for i in range(len(bkeys)):
                    for j in range(i + 1, len(bkeys)):
                        if bkeys[i] != bkeys[j]:
                            continue
                        diff_t = float((comp_t[i] - comp_t[j]).item())
                        if abs(diff_t) < 0.05:
                            continue
                        va_pair_tot += 1
                        if diff_t * float((comp_p[i] - comp_p[j]).item()) > 0:
                            va_pair_ok += 1

        va_loss = float(np.mean(va_losses))
        va_mae = float(np.mean(va_dest_mae))
        va_2a = float(np.mean(va_2s_acc))
        va_3a = float(np.mean(va_3s_acc))
        va_pair_acc = (va_pair_ok / va_pair_tot) if va_pair_tot > 0 else None
        ds_str = f"ds_mae={np.mean(va_ds_mae):.3f}" if va_ds_mae else "ds_mae=n/a"
        pr_str = f"pair={va_pair_ok}/{va_pair_tot}({va_pair_acc*100:.0f}%)" if va_pair_tot > 0 else "pair=n/a"
        star = ""
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "best_epoch": ep,
                "val_loss": round(va_loss, 4),
                "val_dest_mae": round(va_mae, 4),
                "val_2star_acc": round(va_2a, 4),
                "val_3star_acc": round(va_3a, 4),
                "val_dragon_surv_mae": round(float(np.mean(va_ds_mae)), 4) if va_ds_mae else None,
                "val_pair_acc": round(va_pair_acc, 4) if va_pair_acc is not None else None,
                "val_pair_total": va_pair_tot,
                "n_train": len(train_samples),
                "n_val": len(val_samples),
            }
            star = " *BEST*"
        if ep == 1 or ep % 5 == 0 or ep == epochs or star:
            print(
                f"Ep {ep:02d}/{epochs} | tr={tr_loss_sum/max(1,tr_n):.4f} "
                f"| val_loss={va_loss:.4f} dest_mae={va_mae*100:.1f}% 2*={va_2a:.2f} 3*={va_3a:.2f} {ds_str} {pr_str}{star}"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": best_state or model.state_dict(),
            "model_cfg": model_cfg,
            "metrics": best_metrics,
        },
        str(out_path),
    )
    meta_path = out_path.with_suffix(".metrics.json")
    meta_path.write_text(json.dumps(best_metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[OPENING-TRAIN] Saved checkpoint -> {out_path} ({best_metrics})")
    return best_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--base-ch", type=int, default=24)
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--reweight-qshift", action="store_true")
    parser.add_argument("--diag-only", action="store_true")
    parser.add_argument("--allow-val-dirs", action="store_true")
    args = parser.parse_args()

    samples = load_opening_episodes(args.data_dirs, allow_val_dirs=args.allow_val_dirs)
    print_feature_diagnostics(samples)
    if args.diag_only:
        return
    if len(samples) < 6:
        raise RuntimeError(f"Need at least 6 valid opening episodes to train, got {len(samples)}")
    train_opening_planner(
        samples,
        args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        base_ch=args.base_ch,
        init_ckpt=args.init_ckpt,
        freeze_backbone=args.freeze_backbone,
        reweight_qshift=args.reweight_qshift,
    )


if __name__ == "__main__":
    main()
