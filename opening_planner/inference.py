"""Live inference & smart paired-exploration selector for the 72-choose-1 Opening Planner v2."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from .encoder import (
    OPENING_NUM_CHANNELS,
    OPENING_SCALAR_DIM,
    StaticBuilding,
    compute_dragon_flank_physics,
    encode_all_candidates,
)
from .model import OpeningPlannerNet


class OpeningPlannerPolicy:
    """Loads a trained OpeningPlannerNet v2 checkpoint and scores all 72 opening plans in ~4ms."""

    def __init__(self, ckpt_path: str | Path, device: str = "auto"):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
        cfg = ckpt.get("model_cfg", {})
        self.model = OpeningPlannerNet(
            in_channels=int(cfg.get("in_channels", OPENING_NUM_CHANNELS)),
            scalar_dim=int(cfg.get("scalar_dim", OPENING_SCALAR_DIM)),
            base_ch=int(cfg.get("base_ch", 24)),
            dropout=float(cfg.get("dropout", 0.30)),
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.ckpt_path = str(ckpt_path)
        self.meta = ckpt.get("metrics", {})

    @torch.no_grad()
    def rank_candidates(
        self,
        buildings: list[StaticBuilding],
        deployable_mask: np.ndarray,
        th_tile: tuple[float, float] | None = None,
        *,
        w_dest: float = 1.0,
        w_2star: float = 0.35,
        w_3star: float = 0.30,
        w_dragon_surv: float = 0.18,
        w_funnel: float = 0.12,
        w_queen_surv: float = 0.05,
        funnel_guard: bool = True,
    ) -> list[dict]:
        cands, sp_np, sc_np = encode_all_candidates(buildings, deployable_mask, th_tile=th_tile)
        sp_t = torch.from_numpy(sp_np).to(self.device)
        sc_t = torch.from_numpy(sc_np).to(self.device)
        preds = self.model(sp_t, sc_t)
        scores = OpeningPlannerNet.composite_score(
            preds,
            w_dest=w_dest,
            w_2star=w_2star,
            w_3star=w_3star,
            w_dragon_surv=w_dragon_surv,
            w_funnel=w_funnel,
            w_queen_surv=w_queen_surv,
        )
        p2 = torch.sigmoid(preds["two_star_logit"])
        p3 = torch.sigmoid(preds["three_star_logit"])

        ranked: list[dict] = []
        for i, cand in enumerate(cands):
            item = dict(cand)
            raw_score = float(scores[i].item())
            d_drift = float(sc_np[i, 17])
            q_drift = float(sc_np[i, 19])
            d_phys = compute_dragon_flank_physics(buildings, cand)
            funnel_pen = 0.0
            dragon_adj = 0.0
            if funnel_guard:
                # 1) Anti-double-deep-wrap & high-drift funnel guard:
                # 41-battle validation audit: double deep_wrap (d=-1 & q=-1) drops 3-star rate from
                # 72.7% (97.4% avg) down to 37.5% (86.4% avg) because both heroes wrap too far around
                # the perpendicular edges and leave the entire entry rim untouched!
                if int(cand["dragon_shift"]) == -1 and int(cand["queen_shift"]) == -1:
                    funnel_pen += 0.025
                if d_drift > 0.35:
                    funnel_pen += 0.018 * (d_drift - 0.35)
                if q_drift > 0.45:
                    funnel_pen += 0.018 * (q_drift - 0.45)

                # 2) TH19 Stage 1 Threat-Asymmetry & Dragon Duke Reflect-Equipment physics:
                # - DODGE anti-Dragon single-target killers (low threat to Miners/Hogs, lethal to Dragon Duke):
                #   Spiky Tower, Monolith, Single Inferno, enemy air-targeting heroes (DD/MP/AQ/RC).
                # - HUNT fast-attack Reflect Fuel (Air X-Bow 7.8/s, Multi-Inferno 7.8/s, Multi-Archer 5.0/s).
                # - HUNT main-army AOE splash killers (Bomb Tower, Super Wizard Tower, Firecracker Tower,
                #   Scattershot) that barely scratch Dragon Duke but melt Miner/Hog swarms!
                refl_hps = float(d_phys["d_refl_hps"])
                splash_val = float(d_phys.get("flank_splash_val", 0.0))
                dragon_adj = (
                    -0.028 * int(d_phys["d_in_spiky"])
                    - 0.025 * int(d_phys["d_in_mono"])
                    - 0.022 * int(d_phys["d_in_ahero"])
                    - 0.018 * int(d_phys["d_in_sinf"])
                    + 0.024 * min(refl_hps / 12.0, 1.0)
                    - (0.012 if refl_hps < 2.0 else 0.0)
                    + 0.011 * min(splash_val, 3.0)
                )
            eff_score = raw_score - funnel_pen + dragon_adj
            item["raw_nn_score"] = round(raw_score, 4)
            item["funnel_penalty"] = round(funnel_pen, 4)
            item["dragon_physics_adj"] = round(dragon_adj, 4)
            item.update(d_phys)
            item["nn_score"] = round(eff_score, 4)
            item["pred_dest"] = round(float(preds["destruction"][i].item()), 4)
            item["pred_2star"] = round(float(p2[i].item()), 4)
            item["pred_3star"] = round(float(p3[i].item()), 4)
            item["pred_dragon_surv"] = round(float(preds["dragon_surv"][i].item()), 4)
            item["pred_funnel"] = round(float(preds["funnel_quality"][i].item()), 4)
            item["pred_dragon_clear"] = round(float(preds["dragon_clear"][i].item()), 4)
            item["pred_queen_surv"] = round(float(preds["queen_surv"][i].item()), 4)
            item["d_inward_drift"] = round(d_drift, 3)
            item["q_inward_drift"] = round(q_drift, 3)
            item["score"] = round(-item["nn_score"], 4)
            ranked.append(item)
        ranked.sort(key=lambda x: x["nn_score"], reverse=True)
        return ranked

    # Backward-compat alias
    rank_24_candidates = rank_candidates

    def select_plan(
        self,
        buildings: list[StaticBuilding],
        deployable_mask: np.ndarray,
        th_tile: tuple[float, float] | None = None,
        *,
        temp: float = 0.0,
        visit_counts: dict[int, int] | None = None,
        ucb_c: float = 0.0,
        top_k: int = 12,
    ) -> tuple[dict, list[dict]]:
        ranked = self.rank_candidates(buildings, deployable_mask, th_tile=th_tile)
        if ucb_c > 0.0 and visit_counts is not None:
            total_n = sum(visit_counts.values()) + 1
            for item in ranked:
                cid = item["candidate_id"]
                n_i = visit_counts.get(cid, 0)
                # Diversify across (side, wing_swap) groups AND across queen_shift / dragon_shift
                # so UCB explores q=0/+1 and d=0/+1 instead of collapsing onto v2's q=-1 prior!
                sw_n = sum(v for k, v in visit_counts.items() if (k // 9) == (cid // 9))
                d_n = sum(v for k, v in visit_counts.items() if ((k % 9) // 3) == ((cid % 9) // 3))
                q_n = sum(v for k, v in visit_counts.items() if (k % 3) == (cid % 3))
                item["ucb_score"] = (
                    item["nn_score"]
                    + ucb_c * math.sqrt(math.log(total_n + 1.0) / (n_i + 1.0))
                    - 0.12 * sw_n
                    - 0.06 * d_n
                    - 0.09 * q_n
                    + float(np.random.uniform(0.0, 0.045))
                )
            chosen = max(ranked, key=lambda x: x["ucb_score"])
            return chosen, ranked

        if temp <= 1e-6:
            return ranked[0], ranked

        pool = ranked[: max(1, min(top_k, len(ranked)))]
        logits = np.array([x["nn_score"] / temp for x in pool], dtype=np.float64)
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        idx = int(np.random.choice(len(pool), p=probs))
        return pool[idx], ranked


def pick_diverse_exploration_candidate(
    buildings: list[StaticBuilding],
    deployable_mask: np.ndarray,
    *,
    th_tile: tuple[float, float] | None = None,
    visited_counts: dict[int, int] | None = None,
    round_idx: int = 1,
) -> tuple[dict, list[dict]]:
    """Select an informative, high-contrast flank-wrap candidate among 72 options for paired A/B collection.

    Mildly prioritizes TH-accessible, low-inward-drift, Monolith/Spiky-safe flank wraps while strongly
    diversifying across (side, wing_swap, dragon_shift, queen_shift) across consecutive rounds.
    """
    cands, _, sc_np = encode_all_candidates(buildings, deployable_mask, th_tile=th_tile)
    visits = visited_counts or {}

    scored = []
    for i, cand in enumerate(cands):
        sc = sc_np[i]
        # sc indices:
        #   0=d_mono(sat16), 1=in_mono, 2=d_spiky(sat16), 3=in_spiky, 4=ad_cnt,
        #   7=d_guard, 10=dist_th, 11=fs_corr, 17=d_inward_drift, 19=q_inward_drift
        prior = (
            -1.45 * float(sc[10])  # strong TH proximity (prevents far-TH 1-stars!)
            - 0.55 * float(sc[11]) # avoid head-on Firespitter cones
            + 0.45 * float(sc[0])  # Dragon Monolith safe distance (saturated @ 16t)
            + 0.30 * float(sc[2])  # Dragon Spiky safe distance (saturated @ 16t)
            - 0.35 * float(sc[1])  # Dragon enters Monolith range
            - 0.25 * float(sc[3])  # Dragon enters Spiky range
            + 0.25 * float(sc[7])  # Dragon Guardian distance
            - 0.65 * float(sc[17]) # penalize Dragon hooking inward into center!
            - 0.65 * float(sc[19]) # penalize Queen hooking inward into center!
        )
        cid = cand["candidate_id"]
        n_v = visits.get(cid, 0)
        sw_visits = sum(v for k, v in visits.items() if (k // 9) == (cid // 9))
        side_visits = sum(v for k, v in visits.items() if (k // 18) == (cid // 18))
        explore_score = prior - 2.0 * n_v - 0.85 * sw_visits - 0.35 * side_visits
        item = dict(cand)
        item["explore_score"] = round(explore_score, 4)
        item["prior_score"] = round(prior, 4)
        item["d_inward_drift"] = round(float(sc[17]), 3)
        item["q_inward_drift"] = round(float(sc[19]), 3)
        item["score"] = round(-explore_score, 4)
        scored.append(item)

    scored.sort(key=lambda x: x["explore_score"], reverse=True)
    chosen = scored[0] if visits else scored[(max(1, round_idx) - 1) % min(8, len(scored))]
    return chosen, scored
