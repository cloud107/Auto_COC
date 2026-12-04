"""Live inference & smart paired-exploration selector for the 24-choose-1 Opening Planner."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from .encoder import (
    NUM_CANDIDATES,
    StaticBuilding,
    encode_all_24_candidates,
)
from .model import OpeningPlannerNet


class OpeningPlannerPolicy:
    """Loads a trained OpeningPlannerNet checkpoint and scores all 24 opening plans in <5ms."""

    def __init__(self, ckpt_path: str | Path, device: str = "auto"):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
        cfg = ckpt.get("model_cfg", {})
        self.model = OpeningPlannerNet(
            in_channels=int(cfg.get("in_channels", 40)),
            scalar_dim=int(cfg.get("scalar_dim", 16)),
            base_ch=int(cfg.get("base_ch", 32)),
            dropout=float(cfg.get("dropout", 0.25)),
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.ckpt_path = str(ckpt_path)
        self.meta = ckpt.get("metrics", {})

    @torch.no_grad()
    def rank_24_candidates(
        self,
        buildings: list[StaticBuilding],
        deployable_mask: np.ndarray,
        th_tile: tuple[float, float] | None = None,
        *,
        w_dest: float = 1.0,
        w_3star: float = 0.25,
        w_dragon_surv: float = 0.18,
        w_queen_surv: float = 0.05,
    ) -> list[dict]:
        cands, sp_np, sc_np = encode_all_24_candidates(buildings, deployable_mask, th_tile=th_tile)
        sp_t = torch.from_numpy(sp_np).to(self.device)
        sc_t = torch.from_numpy(sc_np).to(self.device)
        preds = self.model(sp_t, sc_t)
        scores = OpeningPlannerNet.composite_score(
            preds,
            w_dest=w_dest,
            w_3star=w_3star,
            w_dragon_surv=w_dragon_surv,
            w_queen_surv=w_queen_surv,
        )
        p3 = torch.sigmoid(preds["three_star_logit"])

        ranked: list[dict] = []
        for i, cand in enumerate(cands):
            item = dict(cand)
            item["nn_score"] = round(float(scores[i].item()), 4)
            item["pred_dest"] = round(float(preds["destruction"][i].item()), 4)
            item["pred_3star"] = round(float(p3[i].item()), 4)
            item["pred_dragon_surv"] = round(float(preds["dragon_surv"][i].item()), 4)
            item["pred_dragon_clear"] = round(float(preds["dragon_clear"][i].item()), 4)
            item["pred_queen_surv"] = round(float(preds["queen_surv"][i].item()), 4)
            item["score"] = round(-item["nn_score"], 4)  # lower-is-better compat
            ranked.append(item)
        ranked.sort(key=lambda x: x["nn_score"], reverse=True)
        return ranked

    def select_plan(
        self,
        buildings: list[StaticBuilding],
        deployable_mask: np.ndarray,
        th_tile: tuple[float, float] | None = None,
        *,
        temp: float = 0.0,
        visit_counts: dict[int, int] | None = None,
        ucb_c: float = 0.0,
        top_k: int = 8,
    ) -> tuple[dict, list[dict]]:
        ranked = self.rank_24_candidates(buildings, deployable_mask, th_tile=th_tile)
        if ucb_c > 0.0 and visit_counts is not None:
            total_n = sum(visit_counts.values()) + 1
            for item in ranked:
                n_i = visit_counts.get(item["candidate_id"], 0)
                item["ucb_score"] = item["nn_score"] + ucb_c * math.sqrt(math.log(total_n + 1.0) / (n_i + 1.0))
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
    """Select an informative, high-contrast opening candidate for paired A/B data collection.

    Before a neural planner exists (or during cold-start exploration), we want rich paired contrast
    on every training base:
      - Covers all plausible sides (weighted toward TH proximity & Firespitter avoidance, but still
        exploring both wing_swap=0 and wing_swap=1 and all 3 Dragon shifts -1/0/+1)
      - Explicitly prioritizes untested (side, wing_swap, dragon_shift) combinations so every
        consecutive round on the same A/B base produces clean counterfactual pairs!
    """
    cands, _, sc_np = encode_all_24_candidates(buildings, deployable_mask, th_tile=th_tile)
    visits = visited_counts or {}

    # Compute a mild physical plausibility prior ONLY for exploration ordering (never blocks exploration!)
    # sc_np indices: 0=d_mono, 1=in_mono, 2=d_spiky, 3=in_spiky, 4=ad_cnt, 7=d_guard, 10=dist_th, 11=fs_corr
    scored = []
    for i, cand in enumerate(cands):
        sc = sc_np[i]
        # Plausibility keeps exploration focused on competitive openings while covering Monolith/Spiky contrasts
        prior = (
            -1.2 * float(sc[10])   # closer to TH
            - 0.45 * float(sc[11]) # less head-on Firespitter
            + 0.35 * float(sc[0])  # Dragon Monolith distance
            + 0.25 * float(sc[2])  # Dragon Spiky distance
            - 0.25 * float(sc[1])  # Dragon inside Monolith
            - 0.20 * float(sc[3])  # Dragon inside Spiky
            + 0.30 * float(sc[7])  # Dragon Guardian distance
        )
        cid = cand["candidate_id"]
        n_v = visits.get(cid, 0)
        # Also penalize reusing the same (side, wing_swap) pair so rounds immediately contrast wing swaps & sides!
        sw_visits = sum(
            v for k, v in visits.items()
            if (k // 3) == (cid // 3)
        )
        side_visits = sum(
            v for k, v in visits.items()
            if (k // 6) == (cid // 6)
        )
        explore_score = prior - 2.0 * n_v - 0.85 * sw_visits - 0.35 * side_visits
        item = dict(cand)
        item["explore_score"] = round(explore_score, 4)
        item["prior_score"] = round(prior_score := prior, 4)
        item["score"] = round(-explore_score, 4)
        scored.append(item)

    scored.sort(key=lambda x: x["explore_score"], reverse=True)
    # Deterministic round-aware tie breaking so repeated calls without state still diversify cleanly
    chosen = scored[0] if visits else scored[(max(1, round_idx) - 1) % min(6, len(scored))]
    return chosen, scored
