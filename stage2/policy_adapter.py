"""Runtime adapter wrapping Stage 2 FactorizedBattlePolicy as a drop-in CLOSED_LOOP_MICRO decision brain."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from battle_grid_state import BattleLedgerTracker, GRID_SIZE, LEDGER_VEC_DIM
from potential_fsm import FactorizedAction, HERO_SLOTS, SLOTS, SPELL_SLOTS, compute_action_masks
from th19_threat_model import guardian_one_hot

from .policy_net import FactorizedBattlePolicy


MICRO_EXPLORE_BUCKET_NAMES = {
    0: "free_policy",
    1: "core_gate_mod",
    2: "core_gate_sync",
    3: "hold_tome_rage_combo",
}


class Stage2PolicyAgent:
    """Loads a trained Stage 2 checkpoint and emits legal FactorizedAction objects at 10Hz."""

    def __init__(
        self,
        checkpoint_path: Path,
        *,
        device: str = "auto",
        temperature: float = 0.0,
        min_action_prob: float = 0.40,
        action_cooldown_s: float = 0.60,
        micro_explore_bucket: int | None = None,
        og_explore: bool = False,
    ):
        if device == "auto":
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        cfg = ckpt.get("config", {})
        self.model = FactorizedBattlePolicy(
            in_map_channels=cfg.get("in_map_channels", 13),
            in_vec_dim=cfg.get("in_vec_dim", 28),
            hidden_ch=cfg.get("hidden_ch", 64),
            global_dim=cfg.get("global_dim", 128),
            num_slots=cfg.get("num_slots", 18),
            critic_use_svec=bool(cfg.get("critic_use_svec", False)),
            has_prob_head=bool(cfg.get("has_prob_head", False)),
            policy_vec_dim=cfg.get("policy_vec_dim", None),
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self._fallback_ledger = BattleLedgerTracker()
        self.temperature = temperature
        self.min_action_prob = min_action_prob
        self.action_cooldown_s = action_cooldown_s
        self.micro_explore_bucket = micro_explore_bucket
        self.og_explore = bool(og_explore)
        self.last_action_at = -99.0
        self.last_rc_ability_at = -99.0
        self.last_freeze_at = -99.0
        self.last_tome_at = -99.0
        self._last_army_tile: np.ndarray | None = None
        self._last_army_tile_t: float = -99.0

        yy, xx = np.mgrid[:GRID_SIZE, :GRID_SIZE]
        self._gx = xx.astype(np.float32) + 0.5
        self._gy = yy.astype(np.float32) + 0.5

    def _build_extra(self, state, army_groups, live_guardian_tile, enemy_hero_tiles, active_spells) -> np.ndarray:
        now = float(state["time"])
        extra = np.zeros((5, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        # Extra Ch 0 (Ch 8 of S_map): Normalized leaky incoming-DPS damage load [0, 1] across active army packs
        # (matches TrajectoryRecorder.add bit-for-bit; replaces noisy single-frame HP bar hurt_ratio)
        pack_loads = state.get("damage_pack_loads")
        if pack_loads:
            for ptile, w_p in pack_loads:
                extra[0] += float(w_p) * np.exp(-0.5 * ((self._gx - float(ptile[0])) ** 2 + (self._gy - float(ptile[1])) ** 2) / 4.0)
            np.clip(extra[0], 0.0, 1.0, out=extra[0])
        elif state.get("army_tile") is not None:
            dl = float(state.get("damage_load", 0.0))
            if dl > 0.0:
                t = state["army_tile"]
                extra[0] += dl * np.exp(-0.5 * ((self._gx - float(t[0])) ** 2 + (self._gy - float(t[1])) ** 2) / 4.0)
        g_tile = live_guardian_tile
        if g_tile is None and state.get("guardian") is not None and state["guardian"].alive:
            g_tile = state["guardian"].tile
        if g_tile is not None:
            extra[1] += np.exp(-0.5 * ((self._gx - float(g_tile[0])) ** 2 + (self._gy - float(g_tile[1])) ** 2) / 1.96)
        for et in (enemy_hero_tiles or []):
            extra[2] += np.exp(-0.5 * ((self._gx - float(et[0])) ** 2 + (self._gy - float(et[1])) ** 2) / 1.69)
        for sp in (active_spells or []):
            rem = float(sp["end"] - now)
            if rem <= 0:
                continue
            frac = min(1.0, rem / max(0.1, float(sp["duration"])))
            r2 = float(sp["radius"]) ** 2
            mask = ((self._gx - float(sp["tile"][0])) ** 2 + (self._gy - float(sp["tile"][1])) ** 2) <= r2
            if sp["slot"] == 11:
                extra[3][mask] = np.maximum(extra[3][mask], frac)
            elif sp["slot"] == 12:
                extra[4][mask] = np.maximum(extra[4][mask], frac)
        return extra

    def step(
        self,
        state: dict,
        card_counts: dict[int, int],
        hero_states: list[int],
        *,
        army_groups: list[dict] | None = None,
        enemy_hero_tiles: list[np.ndarray] | None = None,
        fallen_hero_slot: int | None = None,
        live_guardian_tile: np.ndarray | None = None,
        active_spells: list[dict] | None = None,
        hero_hps: dict[int, float] | None = None,
        phase: str = "CLOSED_LOOP_MICRO",
    ) -> FactorizedAction:
        now = float(state["time"])
        spatial = state["spatial"]
        raw_at = state.get("army_tile")
        if raw_at is not None:
            self._last_army_tile = np.asarray(raw_at, dtype=np.float32)
            self._last_army_tile_t = now
        eff_army_tile = (
            self._last_army_tile
            if (self._last_army_tile is not None and (now - self._last_army_tile_t) <= 2.5)
            else None
        )
        army_vel = state.get("army_vel_tile")

        slot_mask, _ = compute_action_masks(
            card_counts,
            hero_states,
            spatial[7],
            army_channel=spatial[4],
            hero_channel=spatial[5],
            army_tile=eff_army_tile,
            army_vel=army_vel,
        )
        # Never let Stage 2 micro re-cast Ice Block (slot 14) or Queen Ability (slot 8) — both are owned
        # exclusively by FlankHeroMicroNet / flank controller across Stage 1 + Stage 2 to avoid dual-net conflicts!
        slot_mask[SLOTS["ice_block"]] = False
        slot_mask[SLOTS["archer_queen"]] = False
        if fallen_hero_slot is None:
            slot_mask[SLOTS["revive_spell"]] = False

        # Physical troop-presence & combat-engagement hard guardrails (NO hardcoded Heal cooldown, NO d_edge!):
        # Prevent buff spells (Heal 11 / Rage 17) and tactical disruption spells (Freeze 12 / Totem 13 / Poison 15)
        # from firing before the main army is actually present or engaged with enemy defenses.
        friendly_map = spatial[4] + 0.5 * spatial[5]
        has_friendly = bool(float(friendly_map.max()) >= 0.25 or eff_army_tile is not None)
        if not has_friendly:
            for sp_k in ("healing_spell", "rage_spell", "freeze_spell", "totem_spell", "poison_spell"):
                slot_mask[SLOTS[sp_k]] = False
        else:
            inc_d_g = state.get("incoming_dps") or {}
            tot_dps_g = float(inc_d_g.get("total_dps", 0.0))
            dmg_load_g = float(state.get("damage_load", 0.0))
            in_combat = (tot_dps_g >= 120.0) or (dmg_load_g >= 0.12)
            if not in_combat:
                # Fallback spatial proximity check: any surviving TH/Core/Normal defense within 8.5t of main army
                def_map = spatial[0] + spatial[1] + spatial[2]
                if eff_army_tile is not None:
                    d2_def = (self._gx - float(eff_army_tile[0])) ** 2 + (self._gy - float(eff_army_tile[1])) ** 2
                    in_combat = bool(float(def_map[d2_def <= 72.25].max()) >= 0.25) if (d2_def <= 72.25).any() else False
                elif float(friendly_map.max()) >= 0.25:
                    fr_r, fr_c = np.unravel_index(int(np.argmax(friendly_map)), friendly_map.shape)
                    d2_def = (self._gx - (float(fr_c) + 0.5)) ** 2 + (self._gy - (float(fr_r) + 0.5)) ** 2
                    in_combat = bool(float(def_map[d2_def <= 72.25].max()) >= 0.25) if (d2_def <= 72.25).any() else False
            if not in_combat:
                slot_mask[SLOTS["healing_spell"]] = False
                slot_mask[SLOTS["rage_spell"]] = False
        # Stagger Freeze Spell (slot 12) & RC Frost Flake (slot 10) cleanly past the >7.0s positive chain window:
        # 1) Let RC Frost Flake lead the opening wave (suppress Freeze for first 6.0s while RC ability is unused);
        # 2) Hold Freeze for 7.2s after RC Frost Flake;
        # 3) Hold non-emergency RC (hp > 30%) for 7.2s if Freeze fired first.
        rc_unused = len(hero_states) >= 4 and int(hero_states[3]) == 1
        if (now < 6.0 and rc_unused) or (now - self.last_rc_ability_at) < 7.2:
            slot_mask[SLOTS["freeze_spell"]] = False
        rc_hp_now = float((hero_hps or {}).get(SLOTS["royal_champion"], 1.0))
        if (now - self.last_freeze_at) < 7.2 and rc_hp_now > 0.30:
            slot_mask[SLOTS["royal_champion"]] = False

        # Training-collection-only Rage(17)/Tome(9) timing-bucket UCB exploration (strictly OFF when None!):
        # Uses ONLY live core/TH 5-tile contact & incoming DPS (ZERO d_edge restriction!).
        force_sync_rage = False
        force_combo_tome = False
        if self.micro_explore_bucket in (1, 2, 3):
            bkt = int(self.micro_explore_bucket)
            at = state.get("army_tile")
            if at is not None:
                ac, ar = float(at[0]), float(at[1])
                circ5 = ((self._gx - ac) ** 2 + (self._gy - ar) ** 2) <= 25.0
                army_th5 = bool(circ5.any() and float(spatial[0][circ5].max()) >= 0.25)
                army_core5 = float(spatial[1][circ5].sum()) if circ5.any() else 0.0
            else:
                army_th5, army_core5 = False, 0.0
            inc_d = state.get("incoming_dps") or {}
            tot_dps = float(inc_d.get("total_dps", 0.0))
            gw_hp_now = float((hero_hps or {}).get(SLOTS["grand_warden"], 1.0))
            tome_just_fired = 0.0 <= (now - self.last_tome_at) <= 2.5

            if bkt == 1:  # core_gate_mod: hold Rage until moderate core/TH contact or >=750 DPS
                rage_ready = army_th5 or (army_core5 >= 22.0) or (tot_dps >= 750.0) or (now >= 18.0)
                if not rage_ready:
                    slot_mask[SLOTS["rage_spell"]] = False
            elif bkt == 2:  # core_gate_sync: hold Rage for strong core/TH or Tome sync; sync immediately on Tome
                rage_ready = tome_just_fired or army_th5 or (army_core5 >= 32.0) or (tot_dps >= 950.0) or (now >= 22.0)
                if not rage_ready:
                    slot_mask[SLOTS["rage_spell"]] = False
                elif tome_just_fired and slot_mask[SLOTS["rage_spell"]] and (army_th5 or army_core5 >= 16.0 or tot_dps >= 550.0):
                    force_sync_rage = True
            elif bkt == 3:  # hold_tome_rage_combo: hold BOTH Tome & Rage for peak core/TH burst, then fire together
                peak_ready = army_th5 or (army_core5 >= 36.0) or (tot_dps >= 1050.0) or (now >= 22.0)
                if not peak_ready:
                    slot_mask[SLOTS["rage_spell"]] = False
                    if gw_hp_now > 0.35:
                        slot_mask[SLOTS["grand_warden"]] = False
                else:
                    if slot_mask[SLOTS["grand_warden"]] and slot_mask[SLOTS["rage_spell"]] and (army_th5 or army_core5 >= 36.0 or tot_dps >= 1150.0):
                        force_combo_tome = True
                    elif tome_just_fired and slot_mask[SLOTS["rage_spell"]]:
                        force_sync_rage = True

        if (now - self.last_action_at) < self.action_cooldown_s:
            return FactorizedAction(0, None, "noop", "stage2_cooldown", phase, slot_mask, None)

        if force_combo_tome:
            self.last_action_at = now
            self.last_tome_at = now
            return FactorizedAction(SLOTS["grand_warden"], None, "hero_ability", "stage2_ucb_b3_tome_combo", phase, slot_mask, None)
        if force_sync_rage and state.get("army_tile") is not None:
            at = state["army_tile"]
            rg = (int(np.clip(round(float(at[0])), 0, GRID_SIZE - 1)), int(np.clip(round(float(at[1])), 0, GRID_SIZE - 1)))
            _, gmask = compute_action_masks(card_counts, hero_states, spatial[7], SLOTS["rage_spell"], th_channel=spatial[0])
            self.last_action_at = now
            return FactorizedAction(SLOTS["rage_spell"], rg, "spell", f"stage2_ucb_b{self.micro_explore_bucket}_rage_sync", phase, slot_mask, gmask)

        extra = self._build_extra(state, army_groups, live_guardian_tile, enemy_hero_tiles, active_spells)
        s_map_np = np.concatenate([spatial.astype(np.float32), extra], axis=0)[None, ...]
        hps = hero_hps or {}
        hp_vec = np.array([float(hps.get(s, 0.0)) for s in (7, 8, 9, 10)], dtype=np.float32)
        g_vec = state["global"].astype(np.float32)
        if self.model.in_vec_dim == 26 and len(g_vec) == 24:
            g_vec = np.concatenate([g_vec[:18], g_vec[20:]], axis=0)
        parts = [g_vec, hp_vec]
        if self.model.in_vec_dim >= 34:
            inc_d = state.get("incoming_dps") or {}
            g_obj = state.get("guardian")
            g_nm = getattr(g_obj, "name", None) if g_obj is not None else None
            g_sm, g_lg, g_ls = guardian_one_hot(g_nm)
            t_vec = np.array(
                [
                    float(np.clip(float(inc_d.get("total_dps", 0.0)) / 1200.0, 0.0, 2.0)),
                    float(np.clip(float(inc_d.get("splash_dps", 0.0)) / 1000.0, 0.0, 2.0)),
                    float(np.clip(float(inc_d.get("guardian_dps", 0.0)) / 500.0, 0.0, 2.0)),
                    g_sm,
                    g_lg,
                    g_ls,
                ],
                dtype=np.float32,
            )
            parts.append(t_vec)
        # Live Guardian proximity [guardian_alive, army_guardian_dist/44] (bit-for-bit match to dataset.py dims 34..35!)
        g_alive_f = 1.0 if float(extra[1].max()) >= 0.25 else 0.0
        g_dist_t = 99.0
        if g_alive_f > 0.5:
            gr_i, gc_i = np.unravel_index(int(np.argmax(extra[1])), extra[1].shape)
            gx_l, gy_l = float(gc_i) + 0.5, float(gr_i) + 0.5
            if eff_army_tile is not None:
                ax_l, ay_l = float(eff_army_tile[0]), float(eff_army_tile[1])
            elif float(spatial[4].sum()) > 1e-3:
                asum_l = float(spatial[4].sum())
                ax_l = float((spatial[4] * self._gx).sum() / asum_l)
                ay_l = float((spatial[4] * self._gy).sum() / asum_l)
            else:
                ax_l, ay_l = GRID_SIZE * 0.5, GRID_SIZE * 0.5
            g_dist_t = float(np.hypot(ax_l - gx_l, ay_l - gy_l))
            g_dist_norm = float(np.clip(g_dist_t / float(GRID_SIZE), 0.0, 1.0))
        else:
            g_dist_norm = 1.0
        if self.model.in_vec_dim == 36 or self.model.in_vec_dim >= 36 + LEDGER_VEC_DIM:
            parts.append(np.array([g_alive_f, g_dist_norm], dtype=np.float32))
        if self.model.in_vec_dim >= 34 + LEDGER_VEC_DIM:
            l_vec = state.get("ledger_vec")
            if l_vec is None:
                ds_st = state.get("damage_state") or {}
                l_vec = self._fallback_ledger.update(
                    now,
                    spatial,
                    float(g_vec[1]),
                    eff_dps=float(ds_st.get("eff_dps", 0.0)),
                    under_tome=bool(ds_st.get("under_tome", False)),
                    under_heal=bool(ds_st.get("under_heal", False)),
                )
            parts.append(np.asarray(l_vec, dtype=np.float32))
        s_vec_np = np.concatenate(parts, axis=0)[: self.model.in_vec_dim][None, ...]
        sm_use = slot_mask[: self.model.num_slots + 1]

        s_map_t = torch.from_numpy(s_map_np).to(self.device)
        s_vec_t = torch.from_numpy(s_vec_np).to(self.device)
        slot_mask_t = torch.from_numpy(sm_use[None, ...]).to(self.device)

        def grid_mask_fn(chosen_slot: int) -> torch.Tensor:
            _, gm = compute_action_masks(
                card_counts,
                hero_states,
                spatial[7],
                chosen_slot,
                th_channel=spatial[0],
                army_channel=spatial[4],
                hero_channel=spatial[5],
                army_tile=eff_army_tile,
                army_vel=army_vel,
            )
            return torch.from_numpy(gm[None, ...]).to(self.device)

        slot, grid, prob, val_est = self.model.act(
            s_map_t,
            s_vec_t,
            slot_mask_t,
            grid_mask_fn,
            temperature=self.temperature,
            min_action_prob=self.min_action_prob,
        )
        # Revive Spell (slot 16) is rare (1 frame/battle) and already strictly safety-gated by `fallen_hero_slot`
        # (only non-None when Dragon Duke is KO'd and safe to revive). Trigger if model gives >=0.12 prob or >=45s.
        if slot == 0 and fallen_hero_slot is not None and slot_mask[SLOTS["revive_spell"]]:
            with torch.no_grad():
                _, joint_z, _ = self.model.encode(s_map_t, s_vec_t)
                sl_rev = self.model.slot_head(joint_z).masked_fill(~slot_mask_t, -1e4)
                p_rev = float(torch.softmax(sl_rev, dim=-1)[0, SLOTS["revive_spell"]].item())
            if p_rev >= 0.12 or now >= 45.0:
                self.last_action_at = now
                return FactorizedAction(
                    SLOTS["revive_spell"],
                    (int(fallen_hero_slot), -1),
                    "revive_hud",
                    f"stage2_revive_p={p_rev:.2f}",
                    phase,
                    slot_mask,
                    None,
                )
        if slot == 0:
            return FactorizedAction(0, None, "noop", f"stage2_noop_v={val_est:.2f}", phase, slot_mask, None)

        # Restrained Guardian early-Tome guardrail: ONLY when Guardian is alive >11t away, TH is >8.5t away,
        # Warden is healthy (>60% HP), splash/total DPS is non-lethal (<450 / <950), AND Heal is still in hand,
        # raise Tome confidence threshold (0.40 -> 0.68) so casual early jitter does not burn Tome before Guardian contact!
        if slot == SLOTS["grand_warden"] and g_alive_f > 0.5 and g_dist_t > 11.0:
            th_alive_l = float(spatial[0].max()) >= 0.25
            if th_alive_l:
                tr_l, tc_l = np.unravel_index(int(np.argmax(spatial[0])), spatial[0].shape)
                if eff_army_tile is not None:
                    d_th_l = float(np.hypot(float(eff_army_tile[0]) - (tc_l + 0.5), float(eff_army_tile[1]) - (tr_l + 0.5)))
                else:
                    d_th_l = 99.0
            else:
                d_th_l = 99.0
            gw_hp_l = float(hps.get(SLOTS["grand_warden"], 1.0))
            inc_d_l = state.get("incoming_dps") or {}
            sp_dps_l = float(inc_d_l.get("splash_dps", 0.0))
            tot_dps_l = float(inc_d_l.get("total_dps", 0.0))
            has_heal_l = int(card_counts.get(SLOTS["healing_spell"], 0)) > 0
            if (
                d_th_l > 8.5
                and gw_hp_l > 0.60
                and sp_dps_l < 450.0
                and tot_dps_l < 950.0
                and has_heal_l
                and prob < 0.78
            ):
                return FactorizedAction(
                    0,
                    None,
                    "noop",
                    f"stage2_hold_tome_for_guardian(dg={g_dist_t:.1f},p={prob:.2f})",
                    phase,
                    slot_mask,
                    None,
                )

        self.last_action_at = now
        if slot == SLOTS["royal_champion"]:
            self.last_rc_ability_at = now
        elif slot == SLOTS["freeze_spell"]:
            self.last_freeze_at = now
        elif slot == SLOTS["grand_warden"]:
            self.last_tome_at = now
        if slot == SLOTS["revive_spell"] and fallen_hero_slot is not None:
            return FactorizedAction(
                slot, (int(fallen_hero_slot), -1), "revive_hud", f"stage2_revive_p={prob:.2f}", phase, slot_mask, None
            )
        if slot in HERO_SLOTS:
            return FactorizedAction(slot, None, "hero_ability", f"stage2_hero_p={prob:.2f}_v={val_est:.2f}", phase, slot_mask, None)
        _, gmask = compute_action_masks(
            card_counts,
            hero_states,
            spatial[7],
            slot,
            th_channel=spatial[0],
            army_channel=spatial[4],
            hero_channel=spatial[5],
            army_tile=eff_army_tile,
            army_vel=army_vel,
        )
        kind = "spell" if slot in SPELL_SLOTS else "deploy"
        reason = f"stage2_{kind}_p={prob:.2f}_v={val_est:.2f}"
        # Training-collection-only Overgrowth (slot 18) spatial exploration across distinct legal flank clusters
        # (strictly disabled during validation/eval when self.og_explore=False!)
        if self.og_explore and slot == SLOTS["overgrowth_spell"]:
            with torch.no_grad():
                f_map_og, _, g_emb_og = self.model.encode(s_map_t, s_vec_t)
                sl_t = torch.tensor([slot], dtype=torch.long, device=self.device)
                g_feat = self.model.grid_cond(f_map_og, g_emb_og + self.model.slot_embed(sl_t))
                gl_np = self.model.grid_head(g_feat).flatten().float().cpu().numpy().reshape(GRID_SIZE, GRID_SIZE)
            # Blend policy spatial score with live Ch 1 core defense pockets (excluding <=9t around TH via gmask)
            cand_score = np.where(gmask, gl_np + 1.2 * spatial[1], -1e9)
            flat_ord = np.argsort(cand_score.ravel())[::-1]
            cands: list[tuple[int, int, float]] = []
            for fi in flat_ord:
                val = float(cand_score.ravel()[fi])
                if val < -1e8:
                    break
                r_c, c_c = int(fi // GRID_SIZE), int(fi % GRID_SIZE)
                if all((r_c - pr) ** 2 + (c_c - pc) ** 2 >= 36 for pc, pr, _ in cands):
                    cands.append((c_c, r_c, val))
                    if len(cands) >= 4:
                        break
            if len(cands) >= 2:
                scores = np.array([v for _, _, v in cands], dtype=np.float64)
                scores = (scores - scores.max()) / 1.5
                probs_og = np.exp(scores)
                probs_og /= probs_og.sum()
                pick_i = int(np.random.choice(len(cands), p=probs_og))
                grid = (cands[pick_i][0], cands[pick_i][1])
                reason = f"stage2_og_explore_k={pick_i}_p={prob:.2f}_v={val_est:.2f}"
        return FactorizedAction(slot, grid, kind, reason, phase, slot_mask, gmask)
