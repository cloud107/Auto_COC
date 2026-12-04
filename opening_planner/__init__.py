"""Stage 1 Neural Opening Planner (72-choose-1: 4 sides x 2 wing swaps x 3 Dragon shifts x 3 Queen shifts)."""

from .encoder import (
    NUM_CANDIDATES,
    OPENING_CHANNEL_NAMES,
    OPENING_NUM_CHANNELS,
    OPENING_SCALAR_DIM,
    SIDES,
    candidate_id_to_spec,
    encode_all_candidates,
    encode_opening_candidate,
    enumerate_72_candidates,
    infer_dragon_shift_from_plan,
    infer_queen_shift_from_plan,
    infer_wing_swap_from_plan,
    simulate_funnel_chain,
    spec_to_candidate_id,
)

# Backward-compat alias
encode_all_24_candidates = encode_all_candidates

__all__ = [
    "NUM_CANDIDATES",
    "OPENING_CHANNEL_NAMES",
    "OPENING_NUM_CHANNELS",
    "OPENING_SCALAR_DIM",
    "SIDES",
    "candidate_id_to_spec",
    "encode_all_candidates",
    "encode_all_24_candidates",
    "encode_opening_candidate",
    "enumerate_72_candidates",
    "infer_dragon_shift_from_plan",
    "infer_queen_shift_from_plan",
    "infer_wing_swap_from_plan",
    "simulate_funnel_chain",
    "spec_to_candidate_id",
]
