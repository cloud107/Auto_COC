"""Stage 1 Neural Opening Planner (24-choose-1: 4 sides x 2 wing swaps x 3 Dragon shifts)."""

from .encoder import (
    NUM_CANDIDATES,
    OPENING_CHANNEL_NAMES,
    OPENING_NUM_CHANNELS,
    OPENING_SCALAR_DIM,
    SIDES,
    candidate_id_to_spec,
    encode_all_24_candidates,
    encode_opening_candidate,
    enumerate_24_candidates,
    infer_wing_swap_from_plan,
    spec_to_candidate_id,
)

__all__ = [
    "NUM_CANDIDATES",
    "OPENING_CHANNEL_NAMES",
    "OPENING_NUM_CHANNELS",
    "OPENING_SCALAR_DIM",
    "SIDES",
    "candidate_id_to_spec",
    "encode_all_24_candidates",
    "encode_opening_candidate",
    "enumerate_24_candidates",
    "infer_wing_swap_from_plan",
    "spec_to_candidate_id",
]
