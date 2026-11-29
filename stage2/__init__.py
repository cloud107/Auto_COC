"""Stage 2 Factorized Spatial-Global Policy (BC / AWR / Offline & Online RL) for AI4COC."""

from .dataset import BattleTrajectoryDataset, apply_d4_transform, discover_trajectories
from .policy_net import FactorizedBattlePolicy, SPATIAL_ACTION_SLOTS

__all__ = [
    "BattleTrajectoryDataset",
    "FactorizedBattlePolicy",
    "SPATIAL_ACTION_SLOTS",
    "apply_d4_transform",
    "discover_trajectories",
]
