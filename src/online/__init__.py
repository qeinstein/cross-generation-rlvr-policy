"""Unified online RLVR / OPD / S2D-OPD / RELEX baselines package (Steps 9-10, 15)."""

from .losses import (
    compute_direct_opd_loss,
    compute_grpo_advantages,
    compute_grpo_loss,
    compute_s2d_opd_loss,
)
from .relex import extrapolate_relex_state_dicts

__all__ = [
    "compute_grpo_advantages",
    "compute_grpo_loss",
    "compute_direct_opd_loss",
    "compute_s2d_opd_loss",
    "extrapolate_relex_state_dicts",
]
