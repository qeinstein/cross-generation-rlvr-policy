"""Reusable offline Rank-k decision-fork compiler package."""

from .rank_adapter import TARGET_SUFFIXES, RankKLinear, attach_rank_adapters, save_rank_adapters
from .targets import (
    FACTORIAL_ARMS,
    build_target_probs,
    build_token_mask,
    compute_delta_af,
    compute_shift_diagnostics,
)

__all__ = [
    "TARGET_SUFFIXES",
    "RankKLinear",
    "attach_rank_adapters",
    "save_rank_adapters",
    "FACTORIAL_ARMS",
    "build_target_probs",
    "build_token_mask",
    "compute_delta_af",
    "compute_shift_diagnostics",
]
