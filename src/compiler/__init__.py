"""Reusable offline Rank-k decision-fork compiler package."""

from .default_recipe import (
    DEFAULT_CONFIG,
    ForkCompileDefaultConfig,
    build_round2_proximal_targets,
    compile_fork_default,
    fit_fork_default_from_cached,
    should_run_round2,
)
from .rank_adapter import TARGET_SUFFIXES, RankKLinear, attach_rank_adapters, save_rank_adapters
from .targets import (
    FACTORIAL_ARMS,
    build_target_probs,
    build_token_mask,
    compute_delta_af,
    compute_shift_diagnostics,
)

__all__ = [
    "DEFAULT_CONFIG",
    "ForkCompileDefaultConfig",
    "build_round2_proximal_targets",
    "compile_fork_default",
    "fit_fork_default_from_cached",
    "should_run_round2",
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
