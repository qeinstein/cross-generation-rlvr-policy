"""Unified, high-throughput vLLM evaluation harness for cross-generation RLVR research."""

from .accounting import ComputeTracker, detect_hardware_info, load_compute_ledger
from .metrics import aggregate_problem_outcomes, pass_at_k_unbiased
from .verifiers import (
    extract_boxed,
    extract_gsm8k_gold,
    extract_python_code,
    math_answers_match,
    normalize_math_answer,
    verify_code_scripts_parallel,
)

__all__ = [
    "ComputeTracker",
    "detect_hardware_info",
    "load_compute_ledger",
    "aggregate_problem_outcomes",
    "pass_at_k_unbiased",
    "extract_boxed",
    "extract_gsm8k_gold",
    "extract_python_code",
    "math_answers_match",
    "normalize_math_answer",
    "verify_code_scripts_parallel",
]
