"""Unit tests for problem-level statistical significance suite (Step 22)."""

from __future__ import annotations

import numpy as np
import pytest

from src.eval_harness.stats import (
    compare_problem_outcomes,
    exact_mcnemar_pvalue,
    paired_bootstrap_ci,
    paired_sign_permutation_pvalue,
    summarize_multiseed,
)


def test_paired_bootstrap_and_permutation_detect_clear_signal():
    a = np.array([1.0] * 40 + [0.0] * 10)
    b = np.array([0.0] * 40 + [0.0] * 10)
    ci = paired_bootstrap_ci(a, b, n_resamples=2000, seed=0)
    assert ci["diff"] == pytest.approx(0.80, abs=1e-9)
    assert ci["ci_low"] > 0.65 and ci["ci_high"] < 0.95
    p = paired_sign_permutation_pvalue(a, b, n_perm=2000, seed=0)
    assert p < 0.001


def test_paired_tests_null_identical_arrays():
    x = np.linspace(0.0, 1.0, 50)
    ci = paired_bootstrap_ci(x, x, n_resamples=1000, seed=1)
    assert ci["diff"] == 0.0 and ci["ci_low"] == 0.0 and ci["ci_high"] == 0.0
    assert paired_sign_permutation_pvalue(x, x, n_perm=1000, seed=1) == 1.0


def test_exact_mcnemar_known_binomial_case():
    # b=10, c=0 -> exact two-sided binomial p = 2 * (0.5^10) = 2/1024 = 0.001953125
    a = [1] * 10 + [1] * 5 + [0] * 5
    b = [0] * 10 + [1] * 5 + [0] * 5
    res = exact_mcnemar_pvalue(a, b)
    assert res["a_only"] == 10 and res["b_only"] == 0
    assert res["p_mcnemar"] == pytest.approx(2.0 / 1024.0, rel=1e-9)


def test_compare_problem_outcomes_and_multiseed():
    ca = [6] * 30 + [0] * 20
    cb = [2] * 30 + [0] * 20
    out = compare_problem_outcomes(ca, cb, n_samples=8, n_resamples=1000, seed=42)
    assert out["avg_at_k"]["diff"] == pytest.approx(0.30, abs=1e-9)
    assert out["avg_at_k"]["p_perm"] < 0.005
    # Pass@8 is identical (both solve the same 30 problems >= 1 time)
    assert out["pass_at_k"]["diff"] == pytest.approx(0.0, abs=1e-9)
    assert out["pass_at_k"]["mcnemar"]["p_mcnemar"] == 1.0

    ms = summarize_multiseed([0.50, 0.52, 0.54])
    assert ms["n_seeds"] == 3
    assert ms["mean"] == pytest.approx(0.52, abs=1e-9)
    assert ms["std"] == pytest.approx(0.02, abs=1e-9)
