"""Problem-Level Statistical Significance Suite (Step 22).

Strict problem-level paired inference on 100% per-problem outcome arrays (zero rollout-level z-tests):
  1. 10,000-resample paired bootstrap 95% confidence intervals for mean accuracy/Pass@k differences.
  2. Two-sided paired sign-flip permutation test (10,000 resamples) for exact p-values.
  3. Exact two-sided McNemar test on binary Pass@k problem-level discordance counts (b, c).
  4. Multi-seed aggregation (mean +/- sample std, ddof=1) and pooled paired problem-level stats.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def pass_at_k_array(correct_counts: Sequence[int], n_samples: int, k: int | None = None) -> np.ndarray:
    """Convert per-problem correct counts into exact unbiased Pass@k array of shape (N,)."""
    k_eff = n_samples if k is None else min(int(k), int(n_samples))
    out = np.empty(len(correct_counts), dtype=np.float64)
    for i, c_raw in enumerate(correct_counts):
        c = int(c_raw)
        if n_samples - c < k_eff:
            out[i] = 1.0
        else:
            out[i] = 1.0 - float(np.prod(1.0 - k_eff / np.arange(n_samples - c + 1, n_samples + 1)))
    return out


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(vals_a - vals_b) across problems."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"Expected matching non-empty 1D arrays, got {a.shape} vs {b.shape}")
    diff = a - b
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    # Chunked to avoid huge peak memory when N >= 1000 and n_resamples = 10,000
    boot = np.empty(n_resamples, dtype=np.float64)
    chunk = 2000
    n = diff.size
    for st in range(0, n_resamples, chunk):
        ed = min(st + chunk, n_resamples)
        idx = rng.integers(0, n, size=(ed - st, n))
        boot[st:ed] = diff[idx].mean(axis=1)
    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": obs,
        "ci_low": lo,
        "ci_high": hi,
        "se": float(boot.std(ddof=1)),
    }


def paired_sign_permutation_pvalue(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_perm: int = 10_000,
    seed: int = 42,
) -> float:
    """Two-sided exact paired sign-flip permutation p-value with +1/+1 Phipson-Smyth smoothing."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"Expected matching non-empty 1D arrays, got {a.shape} vs {b.shape}")
    diff = a - b
    obs = abs(float(diff.mean()))
    if obs <= 1e-15:
        return 1.0
    rng = np.random.default_rng(seed)
    ge_count = 0
    chunk = 2000
    n = diff.size
    for st in range(0, n_perm, chunk):
        ed = min(st + chunk, n_perm)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(ed - st, n))
        null = np.abs((signs * diff).mean(axis=1))
        ge_count += int((null >= obs - 1e-12).sum())
    return float((ge_count + 1) / (n_perm + 1))


def exact_mcnemar_pvalue(binary_a: Sequence[int | bool], binary_b: Sequence[int | bool]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired binary Pass@k outcomes."""
    a = np.asarray(binary_a, dtype=bool)
    b = np.asarray(binary_b, dtype=bool)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"Expected matching non-empty 1D binary arrays, got {a.shape} vs {b.shape}")
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(~a & b))
    both_pos = int(np.sum(a & b))
    both_neg = int(np.sum(~a & ~b))
    n_disc = a_only + b_only
    if n_disc == 0:
        pval = 1.0
    else:
        k_min = min(a_only, b_only)
        # Exact two-sided binomial p-value: 2 * sum_{i=0}^{k_min} C(n_disc, i) * 0.5^n_disc
        # Computed in log-space for numerical stability even at n_disc > 1000
        log_half_n = -n_disc * math.log(2.0)
        log_terms = [
            math.lgamma(n_disc + 1) - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + log_half_n
            for i in range(k_min + 1)
        ]
        m = max(log_terms)
        tail = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
        pval = min(1.0, 2.0 * tail)
    return {
        "n_problems": int(a.size),
        "a_only": a_only,
        "b_only": b_only,
        "both_correct": both_pos,
        "both_wrong": both_neg,
        "p_mcnemar": float(pval),
    }


def compare_problem_outcomes(
    correct_a: Sequence[int],
    correct_b: Sequence[int],
    *,
    n_samples: int,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Full paired statistical comparison (avg@k + Pass@k bootstrap CI, sign-perm p, McNemar p)."""
    ca = np.asarray(correct_a, dtype=np.float64)
    cb = np.asarray(correct_b, dtype=np.float64)
    avg_a = ca / float(n_samples)
    avg_b = cb / float(n_samples)
    pass_a = (ca > 0).astype(np.float64)
    pass_b = (cb > 0).astype(np.float64)

    avg_ci = paired_bootstrap_ci(avg_a, avg_b, n_resamples=n_resamples, seed=seed)
    avg_p = paired_sign_permutation_pvalue(avg_a, avg_b, n_perm=n_resamples, seed=seed)

    pass_ci = paired_bootstrap_ci(pass_a, pass_b, n_resamples=n_resamples, seed=seed + 1)
    pass_p = paired_sign_permutation_pvalue(pass_a, pass_b, n_perm=n_resamples, seed=seed + 1)
    mcn = exact_mcnemar_pvalue(ca > 0, cb > 0)

    return {
        "n_problems": int(ca.size),
        "n_samples": int(n_samples),
        "avg_at_k": {**avg_ci, "p_perm": avg_p},
        "pass_at_k": {**pass_ci, "p_perm": pass_p, "mcnemar": mcn},
    }


def summarize_multiseed(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"n_seeds": 0, "mean": 0.0, "std": 0.0}
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {
        "n_seeds": int(arr.size),
        "mean": float(arr.mean()),
        "std": std,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }
