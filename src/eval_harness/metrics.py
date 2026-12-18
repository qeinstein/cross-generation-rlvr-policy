"""Exact unbiased Pass@k and canonical per-problem outcome aggregation."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    """Exact unbiased estimator 1 - C(n - c, k) / C(n, k) (Chen et al., 2021)."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if n < k:
        raise ValueError(f"n ({n}) must be >= k ({k})")
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    # Product form avoids factorial overflow even for large n.
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1, dtype=np.float64)))


def default_k_ladder(n_samples: int) -> list[int]:
    """Return canonical Pass@k ladder up to n_samples."""
    candidates = [1, 4, 8, 16, 32, 64]
    ks = [k for k in candidates if k <= n_samples]
    if n_samples not in ks:
        ks.append(n_samples)
    return sorted(set(ks))


def aggregate_problem_outcomes(
    per_problem_correct: Sequence[int],
    n_samples: int,
    *,
    ks: Sequence[int] | None = None,
    levels: Sequence[int] | None = None,
    problem_ids: Sequence[str] | None = None,
    extra: dict | None = None,
) -> dict:
    """Aggregate per-problem solve counts into a canonical, statistically complete dict.

    Always preserves 100% per-problem outcome arrays (`per_problem_correct`, `problem_ids`,
    `levels`) so downstream paired bootstrap, sign-permutation, and McNemar tests never
    encounter missing problem-level vectors.
    """
    counts = [int(c) for c in per_problem_correct]
    n_problems = len(counts)
    if n_problems == 0:
        raise ValueError("per_problem_correct must be non-empty")
    for idx, c in enumerate(counts):
        if c < 0 or c > n_samples:
            raise ValueError(f"Problem {idx} has invalid count {c} for n_samples={n_samples}")

    k_list = sorted(set(ks if ks is not None else default_k_ladder(n_samples)))
    k_list = [k for k in k_list if k <= n_samples]

    res: dict = {
        "n_problems": n_problems,
        "n_samples": int(n_samples),
        "avg_at_k": round(float(np.mean([c / n_samples for c in counts])), 6),
        "zero_solve_count": int(sum(1 for c in counts if c == 0)),
    }
    for k in k_list:
        res[f"pass_at_{k}"] = round(
            float(np.mean([pass_at_k_unbiased(n_samples, c, k) for c in counts])),
            6,
        )
    res["pass_at_k"] = res[f"pass_at_{n_samples}"] if f"pass_at_{n_samples}" in res else round(
        float(np.mean([pass_at_k_unbiased(n_samples, c, n_samples) for c in counts])),
        6,
    )

    if levels is not None:
        lvl_list = [int(l) for l in levels]
        if len(lvl_list) != n_problems:
            raise ValueError(f"levels length ({len(lvl_list)}) != n_problems ({n_problems})")
        hard_idx = [i for i, l in enumerate(lvl_list) if l >= 4]
        if hard_idx:
            res["hard_L4_5_n_problems"] = len(hard_idx)
            res["hard_L4_5_avg_at_k"] = round(
                float(np.mean([counts[i] / n_samples for i in hard_idx])),
                6,
            )
            for k in k_list:
                res[f"hard_L4_5_pass_at_{k}"] = round(
                    float(np.mean([pass_at_k_unbiased(n_samples, counts[i], k) for i in hard_idx])),
                    6,
                )
            res["hard_L4_5_pass_at_k"] = (
                res[f"hard_L4_5_pass_at_{n_samples}"]
                if f"hard_L4_5_pass_at_{n_samples}" in res
                else round(
                    float(np.mean([pass_at_k_unbiased(n_samples, counts[i], n_samples) for i in hard_idx])),
                    6,
                )
            )
        res["levels"] = lvl_list

    if problem_ids is not None:
        if len(problem_ids) != n_problems:
            raise ValueError(f"problem_ids length ({len(problem_ids)}) != n_problems ({n_problems})")
        res["problem_ids"] = [str(pid) for pid in problem_ids]

    res["per_problem_correct"] = counts

    if extra:
        res.update(extra)
    return res
