#!/usr/bin/env python3
"""Step 12 — Lock Prospective Out-of-Sample Regime Predictions (PREREGISTERED_PREDICTIONS.json).

Reads verified Step-0 audit artifacts from Step 11 (`results/evals/step11_prereg_audits.json`),
verifies all 6 unseen pairs are present and strictly finite (zero NaN/Inf allowed), applies the
frozen threshold gamma_CSH* = 0.10 from the Dec 5 draft, and writes `PREREGISTERED_PREDICTIONS.json`
with a cryptographic SHA-256 content hash ready for timestamped git commit BEFORE running
any Pillar 1-4 transfers or RELEX baselines.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compiler.step0_audit import FROZEN_GAMMA_CSH_THRESHOLD, predict_regime
from src.eval_harness.runner import atomic_write_json

REQUIRED_UNSEEN_PAIRS: list[str] = [
    "qwen25_7b_to_qwen3_8b",
    "qwen25_14b_to_qwen3_14b",
    "olmo3_s1_to_s2_7b",
    "qwen25_14b_to_llama31_8b",
    "olmo3_7b_rlzero_to_qwen3_8b",
    "qwen25_14b_to_qwen35_9b",
]


def _require_finite(name: str, value: Any) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite Step-0 diagnostic {name}={value!r}; cannot lock pre-registration.")
    return fval


def build_preregistered_predictions(
    step11_report: dict[str, Any],
    *,
    required_pairs: list[str] = REQUIRED_UNSEEN_PAIRS,
    threshold: float = FROZEN_GAMMA_CSH_THRESHOLD,
) -> dict[str, Any]:
    pairs_in = step11_report.get("pairs", {})
    missing = [p for p in required_pairs if p not in pairs_in]
    if missing:
        raise ValueError(f"Cannot lock PREREGISTERED_PREDICTIONS.json; missing Step-0 audits: {missing}")

    locked_entries: dict[str, Any] = {}
    for pk in required_pairs:
        rec = pairs_in[pk]
        csa = rec["cold_start_audit"]
        ab = rec["absorption_audit"]

        gamma_full = _require_finite(f"{pk}.gamma_full", csa["math500_full"]["cold_start_hard_frac"])
        gamma_hard = _require_finite(f"{pk}.gamma_hard", csa["math500_hard_L4_5"]["cold_start_hard_frac"])
        gamma_120 = _require_finite(f"{pk}.gamma_120", csa["math500_120_stratified"]["cold_start_hard_frac"])
        m2_avg8 = _require_finite(f"{pk}.m2_avg8", csa["math500_full"]["m2_avg_at_k"])
        m1_avg8 = _require_finite(f"{pk}.m1_avg8", csa["math500_full"]["m1_avg_at_k"])
        matched_t = _require_finite(f"{pk}.matched_null_T", ab["matched_null_T"])
        fork_excess = _require_finite(f"{pk}.fork_excess", ab["forks_top20pct"]["excess_absorption_over_null"])
        rout_excess = _require_finite(f"{pk}.rout_excess", ab["routine_80pct"]["excess_absorption_over_null"])
        fork_realized_med = _require_finite(
            f"{pk}.fork_realized_med",
            ab["forks_top20pct"].get("realized_token_median_abs_delta_rl", ab["forks_top20pct"].get("median_abs_delta_rl")),
        )

        pred_full = predict_regime(gamma_full, threshold=threshold)
        pred_hard = predict_regime(gamma_hard, threshold=threshold)

        locked_entries[pk] = {
            "pillar": rec["pillar"],
            "mode": rec["mode"],
            "prompt_mode": rec["prompt_mode"],
            "models": rec["models"],
            "step0_diagnostics": {
                "gamma_csh_math500_full": gamma_full,
                "gamma_csh_math500_hard_L4_5": gamma_hard,
                "gamma_csh_math500_120_stratified": gamma_120,
                "m2_base_math500_avg8": m2_avg8,
                "m1_rl_math500_avg8": m1_avg8,
                "matched_null_T": matched_t,
                "matched_null_boundary_saturated": bool(ab.get("matched_null_boundary_saturated", False)),
                "forks_excess_absorption_over_null": fork_excess,
                "routine_excess_absorption_over_null": rout_excess,
                "forks_realized_token_median_abs_delta_rl": fork_realized_med,
            },
            "primary_prediction_math500_full": pred_full,
            "hard_subset_prediction_L4_5": pred_hard,
            "outcome_observed": None,
            "prediction_correct": None,
        }

    core_payload = {
        "schema_version": "1.0",
        "protocol": "Prospective out-of-sample test of Proposition 1 cold-start-hard boundary (goal.md Section 4.2)",
        "frozen_threshold_gamma_csh": float(threshold),
        "primary_evaluation_rule": (
            "On full MATH-500 (N=500, avg@8), compare zero-tuning ForkCompile-Default (3-seed mean) "
            "against Standalone RELEX (matched evaluation). If gamma_CSH >= 0.10, predict "
            "ForkCompile-Default > Standalone RELEX; if gamma_CSH < 0.10, predict Standalone RELEX >= ForkCompile-Default."
        ),
        "n_unseen_pairs": len(locked_entries),
        "predictions": locked_entries,
    }
    canonical = json.dumps(core_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    sha256_hex = hashlib.sha256(canonical).hexdigest()

    return {
        **core_payload,
        "locked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "content_sha256": sha256_hex,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 12: Lock PREREGISTERED_PREDICTIONS.json.")
    parser.add_argument("--input", default="results/evals/step11_prereg_audits.json")
    parser.add_argument("--output", default="PREREGISTERED_PREDICTIONS.json")
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Step 11 audit report not found: {in_path}")
    step11 = json.loads(in_path.read_text())
    locked = build_preregistered_predictions(step11)
    # Validate strict JSON serialization with allow_nan=False before writing
    json.dumps(locked, allow_nan=False)
    atomic_write_json(args.output, locked)
    print(
        f"[Step 12] Locked {locked['n_unseen_pairs']} prospective predictions -> {args.output} "
        f"(sha256={locked['content_sha256'][:16]}...)",
        flush=True,
    )
    for pk, entry in locked["predictions"].items():
        d = entry["step0_diagnostics"]
        p = entry["primary_prediction_math500_full"]
        print(
            f"  - {pk:30s}: gamma_CSH={d['gamma_csh_math500_full']*100:5.2f}% "
            f"(Hard={d['gamma_csh_math500_hard_L4_5']*100:5.2f}%) -> {p['predicted_regime']} "
            f"| fork_excess={d['forks_excess_absorption_over_null']*100:+6.2f} pp | T*={d['matched_null_T']}"
        )


if __name__ == "__main__":
    main()
