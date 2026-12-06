"""CPU unit tests for standardized compute & wall-clock accounting (Step 2 of plan.md)."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval_harness.accounting import ComputeTracker, load_compute_ledger


def test_compute_tracker_offline_e2e_accumulation():
    tracker = ComputeTracker(
        run_id="qwen3_8b_fork_2r_s42",
        scale="8B",
        method="offline_fork_2r",
        n_gpus=1,
        hourly_rate_usd=3.00,
    )
    # Round 1 + Round 2 stages accumulate cleanly into canonical totals
    tracker.record_stage("prefix_gen", 40.0)
    tracker.record_stage("prefix_gen", 35.5)
    tracker.record_stage("logit_cache", 22.5)
    tracker.record_stage("adapter_fit", 58.0)
    tracker.record_stage("eval", 120.0)

    summary = tracker.summary()
    assert summary["run_id"] == "qwen3_8b_fork_2r_s42"
    assert summary["scale"] == "8B"
    assert summary["method"] == "offline_fork_2r"
    assert summary["prefix_gen_sec"] == 75.5
    assert summary["logit_cache_sec"] == 22.5
    assert summary["adapter_fit_sec"] == 58.0
    assert summary["offline_e2e_sec"] == 156.0
    assert summary["online_train_sec"] == 0.0
    assert summary["eval_sec"] == 120.0
    assert summary["stage_calls"]["prefix_gen"] == 2
    assert summary["n_gpus"] == 1


def test_compute_tracker_context_manager_and_ledger(tmp_path: Path):
    ledger = tmp_path / "compute_ledger.jsonl"
    t1 = ComputeTracker(run_id="run_a", scale="1.7B", method="online_direct_opd", n_gpus=1)
    with t1.stage("online_train"):
        time.sleep(0.05)
    t1.append_ledger(ledger)

    t2 = ComputeTracker(run_id="run_b", scale="4B", method="offline_fork", n_gpus=1)
    with t2.stage("adapter_fit"):
        time.sleep(0.03)
    t2.append_ledger(ledger)

    entries = load_compute_ledger(ledger)
    assert len(entries) == 2
    assert entries[0]["run_id"] == "run_a"
    assert entries[0]["online_train_sec"] >= 0.04
    assert entries[1]["run_id"] == "run_b"
    assert entries[1]["adapter_fit_sec"] >= 0.02
    assert math.isclose(entries[1]["offline_e2e_sec"], entries[1]["adapter_fit_sec"], abs_tol=1e-6)


def test_compute_tracker_rejects_negative_duration():
    tracker = ComputeTracker(run_id="bad_run")
    with pytest.raises(ValueError, match="non-negative"):
        tracker.record_stage("adapter_fit", -1.0)


def test_compute_tracker_resume_and_cpu_consistency():
    t1 = ComputeTracker(run_id="resumed_job", scale="8B", method="eval", n_gpus=1)
    t1.record_stage("eval", 60.0)
    prior = t1.summary()

    t2 = ComputeTracker(run_id="resumed_job", scale="8B", method="eval", n_gpus=1)
    t2.load_prior_compute(prior)
    t2.record_stage("eval", 40.0)
    merged = t2.summary()
    assert merged["eval_sec"] == 100.0
    assert merged["stage_calls"]["eval"] == 2
    assert merged["total_wall_sec"] >= prior["total_wall_sec"]

    # On CPU with no explicit n_gpus override, n_gpus and gpu_hours must agree
    t_cpu = ComputeTracker(run_id="cpu_only")
    s_cpu = t_cpu.summary()
    if s_cpu["gpu_name"] == "cpu":
        assert s_cpu["n_gpus"] == 0
        assert s_cpu["gpu_hours"] == 0.0

