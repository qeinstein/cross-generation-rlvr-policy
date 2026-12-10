"""CPU checks for the unattended GPU pipeline: every queued command must parse against its script."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from scripts import gpu_pipeline as gp

REPO = Path(__file__).resolve().parent.parent


def _script_flags(script: Path) -> dict[str, str]:
    """Map each --flag of a script to its add_argument() source text."""
    src = script.read_text(encoding="utf-8")
    return {m.group(1): m.group(0) for m in re.finditer(r'add_argument\(\s*"(--[a-z0-9-]+)"[^\n]*', src)}


def _resolved_argv(job: gp.Job) -> list[str]:
    return job.argv() if callable(job.argv) else job.argv


def test_job_names_unique_and_steps_in_plan_order():
    jobs = gp.build_jobs()
    names = [j.name for j in jobs]
    assert len(names) == len(set(names))
    steps = [j.step for j in jobs]
    assert steps == sorted(steps)
    assert {13, 14, 15, 16, 17, 18, 19, 20, 21} == set(steps)


@pytest.mark.parametrize("job", gp.build_jobs(), ids=lambda j: j.name)
def test_every_flag_exists_in_target_script(job):
    argv = _resolved_argv(job)
    script = REPO / argv[2]
    assert script.exists(), script
    flags = _script_flags(script)
    for tok in argv[3:]:
        if tok.startswith("--"):
            assert tok in flags, f"{job.name}: {tok} not accepted by {script.name}"
    for tok in argv[3:]:
        # choices-constrained flags must get a valid value
        if tok in ("--method", "--domain", "--prompt-mode") and tok in flags:
            val = argv[argv.index(tok) + 1]
            m = re.search(r"choices=\[([^\]]*)\]", flags[tok])
            if m:
                assert f'"{val}"' in m.group(1), f"{job.name}: {tok} {val}"


def test_compile_relex_reads_prior_compile_seconds_from_step13_json():
    job = next(j for j in gp.build_jobs() if j.name == "15_compile_relex_1.7B_s123")
    argv = _resolved_argv(job)
    i = argv.index("--prior-compile-sec")
    import json

    expect = json.loads((REPO / "results/evals/step5_default_1.7b_s123.json").read_text())["compile"]["compute"][
        "offline_e2e_sec"
    ]
    assert float(argv[i + 1]) == pytest.approx(expect, abs=0.01)
    assert argv[argv.index("--init-adapter") + 1] == "results/adapters/default_v1/fork_default_1.7b_s123.pt:1.0"


def test_online_protocols_match_tuned_step9_and_step10_configs():
    jobs = {j.name: _resolved_argv(j) for j in gp.build_jobs()}

    def val(argv, flag):
        return argv[argv.index(flag) + 1]

    g = jobs["15_grpo_1.7B_s42"]  # Step 10 Gate C protocol
    assert (val(g, "--steps"), val(g, "--prompts-per-step"), val(g, "--group-size")) == ("80", "4", "8")
    assert (val(g, "--lr"), val(g, "--kl-coef"), val(g, "--max-new-tokens")) == ("3e-5", "0.01", "768")
    i = g.index("--relex-steps")
    assert g[i + 1 : i + 21] == [str(t) for t in range(1, 21)] and g[i + 21] == "--relex-target-step"
    o = jobs["15_direct_opd_1.7B_s42"]  # Step 9 tuned 100%-budget protocol
    assert (val(o, "--steps"), val(o, "--prompts-per-step"), val(o, "--lr"), val(o, "--kl-coef")) == (
        "20", "16", "1e-4", "0.0"
    )
    assert "--cosine-lr" in o and val(o, "--max-new-tokens") == "512"


def test_duplicate_shard_repo_is_served_from_local_index_only_snapshot():
    argv = _resolved_argv(next(j for j in gp.build_jobs() if j.name == "13d_code_base"))
    rl = argv[argv.index("--m1-rl") + 1]
    assert rl.endswith("models_local/TIGER-Lab--AceCoder-Qwen2.5-Coder-7B-Ins-Rule")
    # Name-based size detection still sees a 7B model through the local path
    from src.eval_harness.gpu_profile import is_mid_7b_9b_model

    assert is_mid_7b_9b_model(rl)


def test_evict_prefers_never_needed_then_furthest(monkeypatch):
    import types

    deleted: list[str] = []

    class _Rev:
        def __init__(self, h):
            self.commit_hash = h

    def _repo(rid):
        return types.SimpleNamespace(repo_id=rid, repo_type="model", size_on_disk=10e9, revisions=[_Rev(rid)])

    class _Info:
        repos = [_repo("near"), _repo("never"), _repo("far"), _repo("running")]

        def delete_revisions(self, *hashes):
            return types.SimpleNamespace(execute=lambda: deleted.extend(hashes))

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "scan_cache_dir", lambda: _Info())
    frees = iter([0.0, 0.0, 0.0, 100.0, 100.0])
    monkeypatch.setattr(gp, "free_gb", lambda *a: next(frees))
    gp.evict_for([["running"], ["near"], ["x"], ["far"]], protect={"running"}, need_gb=50.0)
    assert deleted == ["never", "far"]
