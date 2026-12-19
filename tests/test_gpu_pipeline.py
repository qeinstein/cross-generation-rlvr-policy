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

    g = jobs["15_grpo_1.7B"]  # Step 10 Gate C protocol (fused 3 seeds)
    assert (val(g, "--steps"), val(g, "--prompts-per-step"), val(g, "--group-size")) == ("80", "4", "8")
    assert (val(g, "--lr"), val(g, "--kl-coef"), val(g, "--max-new-tokens")) == ("3e-5", "0.01", "768")
    i = g.index("--relex-steps")
    assert g[i + 1 : i + 21] == [str(t) for t in range(1, 21)] and g[i + 21] == "--relex-target-step"
    o = jobs["15_opd_1.7B"]  # Step 9 tuned 100%-budget protocol (fused direct_opd + s2d_opd x 3 seeds)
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
    monkeypatch.setattr(gp, "_min_storage_free_gb", lambda: next(frees))
    gp.evict_for([["running"], ["near"], ["x"], ["far"]], protect={"running"}, need_gb=50.0)
    assert deleted == ["never", "far"]


def test_gpu_release_overlap_runs_independent_job_and_holds_dependent_job(tmp_path, monkeypatch, capsys):
    """A releases the GPU then verifies on CPU; B (independent) overlaps A; C (needs A's output) waits."""
    import sys as _sys
    import time as _t

    monkeypatch.setattr(gp, "REPO", tmp_path)
    monkeypatch.setattr(gp, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(gp, "STATE_FILE", tmp_path / "state.json")
    (tmp_path / "out").mkdir()

    def script(body: str) -> list[str]:
        return [_sys.executable, "-c", "import os, time, pathlib\n" + body]

    a_out, b_out, c_out = "out/a.json", "out/b.json", "out/c.json"
    stamp = "pathlib.Path('out/{n}.t').write_text(str(time.time()))\n"
    jobs = [
        gp.Job("A", 13, script("pathlib.Path(os.environ['RLVR_GPU_RELEASE_FILE']).write_text('x')\n"
                               "time.sleep(1.5)\n" + stamp.format(n="a_end") + f"pathlib.Path('{a_out}').write_text('1')\n"),
               lambda: (tmp_path / a_out).exists(), [], outputs=[a_out]),
        gp.Job("B", 13, script(stamp.format(n="b_start") + f"pathlib.Path('{b_out}').write_text('1')\n"),
               lambda: (tmp_path / b_out).exists(), []),
        gp.Job("C", 13, script(stamp.format(n="c_start") + f"pathlib.Path('{c_out}').write_text('1')\n"),
               lambda: (tmp_path / c_out).exists(), [], requires=[a_out]),
    ]
    pl = gp.Pipeline(jobs, stall_minutes=5, backup=False)
    pl.poll_sec = 0.1
    pl.run(retry_failed=False)
    r = lambda n: float((tmp_path / f"out/{n}.t").read_text())
    assert r("b_start") < r("a_end"), "independent job must overlap the CPU finisher"
    assert r("c_start") > r("a_end"), "dependent job must wait for the finisher"
    assert all(pl.state["jobs"][n]["status"] == "done" for n in "ABC")
    out = capsys.readouterr().out
    assert "GPU released by A" in out and "waiting for A" in out


def test_compile_jobs_carry_alltok_arm_and_need_both_evals(tmp_path, monkeypatch):
    import json as _json

    jobs = {j.name: j for j in gp.build_jobs()}
    for n in ("13d_code_base", "13e_code_inst", "14a_8b", "14b_14b", "13g_alltok_0.6B", "13g_alltok_4B"):
        assert "--alltok-raw-arm" in jobs[n].argv, n
    j = jobs["13g_alltok_1.7B"]
    assert set(j.requires) == set(gp.step5_outputs("step5_default", "1.7B", gp.SEEDS))
    suites = ["math500", "math500_hard_p32", "amc23", "gsm8k", "aime_24_26"]
    monkeypatch.setattr(gp, "REPO", tmp_path)
    for p in j.outputs:
        f = tmp_path / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(_json.dumps({"eval": {s: {} for s in suites}}))
    assert not j.done()
    for p in j.outputs:
        (tmp_path / p).write_text(_json.dumps({"eval": {s: {} for s in suites},
                                               "alltok_raw_eval": {s: {} for s in suites}}))
    assert j.done()
