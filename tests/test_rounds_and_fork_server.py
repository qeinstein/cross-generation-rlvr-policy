"""Rounds of samples that survive a crash, and RAST in one engine."""
import gzip, json, sys, types
import pytest
from test_eval_v2 import ITEMS, SamplingParams, ev, install, run


def load(p):
    with gzip.open(p, "rt") as f:
        return json.load(f)


def test_adaptive_needs_no_adapters(tmp_path, monkeypatch):
    install(monkeypatch, tmp_path, lambda *a: 0.5)
    with pytest.raises(SystemExit):
        run(monkeypatch, ev, "--model", "olmo_7b", "--suite", "dev", "--settings", "olmo:0.7", "--adaptive", "--spec", "8", "--arms", "base", "x=y")


def test_rast_one_engine(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import run_rast as rr
    from src.eval_harness import rast_vllm
    calls = install(monkeypatch, tmp_path, lambda arm, style, t: 0.4 + 0.3 * (t == 0.5))
    monkeypatch.setattr(rast_vllm, "build_llm", lambda *a, **k: sys.modules["vllm"].LLM())
    monkeypatch.setattr(rr, "shared_vocab", lambda a: (None, 10))
    monkeypatch.setattr(rr, "load_suite", lambda s: ITEMS[s])
    # the shared queue itself is tested in test_rast_rounds.py and test_streamed_rounds.py
    monkeypatch.setattr(rr, "generate_rounds", lambda llm, rounds, waves: ((k, llm.generate(p, sp)) for k, (p, sp, _) in enumerate(rounds)))
    argv = ["--student", "a/s", "--teacher-rl", "a/r", "--teacher-base", "a/b", "--name", "rast_x", "--stage", "dev", "--temperature", "0", "0.5", "1.0", "--then", "confirm"]
    with pytest.raises(SystemExit, match="passed --check"):
        run(monkeypatch, rr, *argv)
    (tmp_path / "rast_engine_ok__s_r_b.json").write_text("{}")
    run(monkeypatch, rr, *argv)
    assert calls == ["start", 150, 150, 150, 150]
    d = load(tmp_path / "generations/rast_x__confirm__simplerl__T0.5__s42__lam1__n8.json.gz")
    assert len(d["rows"][0]["samples"]) == 8 and d["prompt"] == "simplerl" and d["stage"] == "confirm"
    run(monkeypatch, rr, *argv)
    assert calls.count("start") == 1


def test_fork_servers(monkeypatch, tmp_path):
    from src.eval_harness import verifiers as V
    monkeypatch.setattr(V, "_SANDBOX_SLOTS", V.SandboxSlots(2, str(tmp_path / "slots")))
    monkeypatch.setattr(V, "_SERVER_LIFE", 3)
    d = tmp_path / "live"; d.mkdir()
    # every program counts how many others run at the same time
    scripts = [f"import os,time\np=r'{d}/{i}'\nopen(p,'w').close()\nn=len(os.listdir(r'{d}'))\ntime.sleep(.1)\nos.remove(p)\nassert n<=2\n" for i in range(12)]
    assert all(V.verify_code_scripts_parallel(scripts, max_workers=8))
    good = ["import sys\nsys.exit(0)\n", "assert 'cpu' not in globals() and 'runpy' not in globals()\n", "x=bytearray(64<<20)\n", "import numpy\n", "assert __name__=='__main__'\n"]
    bad = ["def f(:\n", "import sys\nsys.exit(3)\n", "x=bytearray(1200<<20)\n", "while True: pass\n", "input()\n", "try:\n    numpy\nexcept NameError:\n    raise\n"]
    assert V.verify_code_scripts_parallel(good + bad) == [True] * len(good) + [False] * len(bad)
