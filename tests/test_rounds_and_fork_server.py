"""Rounds of samples that survive a crash, and RAST in one engine."""
import gzip, json, sys, types
import pytest
from test_eval_v2 import ITEMS, SamplingParams, ev, install, run


def load(p):
    with gzip.open(p, "rt") as f:
        return json.load(f)


def test_rounds_survive_a_crash(tmp_path, monkeypatch):
    calls = install(monkeypatch, tmp_path, lambda arm, style, t: 0.5 + 0.2 * (t == 1.0))
    fake = sys.modules["vllm"]
    LLM, seeds, kws = fake.LLM, [], []
    state = {"left": 2}

    class Crash(LLM):
        def __init__(self, **k):
            seeds.append(k["seed"]); kws.append(k); super().__init__(**k)

        def generate(self, prompts, params, lora_request=None):
            if state["left"] == 0:
                raise KeyboardInterrupt
            state["left"] -= 1
            return super().generate(prompts, params, lora_request)

    fake.LLM = Crash
    argv = ["--model", "rl_olmo_7b", "--suite", "dev", "--then", "confirm", "--settings", "simplerl:0.7", "simplerl:1.0",
            "--parts", "4", "--max-seqs", "32"]
    with pytest.raises(KeyboardInterrupt):
        run(monkeypatch, ev, *argv)
    assert len(list((tmp_path / "generations").glob("*.part*"))) == 4 and not list((tmp_path / "generations").glob("*.gz"))
    state["left"] = 99
    run(monkeypatch, ev, *argv)
    assert calls == ["start", 300, 300, "start", 300, 300, 150, 150, 150, 150]
    assert seeds[0] != seeds[1] and kws[0]["max_num_seqs"] == 32
    d = load(tmp_path / "generations/rl_olmo_7b__confirm__simplerl__T1.0__s42__n8.json.gz")
    assert len(d["rows"]) == 150 and all(len(r["samples"]) == 8 for r in d["rows"]) and d["n"] == 8
    assert not list((tmp_path / "generations").glob("*.part*"))
    run(monkeypatch, ev, *argv)
    assert calls.count("start") == 2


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
    argv = ["--student", "a/s", "--teacher-rl", "a/r", "--teacher-base", "a/b", "--name", "rast_x", "--stage", "dev", "--temperature", "0", "0.5", "1.0", "--then", "confirm"]
    with pytest.raises(SystemExit, match="passed --check"):
        run(monkeypatch, rr, *argv)
    (tmp_path / "rast_engine_ok__s_r_b.json").write_text("{}")
    run(monkeypatch, rr, *argv)
    assert calls == ["start", 150, 300, 150]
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
