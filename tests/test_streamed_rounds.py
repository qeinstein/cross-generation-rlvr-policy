"""Rounds share one engine queue: answers finish in any order, each round is saved only when it is complete."""
import gzip, itertools, json, random, sys, types
from types import SimpleNamespace as NS
import pytest
from src.eval_harness.drafting import generate_rounds
from test_eval_v2 import SamplingParams, ev, install, run


class Engine:
    """Finishes queued requests in a random order, 7 per step."""
    def __init__(self, stop_after=10**9):
        self.request_counter = itertools.count(5); self.q = []; self.done = 0; self.stop = stop_after; self.llm_engine = self; self.sizes = []
    def enqueue(self, prompts, params, lora_request=None):
        assert all(p.n == 1 for p in params)
        self.sizes.append(len(prompts))
        for i, p in enumerate(prompts):
            self.q.append((str(next(self.request_counter)), p, params[i], lora_request[i] if lora_request else None))
        random.Random(0).shuffle(self.q)
    def has_unfinished_requests(self): return bool(self.q)
    def step(self):
        if self.done >= self.stop: raise KeyboardInterrupt
        now, self.q = self.q[:7], self.q[7:]; self.done += len(now)
        return [NS(finished=True, request_id=i, prompt=p, outputs=[NS(text=f"{p}|{s.temperature}|{getattr(l, 'name', l)}|\\boxed{{7}}", token_ids=[1, 2], finish_reason="stop", stop_reason=None)]) for i, p, s, l in now]


@pytest.mark.parametrize("waves", [False, True])
def test_every_answer_in_its_place(waves):
    rounds = [([f"r{k}p{i}" for i in range(20)], [SamplingParams(n=1 + (i + k) % 3, temperature=k + 1) for i in range(20)], [NS(name=f"a{i % 2}") if i % 2 else None for i in range(20)]) for k in range(3)]
    seen = {}
    for k, outs in generate_rounds(Engine(), rounds, waves):
        assert k not in seen; seen[k] = outs
    assert sorted(seen) == [0, 1, 2]
    for k, outs in seen.items():
        for i, o in enumerate(outs):
            assert [x.text for x in o.outputs] == [f"r{k}p{i}|{k + 1}|{'a1' if i % 2 else None}|\\boxed{{7}}"] * (1 + (i + k) % 3)


def test_crash_resume_and_own_settings(tmp_path, monkeypatch):
    calls = install(monkeypatch, tmp_path, lambda *a: 0.5); fake = sys.modules["vllm"]; Old = fake.LLM; made, seeds = [], []
    class LLM(Engine, Old):
        def __init__(self, **k):
            Old.__init__(self, **k); Engine.__init__(self, stop[0]); made.append(self); seeds.append(k["seed"])
    fake.LLM = LLM; stop = [2990]
    for a in ("port_s42", "port_s123"): (tmp_path / a).write_text(a)
    argv = ["--model", "student_1.7b", "--suite", "confirm", "--settings", "simplerl:1.0", "--parts", "4", "--arms", "base",
            *(f"{a}={tmp_path / a}" for a in ("port_s42", "port_s123")), "--at", "base=harness:0.7", "port=simplerl:0.5"]
    with pytest.raises(KeyboardInterrupt): run(monkeypatch, ev, *argv)
    parts = list((tmp_path / "generations").glob("*.part*")); assert made[0].sizes == [150 * 3 * 8]
    stop[0] = 10**9; run(monkeypatch, ev, *argv)
    assert calls.count("start") == 2 and made[1].sizes == [3600 - 300 * len(parts)]
    assert not parts or seeds[0] != seeds[1]
    files = sorted(p.name for p in (tmp_path / "generations").glob("*"))
    assert files == ["student_1.7b+port_s123__confirm__simplerl__T0.5__s42__n8.json.gz", "student_1.7b+port_s42__confirm__simplerl__T0.5__s42__n8.json.gz", "student_1.7b__confirm__harness__T0.7__s42__n8.json.gz"]
    for f in files:
        d = json.load(gzip.open(tmp_path / "generations" / f, "rt")); arm = f.split("__")[0].partition("+")[2] or None
        assert len(d["rows"]) == 150
        for r in d["rows"]:
            assert len(r["samples"]) == 8 and all(r["problem"] in s["text"] and f"|{d['temperature']}|{arm}|" in s["text"] for s in r["samples"])
    run(monkeypatch, ev, *argv); assert calls.count("start") == 2


def test_greedy_beside_rounds(tmp_path, monkeypatch):
    calls = install(monkeypatch, tmp_path, lambda *a: 0.5); fake = sys.modules["vllm"]; Old = fake.LLM
    class LLM(Engine, Old):
        def __init__(self, **k): Old.__init__(self, **k); Engine.__init__(self)
    fake.LLM = LLM
    run(monkeypatch, ev, "--model", "q25_1.5b", "--suite", "dev", "--settings", "simplerl:0", "simplerl:1.0", "--parts", "2", "--then", "confirm")
    assert calls[:2] == ["start", 150] and len(list((tmp_path / "generations").glob("*.gz"))) == 3
