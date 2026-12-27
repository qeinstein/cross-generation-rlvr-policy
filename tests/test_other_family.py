"""Qwen's file in Llama (scripts/other_family.py): the steps with a stand-in engine, and the rule."""
import argparse
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import other_family as of  # noqa: E402
from src.eval_harness import native_adapter  # noqa: E402

N = argparse.Namespace


class Fake:
    cost, calls = {None: 1.0, "S": 0.5, "P": 1.1}, []

    def __init__(self, model, files, rank, **kw):
        assert kw["llama"] and rank == 1; self.model, self.files = model, files

    def generate(self, prompts, params, lora_request=None):
        assert lora_request is None or lora_request in self.files; Fake.calls.append((self.model, lora_request, len(prompts)))
        if isinstance(prompts[0], dict):
            return [N(prompt_logprobs=[None] + [{t: N(logprob=-self.cost[lora_request])} for t in p["prompt_token_ids"][1:]]) for p in prompts]
        text = {"S": "so \\boxed{7}", "P": "it goes on", None: "The answer is 7." if self.model == of.TWIN else "The answer is 8."}[lora_request]
        return [N(prompt_token_ids=[128000, 5], outputs=[N(text=text, token_ids=[1, 2], finish_reason="length" if lora_request == "P" else "stop")]) for _ in prompts]


def test_steps(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **k: k)); monkeypatch.setattr(native_adapter, "build_llm", Fake)
    of.save(tmp_path / "P.json", {"problems": [{"id": f"p{i}", "n": 4224 + i, "gold": "7", "prompt": "q"} for i in range(40)], "check": [{"ids": [128000, 1, 2, 3], "p_len": 2}]})
    for what in ("files", "twin", "files"):
        of.judge(N(problems=str(tmp_path / "P.json"), out=str(tmp_path / "o"), what=what, dir=str(tmp_path), dtype="x", memory=0.9, max_seqs=1))
    assert [c for c in Fake.calls if c[2] == 40] == [(of.HOST, "S", 40), (of.HOST, "P", 40), (of.HOST, None, 40), (of.TWIN, None, 40)]
    r = of.verdict(N(out=str(tmp_path / "o"))); assert {k: v["judged"] for k, v in r["right"].items()} == {"A": 0, "S": 100, "P": 0, "R": 100} and r["right"]["P"]["cut off"] == 100
    assert r["1. normal RL helps here"] == "yes" and r["2. a file carries across families"] == ["S"] == r["3. as good as normal RL"] and r["4. our method is what does it"] == "not shown"
    (tmp_path / "o" / "judged_S.json.gz").unlink(); monkeypatch.setitem(Fake.cost, "S", 1.0)
    with pytest.raises(SystemExit, match="S: the engine"):
        of.judge(N(problems=str(tmp_path / "P.json"), out=str(tmp_path / "o"), what="files", dir=str(tmp_path), dtype="x", memory=0.9, max_seqs=1))


def test_rule(tmp_path):
    def say(**right):
        for k in "ASPR":
            of.save(tmp_path / f"judged_{k}.json.gz", [{"id": str(i), "samples": [{"right": i < right[k], "finish": "stop", "text": ""}]} for i in range(1000)])
        r = of.verdict(N(out=str(tmp_path))); return [r[k] for k in r if k[0] in "1234"]
    assert say(A=100, S=300, P=400, R=300) == ["yes", ["S", "P"], ["S", "P"], "yes"]
    assert say(A=100, S=200, P=110, R=300) == ["yes", ["S"], "not shown", "not shown"]
    assert say(A=290, S=400, P=300, R=300)[0] == "no yardstick" and say(A=290, S=400, P=300, R=300)[2] == "not shown"
