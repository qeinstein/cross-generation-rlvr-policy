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
        of.judge(N(problems=str(tmp_path / "P.json"), out=str(tmp_path / "o"), what=what, dir=str(tmp_path), dtype="x", memory=0.9, max_seqs=1, host="llama", sampled=False, only=None))
    assert [c for c in Fake.calls if c[2] == 40] == [(of.HOST, "S", 40), (of.HOST, "P", 40), (of.HOST, None, 40), (of.TWIN, None, 40)]
    r = of.verdict(N(problems=str(tmp_path / "P.json"), out=str(tmp_path / "o")))["as written in the rule"]; assert {k: v["judged"] for k, v in r["right"].items()} == {"A": 0, "S": 100, "P": 0, "R": 100} and r["right"]["P"]["cut off"] == 100
    assert r["1. normal RL helps here"] == "yes" and r["2. a file carries across families"] == ["S"] == r["3. as good as normal RL"] and r["4. our method is what does it"] == "not shown"
    (tmp_path / "o" / "judged_S.json.gz").unlink(); monkeypatch.setitem(Fake.cost, "S", 1.0)
    with pytest.raises(SystemExit, match="S: the engine"):
        of.judge(N(problems=str(tmp_path / "P.json"), out=str(tmp_path / "o"), what="files", dir=str(tmp_path), dtype="x", memory=0.9, max_seqs=1, host="llama", sampled=False, only=None))


def test_rule(tmp_path):
    def say(**right):
        for k in "ASPR":
            of.save(tmp_path / f"judged_{k}.json.gz", [{"id": str(i), "samples": [{"right": i < right[k], "finish": "stop", "text": f"\\boxed{{{7 if i < right[k] else 8}}}"}]} for i in range(1000)])
        of.save(tmp_path / "P.json", {"problems": [{"id": str(i), "gold": "7"} for i in range(1000)]}); r = of.verdict(N(problems=str(tmp_path / "P.json"), out=str(tmp_path))); assert r["holds under both"] == {k: v for k, v in r["as written in the rule"].items() if k[0] in "1234"}; return list(r["holds under both"].values())
    assert say(A=100, S=300, P=400, R=300) == ["yes", ["S", "P"], ["S", "P"], "yes"]
    assert say(A=100, S=200, P=110, R=300) == ["yes", ["S"], "not shown", "not shown"]
    assert say(A=290, S=400, P=300, R=300) == ["no yardstick", "not shown", "not shown", "not shown"]


def test_kinder_marking():
    k = of.kinder
    assert k("so we get 25/4 at last\nAnswer: C", "\\frac{25}{4}", "stop") and not k("the count is 12", "12", "length") and k("The answer is 12. And so on", "12", "length")
    assert k("Then $x = \\frac{2}{3}$.", "\\frac{2}{3}", "stop") and k("x = - 6.25", "-6.25", "stop") and k("the point (3, 4)", "(3,4)", "stop") and k("Answer: C", "C", "stop")
    assert not k("first 12, then 13 and 14\nso it is 15", "12", "stop") and not k("\\boxed{5} and 7", "7", "stop")
    assert not k("so $9^{9^{9^{9}}}$", "12", "stop") and k("the big one is $9^{9^{9^{9}}}$ but\nso it is 12", "12", "stop")


def test_pages_of_examples(tmp_path, monkeypatch):
    seen = []

    class Shots(Fake):
        def generate(self, prompts, params, lora_request=None):
            seen.append((lora_request, prompts[0] if isinstance(prompts[0], str) else "check")); return super().generate(prompts, params, lora_request)
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **k: k)); monkeypatch.setattr(native_adapter, "build_llm", Shots)
    of.save(tmp_path / "P.json", {"problems": [{"id": str(i), "n": 4224 + i, "gold": "7", "prompt": "q"} for i in range(1000)], "check": [{"ids": [128000, 1, 2, 3], "p_len": 2}], "shots": {"F": "four of ours\n\n", "G": "four known\n\n"}})
    of.judge(N(problems=str(tmp_path / "P.json"), out=str(tmp_path), what="shots", dir=None, dtype="x", memory=0.9, max_seqs=1, host="llama", sampled=False, only=None))
    assert [x for x in seen if x[1] != "check"] == [(None, "four of ours\n\nq"), (None, "four known\n\nq")] and (tmp_path / "judged_F.json.gz").exists() and (tmp_path / "judged_G.json.gz").exists()

    def say(**right):
        for k, n in right.items():
            of.save(tmp_path / f"judged_{k}.json.gz", [{"id": str(i), "samples": [{"right": i < n, "finish": "stop", "text": f"\\boxed{{{7 if i < n else 8}}}"}]} for i in range(1000)])
        return of.verdict(N(problems=str(tmp_path / "P.json"), out=str(tmp_path)))["holds under both"]["5. more than a page of examples"]
    assert say(A=100, S=300, P=100, R=250, F=200, G=220) == ["S"] and say(G=260) == "not shown" and say(F=300, G=100) == "not shown" and say(F=100, S=130) == "not shown"


def test_another_family(tmp_path, monkeypatch):
    tok = pytest.importorskip("transformers").AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1"); from src.compiler.cross_shift import token_bytes
    p, g = of.in_tokens(tok, "Question:\n1+1?\nAnswer:\nLet's think step by step.\n", "To find 1+1, \u2264 add: \\(\\boxed{2}\\).")
    assert p[0] == 1 and tok.convert_ids_to_tokens(g[0]) == "To" and tok.decode(g) == "To find 1+1, \u2264 add: \\(\\boxed{2}\\)."  # no space sneaks in front
    b = token_bytes(tok); assert b"".join(b[i] for i in g).decode() == tok.decode(g) and b[tok.eos_token_id] is None
    with pytest.raises(AssertionError):
        of.in_tokens(tok, "Q\n", "it ends</s> here")
    seen = []

    class Two(Fake):
        cost = {None: 1.0, "S": 0.5, "B": 0.6}

        def __init__(self, model, files, rank, **kw):
            super().__init__(model, files, rank, **kw); seen.append((model, sorted(files)))

        def generate(self, prompts, params, lora_request=None):
            if isinstance(prompts[0], dict):
                return super().generate(prompts, params, lora_request)
            assert (params["temperature"], params.get("top_p")) == ((1.0, 0.95) if self.model.endswith("Zoo") else (0, None))
            return [N(prompt_token_ids=[1, 5], outputs=[N(text="\\boxed{7}" if lora_request == "S" or self.model.endswith("Zoo") and i % 2 else "\\boxed{8}", token_ids=[1], finish_reason="stop")]) for i, _ in enumerate(prompts)]
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **k: k)); monkeypatch.setattr(native_adapter, "build_llm", Two)
    of.save(tmp_path / "P.json", {"problems": [{"id": str(i), "n": 4224 + i, "gold": "7", "prompt": "q"} for i in range(100)], "check": [{"ids": [1, 1, 2, 3], "p_len": 2}], "shots": {"F": "f", "G": "g"}})
    for what in ("files", "twin", "shots"):
        of.judge(N(problems=str(tmp_path / "P.json"), out=str(tmp_path), what=what, dir=str(tmp_path), dtype="x", memory=0.9, max_seqs=1, host="mistral", sampled=what == "twin", only=None))
    assert seen == [("mistralai/Mistral-7B-v0.1", ["B", "S"]), ("hkust-nlp/Mistral-7B-v0.1-SimpleRL-Zoo", []), ("mistralai/Mistral-7B-v0.1", [])]
    of.judge(N(problems=str(tmp_path / "P.json"), out=str(tmp_path / "part"), what="files", dir=str(tmp_path), dtype="x", memory=0.9, max_seqs=1, host="mistral", sampled=False, only="SA"))
    assert seen.pop() == ("mistralai/Mistral-7B-v0.1", ["S"]) and sorted(x.name for x in (tmp_path / "part").iterdir()) == ["judged_A.json.gz", "judged_S.json.gz"]

    def rule():
        return of.verdict(N(problems=str(tmp_path / "P.json"), out=str(tmp_path), host="mistral"))["holds under both"]
    assert rule() == {"1. normal RL helps here": "yes", "2. a file carries across families": ["S"], "3. as good as normal RL": "decided after marking 150 answers by hand", "5. more than a page of examples": ["S"], "6. part of it comes from the RL": "yes"}
    of.save(tmp_path / "judged_R.json.gz", of.load(tmp_path / "judged_A.json.gz")); r = rule()  # normal RL did nothing: no yardstick, but the file is still judged
    assert r["1. normal RL helps here"] == "no yardstick" == r["3. as good as normal RL"] and r["2. a file carries across families"] == ["S"] == r["5. more than a page of examples"] and r["6. part of it comes from the RL"] == "yes"


def test_home_ground(tmp_path):
    n = of.number_said
    for text, want in {"The answer is $18 ($9 x 2).": 18, "The answer is $18.\nEach egg is $2, and 3 eggs cost $6.": 18, "The answer is $5 + $13 = $18.": 18, "so \\boxed{\\text{18 eggs}}": 18, "It is 18.\nAnswer: C": 18, "First 18\nThen 18+5=23": 23,
                       "\\boxed{\\$1,200.00}": 1200, "\\boxed{1{,}200}": 1200, "\\boxed{\\frac{7}{2}}": 3.5, "#### 18\n\nProblem 2: Tom has 5\n#### 5": 18, "5+13=18 eggs left after 3 days.": 18, "He pays 10-3": 3, "the answer is -$10": -10, "So:\n- 18 eggs": 18, "18 = x": 18}.items():
        assert n(text, "stop") == want, text
    assert n("5+5=10 and", "length") is None and n("The answer is 10. The", "length") == 10 and n("no digits", "stop") is None and of.number_right("so 1,200", "1200", "stop")
    of.save(tmp_path / "P.json", {"problems": [{"id": f"gsm8k_test_{i}", "gold": "7"} for i in range(1000)]})

    def say(**right):
        for k, m in right.items():
            of.save(tmp_path / f"judged_{k}.json.gz", [{"id": f"gsm8k_test_{i}", "samples": [{"right": 0, "finish": "stop", "text": f"it is {7 if i < m else 8}"}]} for i in range(1000)])
        return list(of.verdict(N(problems=str(tmp_path / "P.json"), out=str(tmp_path), host="mistral"))["the number it ends on"]["statements, before the marks by hand"].values())
    assert say(A=100, S=300, R=600) == [True, True, False] and say(R=305) == [True, True, True] and say(R=120) == [False, True, False] and say(R=305, B=200) == [True, True, True, True] and say(B=290) == [True, True, True, False]
