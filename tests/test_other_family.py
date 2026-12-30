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

    P = of.load(tmp_path / "P.json"); P["shots"] |= {k: f"page {k}\n\n" for k in "HJKN"}; P["room"] = {"llama": {"H": 10, "J": 20, "K": 9000, "N": 30}}; of.save(tmp_path / "R.json", P); seen.clear(); room = []
    monkeypatch.setattr(native_adapter, "build_llm", lambda *x, **kw: room.append(kw["max_model_len"]) or Shots(*x, **kw))
    for only in ("HJN", "K", "F"):
        of.judge(N(problems=str(tmp_path / "R.json"), out=str(tmp_path / "new"), what="reads", dir=None, dtype="x", memory=0.9, max_seqs=1, host="llama", sampled=False, only=only))
    assert [x[1] for x in seen if x[1] != "check"] == [f"page {k}\n\nq" for k in "JNHK"] + ["four of ours\n\nq"] and room == [2048 + 4096, 2048 + 9008, 2048 + 4096]

    def say(**right):
        for k, n in right.items():
            of.save(tmp_path / f"judged_{k}.json.gz", [{"id": str(i), "samples": [{"right": i < n, "finish": "stop", "text": f"\\boxed{{{7 if i < n else 8}}}"}]} for i in range(1000)])
        return of.verdict(N(problems=str(tmp_path / "P.json"), out=str(tmp_path)))["holds under both"]["5. more than a page of examples"]
    assert say(A=100, S=300, P=100, R=250, F=200, G=220) == ["S"] and say(G=260) == "not shown" and say(F=300, G=100) == "not shown" and say(F=100, S=130) == "not shown"

    def pages(host="llama", turn=False, **right):
        """`right` of 1,000, one after another; a pair (from, to) puts them elsewhere."""
        for f in (tmp_path / "new").glob("judged_*"):
            f.unlink()
        for k, n in right.items():
            lo, hi = n if isinstance(n, tuple) else (0, n); xs = [{"id": str(i), "samples": [{"right": lo <= i < hi, "finish": "stop", "text": f"\\boxed{{{7 if lo <= i < hi else 8}}}"}]} for i in range(1000)]
            of.save((tmp_path if k in "AFRS" else tmp_path / "new") / f"judged_{k}.json.gz", xs[::-1] if turn else xs)
        return of.reading(N(problems=str(tmp_path / "R.json"), old=str(tmp_path), new=str(tmp_path / "new"), host=host))
    r = pages(H=150, J=300, K=100, N=200, F=100); v = r["kinder"]; assert v["right"]["J"] == 30 and v["minus"]["J - N"][0] == 10 and v["minus"]["J - F"][0] == 20 and v["minus"]["K - F"][0] == 0 and 7 < v["minus"]["J - N"][1] < 9
    rule = lambda r: [v for k, v in r["rule"].items() if k != "compared with"]  # noqa: E731
    assert rule(r) == ["yes", ["J"], "yes", "yes", "build the adapter that only reads"] and rule(pages(J=300, K=100, N=200, turn=True)) == rule(r)
    assert rule(pages(J=120, K=229, N=100, F=200)) == ["no", [], "no", "no", "this route stops"]
    assert rule(pages(J=120, K=234, N=100, F=200)) == ["yes", ["K"], "no", "no", "one better page may be made, on other problems, and tested once"]
    assert rule(pages(J=120, K=235, N=90)) == ["yes", ["K"], "yes", "yes", "build the adapter that only reads"]
    assert rule(pages(J=210)) == ["open", [], "open", "open", "wait for the other page"] and rule(pages(J=234)) == ["yes", ["J"], "open", "open", "wait for the other page"]
    assert rule(pages(J=(400, 640), K=100, N=235))[:3] == ["no", [], "yes"]  # 4 more, but on other problems: the interval holds zero
    assert rule(pages("mistral", J=134, N=130, F=127)) == ["no", [], "yes", "no"] and rule(pages("mistral", J=133, N=100, F=127)) == ["no", [], "no", "yes"] and rule(pages("mistral", J=130, N=130, F=100)) == ["yes", ["J"], "yes", "no"]
    pages(J=400, K=100, N=100, F=500); of.save(tmp_path / "new" / "judged_F.json.gz", of.load(tmp_path / "judged_A.json.gz"))  # a card that read F itself: only that one counts
    r = of.reading(N(problems=str(tmp_path / "R.json"), old=str(tmp_path), new=str(tmp_path / "new"), host="llama")); assert rule(r)[:3] == ["yes", ["J"], "yes"] and set(r["kinder"]["right"]) == set("JKNF") and r["rule"]["compared with"] == "the F of the new folder"
    pages(J=200, K=100, N=100); (tmp_path / "judged_F.json.gz").unlink()
    assert rule(of.reading(N(problems=str(tmp_path / "R.json"), old=str(tmp_path), new=str(tmp_path / "new"), host="llama"))) == ["open", [], "open", "yes", "wait for the other page"]
    assert rule(of.reading(N(problems=str(tmp_path / "R.json"), old=str(tmp_path), new=str(tmp_path / "new"), host="mistral")))[:3] == ["open", [], "yes"] and rule(pages("mistral", J=100))[2] == "open"; pages("mistral", J=130, F=100)
    xs = of.load(tmp_path / "new" / "judged_J.json.gz"); of.save(tmp_path / "new" / "judged_J.json.gz", [*xs, xs[0]])
    with pytest.raises(AssertionError, match="each once"):
        of.reading(N(problems=str(tmp_path / "R.json"), old=str(tmp_path), new=str(tmp_path / "new"), host="mistral"))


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
            assert [(q["temperature"], q.get("top_p"), q.get("seed")) for q in params] == [(1.0, 0.95, 4224 + i) if self.model.endswith("Zoo") else (0, None, None) for i in range(100)]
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
                       "\\boxed{\\$1,200.00}": 1200, "\\boxed{1{,}200}": 1200, "\\boxed{\\frac{7}{2}}": 3.5, "#### 18\n\nProblem 2: Tom has 5\n#### 5": 18, "5+13=18 eggs left after 3 days.": 18, "the answer is -$10": -10, "So:\n- 18 eggs": 18, "18 = x": 18,
                       # the second audit: headings, side remarks, units, boxes that are empty or not closed, "Answer:" over a whole solution, odd numbers
                       "#### Step 3: Total\n5 + 13 = 18.\nThe answer is 18.": 18, "5 + 13 = 18\n#### Final Answer\nThe answer is 18.": 18, "The value of $p$ when $q=15$ is $10$.": 10, "The answer is 18 eggs (since 1 dozen = 12 eggs, plus 6).": 18,
                       "Since 1 dozen = 12, he has 24 eggs.": 24, "The area is 36 m^2.": 36, "He finishes at 2:00 PM.": 2, "He has 18 eggs left after 3 days.": 18, "x = 18, which is 3 more than 15": 18, "Answer:\nTom has 3 apples.\nHe buys 15 more.\nSo he has 18 apples.": 18,
                       "The answer is: After 3 days, she earns $18.": 18, "The answer is 18. This answer is 100% right.": 18, "Put it in \\boxed{}. 5 + 13 = 18. The answer is 18.": 18, "So \\boxed{18}. Again: \\boxed{18": 18, "\\boxed{1\\,200}": 1200,
                       "The answer is 36/1.5.": 24, "\\boxed{1\\frac{1}{2}}": 1.5, "\\boxed{\\frac{-36}{2}}": -18, "So x = - 5.": -5, "18 in all.\n\nAnother problem: Tom has 5. The answer is 5.": 18, "It is 18, so \\boxed{\\infty}": None, "Total is -$-5": None,
                       # the third: found on GSM8K's own worked solutions, which must be marked right without their last line
                       "#### 18.\nHope this helps!": 18, "#### 10. Step 1: Add\n5 + 13 = 18.\nThe answer is 18.": 18, "It will take her 120/24 = 5 hours to read 120 pages.": 5, "42 - 24 = 18 coconuts after he sold 24 of them.": 18, "18 eggs are 350 - 332 = 18 eggs sold on the 4th day.": 18,
                       "She needed 18 spoons to make 16 muffins.": 18, "Answer: Let's think.\n3 + 5 = 8.\n8 + 10 = 18.": 18, "Answer:\n18 eggs\nCheck: 18 / 2 = 9.": 18, "The answer is 18, since 18 / 2 = 9.": 18, "\\boxed{-\\frac{36}{2}}": -18, "Step 1: Try.\n\nExample: For n = 2, we get 4.\n\nSo it is 18.": 18,
                       "It is $400 000 - $282 000 = $118 000.": 118000, "It is 1 1/2.": 1.5, "So \\boxed {18}.\nCheck: 18 / 2 = 9.": 18, "32/96*100% = 33.3%, which rounds down to 33%": 33}.items():
        assert n(text, "stop") == want, text
    assert n("#### Case 21: ABBB", "length") is None and n("5+5=10 and", "length") is None and n("The answer is 10. The", "length") == 10 and n("no digits", "stop") is None and of.number_right("so 1,200", "1200", "stop")
    of.save(tmp_path / "P.json", {"problems": [{"id": f"gsm8k_test_{i}", "gold": "7"} for i in range(1000)]})

    def say(**right):
        for k, m in right.items():
            of.save(tmp_path / f"judged_{k}.json.gz", [{"id": f"gsm8k_test_{i}", "samples": [{"right": 0, "finish": "stop", "text": f"it is {7 if i < m else 8}"}]} for i in range(1000)])
        return list(of.verdict(N(problems=str(tmp_path / "P.json"), out=str(tmp_path), host="mistral"))["the number it ends on"]["statements, before the marks by hand"].values())
    no = "arm B is missing"
    assert say(A=100, S=300, R=600) == [True, True, False, no] and say(R=305) == [True, True, True, no] and say(R=120) == [False, True, "no yardstick", no] and say(R=305, B=200) == [True, True, True, True] and say(B=290) == [True, True, True, False]


def test_a_lost_card_costs_minutes(tmp_path):
    class Engine:
        def __init__(self, dies_after=None):
            self.queue, self.asked, self.dies_after = [], [], dies_after

        def add_request(self, request_id, prompt, params):
            self.queue.append((request_id, prompt, params)); self.asked.append(prompt); return request_id + "-inside"

        def step(self):  # the last one asked finishes first, one unfinished answer comes along
            if self.dies_after == 0:
                raise RuntimeError("the card is gone")
            self.dies_after = self.dies_after and self.dies_after - 1; i, prompt, params = self.queue.pop()
            return [N(request_id=i, finished=True, prompt_token_ids=[1, 5], outputs=[N(text=f"{prompt} {params}", token_ids=[1, 2], finish_reason="stop")]), N(request_id="99", finished=False)]

    class LLM:
        def __init__(self, count, **kw):
            self.llm_engine, self.count = Engine(**kw), count  # other requests came before these

        def generate(self, prompts, params, lora_request=None):
            assert lora_request == "S"; out = []
            for p, q in zip(prompts, params):
                self.llm_engine.add_request(str(self.count), p, q); self.count += 1
            while self.llm_engine.queue:
                out += [o for o in self.llm_engine.step() if o.finished]
            return sorted(out, key=lambda o: int(o.request_id))
    ps = [{"id": f"p{i}", "n": i, "gold": "7"} for i in range(12)]; prompts, how, part = [f"q{i}" for i in range(12)], [f"seed {i}" for i in range(12)], tmp_path / "judged_S.part.json.gz"
    whole = of.answers(LLM(8), "S", prompts, how, ps, tmp_path / "none.json.gz", 1, "greedy")
    assert [x["text"] for x in whole] == [f"q{i} seed {i}" for i in range(12)] and [x["n"] for x in whole] == list(range(12)) and not (tmp_path / "none.json.gz").exists()
    first = LLM(95, dies_after=5); step = first.llm_engine.step
    with pytest.raises(RuntimeError):
        of.answers(first, "S", prompts, how, ps, part, 1, "greedy", every=-1, block=2)
    assert [x["id"] for x in of.load(part)["rows"]] == [f"p{i}" for i in range(8, 12)] and first.llm_engine.step == step
    again = LLM(3); assert of.answers(again, "S", prompts, how, ps, part, 1, "greedy") == whole and again.llm_engine.asked == prompts[:8]
    with pytest.raises(AssertionError):
        of.answers(LLM(0), "S", prompts[:5], how[:5], ps[:5], part, 1, "greedy")
    with pytest.raises(AssertionError, match="other settings"):
        of.answers(LLM(0), "S", prompts, how, ps, part, 1, "sampled")
    assert of.rows(ps, whole)[3]["samples"][0] | {"right": 0} == {"text": "q3 seed 3", "n_tokens": 2, "finish": "stop", "right": 0}


def test_file_with_easy_and_hard(tmp_path, monkeypatch):
    """Only right answers that end and have a box, as many of each kind, one order; and the engine's arm M."""
    ask = [{"id": f"e{i}", "kind": "easy", "problem": f"e{i}?", "gold": "18"} for i in range(8)] + [{"id": f"h{i}", "kind": "hard", "problem": f"h{i}?", "gold": "\\frac{1}{2}"} for i in range(6)]
    of.save(tmp_path / "L.json", {"ask": ask, "known": {"m0": "3", "m1": "4"}}); right = {"easy": "so \\boxed{18}", "hard": "so \\boxed{\\frac12}"}
    ans = [{"id": p["id"], "answer": right[p["kind"]], "ends": True, "tokens": 5} for p in ask]; ans[0]["answer"] = "so \\boxed{19}"; ans[1]["ends"] = False; ans[2]["answer"] = "The answer is 18."; ans[8]["answer"] = "\\boxed{2}"
    for k, odd in enumerate(("\nso \\boxed{18}", "so \\boxed{18}</s>", "<|im_end|> \\boxed{18}")):  # right, but would not cut into tokens cleanly
        ask.insert(8, {"id": f"o{k}", "kind": "easy", "problem": "o?", "gold": "18"}); ans.append({"id": f"o{k}", "answer": odd, "ends": True, "tokens": 5})
    of.save(tmp_path / "L.json", {"ask": ask, "known": {"m0": "3", "m1": "4"}}); of.save(tmp_path / "A.json.gz", ans)
    of.save(tmp_path / "S.json.gz", {"S": [{"id": "m0", "n": 0, "prompt": "Question:\nm0?\nAnswer:\nLet's think step by step.\n", "answer": "\\boxed{3}", "ends": True}, {"id": "m1", "n": 1, "prompt": "q", "answer": "\\boxed{3}", "ends": True}]})
    run = lambda each: of.mixfile(N(list=str(tmp_path / "L.json"), answers=str(tmp_path / "A.json.gz"), file=str(tmp_path / "S.json.gz"), out=str(tmp_path / "M.json.gz"), each=each))  # noqa: E731
    run(5); m = of.load(tmp_path / "M.json.gz")["M"]; assert {x["id"] for x in m} == {"e3", "e4", "e5", "e6", "e7", "m0", "h1", "h2", "h3", "h4"} and [x["n"] for x in m] == list(range(10)) and len({x["prompt"].split("m0")[-1].split("e3")[-1][-30:] for x in m}) == 1
    assert all(x["prompt"] == f"Question:\n{x['id']}?\nAnswer:\nLet's think step by step.\n" for x in m)
    with pytest.raises(AssertionError, match="too few"):
        run(6)
    of.save(tmp_path / "L2.json", {"ask": [{"id": f"f{i}", "kind": "easy", "problem": f"f{i}?", "gold": "18"} for i in range(4)], "known": {}, "first": 14}); of.save(tmp_path / "A2.json.gz", [{"id": f"f{i}", "answer": "\\boxed{18}" if i else "\\boxed{1}", "ends": True, "tokens": 5} for i in range(4)])
    of.mixfile(N(list=str(tmp_path / "L.json"), answers=str(tmp_path / "A.json.gz"), file=str(tmp_path / "S.json.gz"), out=str(tmp_path / "M2.json.gz"), each=5, easy=7, more=[str(tmp_path / "L2.json"), str(tmp_path / "A2.json.gz")])); m2 = of.load(tmp_path / "M2.json.gz")["M"]
    assert len(m2) == 12 and {x["id"] for x in m2} == {x["id"] for x in m} | {"f1", "f2"} and sorted(x["n"] for x in m2) == list(range(12))  # the same hard ones, the easy ones go on in their order
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **k: k))

    class Mix(Fake):
        cost = {None: 1.0, "M": 0.5}

        def generate(self, prompts, params, lora_request=None):
            assert self.files == {"M": str(tmp_path / "q4_mix_s42.pt")}
            return super().generate(prompts, params, lora_request) if isinstance(prompts[0], dict) else [N(prompt_token_ids=[128000, 5], outputs=[N(text="\\boxed{7}", token_ids=[1], finish_reason="stop")]) for _ in prompts]
    monkeypatch.setattr(native_adapter, "build_llm", Mix); of.save(tmp_path / "P.json", {"problems": [{"id": f"p{i}", "n": 4224 + i, "gold": "7", "prompt": "q"} for i in range(40)], "check": [{"ids": [128000, 1, 2, 3], "p_len": 2}]})
    of.judge(N(problems=str(tmp_path / "P.json"), out=str(tmp_path / "o"), what="mix", dir=str(tmp_path), dtype="x", memory=0.9, max_seqs=1, host="llama", sampled=False, only=None)); assert sum(x["samples"][0]["right"] for x in of.load(tmp_path / "o" / "judged_M.json.gz")) == 40
