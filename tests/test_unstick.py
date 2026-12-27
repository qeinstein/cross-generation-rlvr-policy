"""Stuck-model test (scripts/unstick.py): hints never hold the answer, prompts, and all steps with a stand-in engine."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import unstick as u  # noqa: E402
import votes as vt  # noqa: E402

FRAME = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{}\n" + u.ASK + "<|im_end|>\n<|im_start|>assistant\n"


def prob(n, text="What is $7 \\cdot 8 + 4$?", gold="60"):
    return {"n": n, "id": f"p{n}", "gold": gold, "prompt": FRAME.replace("{}", text, 1)}


def test_a_hint_never_holds_the_answer():
    assert u.tells("so it is 1,200 ways", "1200") and u.tells("$\\dfrac{1}{2}$", "\\frac{1}{2}") and u.tells("the value 2.", "2") and u.tells("face EAST", "east") and u.tells("$( 3, 4 )$", "(3,4)")
    assert not u.tells("x = 12", "2") and not u.tells("about 2.5", "2") and not u.tells("is 12.0", "2.0")
    for text, gold in (("$23,000", "\\$23{,}000"), ("11,090", "11,\\!090"), ("11090", "11,\\!090"), ("1.06", "\\$ 1.06"), ("125 miles", "125\\textnormal{ miles}"), ("30\u00b0", "30^\\circ"), ("30 degrees", "30^\\circ"), ("30^{\\circ}", "30^\\circ"), ("4\\sqrt3", "4\\sqrt{3}"), ("24\u03c0", "24 \\pi")):
        assert u.tells(text, gold), (text, gold)
    p = prob(192); a = "We have $7 \\cdot 8 = 56$ and $56 + 4 = 60$. Also $a = 60.0$, $b = 7$, $c = 1$, $d = \\frac{5}{6}$, $e = 13x$. So \\boxed{60} = 99"
    assert u.numbers(a, p) == ["56", "\\frac{5}{6}"]  # not the answer in either form, not a number of the problem, not trivial, nothing after the box
    assert u.numbers("Take $90$ and $\\sqrt{60}$, then 45 of them, \\boxed{60}", p) == ["90", "45"]  # no '=': every number, but not one that holds the answer
    assert u.numbers("$a = 59.7$ and $b = 58.7$ and $c = 45$ \\boxed{60}", p) == ["58.7", "45"]
    assert u.numbers("no result \\boxed{60}", p) == [] and len(u.numbers(" ".join(f"$={k}$" for k in range(20, 50)) + "\\boxed{60}", p)) == u.TOP
    o = lambda *t, f="stop": [argparse.Namespace(text=x, finish_reason=f) for x in t]  # noqa: E731
    assert u.first_clue(o("It is 60 in the end, trust me", " Too short", "Multiply first and add the rest afterwards.\nmore"), "60") == "Multiply first and add the rest afterwards." and u.first_clue(o("the answer is 60 of course"), "60") is None
    assert u.first_clue(o("Multiply first and add the rest afterwards.", f="length"), "60") is None and u.first_clue(o("you should reach 9/4 at the end"), "\\frac{9}{4}") is None and u.first_clue(o("you should reach 2.25 at the end"), "\\frac{9}{4}") is None
    assert u.numbers("Step 5: we go on\n4. Then $a = 45$\n17) and $b = 46$ \\boxed{60}", p) == ["45", "46"]  # step labels are not results
    s = lambda n, r=True: {"text": "x" * n + "\\boxed{1}", "right": r, "finish": "stop"}  # noqa: E731
    assert len(u.middle([s(5), s(50), s(9), s(7, False)])) == 9 + 9 and u.middle([s(5, False)]) is None
    row = lambda gold, *x: {"gold": gold, "hints": {"numbers": list(x)}}  # noqa: E731
    assert u.last_sum(row("6960", "120", "6840")) and u.last_sum(row("\\frac{89}{245}", "445", "1225")) and not u.last_sum(row("60", "7", "9")) and not u.last_sum(row("x+1", "7", "9"))
    assert "60" not in u.hinted(p, "numbers", ["56"]).split("<|im_start|>user")[1].replace(u.ASK, "") and u.bare(p) == "What is $7 \\cdot 8 + 4$?"
    assert "Solution: S" in u.clue_prompt(p, "S") and "Final answer: 60" in u.clue_prompt(p, None) and "Solution" not in u.clue_prompt(p, None)


class Fake:
    """Right on a problem only when a true clue or the solution is shown."""
    seen: list = []

    def __init__(self, repo):
        self.repo = repo


def fake_ask(e, prompts, n, cap, seed, stop):
    o = lambda t: argparse.Namespace(text=t, finish_reason="stop", token_ids=[1] * 5)  # noqa: E731
    Fake.seen.append((e.repo, len(prompts), n)); r = []
    for q in prompts:
        if "Explain step by step why" in q:
            assert e.repo == "H" and "The final answer is $60$." in q; r.append([o("Read it again and find \\boxed{60}")] * n)
        elif q.rstrip().endswith(":"):
            assert "Solution: " in q
            r.append([o("The result is 60."), *[o("Multiply first and only then add the rest." if e.repo == "S" else "Read the problem again with great care.")] * (n - 1)])
        elif e.repo == "S":
            r.append([o("It is $7 \\cdot 8 = 56$, so \\boxed{60}")] + [o("\\boxed{1}")] * (n - 1) if "Q3" not in q else [o("\\boxed{1}")] * n)
        else:
            r.append([o("\\boxed{60}" if "Multiply first and only" in q or "Here is a correct" in q else "\\boxed{5}")] * n)
    return r


def test_all_steps(tmp_path, monkeypatch):
    monkeypatch.setattr(vt, "SMALL", 8); monkeypatch.setattr(vt, "BLOCK", 16); monkeypatch.setattr(u, "engine", lambda repo, a: Fake(repo)); monkeypatch.setattr(u, "ask", fake_ask)
    P = [prob(n, f"Q{n % 10} What is $7 \\cdot 8 + 4$?") for n in range(192, 232)] + [prob(1024), prob(1200)]; vt.save(tmp_path / "P.json", P); (tmp_path / "v").mkdir()
    for f, ps in vt.vote_files(vt.read(str(tmp_path / "P.json"))).items():
        vt.save(tmp_path / "v" / f, {"rows": [{"id": p["id"], "samples": [{"right": p["n"] % 2 == 0 and k == 3} for k in range(8)]} for p in ps]})
    a = argparse.Namespace(problems=str(tmp_path / "P.json"), votes=str(tmp_path / "v"), out=str(tmp_path / "o"), source="S", host="H"); (tmp_path / "o").mkdir()
    u.source(a); s = vt.load(tmp_path / "o" / "source.json.gz"); assert len(s) == 20 and all(r["n"] % 2 for r in s) and sum(bool(r["solution"]) for r in s) == 16  # only stuck fit problems, and only those the source solves have hints
    u.host(a); t = vt.load(tmp_path / "o" / "tries.json.gz"); assert len(t) == 16 and all(set(r["tries"]) == set(u.ARMS) for r in t) and all(r["hints"]["clue"].startswith("Multiply") and r["hints"]["own clue"].startswith("Read") for r in t)
    before = len(Fake.seen); u.source(a); u.host(a); assert len(Fake.seen) == before
    r = u.verdict(a); assert r["solved at least once in 8"] == {"none": 0.0, "numbers": 0.0, "clue": 100.0, "own clue": 0.0, "other numbers": 0.0, "other clue": 100.0, "solution": 100.0}  # the stand-in is helped by any clue, so also by another problem's
    assert r["1. a carried hint works"] == "no" and r["where 1 fails"] == {"numbers": "stop", "clue": "not shown"} and r["differences, solved at least once"]["clue - own clue"]["points"] == 100
    for x in t:
        x["tries"]["other clue"] = x["tries"]["none"]
        x["tries"]["clue"] = [{**y, "right": k == 0} for k, y in enumerate(x["tries"]["clue"])]
    vt.save(tmp_path / "o" / "tries.json.gz", t); r = u.verdict(a); assert r["solved at least once in 8"]["clue"] == 50.0  # one right try in 16: half of all sets of 8 hold it
    assert r["1. a carried hint works"] == ["clue"] == r["2. carrying it beats a hint the host writes itself"]
