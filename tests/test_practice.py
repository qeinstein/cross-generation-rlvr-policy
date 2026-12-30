"""The practice loop: marks, siblings, passes, the gradient, that it learns on a toy task, and that a stopped run goes on exactly where it was."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "scripts")]
import practice as pr  # noqa: E402
from src.compiler.rank_adapter import attach_rank_adapters, load_rank_adapters  # noqa: E402
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

TINY = dict(vocab_size=40, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)


def tiny():
    torch.manual_seed(0); pr.ENDS = [38, 39]; m = Qwen2ForCausalLM(Qwen2Config(**TINY, tie_word_embeddings=True)).float(); m.model.embed_tokens.weight.data *= 8  # else no word could ever get more than 5%
    for p in m.parameters():
        p.requires_grad = False
    return m


def test_small_parts():
    assert pr.worth(np.array([[1., 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]])).tolist() == [[1, *[-1 / 3] * 3], [0] * 4, [0] * 4]
    P = {"easy": [{"q": f"e{i}", "a": "1"} for i in range(10)], "hard": [{"q": f"h{i}", "a": "1"} for i in range(7)]}; seen = [x["q"] for s in range(5) for x in pr.draw(P, s, 4)]
    assert sorted(x for x in seen if x[0] == "e") == sorted(p["q"] for p in P["easy"]) and len({x for x in seen if x[0] == "h"}) == 7 and pr.draw(P, 3, 4) == pr.draw(P, 3, 4)
    L = [5, 900, 7, 6, 300, 8]; B = pr.batches(L, 600); assert sorted(i for b in B for i in b) == list(range(6)) and all(len(b) == 1 or len(b) * max(L[i] for i in b) <= 600 for b in B)
    assert [pr.mark(x) for x in (("so 2+3=5. The answer is 5.", "5", "stop"), ("The answer is 5.", "5", "length"), ("The answer is 6.", "5", "stop"), ("we get $\\boxed{\\frac{1}{2}}$", "0.5", "stop"), ("$\\boxed{(((9^{99})^{99})^{99})^{99}}$", "5", "stop"))] == [1, 0, 0, 1, 0]


def test_gradient():
    m = tiny(); ads = attach_rank_adapters(m, rank=1)
    with torch.no_grad():
        for x in ads.values():
            x.lora_B.normal_(0, 0.1)
    seqs = [{"ids": torch.randint(0, 38, (n,)).tolist(), "p_len": 3, "worth": w} for n, w in ((9, 1.0), (14, -0.5), (6, 0.25))]; want, tot = {}, 0
    for s in seqs:
        lp = m(torch.tensor([s["ids"]])).logits[0].log_softmax(-1); lp = lp[2:-1].gather(1, torch.tensor(s["ids"][3:])[:, None])[:, 0]; s["logp"] = lp.tolist(); tot = tot - s["worth"] * lp.sum()
    ps = [p for x in ads.values() for p in (x.lora_A, x.lora_B)]; ref = torch.autograd.grad(tot, ps)
    for room in (1, 30, 1000):
        m.zero_grad(set_to_none=True); gap, n = pr.gradient(m, seqs, room, "cpu"); assert gap < 1e-5 and n == 6 + 11 + 3
        assert all(torch.allclose(p.grad / pr.WEIGHT, r, atol=1e-5) for p, r in zip(ps, ref))


def setup(out, steps):
    """Prompts are the letters of the question; a try is right if it says token 7 in its 6 words."""
    m = tiny(); ads = attach_rank_adapters(m, rank=1); m.train()

    @torch.no_grad()
    def engine(prompts, tries, seed, file):
        state = {k: (v.lora_A.clone(), v.lora_B.clone()) for k, v in ads.items()}; load_rank_adapters(ads, file); assert all(torch.equal(ads[k].lora_B, v[1]) for k, v in state.items())  # the engine reads the newest file
        g = torch.Generator().manual_seed(seed); r = []
        for p in prompts:
            pid = [ord(c) % 30 for c in p[-40:-32]]; x = torch.tensor([pid] * tries); lps = []
            for _ in range(6):
                l = m(x).logits[:, -1].log_softmax(-1); t = torch.multinomial(l.exp(), 1, generator=g); lps.append(l.gather(1, t)); x = torch.cat([x, t], 1)
            r.append((pid, [{"ids": x[j, len(pid):].tolist(), "text": " ".join(map(str, x[j, len(pid):].tolist())), "finish": "stop", "logp": [float(q[j]) for q in lps]} for j in range(tries)]))
        return r
    P = {"easy": [{"q": f"what is {i} and {i}", "a": "7"} for i in range(16)], "hard": [{"q": f"how is {i} or {i}", "a": "7"} for i in range(16)]}
    a = argparse.Namespace(lr=0.01, steps=steps, exercises=16, tries=8, host="tiny", dtype="float32", room=400, tolerance=0.01)
    return lambda: pr.practice(engine, m, ads, P, out, a, "cpu", lambda jobs: [int("7" in t.split()) for t, _, _ in jobs]), ads, engine


def test_it_learns_and_goes_on(tmp_path):
    go, ads, _ = setup(tmp_path / "a", 40); log = go(); first, last = (np.mean([x["right"] for x in log[s]]) for s in (slice(0, 5), slice(-5, None))); assert first < 40 and last > 80, (first, last)
    assert (tmp_path / "a/step25.pt").exists() and (tmp_path / "a/step25.pt").exists() and all(x["engine against trainer"] < 1e-4 for x in log)


@pytest.mark.parametrize("where", ["now.pt", "log.json", "step25.pt", "state.pt"])
def test_a_crash_changes_nothing(tmp_path, monkeypatch, where):
    """Cut off right after any file is written, at step 25 (state.pt: right after the step): the run ends with exactly the same numbers."""
    import src.compiler.rank_adapter as ra
    go, ads, _ = setup(tmp_path / "a", 28); go(); seen, real_save, real_file, real_replace = [], pr.save, ra.save_rank_adapters, pr.os.replace

    def boom(name):
        seen.append(name)
        if name == where and seen.count(name) == {"now.pt": 26, "log.json": 25, "step25.pt": 1, "state.pt": 25}[where]:
            raise KeyboardInterrupt
    monkeypatch.setattr(pr, "save", lambda f, x: (real_save(f, x), boom(f.name))); monkeypatch.setattr(ra, "save_rank_adapters", lambda x, f, **k: (real_file(x, f, **k), boom(Path(f).name)))
    monkeypatch.setattr(pr.os, "replace", lambda x, y: (real_replace(x, y), Path(y).name == "state.pt" and boom("state.pt")))
    with pytest.raises(KeyboardInterrupt):
        setup(tmp_path / "b", 28)[0]()
    monkeypatch.undo(); go3, ads3, _ = setup(tmp_path / "b", 28); torch.nn.init.ones_(next(iter(ads3.values())).lora_B); log = go3()
    assert [x["step"] for x in log] == list(range(1, 29)) and (tmp_path / "b/step25.pt").exists() and all(torch.equal(ads[k].lora_A, ads3[k].lora_A) and torch.equal(ads[k].lora_B, ads3[k].lora_B) for k in ads)


def test_verdict(tmp_path):
    ids = {"gsm": [f"gsm8k_test_{i}" for i in range(400)], "math": [f"m{i}" for i in range(400)]}; pr.save(tmp_path / "math.json", {"problems": [{"id": i, "gold": "5"} for i in ids["math"]]})

    def make(name, share, words="The answer is {}."):  # share: how many of 400 are right in each arm
        for s in ids:
            for w in ("greedy", "makers"):
                for k in "ARK":
                    pr.save(tmp_path / name / f"{s}_{w}_{k}.json.gz", [{"id": i, "samples": [{"text": words.format(5 if n < share[k] else 6), "right": int(n < share[k]), "finish": "stop"}]} for n, i in enumerate(ids[s])])
        run = lambda hand=None: pr.verdict(argparse.Namespace(folder=tmp_path / name, math=tmp_path / "math.json", hand=hand, no_twin=False)); return run  # noqa: E731
    v = make("none", dict(A=100, R=100, K=130))(); assert v["1. practice works"]["greedy"] and v["2. as good as normal RL"]["greedy"] == "no yardstick"
    v = make("dead", dict(A=100, R=200, K=100))(); assert not v["1. practice works"]["greedy"] and v["2. as good as normal RL"]["greedy"] is False
    run = make("good", dict(A=100, R=200, K=198)); assert run()["2. as good as normal RL"]["makers"] == "wait for the marks by hand"
    blind = lambda lift, cut={}: {f"{s} {w} {k}": {i: int(n < dict(R=200, K=198)[k] or k == "R" and 200 <= n < 200 + lift) for n, i in list(enumerate(ids[s]))[125:275]} for s in ids for w in ("greedy", "makers") for k in "KR"} | {f"{s} {w} {k} cut": cut.get((s, w, k), {}) for s in ids for w in ("greedy", "makers") for k in "KR"}  # noqa: E731
    for lift, want in ((0, True), (30, False)):  # 30 of the 150 answers of R were marked wrong although they are right: the lead of K over R shrinks by 20 points
        pr.save(tmp_path / "hand.json", blind(lift)); v = run(tmp_path / "hand.json"); assert v["2. as good as normal RL"] == {"greedy": want, "makers": want} and v["1. practice works"] == {"greedy": True, "makers": True}
    # cut-off answers: 40 of R outside the 150 hold the right result (10 points of 400), and the marks by hand have to count them once
    f = tmp_path / "good/math_greedy_R.json.gz"; x = pr.load(f); late = [y["id"] for y in x[350:390]]
    for y in x[350:390]:
        y["samples"][0]["finish"] = "length"
    f.unlink(); pr.save(f, x); pr.save(tmp_path / "hand.json", blind(0, {("math", "greedy", "R"): dict.fromkeys(late, 1)})); v = run(tmp_path / "hand.json")
    assert v["math greedy"]["K - R corrected by hand"][0] == -10.5 and v["gsm greedy"]["K - R corrected by hand"][0] == -0.5 and v["2. as good as normal RL"] == {"greedy": False, "makers": True}
    pr.save(tmp_path / "hand.json", blind(0))
    with pytest.raises(AssertionError, match="every cut-off answer"):
        run(tmp_path / "hand.json")


def test_wrong_engine_stops(tmp_path):
    m, ads = tiny(), None; ads = attach_rank_adapters(m, rank=1); a = argparse.Namespace(lr=0.01, steps=2, exercises=2, tries=2, host="t", dtype="f", room=100, tolerance=0.1); P = {"easy": [{"q": "a", "a": "1"}], "hard": [{"q": "b", "a": "1"}]}
    with pytest.raises(SystemExit, match="do not run the same model"):
        pr.practice(lambda ps, n, s, f: [([1, 2], [{"ids": [3, 4], "text": "x", "finish": "stop", "logp": [-9.0, -9.0]}] * n) for _ in ps], m, ads, P, tmp_path, a, "cpu", lambda j: [1, 0, 1, 0])
