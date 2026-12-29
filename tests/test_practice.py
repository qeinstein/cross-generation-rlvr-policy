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
    assert [pr.mark(x) for x in (("so 2+3=5. The answer is 5.", "5", "stop"), ("The answer is 5.", "5", "length"), ("The answer is 6.", "5", "stop"), ("we get $\\boxed{\\frac{1}{2}}$", "0.5", "stop"))] == [1, 0, 0, 1]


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
    go2, _, _ = setup(tmp_path / "b", 40); real, count = pr.save, [0]

    def dies(path, x):
        real(path, x); count[0] += path.name == "log.json"
        if count[0] == 20:
            count[0] = 99; raise KeyboardInterrupt
    pr.save = dies
    with pytest.raises(KeyboardInterrupt):
        go2()
    pr.save = real; go3, ads3, _ = setup(tmp_path / "b", 40); log3 = go3(); assert len(log3) == 40 and np.mean([x["right"] for x in log3[-5:]]) > 80


def test_wrong_engine_stops(tmp_path):
    m, ads = tiny(), None; ads = attach_rank_adapters(m, rank=1); a = argparse.Namespace(lr=0.01, steps=2, exercises=2, tries=2, host="t", dtype="f", room=100, tolerance=0.1); P = {"easy": [{"q": "a", "a": "1"}], "hard": [{"q": "b", "a": "1"}]}
    with pytest.raises(SystemExit, match="do not run the same model"):
        pr.practice(lambda ps, n, s, f: [([1, 2], [{"ids": [3, 4], "text": "x", "finish": "stop", "logp": [-9.0, -9.0]}] * n) for _ in ps], m, ads, P, tmp_path, a, "cpu", lambda j: [1, 0, 1, 0])
