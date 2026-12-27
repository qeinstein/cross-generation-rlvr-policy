"""Vote test (scripts/votes.py): counting votes, training data without labels, starting from an adapter, the loss scale, the verdict, and all steps on a tiny model."""
import argparse
import math
import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import votes as vt  # noqa: E402
from src.compiler.offline_baselines import fit_rank1_offline_dpo, fit_rank1_offline_sft  # noqa: E402
from src.compiler.rank_adapter import attach_rank_adapters, load_rank_adapters, save_rank_adapters  # noqa: E402


def sample(box, finish="stop", right=0, ids=None):
    return {"box": box, "finish": finish, "right": right, "ids": ids or list(range(5, 25)), "n_tokens": 20, "text": ""}


def test_groups_and_ballot():
    assert vt.groups(["\\frac{1}{2}", "0.5", None, "3", "\\dfrac12", ""]) == [[0, 1, 4], [3]]
    r = random.Random(0)
    good, bad = vt.ballot([sample("1")] * 4 + [sample("2")] * 3 + [sample(None, "length")], r)
    assert len(good) == 2 and set(good) < {0, 1, 2, 3} and len(bad) == 2 and set(bad) <= {4, 5, 6, 7}
    assert vt.ballot([sample("1")] * 4 + [sample("2")] * 4, r) == ([], [])  # a tie
    assert vt.ballot([sample("1")] * 3 + [sample(str(k)) for k in range(5, 10)], r) == ([], [])  # too few
    good, bad = vt.ballot([sample("1", "length")] * 7 + [sample("1")], r)
    assert good == [7] and bad == []  # an answer that was cut off is never a good one


def test_training_set_needs_no_labels():
    rows = [{"id": f"p{k}", "n": 192 + k, "prompt_ids": [1, 2, 3], "samples": [sample("1", ids=list(range(k, k + 20 + j))) for j in range(5)] + [sample("2", ids=[9] * 5), sample("3", ids=list(range(50, 80))), sample(None, ids=[7] * 30)]} for k in range(30)]
    P = [{"id": r["id"], "gold": "1"} for r in rows]; a = vt.training_set(rows, P); b = vt.training_set(rows, [{**p, "gold": "2"} for p in P])
    same = lambda x, y: all(torch.equal(p["ids"], q["ids"]) for p, q in zip(x, y, strict=True))  # noqa: E731
    assert same(a[0], b[0]) and same([g for g, _ in a[1]], [g for g, _ in b[1]]) and same([w for _, w in a[1]], [w for _, w in b[1]])
    assert len(a[0]) == 60 and all(len(q["ids"]) == q["p_len"] + q["g_len"] for q in a[0]) and 0 < a[2]["dropped_short"] and len(a[1]) == 60 - a[2]["dropped_short"]
    assert all(w["g_len"] in (30,) for _, w in a[1])


def tiny(seed=0):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed); m = Qwen3ForCausalLM(Qwen3Config(vocab_size=200, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256, tie_word_embeddings=True))
    for p in m.parameters():
        p.requires_grad = False
    return m, attach_rank_adapters(m, rank=1)


def seqs(n, seed):
    g = torch.Generator().manual_seed(seed); return [{"ids": torch.randint(0, 200, (4 + k % 5 + 12,), generator=g), "p_len": 4, "g_len": k % 5 + 12} for k in range(n)]


def test_start_and_loss_scale(tmp_path):
    m, ads = tiny(); good, bad = seqs(20, 1), seqs(20, 2); kw = dict(device="cpu", epochs=2, seed=3)
    fit_rank1_offline_sft(m, ads, good, lr=1e-2, save_path=tmp_path / "a.pt", **kw); first = {k: (v.lora_A.clone(), v.lora_B.clone()) for k, v in ads.items()}
    fit_rank1_offline_sft(m, ads, good, lr=1e-2, loss_scale=64.0, **kw)
    assert all(torch.allclose(v.lora_B, first[k][1], atol=1e-5) for k, v in ads.items())  # the scale leaves no trace
    fit_rank1_offline_sft(m, ads, good, lr=0.0, eta_min=0.0, start=tmp_path / "a.pt", **kw)
    assert all(torch.equal(v.lora_A, first[k][0]) and torch.equal(v.lora_B, first[k][1]) for k, v in ads.items())  # it goes on from the file
    r = fit_rank1_offline_dpo(m, ads, good, bad, lr=0.0, eta_min=0.0, start=tmp_path / "a.pt", **kw)
    assert abs(r["first_epoch_loss"] - math.log(2)) < 1e-4  # and the file is the reference: nothing has moved yet
    d = [fit_rank1_offline_dpo(m, ads, good, bad, lr=1e-3, start=tmp_path / "a.pt", loss_scale=s, **kw)["last_epoch_loss"] for s in (1.0, 256.0)]
    assert abs(d[0] - d[1]) < 1e-4 and d[0] < math.log(2)
    with pytest.raises(FloatingPointError):
        fit_rank1_offline_sft(m, ads, good, lr=1e-2, loss_scale=1e39, **kw)
    with pytest.raises(ValueError):
        fit_rank1_offline_sft(m, ads, good, start=tmp_path / "a.pt", init="data", **kw)


class FakeEngine:
    """Stands in for vLLM: 'answers' are random tokens, log-probs come from the tiny model with the adapter file really loaded."""
    calls: list = []

    def __init__(self, adapters, a):
        self.paths = adapters

    def ask(self, prompts, arm, n, temp, seed):
        assert arm is None or arm in self.paths; FakeEngine.calls.append((arm, len(prompts), n)); rng = random.Random(f"{arm} {n}"); out = argparse.Namespace
        return [out(prompt=p, prompt_token_ids=[1, 2, 3], outputs=[out(text=f"so \\boxed{{{rng.choice((1, 1, 1, 2))}}}", token_ids=[rng.randrange(200) for _ in range(15)], finish_reason="stop") for _ in range(n)]) for p in prompts]

    def log_probs(self, qs, arm):
        m, ads = tiny(); m.eval()
        if arm:
            load_rank_adapters(ads, self.paths[arm])
        with torch.no_grad():
            return [m(torch.tensor([q["ids"]])).logits[0].float().log_softmax(-1)[range(q["p_len"] - 1, len(q["ids"]) - 1), q["ids"][q["p_len"]:]].tolist() for q in qs]


def test_all_steps(tmp_path, monkeypatch):
    m, ads = tiny()
    with torch.no_grad():
        for v in ads.values():
            v.lora_B.normal_(0, 0.3)
    save_rank_adapters(ads, tmp_path / "shift.pt"); from src.compiler import offline_compiler
    monkeypatch.setattr(offline_compiler, "load_text_causal_lm", lambda *a, **k: tiny_plain()); monkeypatch.setattr(vt, "Engine", FakeEngine); monkeypatch.setattr(vt, "SMALL", 10)
    P = [{"n": n, "id": f"p{n}", "gold": "1", "prompt": f"q{n}"} for n in (*range(192, 222), *range(1024, 1030), *range(1152, 2176)) if n != 1906]; vt.save(tmp_path / "P.json", P)
    for name, start in (("none", "none"), ("shift", str(tmp_path / "shift.pt"))):
        a = argparse.Namespace(problems=str(tmp_path / "P.json"), out=str(tmp_path / name), start=start, dtype="float32", repo="tiny", tolerance=0.01, loss_scale=16.0, memory=0, max_seqs=0)
        vt.write(a); vt.train(a); before = len(FakeEngine.calls); vt.judge(a); assert len(FakeEngine.calls) == before + 4; vt.write(a); vt.train(a); vt.judge(a); assert len(FakeEngine.calls) == before + 4  # a second call does nothing
        d = vt.load(tmp_path / name / "votes_rest.json.gz"); assert len(d["rows"]) == 20 and "text" in d["rows"][0]["samples"][0]
    r = vt.verdict(argparse.Namespace(none=str(tmp_path / "none"), shift=str(tmp_path / "shift")))
    assert r["problems"] == 1023 and set(r["right"]) == set("AbBCdD") and r["minus"]["C - B"]["points"] == pytest.approx(r["right"]["C"]["judged"] - r["right"]["B"]["judged"], abs=0.02)
    (tmp_path / "none" / "sft_small.json").unlink(); c = vt.load(tmp_path / "none" / "check.json"); c["plain"] = [[x + 1 for x in y] for y in c["plain"]]; vt.save(tmp_path / "none" / "check.json", c)
    with pytest.raises(SystemExit):  # another model in the engine is noticed
        vt.train(argparse.Namespace(**{**vars(a), "out": str(tmp_path / "none"), "start": "none"}))


def tiny_plain():
    from transformers import Qwen3ForCausalLM  # noqa: F401
    from src.compiler.rank_adapter import unwrap_rank_adapters_no_merge

    m, _ = tiny(); unwrap_rank_adapters_no_merge(m); return m


def test_verdict_rule(tmp_path):
    def put(folder, key, rate):
        rows = [{"id": f"p{n}", "n": n, "samples": [{"right": int((n * 7919) % 1000 < rate * 10)}]} for n in (*range(1024, 1152), *range(1152, 2176)) if n != 1906]; vt.save(tmp_path / folder / f"greedy__{key}.json.gz", rows)
    for f, k, x in (("n", "start", 50), ("n", "sft_small", 55), ("n", "dpo_small", 54), ("n", "sft_full", 60), ("n", "dpo_full", 62), ("s", "start", 64), ("s", "sft_small", 65), ("s", "dpo_small", 63), ("s", "sft_full", 69), ("s", "dpo_full", 66)):
        put(f, k, x)
    r = vt.verdict(argparse.Namespace(none=str(tmp_path / "n"), shift=str(tmp_path / "s")))
    assert r["right"]["B"]["taken"] == "dpo_full" and r["right"]["b"]["taken"] == "sft_small" and r["right"]["D"]["taken"] == "sft_full"
    assert r["1. the shift adds what votes lack"] and r["2. the shift saves time"] and not r["3. self-training is a weak rival"]
    put("s", "sft_full", 65); put("s", "dpo_full", 64); r = vt.verdict(argparse.Namespace(none=str(tmp_path / "n"), shift=str(tmp_path / "s"))); assert not r["1. the shift adds what votes lack"] and r["2. the shift saves time"]
