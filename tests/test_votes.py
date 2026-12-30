"""Vote test (scripts/votes.py): counting votes, training data without labels, starting from an adapter, the loss scale, the verdict, and all steps on a tiny model."""
import argparse
import math
import random
import shutil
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


def test_marked_by_the_key():
    s = [sample("1", right=1), sample("1", "length", right=1), sample("2"), sample("2"), sample("2"), sample("2"), sample(None, "length"), sample("1", right=1)]
    good, bad = vt.marked(s, random.Random(0)); assert sorted(good) == [0, 7] and len(bad) == 2 and set(bad) <= {2, 3, 4, 5, 6}  # the votes would have called "2" good
    assert vt.marked([sample("2")] * 8, random.Random(0)) == ([], []) and vt.marked([sample("1", "length", right=1)] * 8, random.Random(0)) == ([], [])
    assert vt.marked([sample("1", right=1)] * 8, random.Random(0))[1] == []


class Tok:
    """Token n is the letter n; 1 is a whole boxed answer '\\boxed{1}' and 2 is '\\boxed{2}'."""
    def decode(self, ids, **_):
        return "".join({1: "\\boxed{1}", 2: "\\boxed{2}"}.get(int(i), "x") for i in ids)

    def get_vocab(self):
        return {}


@pytest.fixture(autouse=True)
def names(monkeypatch):
    from src.compiler import cross_shift

    monkeypatch.setattr(cross_shift, "token_bytes", lambda tok: [tok.decode([i]).encode() for i in range(300)])


def test_answers_end_soon_after_the_box():
    long = lambda first, last: sample("1", ids=[first] + [9 + k for k in range(80)] + ([last] if last else []))  # noqa: E731
    rows = [{"id": "p", "n": 192, "prompt_ids": [1, 1, 1], "samples": [long(1, None)] * 4 + [sample("3")] * 2 + [sample("4")] * 2}]; P = [{"id": "p", "gold": "1"}]
    a = vt.training_set(rows, P, Tok()); assert [q["g_len"] for q in a[0]] == [33, 33] and a[2]["cut_after_box"] == 2
    rows[0]["samples"][:4] = [long(2, 1)] * 4; assert [q["g_len"] for q in vt.training_set(rows, P, Tok())[0]] == [82, 82]  # the voted answer is in the last box


def test_training_set_needs_no_labels():
    rows = [{"id": f"p{k}", "n": 192 + k, "prompt_ids": [1, 2, 3], "samples": [sample("1", ids=list(range(k + 10, k + 30 + j))) for j in range(5)] + [sample("2", ids=[9] * 5), sample("3", ids=list(range(50, 80))), sample(None, ids=[7] * 30)]} for k in range(30)]
    P = [{"id": r["id"], "gold": "1"} for r in rows]; a = vt.training_set(rows, P, Tok()); b = vt.training_set(rows, [{**p, "gold": "2"} for p in P], Tok())
    same = lambda x, y: all(torch.equal(p["ids"], q["ids"]) for p, q in zip(x, y, strict=True))  # noqa: E731
    assert same(a[0], b[0]) and same([g for g, _ in a[1]], [g for g, _ in b[1]]) and same([w for _, w in a[1]], [w for _, w in b[1]])
    assert len(a[0]) == 60 and all(len(q["ids"]) == q["p_len"] + q["g_len"] for q in a[0]) and 0 < a[2]["dropped_short"] < 30 and len(a[1]) == 60
    assert all(w["g_len"] in (30,) for _, w in a[1])


def tiny(seed=0):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed); m = Qwen3ForCausalLM(Qwen3Config(vocab_size=200, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256, tie_word_embeddings=True))
    for p in m.parameters():
        p.requires_grad = False
    return m, attach_rank_adapters(m, rank=1)


def tiny2():
    m, _ = tiny(); from src.compiler.rank_adapter import unwrap_rank_adapters_no_merge
    unwrap_rank_adapters_no_merge(m); return m, attach_rank_adapters(m, rank=2)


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
    r = fit_rank1_offline_sft(m, ads, good, lr=1e-2, loss_scale=2.0 ** 131, **kw); assert 1 < r["loss_scale"] < 2.0 ** 131 and all(torch.allclose(v.lora_B, first[k][1], atol=1e-5) for k, v in ads.items())  # overflow: the batch is done again with a lower scale
    m2, two = tiny2(); fit_rank1_offline_sft(m2, two, good, lr=1e-2, start=tmp_path / "a.pt", **kw)
    assert all(torch.equal(v.lora_A[:1], first[k][0]) and torch.equal(v.lora_B[:, :1], first[k][1]) and v.lora_B[:, 1:].abs().max() > 0 for k, v in two.items())  # the saved adapter stays, the second rank learns
    r = fit_rank1_offline_dpo(m2, two, good, bad, lr=0.0, eta_min=0.0, start=tmp_path / "a.pt", **kw); assert abs(r["first_epoch_loss"] - math.log(2)) < 1e-4 and r["fixed_ranks"] == 1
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
        m, ads = tiny()
        if arm:
            if torch.load(self.paths[arm])["model.layers.0.mlp.up_proj"]["lora_A"].shape[0] == 2:
                m, ads = tiny2()
            load_rank_adapters(ads, self.paths[arm])
        m.eval()
        with torch.no_grad():
            return [m(torch.tensor([q["ids"]])).logits[0].float().log_softmax(-1)[range(q["p_len"] - 1, len(q["ids"]) - 1), q["ids"][q["p_len"]:]].tolist() for q in qs]


def test_all_steps(tmp_path, monkeypatch):
    m, ads = tiny()
    with torch.no_grad():
        for v in ads.values():
            v.lora_B.normal_(0, 0.3)
    save_rank_adapters(ads, tmp_path / "shift.pt"); from src.compiler import offline_compiler
    monkeypatch.setattr(offline_compiler, "load_text_causal_lm", lambda *a, **k: tiny_plain()); monkeypatch.setattr(vt, "Engine", FakeEngine); monkeypatch.setattr(vt, "SMALL", 10); monkeypatch.setattr(vt, "BLOCK", 8); import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())
    P = [{"n": n, "id": f"p{n}", "gold": "1", "prompt": f"q{n}"} for n in (*range(192, 222), *range(1024, 1030), *range(1152, 2176)) if n not in (1906, *vt.TWICE)]; vt.save(tmp_path / "P.json", P)
    for name, start in (("none", "none"), ("shift", str(tmp_path / "shift.pt"))):
        a = argparse.Namespace(problems=str(tmp_path / "P.json"), out=str(tmp_path / name), start=start, dtype="float32", repo="tiny", tolerance=0.01, loss_scale=16.0, memory=0, max_seqs=0, key=False, sizes=vt.SIZES)
        vt.write(a); vt.train(a); before = len(FakeEngine.calls); vt.judge(a); assert len(FakeEngine.calls) == before + 4; vt.write(a); vt.train(a); vt.judge(a); assert len(FakeEngine.calls) == before + 4  # a second call does nothing
        assert [len(vt.load(tmp_path / name / f"votes_rest{k}.json.gz")["rows"]) for k in range(3)] == [8, 8, 4]; d = vt.load(tmp_path / name / "votes_rest0.json.gz"); assert "text" in d["rows"][0]["samples"][0]
    r = vt.verdict(argparse.Namespace(none=str(tmp_path / "none"), shift=str(tmp_path / "shift")))
    assert r["problems"] == 1021 and set(r["right"]) == set("AbBCdD") and r["minus"]["C - B"]["points"] == pytest.approx(r["right"]["C"]["judged"] - r["right"]["B"]["judged"], abs=0.02)
    one = argparse.Namespace(**{**vars(a), "out": str(tmp_path / "key"), "start": "none", "key": True, "sizes": ["full"]}); (tmp_path / "key").mkdir()  # PREREGISTERED_WORKOUT.md, the steps of key.sh
    for f in ("check.json", "greedy__start.json.gz", *(x.name for x in (tmp_path / "none").glob("votes_*.json.gz"))):
        shutil.copy(tmp_path / "none" / f, tmp_path / "key" / f)
    vt.train(one); vt.judge(one); w = vt.best(one); assert not (tmp_path / "key" / "sft_small.json").exists() and vt.load(tmp_path / "key" / "sft_full.json")["marked by"] == "key"
    two = argparse.Namespace(**{**vars(one), "out": str(tmp_path / "key2"), "start": str(tmp_path / "key" / f"{w}_full.pt")}); vt.write(two); vt.train(two); vt.judge(two)
    assert vt.load(tmp_path / "key2" / "dpo_full.json")["fit"]["fixed_ranks"] == 1; up = "model.layers.0.mlp.up_proj"
    assert torch.equal(torch.load(tmp_path / "key2" / "dpo_full.pt")[up]["lora_B"][:, :1], torch.load(tmp_path / "key" / f"{w}_full.pt")[up]["lora_B"])  # the first round stays as it is
    r = vt.workout(argparse.Namespace(none=str(tmp_path / "none"), shift=str(tmp_path / "shift"), first=str(tmp_path / "key"), second=str(tmp_path / "key2")))
    assert r["problems"] == 1021 and r["right"]["K"]["taken"] == f"{w}_full" and r["minus"]["K2 - K"]["points"] == pytest.approx(r["right"]["K2"]["judged"] - r["right"]["K"]["judged"], abs=0.02)
    with pytest.raises(SystemExit):  # files about other problems are noticed
        vt.save(tmp_path / "P2.json", P[1:]); vt.write(argparse.Namespace(**{**vars(a), "problems": str(tmp_path / "P2.json")}))
    (tmp_path / "none" / "sft_small.json").unlink(); c = vt.load(tmp_path / "none" / "check.json"); c["plain"] = [[x + 1 for x in y] for y in c["plain"]]; vt.save(tmp_path / "none" / "check.json", c)
    with pytest.raises(SystemExit):  # another model in the engine is noticed
        vt.train(argparse.Namespace(**{**vars(a), "out": str(tmp_path / "none"), "start": "none"}))


def tiny_plain():
    from transformers import Qwen3ForCausalLM  # noqa: F401
    from src.compiler.rank_adapter import unwrap_rank_adapters_no_merge

    m, _ = tiny(); unwrap_rank_adapters_no_merge(m); return m


def test_verdict_rule(tmp_path):
    def put(folder, key, rate, judged=None):
        rows = [{"id": f"p{n}", "n": n, "samples": [{"right": int((n * 7919) % 1000 < (rate if n < 1152 or judged is None else judged) * 10)}]} for n in (*range(1024, 1152), *range(1152, 2176)) if n not in (1906, *vt.TWICE)]; vt.save(tmp_path / folder / f"greedy__{key}.json.gz", rows)
    for f, k, x in (("n", "start", 50), ("n", "sft_small", 55), ("n", "dpo_small", 54), ("n", "sft_full", 60), ("n", "dpo_full", 62), ("s", "start", 64), ("s", "sft_small", 65), ("s", "dpo_small", 63), ("s", "sft_full", 69), ("s", "dpo_full", 66)):
        put(f, k, x)
    r = vt.verdict(argparse.Namespace(none=str(tmp_path / "n"), shift=str(tmp_path / "s")))
    rule = lambda r: (r["1. the shift adds what votes lack"], r["2. the shift saves time"])  # noqa: E731
    assert r["right"]["B"]["taken"] == "dpo_full" and r["right"]["b"]["taken"] == "sft_small" and r["right"]["D"]["taken"] == "sft_full" and rule(r) == ("yes", "yes") and r["self-training worked"]
    again = lambda: rule(vt.verdict(argparse.Namespace(none=str(tmp_path / "n"), shift=str(tmp_path / "s"))))  # noqa: E731
    put("s", "sft_full", 65); put("s", "dpo_full", 64); assert again() == ("too little to carry", "yes")
    put("n", "sft_full", 58, 63); put("n", "dpo_full", 64, 61); assert again()[0] == "too little to carry"  # practice took B's worse way; the better one still counts
    put("n", "sft_full", 51); put("n", "dpo_full", 50); assert again() == ("not decided", "not decided")  # self-training did nothing
