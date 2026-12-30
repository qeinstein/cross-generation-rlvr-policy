"""Fixes from the cross-family audits of 2026-12-23: data start, limited shift, stop strings, cross union, --like."""

import copy
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "scripts")]

import compile_v2 as cv  # noqa: E402
from src.compiler import cross_shift as cs  # noqa: E402
from src.compiler.data_start import sample, start_from_data  # noqa: E402
from src.compiler.offline_baselines import fit_rank1_offline_dpo, fit_rank1_offline_sft  # noqa: E402
from src.compiler.offline_compiler import fit_rank_adapter_kl  # noqa: E402
from src.compiler.rank_adapter import attach_rank_adapters  # noqa: E402


def tiny(seed=0, vocab=64):
    torch.manual_seed(seed)
    return transformers.Qwen2ForCausalLM(transformers.Qwen2Config(
        vocab_size=vocab, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, max_position_embeddings=256))


def data(n=12, k=8):
    torch.manual_seed(5)
    out = []
    for i in range(n):
        g = 6 + i
        lp = torch.log_softmax(torch.randn(g, k), -1) - 0.05
        out.append({"ids": torch.randint(0, 64, (4 + g,)), "p_len": 4, "g_len": g, "prompt_idx": i, "lp_m2": lp,
                    "top_idx": torch.stack([torch.randperm(64)[:k] for _ in range(g)]).int(),
                    "lp_m1_base": torch.zeros(g, k), "lp_m1_rl": torch.randn(g, k)})
    return out


@pytest.mark.parametrize("rank", [1, 2])
def test_data_start_finds_the_top_direction_and_leaves_the_model_unchanged(rank):
    m, ids = tiny(), torch.randint(0, 64, (4, 20))
    plain = copy.deepcopy(m)
    before = m(ids).logits.detach()

    def loss(model):
        return torch.log_softmax(model(ids).logits[:, :-1], -1).gather(-1, ids[:, 1:, None]).mean().neg()

    for p in plain.parameters():
        p.requires_grad_(True)
    loss(plain).backward()
    ads = attach_rank_adapters(m, rank=rank)

    def captured() -> list[float]:
        """Share of the strongest possible first-order gain that each layer's start reaches (random: about 0.25)."""
        out = []
        for name, ad in ads.items():
            g = plain.get_submodule(name).weight.grad.float()
            out.append(float((g @ ad.lora_A.detach().T).norm() / torch.linalg.svdvals(g)[:rank].norm()))
        return out

    start = captured()
    for rounds, least in ((4, 0.85), (12, 0.985)):  # near-equal singular values make the direction itself ambiguous
        torch.manual_seed(1)
        for ad in ads.values():
            ad.reset_adapter()
        start_from_data(ads, lambda: loss(m).backward(), rounds=rounds)
        assert min(captured()) > least and max(captured()) < 1.0001
        assert torch.equal(m(ids).logits, before)
        assert all(float(ad.lora_B.norm()) == 0 and ad.lora_A.grad is None for ad in ads.values())
        assert torch.allclose(torch.stack([ad.lora_A.norm(dim=-1) for ad in ads.values()]), torch.tensor(1.0))
    assert sum(start) / len(start) < 0.6


def test_every_method_can_start_from_data():
    seqs = data()
    targets = [torch.softmax(q["lp_m2"] + q["lp_m1_rl"], -1) for q in seqs]
    kw = dict(pad_token_id=0, epochs=2, batch_size=4, micro_batch_size=2, lr=1e-3, device="cpu")
    fits = {
        "port": lambda m, a, i: fit_rank_adapter_kl(m, a, seqs, targets, shared_vocab=64, reshuffle=True, init=i, **kw),
        "sft": lambda m, a, i: fit_rank1_offline_sft(m, a, seqs, init=i, **kw),
        "dpo": lambda m, a, i: fit_rank1_offline_dpo(m, a, seqs, seqs[::-1], init=i, **kw),
    }
    for name, fit in fits.items():
        got = {}
        for init in ("random", "data"):
            m = tiny()
            ads = attach_rank_adapters(m, rank=1)
            fit(m, ads, init)
            got[init] = {k: (a.lora_A.detach().clone(), a.lora_B.detach().clone()) for k, a in ads.items()}
        k = next(iter(got["data"]))
        assert not torch.allclose(got["random"][k][0], got["data"][k][0]), name
        assert all(torch.isfinite(x).all() and y.norm() > 0 for x, y in got["data"].values()), name


def test_sample_is_spread_over_the_lengths():
    assert sample([5, 1, 3], 64) == [1, 2, 0]
    got = sample(list(range(256)), 64)
    assert len(set(got)) == 64 and abs(sum(got) / 64 - 127.5) < 2


def test_the_shift_is_shrunk_only_where_the_kl_is_too_large():
    seqs = data()
    for q in seqs:
        q["lp_m1_rl"] = q["lp_m1_rl"] * 4
    out, info = cv.reshape_shift(seqs, 1.5, 0.5, 10.0)
    capped = 0
    for q, o in zip(seqs, out):
        want = (q["lp_m1_rl"] * 1.5).clamp(-10, 10)
        ref = torch.log_softmax(q["lp_m2"], -1)

        def kl(d):
            t = torch.log_softmax(q["lp_m2"] + d, -1)
            return (t.exp() * (t - ref)).sum(-1)

        a = (o["lp_m1_rl"] * want).sum(-1) / (want * want).sum(-1)
        assert torch.allclose(o["lp_m1_rl"], a[:, None] * want, atol=1e-4)  # same direction
        over = kl(want) > 0.5
        assert torch.allclose(kl(o["lp_m1_rl"])[over], torch.tensor(0.5), atol=1e-3) and torch.allclose(a[~over], torch.tensor(1.0))
        capped += int(over.sum())
    assert 0 < capped < sum(len(q["lp_m2"]) for q in seqs) and info["tokens_capped"] > 0


def test_a_stop_string_is_cut_and_becomes_the_decision_to_stop():
    try:
        tok = transformers.AutoTokenizer.from_pretrained("NousResearch/Meta-Llama-3.1-8B")
    except OSError:
        pytest.skip("tokenizer not available")
    full = tok("The answer is 12.\nQuestion:", add_special_tokens=False)["input_ids"]
    got = cv.without_stop_string(full, "The answer is 12.", tok)
    assert got[-1] in cs.stop_ids(tok) and tok.decode(got[:-1]) in ("The answer is 12.", "The answer is 12")


@pytest.mark.parametrize("typed, clip", [((), 2.0), (("--clip", "10"), 10.0), (("--clip", "3"), 3.0)])
def test_like_keeps_what_is_given_and_takes_the_rest(tmp_path, monkeypatch, typed, clip):
    monkeypatch.setattr(cv, "OUT_DIR", tmp_path)
    (tmp_path / "7b_1.7b").mkdir()
    conf = dict(arm="port", max_new_tokens=2048, clip=2.0, top_k=32, rank=1, epochs=6, lr=None, beta=0.1, cap=2048, shift="rl")
    (tmp_path / "7b_1.7b" / "old_s42.json").write_text(json.dumps({"config": conf}))
    seen = {}

    def stop(pair):
        raise RuntimeError("far enough")

    monkeypatch.setattr(cv, "_shared_vocab", stop)
    monkeypatch.setattr(sys, "argv", ["x", "fit", "--pair", "7b_1.7b", "--arm", "port", "--name", "new", "--like", "old",
                                      "--reshuffle", "--clean", "--lr", "2e-3", "--init", "data", *typed])
    real = cv.cmd_fit

    def spy(args):
        seen["args"] = args
        real(args)

    monkeypatch.setattr(cv, "cmd_fit", spy)
    with pytest.raises(RuntimeError, match="far enough"):
        cv.main()
    a = seen["args"]
    assert (a.reshuffle, a.clean, a.lr, a.init, a.clip, a.epochs) == (True, True, 2e-3, "data", clip, 6)
    assert (a.cap, a.top_k, a.max_new_tokens, a.beta, a.scoring) == (2048, 32, 2048, 0.1, 1)


def test_packed_numbers_are_scored_digit_by_digit():
    torch.manual_seed(0)
    lp = [torch.log_softmax(torch.randn(12), -1) for _ in range(4)]  # ids 0-9 are the digits
    ids = list(range(10))
    got = cs.number_chain(lambda j: lp[j], ids, b"125", [b"125", b"124", b"12", b"1", b"19", b"7", b"73"], 3)
    end = [float(torch.log1p(-x[:10].exp().sum())) for x in lp]
    want = [lp[0][1] + lp[1][2] + lp[2][5], lp[0][1] + lp[1][2] + lp[2][4], lp[0][1] + lp[1][2] + end[2], lp[0][1] + end[1],
            lp[0][1] + lp[1][9], lp[0][7], lp[0][7]]
    assert got == pytest.approx([float(x) for x in want], abs=1e-4)
    assert cs.number_chain(lambda j: lp[j], ids, b"", [b"12"], 3) == pytest.approx([float(lp[0][1])], abs=1e-5)


def test_packed_numbers_of_a_whole_answer():
    """score_teacher asks for all places at once; each score must equal the one from the teacher's own next-token odds."""
    try:
        ll, qw = (transformers.AutoTokenizer.from_pretrained(r) for r in ("NousResearch/Meta-Llama-3.1-8B", "Qwen/Qwen2.5-7B"))
    except OSError:
        pytest.skip("tokenizers not available")
    model = tiny(3, 151936)
    p, g = ll("Q: ")["input_ids"], ll("so 123 is 45, then 6789", add_special_tokens=False)["input_ids"] + [128001]
    cands = [ll(s, add_special_tokens=False)["input_ids"][0] for s in ("123", "12", "45", "678", "9", " is")]
    q = {"ids": torch.tensor(p + g), "p_len": len(p), "top_idx": torch.tensor([cands] * len(g)), "lp_m2": torch.zeros(len(g), 6)}
    cs.prepare([q], ll, qw, ["Question: "])
    cs.score_teacher(model, [q], "lp", qw, batch_size=1, device="cpu")
    with torch.inference_mode():
        lp = torch.log_softmax(model(q["tea_ids"][None]).logits[0].float(), -1)
    ids = [qw(str(d), add_special_tokens=False)["input_ids"][0] for d in range(10)]
    assert len(q["tea_chain"]) == int((q["tea_pos"] >= 0).sum()) >= 6
    texts = set()
    for t, text, col, words in q["tea_chain"]:
        at = int(q["tea_pos"][t])
        assert q["lp"][t, col].tolist() == pytest.approx(cs.number_chain(lambda j: lp[at + j], ids, text, words, 3), abs=1e-4)
        texts.add(text)
    assert {b"123", b"45", b"678", b"9", b""} <= texts


def test_more_prompts_have_their_own_files(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "OUT_DIR", tmp_path)
    first = cv.rollout_path("7b_1.7b", "student", 42, 2048)
    cv.use_prompts(cv.argparse.Namespace(n_prompts=1024))
    try:
        assert cv.rollout_path("7b_1.7b", "student", 42, 2048).name == "cache_rollouts_student_s42_m2048_n1024.pt" != first.name
    finally:
        cv.use_prompts(cv.argparse.Namespace())
    assert cv.rollout_path("7b_1.7b", "student", 42, 2048) == first and cv.N_PROMPTS == 256


def test_what_follows_the_boxed_answer_is_cut():
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B")
    except OSError:
        pytest.skip("tokenizer not available")

    def seq(text):
        g = tok(text, add_special_tokens=False)["input_ids"]
        return {"ids": torch.tensor([1, 2] + g), "p_len": 2, "g_len": len(g), "lp_m2": torch.zeros(len(g), 4), "prompt_idx": 0}

    long = "So $x = \\boxed{\\frac{1}{2}}$."
    seqs = [seq(long + " and then another problem" * 40), seq(long + " Done."), seq("no box here " * 50), seq("open \\boxed{1" + " and on" * 50)]
    out, info = cv.cut_after_box(seqs, tok)
    text = tok.decode(out[0]["ids"][2:])
    assert text.startswith(long[:-2]) and out[0]["g_len"] == len(out[0]["lp_m2"]) == len(out[0]["ids"]) - 2
    left = text[text.index("}}") + 2:]
    assert cv.AFTER_BOX - 2 <= len(tok(left, add_special_tokens=False)["input_ids"]) <= cv.AFTER_BOX + 2
    assert all(a["g_len"] == b["g_len"] for a, b in zip(seqs[1:], out[1:])) and info["cut_after_box"] == 1


def test_places_without_a_teacher_teach_nothing():
    """Training with such places must equal training with any other targets there."""
    got = []
    for noise in (0.0, 2.0):
        m, seqs = tiny(0), data()
        ads = attach_rank_adapters(m, rank=1)
        for q in seqs:
            q["no_target"] = torch.arange(len(q["lp_m2"])) % 3 == 0
            q["lp_m1_rl"] = q["lp_m1_rl"] + noise * q["no_target"][:, None] * torch.linspace(-1, 1, q["lp_m2"].shape[1])
        targets = [torch.softmax(q["lp_m2"] + q["lp_m1_rl"], -1) for q in seqs]
        fit_rank_adapter_kl(m, ads, seqs, targets, shared_vocab=m.config.vocab_size, epochs=2, batch_size=4, lr=1e-2, device="cpu")
        got.append(torch.cat([a.lora_B.detach().flatten() for a in ads.values()]))
    assert got[0].norm() > 0 and torch.allclose(*got, atol=1e-7)


def test_unknown_tokens_keep_their_share_at_any_scale():
    seqs = data()
    for q in seqs:
        q["mapped"] = torch.ones_like(q["lp_m2"], dtype=torch.bool)
        q["mapped"][:, 1] = False
        q["lp_m1_rl"][:, 1] = q["lp_m1_base"][:, 1] = 0.0
    for scale, cap in ((1.5, 0.0), (1.5, 0.2)):
        for q in cs.fill_unmapped(cv.reshape_shift(seqs, scale, cap, 3.0)[0], 3.0):
            p, t = (torch.softmax(x, -1)[:, 1] for x in (q["lp_m2"], q["lp_m2"] + (q["lp_m1_rl"] - q["lp_m1_base"]).clamp(-3, 3)))
            assert torch.allclose(p, t, atol=1e-5)


def test_cross_union_equals_the_ordinary_union_with_one_tokenizer(tmp_path, monkeypatch):
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B")
    except OSError:
        pytest.skip("tokenizer not available")
    for k, role in enumerate(("student", "rl", "base")):
        m = tiny(k, 151936)
        for p in m.parameters():
            p.data.mul_(8)
        m.save_pretrained(tmp_path / role)
        tok.save_pretrained(tmp_path / role)
    monkeypatch.setattr(cv, "repo_of", lambda pair, role: str(tmp_path / role))
    monkeypatch.setattr(cv, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(cv, "calibration_problems", lambda seed, code=False: [{"id": "0", "problem": "What is 12 + 1?"}])
    p = tok(cv.audit.build_prompt("What is 12 + 1?", "simplerl"))["input_ids"]
    g = tok("We add 12 and 1, so $x = 13$. The answer is \\boxed{13}.", add_special_tokens=False)["input_ids"] + [151645]
    got = {}
    for pair, prompts in (("plain", None), ("cross", ("simplerl", "simplerl"))):
        monkeypatch.setitem(cv.PAIRS, pair, {} if prompts is None else {"prompts": prompts})
        r = cv.rollout_path(pair, "student", 42, 64)
        r.parent.mkdir(parents=True)
        torch.save({"seqs": [{"ids": torch.tensor(p + g), "p_len": len(p), "g_len": len(g), "prompt_idx": 0}]}, r)
        args = cv.argparse.Namespace(pair=pair, seeds=[42], cap=64, top_k=32, cache_batch=1, support="union", teacher_dtype="float32")
        got[pair] = cv.cached_shift(args)[42][0]
    a, b = got["plain"], got["cross"]
    assert a["top_idx"].shape == b["top_idx"].shape
    b = cs.fill_unmapped([b], 3.0)[0]
    stops, n = {151643, 151645}, 0
    for t in range(len(g)):
        x = {int(i): (float(l), float(r - s)) for i, l, r, s in zip(a["top_idx"][t], a["lp_m2"][t], a["lp_m1_rl"][t], a["lp_m1_base"][t]) if l > -1e3}
        y = {int(i): (float(l), float(r - s)) for i, l, r, s, k in zip(b["top_idx"][t], b["lp_m2"][t], b["lp_m1_rl"][t], b["lp_m1_base"][t], b["mapped"][t]) if l > -1e3 and k}
        same = (set(x) & set(y)) - stops
        n += len(same)
        assert len(same) >= 0.6 * len(set(x) - stops)
        for i in same:
            assert x[i] == pytest.approx(y[i], abs=0.2)
    assert n > 200
    assert abs(float(torch.cat(cv.union_targets([b], 3.0)).sum(-1).mean()) - 1) < 1e-5


def test_rast_with_the_compilers_limits_is_the_training_target():
    from src.compiler.targets import build_target_probs
    from src.eval_harness.rast import rast_logits

    torch.manual_seed(3)
    st, rl, ba = (4 * torch.randn(9, 100) for _ in range(3))
    got = torch.softmax(rast_logits(st, rl, ba, lam=1.0, shared_vocab=90, clip=3.0, top=32), -1)
    lp = [torch.log_softmax(x[:, :90], -1) for x in (st, rl, ba)]
    top = lp[0].topk(32, dim=-1).indices
    q = {"lp_m2": lp[0].gather(-1, top), "lp_m1_rl": lp[1].gather(-1, top), "lp_m1_base": lp[2].gather(-1, top),
         "top_idx": top, "g_len": 9, "ent_m2": torch.zeros(9)}
    want = build_target_probs([q], shift_mode="raw_rl", mask_mode="alltok", clip_val=3.0, seed=0)[0][0]
    assert torch.allclose(got.gather(-1, top), want.float(), atol=1e-5) and abs(float(got.sum()) - 9) < 1e-4
    plain = rast_logits(st, rl, ba, lam=1.0, shared_vocab=90)
    assert torch.equal(plain, rast_logits(st, rl, ba, lam=1.0, shared_vocab=90, clip=0.0, top=0)) and torch.isfinite(plain).all()
