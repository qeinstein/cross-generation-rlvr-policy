"""Matching positions, tokens and stops between two tokenizers. Uses the real Qwen and Llama 3 tokenizers."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "scripts")]

import compile_v2 as cv  # noqa: E402
from src.compiler import cross_shift as cs  # noqa: E402

REPOS = {"qwen": "Qwen/Qwen2.5-7B", "llama": "NousResearch/Meta-Llama-3.1-8B"}
TEXT = "So $x = 1234 + 56$, naïve 中文 🙂.\n\nThe answer is \\boxed{1290}."


@pytest.fixture(scope="module")
def toks():
    try:
        return {k: transformers.AutoTokenizer.from_pretrained(r) for k, r in REPOS.items()}
    except OSError:
        pytest.skip("tokenizers not available")


def test_token_bytes_are_exact(toks):
    for t in toks.values():
        b = cs.token_bytes(t)
        assert b"".join(b[i] for i in t(TEXT, add_special_tokens=False)["input_ids"]) == TEXT.encode()


@pytest.mark.parametrize("stu, tea", [("llama", "qwen"), ("qwen", "llama")])
def test_every_matched_position_has_the_same_text_before_it(toks, stu, tea):
    s, t = toks[stu], toks[tea]
    sb, tb = cs.token_bytes(s), cs.token_bytes(t)
    ids = s(TEXT, add_special_tokens=False)["input_ids"] + cs.stop_ids(s)[:1]
    tea_ids, where = cs.align(ids, sb, tb, t)
    assert len(where) == len(ids) and b"".join(tb[i] for i in tea_ids) == TEXT.encode()
    for k, w in enumerate(where):
        if w >= 0:
            assert b"".join(sb[i] for i in ids[:k]) == b"".join(tb[i] for i in tea_ids[:w])
    assert where[0] == 0 and where[-1] == len(tea_ids)  # the first token and the decision to stop are both scored
    assert sum(w < 0 for w in where) <= 6


def test_text_after_a_special_token_or_half_a_character_is_not_matched(toks):
    s, t = toks["llama"], toks["qwen"]
    sb, tb = cs.token_bytes(s), cs.token_bytes(t)
    ids = s("one two", add_special_tokens=False)["input_ids"] + [128001] + s(" three", add_special_tokens=False)["input_ids"]
    tea, where = cs.align(ids, sb, tb, t)
    assert t.decode(tea) == "one two" and where[2] == 2 and where[3:] == [-1]
    half = next(i for i, b in enumerate(sb) if b and b[0] >= 0xC2 and len(b) == 1)
    tea, where = cs.align(ids[:2] + [half], sb, tb, t)
    assert t.decode(tea) == "one two" and where == [0, 1, 2]


def test_a_stray_byte_does_not_end_the_matching(toks):
    for a, b in (("qwen", "llama"), ("llama", "qwen")):
        s, t = toks[a], toks[b]
        sb, tb = cs.token_bytes(s), cs.token_bytes(t)
        stray = [sb.index(bytes([x])) for x in (0xBE, 0xE4)]
        ids = s("so x is", add_special_tokens=False)["input_ids"] + stray + s(" four, 中文 and so on.", add_special_tokens=False)["input_ids"] + [s.eos_token_id]
        tea, where = cs.align(ids, sb, tb, t)
        assert b"".join(tb[i] for i in tea) == b"".join(sb[i] for i in ids[:-1])
        assert where[-1] == len(tea) and sum(w < 0 for w in where) <= 3
        for k, w in enumerate(where):
            assert w < 0 or b"".join(sb[i] for i in ids[:k]) == b"".join(tb[i] for i in tea[:w])


def test_a_rewritten_answer_ends_as_the_base_model_ends_its_own(toks):
    assert cs.own_stop(toks["qwen"]) == 151643 and cs.own_stop(toks["llama"]) == 128001


def test_candidate_map(toks):
    m = cs.candidate_map(toks["llama"], toks["qwen"])
    ll, qw = toks["llama"], toks["qwen"]

    def one(t, s):
        i = t(s, add_special_tokens=False)["input_ids"]
        assert len(i) == 1
        return i[0]

    assert m[one(ll, " the")] == one(qw, " the")
    assert m[one(ll, "123")] == one(qw, "1")
    assert m[128001] == cs.STOP and m[128009] == cs.STOP and m[128000] == cs.UNMAPPED
    assert (m == cs.UNMAPPED).float().mean() < 0.02
    back = cs.candidate_map(qw, ll)
    assert back[one(qw, "7")] == cs.DIGIT - 7 and back[one(qw, " the")] == one(ll, " the")


def test_a_digit_counts_every_number_token_that_starts_with_it(toks):
    ll, qw = toks["llama"], toks["qwen"]
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=128256, hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, bos_token_id=1, eos_token_id=2))
    p, g = qw("Q: ")["input_ids"], qw("so 123 is", add_special_tokens=False)["input_ids"] + [151643]
    top = torch.tensor([[qw(d, add_special_tokens=False)["input_ids"][0] for d in ("1", "2", " is")] + [151643]] * len(g))
    q = {"ids": torch.tensor(p + g), "p_len": len(p), "top_idx": top, "lp_m2": torch.zeros(len(g), 4)}
    cs.prepare([q], qw, ll, ["Question: "])
    cs.score_teacher(model, [q], "lp", ll, batch_size=1, device="cpu")
    at = 2  # before "123"; Llama reads it as one token, so "2" and "3" have no matching position
    assert q["tea_pos"][at] >= 0 and q["tea_pos"][at + 1] == q["tea_pos"][at + 2] == -1
    with torch.inference_mode():
        pr = model(q["tea_ids"][None]).logits[0, q["tea_pos"][at]].float().softmax(-1)
    ones = [i for i, b in enumerate(cs.token_bytes(ll)) if b and b.isdigit() and b[:1] == b"1"]
    assert len(ones) == 111
    want = torch.stack([pr[ones].sum(), pr[m_of(ll, " is")], pr[[128001, 128009]].sum()]).log()
    assert torch.allclose(q["lp"][at][[0, 2, 3]], want, atol=1e-4)


def test_digits_inside_a_number_the_teacher_reads_as_one_token(toks):
    """Every number probability must follow from the teacher's own next-token probabilities at the number's start."""
    ll, qw = toks["llama"], toks["qwen"]
    torch.manual_seed(1)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=128256, hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, bos_token_id=1, eos_token_id=2))
    text = "so 12 is 4567"
    p, g = qw("Q: ")["input_ids"], qw(text, add_special_tokens=False)["input_ids"] + [151643]
    word = {s: m_of(qw, s) for s in (*"0123456789", " is")}
    top = torch.tensor([[*word.values(), 151643]] * len(g))
    q = {"ids": torch.tensor(p + g), "p_len": len(p), "top_idx": top, "lp_m2": torch.zeros(len(g), 12)}
    info = cs.prepare([q], qw, ll, ["Question: "])
    assert info["positions_without_a_shift"] == 0
    cs.score_teacher(model, [q], "lp", ll, batch_size=1, device="cpu")
    with torch.inference_mode():
        pr = model(q["tea_ids"][None]).logits[0].float().softmax(-1)
    b = cs.token_bytes(ll)

    def starts(row, s):
        return pr[row, [i for i, x in enumerate(b) if x and x.isdigit() and x.startswith(s)]].sum()

    said, before = [qw.decode([i]) for i in g], ""
    seen = set()
    for k, s in enumerate(said):
        tail = before[len(before.rstrip("0123456789")):]
        tail = tail[len(tail) // 3 * 3:]  # Llama packs digits in threes from the left
        if tail:
            row = q["tea_num"][k][0]
            start = before[:len(before) - len(tail)]
            assert ll.decode(q["tea_ids"][:row + 1]).endswith("Question: " + start)
            for d in range(10):
                want = starts(row, (tail + str(d)).encode()) / starts(row, tail.encode())
                assert abs(q["lp"][k][d].exp() - want) < 1e-4
            exact = pr[row, b.index(tail.encode())] / starts(row, tail.encode())
            assert abs(q["lp"][k][:10].exp().sum() + exact - 1) < 1e-4  # ten digits or the end: nothing else can follow
            here = 1.0 if q["tea_pos"][k] < 0 else pr[q["tea_pos"][k], m_of(ll, " is")]
            assert torch.allclose(q["lp"][k][10].exp(), exact * here, rtol=1e-3, atol=1e-9)
            seen.add((tail, bool(q["tea_pos"][k] >= 0)))
        else:
            assert q["tea_num"][k] is None
        before += s if k < len(said) - 1 else ""
    assert seen == {("1", False), ("12", True), ("4", False), ("45", False), ("7", True)}


def m_of(tok, s):
    return tok(s, add_special_tokens=False)["input_ids"][0]


def test_same_tokenizer_gives_the_ordinary_shift(toks, tmp_path, monkeypatch):
    """With one tokenizer and one prompt, the cross path must reproduce the ordinary cache."""
    T, tok = transformers, toks["qwen"]
    for k, role in enumerate(("student", "rl", "base")):
        torch.manual_seed(k)
        m = T.Qwen2ForCausalLM(T.Qwen2Config(vocab_size=151936, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                             num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=512))
        for p in m.parameters():
            p.data.mul_(8)
        m.save_pretrained(tmp_path / role)
        tok.save_pretrained(tmp_path / role)
    monkeypatch.setattr(cv, "repo_of", lambda pair, role: str(tmp_path / role))
    monkeypatch.setattr(cv, "OUT_DIR", tmp_path / "out")
    problems = [{"id": str(i), "problem": f"Problem {i}: what is {i} + 1?"} for i in range(5)]
    monkeypatch.setattr(cv, "calibration_problems", lambda seed, code=False: problems)
    seqs = []
    for k, p in enumerate(problems):
        ids = tok(cv.audit.build_prompt(p["problem"], "simplerl"))["input_ids"]
        gen = tok(TEXT * (k + 1), add_special_tokens=False)["input_ids"] + [151645]
        seqs.append({"ids": torch.tensor(ids + gen), "p_len": len(ids), "g_len": len(gen), "prompt_idx": k})
    got = {}
    for pair, prompts in (("plain", None), ("cross", ("simplerl", "simplerl"))):
        monkeypatch.setitem(cv.PAIRS, pair, {} if prompts is None else {"prompts": prompts})
        r = cv.rollout_path(pair, "student", 42, 64)
        r.parent.mkdir(parents=True)
        torch.save({"seqs": [dict(q) for q in seqs]}, r)
        got[pair] = cv.cached_shift(cv.argparse.Namespace(pair=pair, seeds=[42], cap=64, top_k=16, cache_batch=2))[42]
    n = 0
    for a, b in zip(got["plain"], cs.fill_unmapped(got["cross"], 3.0)):
        # The two paths may pick other candidates where the student's log-probs tie; compare the ones that agree.
        same = (a["top_idx"] == b["top_idx"]) & b["mapped"] & ~torch.isin(a["top_idx"].long(), torch.tensor([151643, 151645]))
        assert (b["tea_pos"] >= 0).all() and same.float().mean() > 0.9
        da, db = a["lp_m1_rl"] - a["lp_m1_base"], b["lp_m1_rl"] - b["lp_m1_base"]
        assert torch.allclose(da[same], db[same], atol=0.2)
        n += int(same.sum())
    assert n > 1000


def test_unmapped_candidates_keep_their_probability():
    torch.manual_seed(0)
    lp = torch.log_softmax(torch.randn(50, 8), -1)
    q = {"lp_m2": lp, "lp_m1_rl": 3 * torch.randn(50, 8), "lp_m1_base": torch.zeros(50, 8), "mapped": torch.rand(50, 8) < 0.7}
    q["mapped"][0] = False
    f = cs.fill_unmapped([q], 3.0)[0]
    tgt = torch.softmax(lp + (f["lp_m1_rl"] - f["lp_m1_base"]).clamp(-3, 3), -1)
    assert torch.allclose((tgt * ~q["mapped"]).sum(-1), (lp.exp() * ~q["mapped"]).sum(-1), atol=1e-5)
    assert torch.allclose(tgt[0], lp[0].exp(), atol=1e-6) and not torch.allclose(tgt, lp.exp(), atol=0.05)


def test_stop_ids_match_every_vocabulary():
    a = cv.audit
    for name in ("student_1.7b", "qwen3_8b", "qwen35_9b", "olmo_7b", "rl_olmo_7b"):
        try:
            v = transformers.AutoTokenizer.from_pretrained(a.MODELS[name]).get_vocab()
        except OSError:
            pytest.skip("tokenizers not available")
        assert a.stop_rules("simplerl", name)["stop_token_ids"] == [v["<|im_end|>"], v["<|endoftext|>"]], name


def test_every_cross_pair_has_byte_level_tokenizers():
    for pair in (p for p in cv.PAIRS if cv.is_cross(p)):
        m = cs.candidate_map(cv.tokenizer(pair, "student"), cv.tokenizer(pair, "rl"))
        assert (m == cs.UNMAPPED).float().mean() < 0.35, pair
