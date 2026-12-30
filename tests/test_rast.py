import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.eval_harness.rast import generate_rast, rast_logits, sample_token  # noqa: E402

V = 64


def tiny(seed, vocab=V):
    torch.manual_seed(seed)
    cfg = transformers.Qwen2Config(vocab_size=vocab, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                                   initializer_range=0.6, tie_word_embeddings=False)
    return transformers.Qwen2ForCausalLM(cfg).eval().double()


@pytest.fixture(scope="module")
def models():
    return tiny(1), tiny(2), tiny(3)


PROMPTS = [[5, 6, 7], [9, 8, 7, 6, 5, 4, 3], [11], [20, 21, 22, 23, 24]]
KW = dict(shared_vocab=V, stop_ids=[1, 2, 3, 4], max_new_tokens=24, temperature=0.0)


@torch.no_grad()
def brute_force(s, rl, base, prompt, lam, n=V, steps=24, stops=(1, 2, 3, 4)):
    """No cache, no batching, no padding: the raw formula from the paper."""
    seq, out = list(prompt), []
    for _ in range(steps):
        x = torch.tensor([seq])
        a, b, c = (m(x).logits[0, -1] for m in (s, rl, base))
        a = a.clone()
        a[:n] += lam * (b[:n] - c[:n])
        t = int(a.argmax())
        if t in stops:
            return out, "stop"
        seq.append(t)
        out.append(t)
    return out, "length"


def test_strength_zero_is_exactly_the_student(models):
    s, rl, base = models
    got = generate_rast(s, rl, base, PROMPTS, lam=0.0, **KW)
    assert got == generate_rast(s, None, None, PROMPTS, lam=0.0, **KW)
    assert got == [brute_force(s, rl, base, p, 0.0) for p in PROMPTS]
    x = torch.randn(3, V)
    assert torch.equal(rast_logits(x, x + 1, x * 2, lam=0.0, shared_vocab=V), x)


@pytest.mark.parametrize("lam", [0.5, 1.0])
def test_batched_cached_decoding_matches_the_paper_formula(models, lam):
    s, rl, base = models
    got = generate_rast(s, rl, base, PROMPTS, lam=lam, **KW)
    assert got == [brute_force(s, rl, base, p, lam) for p in PROMPTS]
    assert got != generate_rast(s, rl, base, PROMPTS, lam=0.0, **KW)  # the shift really does something
    assert {f for _, f in got} == {"stop", "length"} or len({len(o) for o, _ in got}) > 1  # rows end at different times


def test_same_teachers_give_no_shift_and_student_equal_base_gives_teacher(models):
    s, rl, base = models
    assert generate_rast(s, rl, rl, PROMPTS, lam=1.0, **KW) == generate_rast(s, None, None, PROMPTS, lam=0.0, **KW)
    assert generate_rast(base, rl, base, PROMPTS, lam=1.0, **KW) == generate_rast(rl, None, None, PROMPTS, lam=0.0, **KW)


def test_student_only_tokens_get_no_shift():
    s, a, b = torch.zeros(1, 6), torch.randn(1, 6), torch.randn(1, 6)
    out = rast_logits(s, a, b, lam=1.0, shared_vocab=4)
    assert torch.equal(out[:, 4:], s[:, 4:]) and not torch.equal(out[:, :4], s[:, :4])


def test_sampling_top_p_and_seed():
    lg = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]])).repeat(20000, 1)
    g = torch.Generator().manual_seed(0)
    f = torch.bincount(sample_token(lg, temperature=1.0, top_p=0.75, generator=g), minlength=4) / 20000
    assert torch.allclose(f, torch.tensor([0.625, 0.375, 0.0, 0.0]), atol=0.02)
    f = torch.bincount(sample_token(lg, temperature=0.5, top_p=1.0, generator=g), minlength=4) / 20000
    assert torch.allclose(f, torch.tensor([0.25, 0.09, 0.0225, 0.0025]) / 0.365, atol=0.02)
