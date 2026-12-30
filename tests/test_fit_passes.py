"""Splitting a step differently, or recomputing some layers, must not change what is learned."""

import random
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]

from src.compiler.fit_passes import PassMemory, micro_batches  # noqa: E402
from src.compiler.offline_baselines import fit_rank1_offline_dpo, fit_rank1_offline_sft  # noqa: E402
from src.compiler.offline_compiler import fit_rank_adapter_kl  # noqa: E402
from src.compiler.rank_adapter import attach_rank_adapters  # noqa: E402

V = 64


def student():
    torch.manual_seed(1)
    cfg = transformers.Qwen3Config(vocab_size=V, hidden_size=32, intermediate_size=48, num_hidden_layers=4, head_dim=8,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                                   initializer_range=0.3, tie_word_embeddings=False)
    m = transformers.Qwen3ForCausalLM(cfg).double()
    for p in m.parameters():
        p.requires_grad = False
    return m, attach_rank_adapters(m, rank=1)


def answers(seed, n=24):
    g, out = random.Random(seed), []
    for _ in range(n):
        p, a = g.randint(3, 8), g.choice([4, 9, 17, 60, 120])
        out.append({"ids": torch.tensor([g.randrange(V) for _ in range(p + a)]), "p_len": p, "g_len": a})
    return out


def fit(kind, tmp_path, **kw):
    m, ads = student()
    common = dict(epochs=2, batch_size=8, seed=3, device="cpu", save_path=tmp_path / "x.pt", lr=1e-2, **kw)
    s = answers(5)
    if kind == "sft":
        res = fit_rank1_offline_sft(m, ads, s, micro_batch_size=4, **common)["epoch_nlls"]
    elif kind == "dpo":
        res = fit_rank1_offline_dpo(m, ads, s, answers(6), micro_batch_size=2, **common)["epoch_losses"]
    else:
        g = torch.Generator().manual_seed(0)
        for q in s:
            q["top_idx"] = torch.stack([torch.randperm(V, generator=g)[:8] for _ in range(q["g_len"])])
        t = [torch.softmax(torch.randn(q["g_len"], 8, generator=g).double(), -1) for q in s]
        r = fit_rank_adapter_kl(m, ads, s, t, shared_vocab=V, micro_batch_size=4, restore_best_epoch=True,
                               reshuffle=kind == "kl_reshuffle", **common)
        res = [r["first_kl"], r["last_kl"]]
    assert not any(getattr(x, "gradient_checkpointing", False) for x in m.modules())
    return res, {k: v for k, v in torch.load(tmp_path / "x.pt", weights_only=True).items()}


@pytest.mark.parametrize("kind", ["kl", "kl_reshuffle", "sft", "dpo"])
def test_same_adapter_however_the_step_is_split(tmp_path, kind):
    want, wa = fit(kind, tmp_path)
    for kw in (dict(pass_tokens=130), dict(pass_tokens=300, free_tokens=100), dict(pass_tokens=1000, free_tokens=1)):
        got, ga = fit(kind, tmp_path, **kw)
        assert got == pytest.approx(want, rel=1e-3), kw
        for k in wa:
            for f in ("lora_A", "lora_B"):
                assert torch.allclose(ga[k][f], wa[k][f], atol=2e-4, rtol=1e-3), (kw, k, f)


def test_groups_cover_everything_with_little_padding():
    g = random.Random(0)
    for _ in range(50):
        n = [g.randint(20, 2200) for _ in range(16)]
        groups = micro_batches(n, 2200)
        assert sorted(i for x in groups for i in x) == list(range(16))
        assert all(len(x) * max(n[i] for i in x) <= 2200 or len(x) == 1 for x in groups)
        assert sum(len(x) * max(n[i] for i in x) for x in groups) < 1.25 * sum(n)
    assert micro_batches([5], 1) == [[0]] and micro_batches([], 10) == []


def test_only_the_layers_that_do_not_fit_are_recomputed():
    m, _ = student()
    mem = PassMemory(m, 100)
    assert [mem.set(t) for t in (50, 100, 134, 200, 10**6)] == [0, 0, 2, 2, 4]
    assert PassMemory(m, None).set(10**9) == 0
