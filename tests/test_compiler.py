"""CPU unit tests for the offline Rank-k compiler & Gate A 2x2 factorial (Step 3)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compiler.offline_compiler import (
    _build_response_gather_indices,
    _forward_selected_logits,
    _forward_selected_topk_logits,
    cache_m2_topk_batched,
    fit_rank_adapter_kl,
)
from src.compiler.rank_adapter import RankKLinear, attach_rank_adapters, save_rank_adapters
from src.compiler.targets import (
    FACTORIAL_ARMS,
    build_target_probs,
    build_token_mask,
    compute_delta_af,
    compute_shift_diagnostics,
)
from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.model_loader import AdapterSpec, merge_rank_adapters_into_model


class TinyLM(nn.Module):
    """Minimal causal LM with q_proj and down_proj for fast CPU end-to-end compiler tests."""

    def __init__(self, vocab_size: int = 32, d_model: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.down_proj = nn.Linear(d_model, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        h = self.emb(input_ids)
        h = h + F.silu(self.q_proj(h))
        h = h + self.down_proj(h)
        logits = self.lm_head(h)

        class Out:
            pass

        out = Out()
        out.logits = logits
        return out


def test_compute_delta_af_cases():
    # Case 0: partial same-sign absorption (d_rl=+1.0, d_gen=+0.6 -> d_af=+0.4)
    # Case 1: full same-sign absorption (d_rl=+1.0, d_gen=+1.5 -> d_af=0.0)
    # Case 2: opposite sign / orthogonal (d_rl=+1.0, d_gen=-0.8 -> d_af=+1.0)
    # Case 3: negative partial absorption (d_rl=-1.0, d_gen=-0.3 -> d_af=-0.7)
    # Case 4: clamping (d_rl=+5.0 -> clamped to +3.0, d_gen=0.0 -> d_af=+3.0)
    lp_m1_base = torch.zeros((1, 5))
    lp_m1_rl = torch.tensor([[1.0, 1.0, 1.0, -1.0, 5.0]])
    lp_m2 = torch.tensor([[0.6, 1.5, -0.8, -0.3, 0.0]])

    d_rl, d_gen, d_af = compute_delta_af(lp_m2, lp_m1_base, lp_m1_rl, clip_val=3.0)
    expected_af = torch.tensor([[0.4, 0.0, 1.0, -0.7, 3.0]])
    assert torch.allclose(d_af, expected_af, atol=1e-6)
    assert math.isclose(float(d_rl[0, 4].item()), 3.0, abs_tol=1e-6)


def test_factorial_masks_equal_budget_and_double_dissociation():
    torch.manual_seed(0)
    ent = torch.rand(100)

    m_all, _ = build_token_mask(ent, mask_mode="alltok", fork_frac=0.20)
    m_fork, tau = build_token_mask(ent, mask_mode="fork", fork_frac=0.20)
    m_rand, _ = build_token_mask(ent, mask_mode="random", fork_frac=0.20, seed=42)
    m_rout, _ = build_token_mask(ent, mask_mode="routine", fork_frac=0.20)

    assert int(m_all.sum().item()) == 100
    assert int(m_fork.sum().item()) == 20
    # Equal-budget negative control must match fork token count identically
    assert int(m_rand.sum().item()) == int(m_fork.sum().item())
    # Double-dissociation: routine is the exact complement of fork
    assert torch.equal(m_fork ^ m_rout, torch.ones(100, dtype=torch.bool))
    assert int((m_fork & m_rout).sum().item()) == 0
    # Every fork token has entropy >= every routine token
    assert float(ent[m_fork].min().item()) >= float(ent[m_rout].max().item())
    assert math.isclose(float(ent[m_fork].min().item()), tau, abs_tol=1e-6)


def test_zero_routine_kl_at_initialization_and_diagnostics():
    torch.manual_seed(1)
    T, K = 40, 8
    seqs = [
        {
            "ent_m2": torch.linspace(0.1, 2.0, T),
            "lp_m2": F.log_softmax(torch.randn(T, K), dim=-1),
            "lp_m1_base": F.log_softmax(torch.randn(T, K), dim=-1),
            "lp_m1_rl": F.log_softmax(torch.randn(T, K), dim=-1),
        }
    ]
    targets, stats = build_target_probs(seqs, shift_mode="af", mask_mode="fork", fork_frac=0.20)
    assert stats["active_tokens"] == 8
    assert stats["total_tokens"] == 40

    # Theorem 1 Part 2: on routine 80% tokens (first 32 tokens here), p_tgt == p_m2 identically
    p_m2 = F.softmax(seqs[0]["lp_m2"], dim=-1)
    assert torch.allclose(targets[0][:32], p_m2[:32], atol=1e-6)
    # On fork tokens (top 20%), target differs from p_m2
    assert not torch.allclose(targets[0][32:], p_m2[32:], atol=1e-4)

    diag = compute_shift_diagnostics(seqs)
    assert diag["total_tokens"] == 40
    assert diag["median_abs_delta_rl_forks"] >= 0.0
    assert 0.0 <= diag["raw_absorbed_frac_forks"] <= 1.0


def test_end_to_end_cpu_cache_fit_save_and_merge_equivalence(tmp_path: Path):
    torch.manual_seed(42)
    vocab, top_k = 32, 8
    model = TinyLM(vocab_size=vocab, d_model=16)

    # Synthetic prefixes
    seqs = [
        {"ids": torch.randint(0, vocab, (14,)), "p_len": 4, "g_len": 10}
        for _ in range(8)
    ]
    cache_m2_topk_batched(model, seqs, shared_vocab=vocab, top_k=top_k, pad_token_id=0, batch_size=4, device="cpu")
    for s in seqs:
        assert s["ent_m2"].shape == (10,)
        assert s["top_idx"].shape == (10, top_k)
        s["lp_m1_base"] = s["lp_m2"] - 0.1 * torch.randn_like(s["lp_m2"])
        s["lp_m1_rl"] = s["lp_m1_base"] + 0.8 * torch.randn_like(s["lp_m2"])

    # Clone clean base model for post-merge equivalence check
    base_clone = TinyLM(vocab_size=vocab, d_model=16)
    base_clone.load_state_dict(model.state_dict())

    for p in model.parameters():
        p.requires_grad = False
    adapters = attach_rank_adapters(model, rank=2)
    assert set(adapters.keys()) == {"q_proj", "down_proj"}

    targets, _ = build_target_probs(seqs, shift_mode="af", mask_mode="fork", fork_frac=0.25)
    ad_path = tmp_path / "toy_r2.pt"
    tracker = ComputeTracker(run_id="toy_fit", scale="tiny", method="fork25_af")

    info = fit_rank_adapter_kl(
        model,
        adapters,
        seqs,
        targets,
        shared_vocab=vocab,
        epochs=12,
        batch_size=4,
        micro_batch_size=2,
        lr=2e-2,
        device="cpu",
        save_path=ad_path,
        tracker=tracker,
    )
    assert info["last_kl"] < info["first_kl"]
    assert ad_path.exists() and info["adapter_bytes"] > 0
    assert tracker.summary()["adapter_fit_sec"] >= 0.0

    # Merging saved adapter into clean base_clone must match wrapped model logits identically
    merge_rank_adapters_into_model(base_clone, [AdapterSpec(path=str(ad_path), scale=1.0)])
    model.eval()
    base_clone.eval()
    test_ids = torch.randint(0, vocab, (2, 12))
    with torch.no_grad():
        lg_wrapped = model(test_ids).logits
        lg_merged = base_clone(test_ids).logits
    assert torch.allclose(lg_wrapped, lg_merged, atol=1e-5)


def test_all_six_factorial_arms_defined():
    names = [a.name for a in FACTORIAL_ARMS]
    assert names == [
        "alltok_raw_rl",
        "alltok_af",
        "fork20_raw_rl",
        "fork20_af",
        "random20_af",
        "routine80_af",
    ]


def test_response_only_lm_head_matches_full_forward_and_gradients():
    """Verify backbone + response-only lm_head produces identical logits & gradients to full forward."""
    torch.manual_seed(9)
    vocab, d = 24, 12

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.proj = nn.Linear(d, d, bias=False)

        def forward(self, input_ids, attention_mask=None):
            class BOut:
                pass
            o = BOut()
            o.last_hidden_state = self.proj(self.emb(input_ids))
            return o

    class HFCausalStyleLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids, attention_mask=None):
            class Out:
                pass
            o = Out()
            o.logits = self.lm_head(self.model(input_ids, attention_mask).last_hidden_state)
            return o

    m_fast = HFCausalStyleLM()
    m_full = HFCausalStyleLM()
    m_full.load_state_dict(m_fast.state_dict())

    seqs = [
        {"ids": torch.randint(0, vocab, (10,)), "p_len": 3, "g_len": 7},
        {"ids": torch.randint(0, vocab, (12,)), "p_len": 4, "g_len": 8},
    ]
    inp = torch.zeros((2, 12), dtype=torch.long)
    msk = torch.zeros((2, 12), dtype=torch.long)
    for bi, s in enumerate(seqs):
        L = len(s["ids"])
        inp[bi, :L] = s["ids"]
        msk[bi, :L] = 1

    b_idx, p_idx, _ = _build_response_gather_indices(seqs, [0, 1], "cpu")
    lg_fast = _forward_selected_logits(m_fast, inp, msk, b_idx, p_idx, vocab)
    lg_full = m_full(inp, msk).logits[b_idx, p_idx]

    assert torch.allclose(lg_fast, lg_full, atol=1e-6)
    lg_fast.pow(2).mean().backward()
    lg_full.pow(2).mean().backward()
    for (_, p1), (_, p2) in zip(m_fast.named_parameters(), m_full.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6)

    # Also verify unique-vocab top-K lm_head slicing produces bit-for-bit identical logits & grads!
    m_uniq = HFCausalStyleLM()
    m_ref = HFCausalStyleLM()
    m_ref.load_state_dict(m_uniq.state_dict())
    flat_tidx = torch.randint(0, vocab, (b_idx.numel(), 6))
    lg_u = _forward_selected_topk_logits(m_uniq, inp, msk, b_idx, p_idx, flat_tidx, vocab)
    lg_r = m_ref(inp, msk).logits[b_idx, p_idx].gather(-1, flat_tidx)
    assert torch.allclose(lg_u, lg_r, atol=1e-6)
    lg_u.pow(2).mean().backward()
    lg_r.pow(2).mean().backward()
    for (_, p1), (_, p2) in zip(m_uniq.named_parameters(), m_ref.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6)


