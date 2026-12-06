"""CPU unit tests for online GRPO, RELEX, Direct-OPD, and S2D-OPD modules (Steps 9-10, 15)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.online.losses import (
    compute_direct_opd_loss,
    compute_grpo_advantages,
    compute_grpo_loss,
    compute_s2d_opd_loss,
)
from src.online.relex import extrapolate_relex_state_dicts


def test_relex_exact_linear_trajectory_extrapolation():
    torch.manual_seed(0)
    w0 = {"w": torch.randn(8, 6), "bias": torch.randn(8)}
    v_w = torch.randn(8, 6) * 0.01
    v_b = torch.randn(8) * 0.01

    w15 = {"w": w0["w"] + 15.0 * v_w, "bias": w0["bias"] + 15.0 * v_b}
    w20 = {"w": w0["w"] + 20.0 * v_w, "bias": w0["bias"] + 20.0 * v_b}
    expected80 = {"w": w0["w"] + 80.0 * v_w, "bias": w0["bias"] + 80.0 * v_b}

    out_sd, stats = extrapolate_relex_state_dicts(w0, [(15, w15), (20, w20)], target_step=80, out_dtype=torch.float32)
    assert torch.allclose(out_sd["w"], expected80["w"], atol=1e-4)
    assert torch.allclose(out_sd["bias"], expected80["bias"], atol=1e-4)
    assert math.isclose(stats["mean_rank1_explained_var"], 1.0, abs_tol=1e-5)


def test_grpo_zero_signal_and_zero_ref_kl_at_init():
    # Group 0: all zeros (cold-start-hard -> exact zero advantage!)
    # Group 1: all ones -> exact zero advantage!
    # Group 2: mixed -> nonzero advantages summing to 0
    rewards = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 0.0]])
    for dr in (True, False):
        adv = compute_grpo_advantages(rewards, dr_grpo=dr)
        assert torch.all(adv[0] == 0.0)
        assert torch.all(adv[1] == 0.0)
        assert math.isclose(float(adv[2].sum().item()), 0.0, abs_tol=1e-6)
        assert float(adv[2, 0].item()) > 0.0 and float(adv[2, 1].item()) < 0.0

    # When lp_cur == lp_ref (pi_compiled anchor at step 0), KL penalty is identically 0
    lp = torch.tensor([[-1.2, -0.5, -2.0]], requires_grad=True)
    loss, m = compute_grpo_loss(lp, lp.detach(), lp.detach(), torch.tensor([0.5]), torch.ones(1, 3), kl_coef=0.1)
    assert math.isclose(m["kl_mean"], 0.0, abs_tol=1e-6)
    loss.backward()
    assert lp.grad is not None


def test_direct_opd_and_s2d_opd_optimization():
    torch.manual_seed(5)
    T, K = 50, 16
    lp_m2 = F.log_softmax(torch.randn(T, K), dim=-1)
    lp_m1b = F.log_softmax(torch.randn(T, K), dim=-1)
    lp_m1r = F.log_softmax(torch.randn(T, K), dim=-1)
    rmask = torch.ones(T)

    # Direct-OPD strictly decreases KL toward target
    lg = lp_m2.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([lg], lr=0.2)
    l0 = None
    for _ in range(20):
        opt.zero_grad()
        loss, _ = compute_direct_opd_loss(lg, lp_m2, lp_m1b, lp_m1r, rmask, kl_direction="reverse")
        if l0 is None:
            l0 = float(loss.item())
        loss.backward()
        opt.step()
    assert float(loss.item()) < l0 * 0.2

    # S2D-OPD selects exact keep_frac=0.20 highest-divergence tokens
    lg2 = lp_m2.clone().detach().requires_grad_(True)
    s2d_loss, stats = compute_s2d_opd_loss(lg2, lp_m2, lp_m1b, lp_m1r, rmask, keep_frac=0.20)
    assert math.isclose(stats["active_frac"], 0.20, abs_tol=1e-5)
    assert float(s2d_loss.item()) > 0.0
    s2d_loss.backward()
    # Exactly 10 of 50 tokens (20%) received non-zero gradients!
    nonzero_rows = int((lg2.grad.abs().sum(dim=-1) > 0).sum().item())
    assert nonzero_rows == 10


def test_batched_online_scorers_and_unwrap_equivalence():
    import torch.nn as nn
    from scripts.run_online_baselines import score_chosen_logprobs_batched, score_topk_logprobs_batched
    from src.compiler.rank_adapter import attach_rank_adapters, merge_and_unwrap_rank_adapters

    torch.manual_seed(12)
    vocab, d = 24, 12

    class MiniLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.q_proj = nn.Linear(d, d, bias=False)
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids, attention_mask=None):
            class Out:
                pass
            o = Out()
            o.logits = self.lm_head(self.q_proj(self.emb(input_ids)))
            return o

    m = MiniLM()
    rollouts = [
        {"ids": torch.randint(0, vocab, (10,)), "p_len": 3, "g_len": 7},
        {"ids": torch.randint(0, vocab, (14,)), "p_len": 5, "g_len": 9},
    ]
    lps = score_chosen_logprobs_batched(m, rollouts, shared_vocab=vocab, pad_token_id=0, batch_size=2, device="cpu")
    # Cross-check against manual single-sequence log_softmax
    for i, r in enumerate(rollouts):
        with torch.no_grad():
            lg = m(r["ids"].unsqueeze(0)).logits[0, r["p_len"] - 1 : r["p_len"] + r["g_len"] - 1]
            tgt = r["ids"][r["p_len"] : r["p_len"] + r["g_len"]]
            ref = F.log_softmax(lg, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        assert torch.allclose(lps[i], ref, atol=1e-5)

    tlps, tidx = score_topk_logprobs_batched(m, rollouts, shared_vocab=vocab, top_k=6, pad_token_id=0, device="cpu")
    tlps2, _ = score_topk_logprobs_batched(m, rollouts, shared_vocab=vocab, top_k=6, pad_token_id=0, top_idx_list=tidx, device="cpu")
    for a, b in zip(tlps, tlps2):
        assert torch.allclose(a, b, atol=1e-5)

    # Verify merge_and_unwrap_rank_adapters produces identical logits and clean nn.Linear modules
    ads = attach_rank_adapters(m, rank=4)
    with torch.no_grad():
        ads["q_proj"].lora_B.normal_(0, 0.1)
        test_inp = torch.randint(0, vocab, (2, 8))
        lg_wrapped = m(test_inp).logits
    n_unw = merge_and_unwrap_rank_adapters(m)
    assert n_unw == 1 and isinstance(m.q_proj, nn.Linear)
    with torch.no_grad():
        lg_unwrapped = m(test_inp).logits
    assert torch.allclose(lg_wrapped, lg_unwrapped, atol=1e-5)

