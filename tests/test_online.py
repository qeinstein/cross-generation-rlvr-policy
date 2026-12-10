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


def test_direct_opd_and_s2d_opd_kl_anchor_and_exact_linear_lora_relex():
    from src.online.relex import extrapolate_relex_lora_into_base_sd

    torch.manual_seed(19)
    T, K = 32, 12
    lp_m2 = F.log_softmax(torch.randn(T, K), dim=-1)
    lp_m1b = F.log_softmax(torch.randn(T, K), dim=-1)
    lp_m1r = F.log_softmax(lp_m1b + 0.6 * torch.randn(T, K), dim=-1)
    rmask = torch.ones(T)

    # At initialization (lg == lp_m2), base_kl must be identically 0.0
    loss0, m0 = compute_direct_opd_loss(lp_m2, lp_m2, lp_m1b, lp_m1r, rmask, kl_coef=0.10)
    assert math.isclose(m0["base_kl"], 0.0, abs_tol=1e-6)
    assert math.isclose(m0["total_loss"], m0["opd_kl"], abs_tol=1e-6)

    # Away from M2_base, kl_coef > 0 strictly adds kl_coef * base_kl
    lg_moved = lp_m2 + 0.5 * torch.randn(T, K)
    l_no_kl, m_no = compute_direct_opd_loss(lg_moved, lp_m2, lp_m1b, lp_m1r, rmask, kl_coef=0.0)
    l_with_kl, m_with = compute_direct_opd_loss(lg_moved, lp_m2, lp_m1b, lp_m1r, rmask, kl_coef=0.25)
    assert m_with["base_kl"] > 0.01
    assert math.isclose(float(l_with_kl.item()), float(l_no_kl.item()) + 0.25 * m_with["base_kl"], abs_tol=1e-5)

    # Verify S2D-OPD kl_coef anchor behaves identically
    s_no, _ = compute_s2d_opd_loss(lg_moved, lp_m2, lp_m1b, lp_m1r, rmask, keep_frac=0.25, kl_coef=0.0)
    s_with, sm = compute_s2d_opd_loss(lg_moved, lp_m2, lp_m1b, lp_m1r, rmask, keep_frac=0.25, kl_coef=0.25)
    assert math.isclose(float(s_with.item()), float(s_no.item()) + 0.25 * sm["base_kl"], abs_tol=1e-5)

    # Verify exact linear LoRA RELEX has ZERO quadratic B(T)@A(T) blow-up even when BOTH A and B drift!
    w0 = {"layer.q_proj.weight": torch.randn(8, 6)}
    # Construct a true linear trajectory in merged delta space: Delta_W(t) = t * V (rank-1 in weight space)
    u = torch.randn(8, 1)
    v = torch.randn(1, 6)
    a15 = v * 1.5
    b15 = (15.0 / 1.5) * u  # b15 @ a15 == 15 * (u @ v)
    a20 = v * 2.5           # Notice A ALSO drifted (1.5 -> 2.5)!
    b20 = (20.0 / 2.5) * u  # b20 @ a20 == 20 * (u @ v)
    snaps = [
        (15, {"layer.q_proj": {"lora_A": a15, "lora_B": b15}}),
        (20, {"layer.q_proj": {"lora_A": a20, "lora_B": b20}}),
    ]
    out_sd, stats = extrapolate_relex_lora_into_base_sd(w0, snaps, target_step=80, out_dtype=torch.float32)
    expected = w0["layer.q_proj.weight"] + 80.0 * (u @ v)
    assert torch.allclose(out_sd["layer.q_proj.weight"], expected, atol=1e-4)
    assert math.isclose(stats["mean_rank1_explained_var"], 1.0, abs_tol=1e-5)

    # Verify TemporarilyMergedLoRA matches unmerged forward and restores exact bit-for-bit base weights!
    import torch.nn as nn
    from src.compiler.rank_adapter import TemporarilyMergedLoRA, attach_rank_adapters

    m = nn.Module()
    m.q_proj = nn.Linear(8, 8, bias=False)
    orig_w = m.q_proj.weight.detach().clone()
    ads = attach_rank_adapters(m, rank=4)
    with torch.no_grad():
        ads["q_proj"].lora_B.normal_(0, 0.2)
        x = torch.randn(3, 8)
        y_unmerged = m.q_proj(x)
        with TemporarilyMergedLoRA(ads):
            assert ads["q_proj"].scale == 0.0
            y_merged = m.q_proj(x)
        assert ads["q_proj"].scale == 1.0
        assert torch.allclose(y_unmerged, y_merged, atol=1e-5)
        assert torch.equal(ads["q_proj"].base.weight, orig_w)

    # Verify PinnedReadOnlyOffload streams cleanly and preserves exact bit-for-bit weights
    from scripts.run_online_baselines import PinnedReadOnlyOffload

    lin = nn.Linear(8, 8, bias=True)
    orig_lin_w = lin.weight.detach().clone()
    off = PinnedReadOnlyOffload(lin, device="cpu")
    with off:
        out_in = lin(x)
    assert torch.equal(lin.weight, orig_lin_w)
    assert torch.allclose(out_in, lin(x), atol=1e-6)






def _reference_relex_numpy(w0, deltas, steps, target):
    """Line-by-line port of the published RELEX (svd_extrapolation.py): SVD of uncentered deltas,
    c_t = <Delta_t, v1>, affine OLS in t, W0 + c(T) v1."""
    import numpy as np

    M = np.stack([d.reshape(-1) for d in deltas]).astype(np.float64)
    _, S, Vt = np.linalg.svd(M, full_matrices=False)
    v1 = Vt[0]
    c = M @ v1
    t = np.asarray(steps, dtype=np.float64)
    a = np.sum((t - t.mean()) * (c - c.mean())) / np.sum((t - t.mean()) ** 2)
    b = c.mean() - a * t.mean()
    return w0.reshape(-1).astype(np.float64) + (a * target + b) * v1


def test_relex_matches_published_algorithm_with_intercept_and_full_prefix():
    torch.manual_seed(3)
    steps = list(range(1, 21))
    w0 = torch.randn(10, 7)
    direction = torch.randn(10, 7)
    # affine coefficient with a nonzero intercept + small per-step noise (a through-origin fit is wrong here)
    deltas = [(0.03 * t + 0.4) * direction + 0.01 * torch.randn(10, 7) for t in steps]
    sds = [(t, {"w": w0 + d}) for t, d in zip(steps, deltas)]
    out, stats = extrapolate_relex_state_dicts({"w": w0}, sds, target_step=80, out_dtype=torch.float32)
    ref = _reference_relex_numpy(w0.numpy(), [d.numpy() for d in deltas], steps, 80)
    assert torch.allclose(out["w"].reshape(-1).double(), torch.from_numpy(ref), atol=1e-4)
    assert stats["n_obs"] == 20 and stats["algorithm"].startswith("relex_wei2026")
    # exact affine trajectory is recovered exactly (intercept included)
    exact = [(t, {"w": w0 + (0.03 * t + 0.4) * direction}) for t in steps]
    out2, _ = extrapolate_relex_state_dicts({"w": w0}, exact, target_step=80, out_dtype=torch.float32)
    assert torch.allclose(out2["w"], w0 + (0.03 * 80 + 0.4) * direction, atol=1e-4)


def test_lora_relex_factor_space_equals_dense_published_algorithm_and_keeps_warm_start():
    from src.online.relex import extrapolate_relex_lora_into_base_sd

    torch.manual_seed(5)
    out_f, in_f, r = 12, 9, 3
    steps = list(range(1, 21))
    w_warm = torch.randn(out_f, in_f)  # e.g. merged compiled policy (Compile -> RELEX)
    A0 = torch.randn(r, in_f) * 0.3
    snaps, dense = [], []
    for t in steps:  # both factors drift + noise: realistic LoRA trajectory
        A = A0 + 0.01 * t * torch.randn(r, in_f) * 0.1
        B = 0.02 * t * torch.randn(out_f, r) * 0.2 + 0.01 * torch.randn(out_f, r)
        snaps.append((t, {"layer.q_proj": {"lora_A": A, "lora_B": B}}))
        dense.append((B @ A).numpy())
    out, stats = extrapolate_relex_lora_into_base_sd(
        {"layer.q_proj.weight": w_warm, "other": torch.ones(2)}, snaps, target_step=80,
        out_dtype=torch.float32, device="cpu",
    )
    ref = _reference_relex_numpy(w_warm.numpy(), dense, steps, 80)
    assert torch.allclose(out["layer.q_proj.weight"].reshape(-1).double(), torch.from_numpy(ref), atol=1e-4)
    assert torch.equal(out["other"], torch.ones(2))
    # the warm start is kept: with zero LoRA deltas the result is exactly the warm-start weight
    zero = [(t, {"layer.q_proj": {"lora_A": A0, "lora_B": torch.zeros(out_f, r)}}) for t in steps]
    out0, _ = extrapolate_relex_lora_into_base_sd({"layer.q_proj.weight": w_warm}, zero, 80, out_dtype=torch.float32, device="cpu")
    assert torch.equal(out0["layer.q_proj.weight"], w_warm)
