"""CPU unit tests for the locked zero-tuning ForkCompile-Default algorithm (Step 5)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.compiler.default_recipe import (
    DEFAULT_CONFIG,
    ForkCompileDefaultConfig,
    build_round2_proximal_targets,
    fit_fork_default_from_cached,
    should_run_round2,
)
from src.compiler.offline_compiler import (
    cache_m2_topk_batched,
    cache_student_at_topidx_batched,
    compute_auto_lr,
    compute_initial_kl,
)
from src.compiler.rank_adapter import attach_rank_adapters


class _TinyLM(nn.Module):
    def __init__(self, vocab_size: int = 48, d_model: int = 32, num_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(use_cache=False, hidden_size=d_model, num_hidden_layers=num_layers)
        self.embed = nn.Embedding(vocab_size, d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, d_model, bias=False)
        self.down_proj = nn.Linear(d_model, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        h = self.embed(input_ids)
        h = h + self.o_proj(F.silu(self.q_proj(h)))
        h = h + self.down_proj(F.silu(self.gate_proj(h)))
        return SimpleNamespace(logits=self.lm_head(h))


def test_should_run_round2_threshold():
    assert should_run_round2({"median_abs_delta_rl_forks": 0.135}) is True
    assert should_run_round2({"median_abs_delta_rl_forks": 0.249}) is True
    assert should_run_round2({"median_abs_delta_rl_forks": 0.250}) is False
    assert should_run_round2({"median_abs_delta_rl_forks": 0.315}) is False


def test_round2_proximal_target_is_exact_fixed_point_with_zero_double_counting():
    torch.manual_seed(0)
    t_len, k = 20, 8
    lp_m2 = F.log_softmax(torch.randn(t_len, k), dim=-1)
    lp_m1_base = F.log_softmax(torch.randn(t_len, k), dim=-1)
    d_rl = torch.clamp(torch.randn(t_len, k) * 0.5, -3.0, 3.0)
    lp_m1_rl = lp_m1_base + d_rl
    ent_pi1 = torch.linspace(0.1, 2.0, t_len)

    # Suppose pi_1 ALREADY reached the exact ideal fork target on forks and M2_base on routine
    fork_mask = ent_pi1 >= torch.sort(ent_pi1, descending=True).values[3]
    lp_pi1 = torch.where(
        fork_mask.unsqueeze(-1),
        F.log_softmax(lp_m2 + d_rl, dim=-1),
        lp_m2,
    )
    seq = {
        "ent_pi1": ent_pi1,
        "lp_pi1": lp_pi1,
        "lp_m2": lp_m2,
        "lp_m1_base": lp_m1_base,
        "lp_m1_rl": lp_m1_rl,
    }
    targets, stats = build_round2_proximal_targets([seq], fork_frac=0.20, clip_val=3.0)
    assert stats["active_tokens"] == 4
    # Exact fixed-point guarantee: KL(p_tgt^(2) || pi_1) must be identically 0.0 (zero double-counting!)
    kl_at_fixed_point = compute_initial_kl([seq], targets, ref_key="lp_pi1")
    assert kl_at_fixed_point < 1e-6


def test_auto_lr_scales_monotonically_with_arch_and_kl():
    m_small = SimpleNamespace(config=SimpleNamespace(hidden_size=1024, num_hidden_layers=28))
    m_ref = SimpleNamespace(config=SimpleNamespace(hidden_size=2048, num_hidden_layers=28))
    m_large = SimpleNamespace(config=SimpleNamespace(hidden_size=5120, num_hidden_layers=40))

    lr_ref_strong = compute_auto_lr(m_ref, kl_init=0.024)
    lr_ref_weak = compute_auto_lr(m_ref, kl_init=0.005)
    lr_large_weak = compute_auto_lr(m_large, kl_init=0.005)
    lr_small_weak = compute_auto_lr(m_small, kl_init=0.009)

    assert abs(lr_ref_strong - 1e-3) < 1e-9
    assert 1e-4 <= lr_large_weak < lr_ref_weak < lr_ref_strong
    assert lr_small_weak > lr_ref_weak


def test_end_to_end_cpu_1round_and_2round_pure_rank1_and_monotone_kl(tmp_path):
    torch.manual_seed(7)
    vocab = 48
    m2 = _TinyLM(vocab_size=vocab, d_model=32, num_layers=2)
    adapters = attach_rank_adapters(m2, rank=1)

    def _make_seqs(shift_scale: float, n: int = 8):
        seqs = []
        for _ in range(n):
            ids = torch.randint(1, vocab, (14,))
            seqs.append({"ids": ids, "p_len": 4, "g_len": 10})
        for ad in adapters.values():
            ad.scale = 0.0
        cache_m2_topk_batched(m2, seqs, shared_vocab=vocab, top_k=8, batch_size=4, device="cpu")
        for s in seqs:
            lp2 = s["lp_m2"]
            s["lp_m1_base"] = lp2.clone()
            # Deterministic teacher shift across all K tokens so p_m2-weighted |Delta_RL| == shift_scale
            signs = torch.tensor([(-1.0) ** j for j in range(lp2.shape[-1])], dtype=lp2.dtype)
            s["lp_m1_rl"] = lp2 + shift_scale * signs.unsqueeze(0)
        return seqs

    cfg = ForkCompileDefaultConfig(epochs_r1=4, epochs_r2=3, batch_size=4, top_k=8)

    # Case 1: Strong shift (>= 0.25) -> automatically stays 1-Round and reduces KL monotonically
    strong_r1 = _make_seqs(shift_scale=0.60)
    strong_extra = _make_seqs(shift_scale=0.60)
    p1 = tmp_path / "strong_r1.pt"
    res1 = fit_fork_default_from_cached(
        m2,
        adapters,
        strong_r1,
        shared_vocab=vocab,
        config=cfg,
        micro_batch_size=4,
        seed=42,
        device="cpu",
        save_path=p1,
        seqs_r2_extra=strong_extra,
    )
    assert res1["auto_triggered_round2"] is False
    assert res1["rounds_executed"] == 1
    assert res1["round1"]["fit"]["last_kl"] <= res1["round1"]["fit"]["kl_init"] + 1e-6

    # Case 2: Weak shift (< 0.25) -> automatically runs 2-Round Proximal Moving Anchor, stays pure Rank-1!
    weak_r1 = _make_seqs(shift_scale=0.10)
    weak_extra = _make_seqs(shift_scale=0.10)
    p2 = tmp_path / "weak_r2.pt"
    res2 = fit_fork_default_from_cached(
        m2,
        adapters,
        weak_r1,
        shared_vocab=vocab,
        config=cfg,
        micro_batch_size=4,
        seed=42,
        device="cpu",
        save_path=p2,
        seqs_r2_extra=weak_extra,
    )
    assert res2["auto_triggered_round2"] is True
    assert res2["rounds_executed"] == 2
    assert res2["round1"]["fit"]["last_kl"] <= res2["round1"]["fit"]["kl_init"] + 1e-6
    assert res2["round2"]["fit"]["last_kl"] <= res2["round2"]["fit"]["kl_init"] + 1e-6

    # Verify saved Round-2 adapter is strictly pure Rank-1 (never inflated to Rank-2)
    saved = torch.load(p2, map_location="cpu", weights_only=True)
    for name, tensors in saved.items():
        assert tensors["lora_A"].shape[0] == 1, f"{name} lora_A must stay rank-1"
        assert tensors["lora_B"].shape[1] == 1, f"{name} lora_B must stay rank-1"

    # Sanity check cache_student_at_topidx_batched populates lp_pi1 and ent_pi1 cleanly
    cache_student_at_topidx_batched(m2, weak_r1, shared_vocab=vocab, batch_size=4, device="cpu")
    assert weak_r1[0]["lp_pi1"].shape == weak_r1[0]["lp_m2"].shape
    assert weak_r1[0]["ent_pi1"].shape == weak_r1[0]["ent_m2"].shape


def _arm_stage_stub(seqs_by_seed):
    import types

    class _M:
        def to(self, *_):
            return self

        def parameters(self):
            return []

    return {
        "seqs_r1_by_seed": seqs_by_seed, "trackers": {s: types.SimpleNamespace(summary=lambda: {}, append_ledger=lambda p: None) for s in seqs_by_seed},
        "spec_by_seed": {s: {"save_path": f"/tmp/arm_s{s}.pt"} for s in seqs_by_seed}, "m2_cpu": _M(),
        "seeds": list(seqs_by_seed), "shared_vocab": 10, "tok_m2": types.SimpleNamespace(pad_token_id=0),
        "eff_micro_bs": 4, "eff_grad_ckpt": False,
    }


def test_alltok_arm_uses_locked_round1_fit_with_only_the_mask_changed(monkeypatch):
    import src.compiler.default_recipe as R

    seqs = {42: [{"dummy": 1}], 123: [{"dummy": 2}]}
    monkeypatch.setattr(R, "_multiseed_r1_stage", lambda **kw: _arm_stage_stub(seqs))
    monkeypatch.setattr(R, "attach_rank_adapters", lambda student, rank: {})
    target_calls, fit_calls = [], []
    monkeypatch.setattr(R, "build_target_probs", lambda s, **kw: (target_calls.append(kw), (["t"], {"active_frac": 1.0}))[1])
    monkeypatch.setattr(R, "fit_rank_adapter_kl", lambda *a, **kw: (fit_calls.append(kw), {"last_kl": 0.1})[1])
    out = R.compile_alltok_raw_arm_multiseed(m1_base="a", m1_rl="b", m2_base="c",
                                             seed_specs=[{"seed": 42}, {"seed": 123}], device="cpu")
    C = R.DEFAULT_CONFIG
    assert set(out) == {42, 123} and all(o["arm"] == R.ALLTOK_RAW_ARM for o in out.values())
    assert all(kw["mask_mode"] == "alltok" and kw["shift_mode"] == "raw_rl" and kw["clip_val"] == C.clip_val
               for kw in target_calls)
    for kw, s in zip(fit_calls, (42, 123)):
        assert (kw["epochs"], kw["batch_size"], kw["lr"], kw["eta_min"], kw["grad_clip"], kw["warmup_frac"]) == (
            C.epochs_r1, C.batch_size, C.base_lr, C.eta_min, C.grad_clip, C.warmup_frac)
        assert kw["auto_lr"] is True and kw["restore_best_epoch"] is True and kw["warm_start"] is False
        assert kw["ref_key"] == "lp_m2" and kw["seed"] == s and kw["save_path"] == f"/tmp/arm_s{s}.pt"


def test_alltok_arm_refuses_an_empty_prefix_cache(monkeypatch):
    import src.compiler.default_recipe as R

    monkeypatch.setattr(R, "_multiseed_r1_stage", lambda **kw: _arm_stage_stub({42: []}))
    monkeypatch.setattr(R, "attach_rank_adapters", lambda student, rank: {})
    with pytest.raises(RuntimeError, match="empty Round-1 prefix cache"):
        R.compile_alltok_raw_arm_multiseed(m1_base="a", m1_rl="b", m2_base="c", seed_specs=[{"seed": 42}],
                                           device="cpu")
