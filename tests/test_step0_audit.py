"""Unit tests for Step-0 Prospective Audit Engine & Pre-Registration Lock (Steps 11-12)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from scripts.step12_lock_preregistration import REQUIRED_UNSEEN_PAIRS, build_preregistered_predictions
from src.compiler.step0_audit import (
    TEMP_GRID,
    _dedup_candidate_teacher_ids,
    cache_student_audit_single_pass,
    cache_student_cross_tokenizer_audit_pack,
    compute_absorbed_fraction,
    compute_cold_start_audit,
    predict_regime,
    prepare_cross_tokenizer_alignment_table,
    score_same_tokenizer_tokens,
    score_teacher_cross_tokenizer_shared_support,
    summarize_absorption_metrics,
)


class _DummyBackbone(nn.Module):
    def __init__(self, vocab: int, dim: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.emb(input_ids)
        return type("Out", (), {"last_hidden_state": h})()


class _DummyLM(nn.Module):
    def __init__(self, vocab: int, dim: int = 16, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.model = _DummyBackbone(vocab, dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)


class _DummyTokenizer:
    def __init__(self, vocab_pieces: list[str], pad_id: int = 0):
        self._pieces = list(vocab_pieces)
        self._str_to_id = {p: i for i, p in enumerate(self._pieces)}
        self.pad_token_id = pad_id
        self.eos_token_id = pad_id
        self.bos_token_id = None
        self.all_special_ids = [pad_id]

    def __len__(self) -> int:
        return len(self._pieces)

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) -> str:
        return "".join(self._pieces[int(i)] for i in ids)

    def batch_decode(self, seqs, skip_special_tokens=False, clean_up_tokenization_spaces=False) -> list[str]:
        return [self.decode(s) for s in seqs]

    def encode(self, text: str, add_special_tokens=False) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for length in range(min(4, len(text) - i), 0, -1):
                sub = text[i : i + length]
                if sub in self._str_to_id and self._str_to_id[sub] != self.pad_token_id:
                    out.append(self._str_to_id[sub])
                    i += length
                    matched = True
                    break
            if not matched:
                raise ValueError(f"Cannot encode char {text[i]!r}")
        return out


def test_absorbed_fraction_exact_bounds():
    drl = np.array([1.0, -2.0, 0.5, -0.5])
    assert compute_absorbed_fraction(drl, np.zeros_like(drl)) == pytest.approx(0.0, abs=1e-9)
    assert compute_absorbed_fraction(drl, drl) == pytest.approx(1.0, abs=1e-9)
    assert compute_absorbed_fraction(drl, 2.0 * drl) == pytest.approx(1.0, abs=1e-9)
    assert compute_absorbed_fraction(drl, -drl) == pytest.approx(0.0, abs=1e-9)
    assert compute_absorbed_fraction(drl, 0.5 * drl) == pytest.approx(0.5, abs=1e-9)


def test_cold_start_audit_and_regime_prediction():
    levels = [lvl for lvl in range(1, 6) for _ in range(40)]
    m2_c = [0] * 30 + [4] * 170
    m1_c = [3] * 25 + [0] * 5 + [5] * 170
    csa = compute_cold_start_audit(m2_c, m1_c, n_samples=8, levels=levels)
    assert csa["math500_full"]["cold_start_hard_count"] == 25
    assert csa["math500_full"]["cold_start_hard_frac"] == pytest.approx(0.125, abs=1e-6)
    assert csa["math500_full"]["both_zero_count"] == 5
    assert csa["math500_120_stratified"]["n_problems"] == 120
    assert csa["math500_120_stratified"]["cold_start_hard_frac"] == pytest.approx(0.20, abs=1e-6)

    assert predict_regime(0.10)["predicted_regime"] == "migration_dominant"
    assert predict_regime(0.0999)["predicted_regime"] == "relex_dominant"
    with pytest.raises(ValueError):
        predict_regime(float("nan"))


def test_dedup_candidate_teacher_ids_preserves_target_and_uniqueness():
    stu_to_tea = torch.tensor([-1, 10, 10, -1, 11], dtype=torch.int32)
    cand_stu = torch.tensor([[1, 2, 3, 4, 2]])
    target_stu = torch.tensor([2])
    cand_tea, valid_cand, tgt_slot = _dedup_candidate_teacher_ids(cand_stu, stu_to_tea, target_stu)
    assert cand_tea[0].tolist() == [10, -1, -1, 11, -1]
    assert valid_cand[0].tolist() == [True, False, False, True, False]
    assert int(tgt_slot[0].item()) == 0


def test_same_tokenizer_out_of_shared_vocab_tokens_masked_cleanly():
    """Regression test for C4: Qwen3 tokens >= shared_vocab (e.g. <think>) must yield NaN, not crash."""
    mdl = _DummyLM(vocab=36, dim=8, seed=11)
    # Token IDs 33 and 34 are outside shared_vocab=32 (mimicking Qwen3 <think>=151667 > 151665)
    seqs = [
        {"ids": torch.tensor([1, 2, 3, 33, 4, 34, 5], dtype=torch.long), "p_len": 2, "g_len": 5},
    ]
    res = score_same_tokenizer_tokens(
        mdl, seqs, pad_token_id=0, shared_vocab=32, temp_grid=[0.5, 1.0, 1.5], batch_size=1, device="cpu"
    )
    assert np.isfinite(res["lp"][0])
    assert np.isnan(res["lp"][1])
    assert np.isfinite(res["lp"][2])
    assert np.isnan(res["lp"][3])
    assert np.isfinite(res["lp"][4])
    assert np.isfinite(res["grid_ent"][1.0])
    assert res["grid_ent"][0.5] < res["grid_ent"][1.0] < res["grid_ent"][1.5]


def test_fused_student_single_pass_matches_separate_scorers():
    mdl = _DummyLM(vocab=36, dim=8, seed=13)
    seqs = [
        {"ids": torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.long), "p_len": 2, "g_len": 5},
        {"ids": torch.tensor([3, 4, 5, 6, 7], dtype=torch.long), "p_len": 2, "g_len": 3},
    ]
    same_sep = score_same_tokenizer_tokens(mdl, seqs, pad_token_id=0, shared_vocab=32, batch_size=2, device="cpu")
    same_fused, packs_fused = cache_student_audit_single_pass(
        mdl, seqs, pad_token_id=0, need_same=True, same_shared_vocab=32, need_cross=True, top_k=8, batch_size=2, device="cpu"
    )
    assert same_fused is not None and packs_fused is not None
    np.testing.assert_allclose(same_sep["lp"], same_fused["lp"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(same_sep["ent"], same_fused["ent"], rtol=1e-5, atol=1e-5)
    assert packs_fused[0]["cand_stu_logits"].dtype == torch.float32


def test_cross_tokenizer_shared_support_invariance_to_unshared_vocab():
    """Proposition 2 test: adding extra unshared teacher vocab tokens must NOT change shared-support log-probs!"""
    base_pieces = ["<pad>", "a", "b", "c", "d", "e", "f", "g", "h", "i"]
    tok_stu = _DummyTokenizer(base_pieces, pad_id=0)
    tok_tea_small = _DummyTokenizer(base_pieces, pad_id=0)
    tok_tea_big = _DummyTokenizer(base_pieces + [f"extra_{k}" for k in range(20)], pad_id=0)

    stu_mdl = _DummyLM(len(tok_stu), dim=8, seed=1)
    tea_small = _DummyLM(len(tok_tea_small), dim=8, seed=2)
    tea_big = _DummyLM(len(tok_tea_big), dim=8, seed=3)
    with torch.no_grad():
        tea_big.model.emb.weight[:10].copy_(tea_small.model.emb.weight[:10])
        tea_big.lm_head.weight[:10].copy_(tea_small.lm_head.weight[:10])
        tea_big.lm_head.weight[10:].fill_(5.0)

    seqs = [
        {"ids": torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.long), "p_len": 2, "g_len": 5},
        {"ids": torch.tensor([2, 3, 4, 5, 6, 1], dtype=torch.long), "p_len": 2, "g_len": 4},
    ]
    pack = cache_student_cross_tokenizer_audit_pack(stu_mdl, seqs, pad_token_id=0, top_k=16, batch_size=2, device="cpu")
    al_small = prepare_cross_tokenizer_alignment_table(pack, tok_stu, tok_tea_small, min_shared_tokens=2)
    al_big = prepare_cross_tokenizer_alignment_table(pack, tok_stu, tok_tea_big, min_shared_tokens=2)

    sc_small = score_teacher_cross_tokenizer_shared_support(
        tea_small, al_small, pad_token_id=0, temp_grid=[0.5, 1.0, 1.5], batch_size=2, device="cpu"
    )
    sc_big = score_teacher_cross_tokenizer_shared_support(
        tea_big, al_big, pad_token_id=0, temp_grid=[0.5, 1.0, 1.5], batch_size=2, device="cpu"
    )

    np.testing.assert_allclose(sc_small["lp_s"], sc_big["lp_s"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sc_small["grid_lp_s"][0.5], sc_big["grid_lp_s"][0.5], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sc_small["grid_lp_s"][1.5], sc_big["grid_lp_s"][1.5], rtol=1e-5, atol=1e-5)
    assert sc_small["grid_ent_s"][0.5] == pytest.approx(sc_big["grid_ent_s"][0.5], abs=1e-5)


def test_same_tokenizer_chunked_scorer_matches_full_log_softmax():
    mdl = _DummyLM(vocab=32, dim=8, seed=7)
    seqs = [
        {"ids": torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.long), "p_len": 2, "g_len": 5},
        {"ids": torch.tensor([3, 4, 5, 6, 7], dtype=torch.long), "p_len": 2, "g_len": 3},
    ]
    res_chunk2 = score_same_tokenizer_tokens(
        mdl, seqs, pad_token_id=0, temp_grid=[0.6, 1.0, 1.6], batch_size=2, logit_chunk_tokens=2, device="cpu"
    )
    res_chunk64 = score_same_tokenizer_tokens(
        mdl, seqs, pad_token_id=0, temp_grid=[0.6, 1.0, 1.6], batch_size=1, logit_chunk_tokens=64, device="cpu"
    )
    np.testing.assert_allclose(res_chunk2["lp"], res_chunk64["lp"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res_chunk2["ent"], res_chunk64["ent"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res_chunk2["grid_lp"][0.6], res_chunk64["grid_lp"][0.6], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res_chunk2["grid_lp"][1.6], res_chunk64["grid_lp"][1.6], rtol=1e-5, atol=1e-5)

    summary = summarize_absorption_metrics(
        lp_m2=res_chunk2["lp"],
        lp_m1_base=res_chunk2["lp"] - 0.1,
        lp_m1_rl=res_chunk2["lp"] + 0.2,
        ent_m2=res_chunk2["ent"],
        ent_m1_base=res_chunk2["ent"],
        grid_lp_m1_base=res_chunk2["grid_lp"],
        grid_ent_m1_base=res_chunk2["grid_ent"],
    )
    assert "forks_top20pct" in summary
    assert "matched_null_boundary_saturated" in summary
    assert TEMP_GRID[-1] == 2.00


def test_step12_lock_builder_validates_all_6_pairs_and_rejects_nan():
    fake_pairs = {}
    for idx, pk in enumerate(REQUIRED_UNSEEN_PAIRS):
        g = 0.05 + 0.04 * idx
        fake_pairs[pk] = {
            "pillar": "Pillar X",
            "mode": "same_tokenizer",
            "prompt_mode": "base",
            "models": {"m1_base": "a", "m1_rl": "b", "m2_base": "c"},
            "cold_start_audit": {
                "math500_full": {"cold_start_hard_frac": g, "m2_avg_at_k": 0.4, "m1_avg_at_k": 0.6},
                "math500_hard_L4_5": {"cold_start_hard_frac": g + 0.05},
                "math500_120_stratified": {"cold_start_hard_frac": g},
            },
            "absorption_audit": {
                "matched_null_T": 0.8,
                "matched_null_boundary_saturated": False,
                "forks_top20pct": {
                    "excess_absorption_over_null": 0.15,
                    "realized_token_median_abs_delta_rl": 0.30,
                },
                "routine_80pct": {"excess_absorption_over_null": 0.02},
            },
        }
    locked = build_preregistered_predictions({"pairs": fake_pairs})
    assert locked["n_unseen_pairs"] == 6
    assert len(locked["content_sha256"]) == 64
    assert locked["predictions"][REQUIRED_UNSEEN_PAIRS[0]]["primary_prediction_math500_full"]["predicted_regime"] == "relex_dominant"
    assert locked["predictions"][REQUIRED_UNSEEN_PAIRS[3]]["primary_prediction_math500_full"]["predicted_regime"] == "migration_dominant"

    # Regression test for M1: NaN diagnostic must raise ValueError, never silently predict relex_dominant
    fake_pairs[REQUIRED_UNSEEN_PAIRS[0]]["cold_start_audit"]["math500_full"]["cold_start_hard_frac"] = float("nan")
    with pytest.raises(ValueError):
        build_preregistered_predictions({"pairs": fake_pairs})
