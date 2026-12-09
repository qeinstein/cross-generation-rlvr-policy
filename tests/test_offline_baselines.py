"""Unit tests for matched-data Rank-1 LoRA SFT and Rank-1 Offline DPO baselines (Step 15)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.compiler.offline_baselines import fit_rank1_offline_dpo, fit_rank1_offline_sft
from src.compiler.rank_adapter import attach_rank_adapters


class _TinyBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.o_proj(torch.tanh(self.q_proj(x)))


class _TinyBackbone(nn.Module):
    def __init__(self, vocab: int, dim: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.block = _TinyBlock(dim)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.block(self.emb(input_ids))
        return type("Out", (), {"last_hidden_state": h})()


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.model = _TinyBackbone(vocab, dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.model(input_ids, attention_mask=attention_mask, use_cache=use_cache).last_hidden_state
        return type("Out", (), {"last_hidden_state": h, "logits": self.lm_head(h)})()


def test_rank1_offline_sft_reduces_nll_and_saves_adapter(tmp_path):
    mdl = _TinyCausalLM(vocab=32, dim=16, seed=1)
    adapters = attach_rank_adapters(mdl, rank=1)
    seqs = [
        {"ids": torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.long), "p_len": 3, "g_len": 5},
        {"ids": torch.tensor([2, 3, 4, 5, 6, 7, 8], dtype=torch.long), "p_len": 3, "g_len": 4},
        {"ids": torch.tensor([1, 3, 5, 4, 5, 6, 7], dtype=torch.long), "p_len": 3, "g_len": 4},
        {"ids": torch.tensor([2, 4, 6, 4, 5, 6, 7, 8], dtype=torch.long), "p_len": 3, "g_len": 5},
    ]
    out_pt = tmp_path / "r1_sft.pt"
    res = fit_rank1_offline_sft(
        mdl,
        adapters,
        seqs,
        pad_token_id=0,
        epochs=8,
        batch_size=2,
        micro_batch_size=2,
        lr=5e-2,
        device="cpu",
        save_path=out_pt,
    )
    assert out_pt.exists()
    assert res["last_epoch_nll"] < res["first_epoch_nll"]


def test_rank1_offline_dpo_increases_preference_margin_and_lowers_loss(tmp_path):
    mdl = _TinyCausalLM(vocab=32, dim=16, seed=2)
    adapters = attach_rank_adapters(mdl, rank=1)
    chosen = [
        {"ids": torch.tensor([1, 2, 3, 10, 11, 12, 13], dtype=torch.long), "p_len": 3, "g_len": 4},
        {"ids": torch.tensor([4, 5, 6, 10, 11, 12], dtype=torch.long), "p_len": 3, "g_len": 3},
        {"ids": torch.tensor([2, 3, 4, 10, 11, 12, 13], dtype=torch.long), "p_len": 3, "g_len": 4},
        {"ids": torch.tensor([5, 6, 7, 10, 11, 12], dtype=torch.long), "p_len": 3, "g_len": 3},
    ]
    rejected = [
        {"ids": torch.tensor([1, 2, 3, 20, 21, 22, 23], dtype=torch.long), "p_len": 3, "g_len": 4},
        {"ids": torch.tensor([4, 5, 6, 20, 21, 22], dtype=torch.long), "p_len": 3, "g_len": 3},
        {"ids": torch.tensor([2, 3, 4, 20, 21, 22, 23], dtype=torch.long), "p_len": 3, "g_len": 4},
        {"ids": torch.tensor([5, 6, 7, 20, 21, 22], dtype=torch.long), "p_len": 3, "g_len": 3},
    ]
    out_pt = tmp_path / "r1_dpo.pt"
    res = fit_rank1_offline_dpo(
        mdl,
        adapters,
        chosen,
        rejected,
        pad_token_id=0,
        beta=0.2,
        epochs=8,
        batch_size=2,
        micro_batch_size=2,
        lr=5e-2,
        device="cpu",
        save_path=out_pt,
    )
    assert out_pt.exists()
    assert res["last_epoch_loss"] < res["first_epoch_loss"]
    assert res["last_epoch_margin"] > 0.0
