"""CPU unit tests for Cross-Tokenizer Fork Alignment, Proposition 2 Invariance & BPM (Steps 6-8)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compiler.cross_tokenizer import (
    align_sequence_byte_boundaries,
    audit_tokenizer_invariance,
    build_cross_tokenizer_targets,
    build_student_to_teacher_id_tensor,
    build_teacher_bytes_to_id,
    compute_shared_support_fork_target,
    compute_shared_support_fork_targets_batch,
    score_multitoken_candidate_bpm,
)


class MockGreedyTokenizer:
    """Deterministic greedy longest-match tokenizer for testing disjoint vocabularies."""

    def __init__(self, vocab: list[str]):
        self.id_to_str = list(vocab)
        self.str_to_id = {s: i for i, s in enumerate(vocab)}

    def __len__(self) -> int:
        return len(self.id_to_str)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        i = 0
        while i < len(text):
            matched = None
            for length in range(min(8, len(text) - i), 0, -1):
                sub = text[i : i + length]
                if sub in self.str_to_id:
                    matched = (self.str_to_id[sub], length)
                    break
            assert matched is not None, f"Unencodable char at {i}: {text[i:]!r}"
            ids.append(matched[0])
            i += matched[1]
        return ids

    def decode(self, token_ids, skip_special_tokens: bool = False, clean_up_tokenization_spaces: bool = False) -> str:
        return "".join(self.id_to_str[int(t)] for t in token_ids)


def test_byte_boundary_alignment_disjoint_tokenizers():
    # Student merges "Let " and "x=" into coarse tokens; teacher splits "Le"+"t " and "x"+"="
    tok_stu = MockGreedyTokenizer(["Let ", "x=", "2", "+", "3", " ", "x", "="])
    tok_tea = MockGreedyTokenizer(["Le", "t ", "x", "=", "2", "+", "3", " "])

    text = "Let x=2+3"
    stu_ids = tok_stu.encode(text)  # ["Let ", "x=", "2", "+", "3"] -> ends at bytes [4, 6, 7, 8, 9]
    # Teacher encodes: ["Le", "t ", "x", "=", "2", "+", "3"] -> ends at bytes [2, 4, 5, 6, 7, 8, 9]
    al = align_sequence_byte_boundaries(tok_stu, tok_tea, stu_ids, p_len=1, g_len=4)
    # Response steps t=0..3 condition on prefixes ending at bytes [4, 6, 7, 8] -> teacher indices [1, 3, 4, 5]
    assert al["teacher_pos"].tolist() == [1, 3, 4, 5]

    # Now reverse: teacher merges "x=2" into one token so byte offset 6 is NOT a teacher boundary
    tok_tea2 = MockGreedyTokenizer(["Let ", "x=2", "+", "3", "x", "=", "2"])
    al2 = align_sequence_byte_boundaries(tok_stu, tok_tea2, stu_ids, p_len=1, g_len=4)
    # Prefix byte offsets: [4 (aligned u=0), 6 (MISALIGNED -> -1), 7 (aligned u=1), 8 (aligned u=2)]
    assert al2["teacher_pos"].tolist() == [0, -1, 1, 2]

    # Also test cross-family BOS handling (e.g. Llama <|begin_of_text|> -> Qwen without BOS)
    tok_llama = MockGreedyTokenizer(["<|begin_of_text|>", "Let ", "x=", "2", "+", "3"])
    tok_llama.bos_token_id = 0
    tok_qwen = MockGreedyTokenizer(["Le", "t ", "x", "=", "2", "+", "3"])
    tok_qwen.bos_token_id = None
    llama_ids = [0] + tok_llama.encode("Let x=2+3")  # p_len=2 (BOS + "Let "), g_len=4
    al_bos = align_sequence_byte_boundaries(tok_llama, tok_qwen, llama_ids, p_len=2, g_len=4)
    assert al_bos["teacher_pos"].tolist() == [1, 3, 4, 5]


def test_proposition2_exact_vocab_size_invariance():
    """Renormalizing onto S_t must be strictly invariant to arbitrary partition shifts (|V_1| != |V_2|)."""
    torch.manual_seed(7)
    K = 16
    lp_m2 = F.log_softmax(torch.randn(K), dim=-1)
    lp_m1b = F.log_softmax(torch.randn(K), dim=-1)
    lp_m1r = F.log_softmax(torch.randn(K), dim=-1)
    shared = torch.tensor([True, True, False, True, True, False, True, True] + [False] * 8)

    p_ref = compute_shared_support_fork_target(lp_m2, lp_m1b, lp_m1r, shared, shift_mode="af")

    # Simulate a larger teacher vocab shifting all teacher log-probs by -2.35 nats
    p_shifted = compute_shared_support_fork_target(
        lp_m2, lp_m1b - 2.35, lp_m1r - 2.35, shared, shift_mode="af"
    )
    assert torch.allclose(p_ref, p_shifted, atol=1e-6)

    # Non-shared coordinates must preserve EXACT untouched M2_base probabilities (zero mass distortion!)
    non_shared = ~shared
    p_m2 = F.softmax(lp_m2, dim=-1)
    assert torch.allclose(p_ref[non_shared], p_m2[non_shared], atol=1e-6)
    assert math.isclose(float(p_ref.sum().item()), 1.0, abs_tol=1e-6)
    assert math.isclose(float(p_ref[shared].sum().item()), float(p_m2[shared].sum().item()), abs_tol=1e-6)


def test_variant_b_multitoken_bpm_exact_chain_rule():
    torch.manual_seed(3)
    vocab = 12
    lm = nn.Sequential()
    emb = nn.Embedding(vocab, 8)
    head = nn.Linear(8, vocab, bias=False)

    class ToyTea(nn.Module):
        def forward(self, input_ids, attention_mask=None):
            return head(emb(input_ids))

    tea = ToyTea()
    prefix = torch.tensor([1, 2, 3], dtype=torch.long)
    with torch.no_grad():
        lp_first = F.log_softmax(tea(prefix.unsqueeze(0))[0, -1], dim=-1)
        cand = [4, 5, 6]
        bpm_lp = score_multitoken_candidate_bpm(tea, prefix, lp_first, cand, device="cpu")

        # Manual chain rule: log p(4|1,2,3) + log p(5|1,2,3,4) + log p(6|1,2,3,4,5)
        full = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
        lg = tea(full)[0]
        manual = (
            float(F.log_softmax(lg[2], dim=-1)[4].item())
            + float(F.log_softmax(lg[3], dim=-1)[5].item())
            + float(F.log_softmax(lg[4], dim=-1)[6].item())
        )
    assert math.isclose(bpm_lp, manual, abs_tol=1e-5)


def test_audit_tokenizer_invariance_and_routine_anchoring():
    tok_stu = MockGreedyTokenizer(["Let ", "x=", "2", "+", "3", "foo"])
    tok_tea = MockGreedyTokenizer(["Let ", "x", "=", "2", "+", "3"])
    t_map = build_teacher_bytes_to_id(tok_tea)
    assert b"Let " in t_map and b"foo" not in t_map

    # 1 sequence with 5 response tokens; top-1 (20%) is token 4 ("3", highest entropy)
    ids = torch.tensor([0, 1, 2, 3, 4, 2], dtype=torch.long)
    seqs = [
        {
            "ids": ids,
            "p_len": 1,
            "g_len": 5,
            "ent_m2": torch.tensor([0.1, 0.2, 0.3, 0.4, 1.8]),
            "top_idx": torch.tensor([[0, 2, 3], [2, 3, 5], [0, 4, 5], [2, 3, 4], [0, 2, 4]], dtype=torch.int32),
            "lp_m2": F.log_softmax(torch.randn(5, 3), dim=-1),
            "lp_m1_base": F.log_softmax(torch.randn(5, 3), dim=-1),
            "lp_m1_rl": F.log_softmax(torch.randn(5, 3), dim=-1),
            "shared_mask": torch.ones((5, 3), dtype=torch.bool),
            "teacher_pos": torch.tensor([0, -1, 2, 3, 4], dtype=torch.int32),
        }
    ]

    audit = audit_tokenizer_invariance(
        seqs, tok_stu, tok_tea, fork_frac=0.20, teacher_bytes_to_id=t_map, use_cached_alignment=True
    )
    assert audit["total_tokens"] == 5
    assert audit["byte_alignment_rate_forks"] == 1.0
    assert audit["byte_alignment_rate_routine"] == 0.75

    targets, stats = build_cross_tokenizer_targets(seqs, shift_mode="af", fork_frac=0.20)
    assert stats["n_forks_total"] == 1
    assert stats["n_forks_shifted"] == 1
    # Routine tokens (0..3) stay strictly anchored to M2_base
    p_m2 = F.softmax(seqs[0]["lp_m2"], dim=-1)
    assert torch.allclose(targets[0][:4], p_m2[:4], atol=1e-6)

    # Verify vectorized lookup tensor & batch target equivalence
    lut = build_student_to_teacher_id_tensor(tok_stu, tok_tea, teacher_bytes_to_id=t_map)
    assert int(lut[0].item()) == 0  # "Let " -> 0
    assert int(lut[5].item()) == -1  # "foo" not in teacher

    torch.manual_seed(11)
    N, K = 10, 8
    l2 = F.log_softmax(torch.randn(N, K), dim=-1)
    l1b = F.log_softmax(torch.randn(N, K), dim=-1)
    l1r = F.log_softmax(torch.randn(N, K), dim=-1)
    sm = torch.rand(N, K) > 0.3
    p_vec, _ = compute_shared_support_fork_targets_batch(l2, l1b, l1r, sm, shift_mode="af")
    for r in range(N):
        p_single = compute_shared_support_fork_target(l2[r], l1b[r], l1r[r], sm[r], shift_mode="af")
        assert torch.allclose(p_vec[r], p_single, atol=1e-6)


def test_replacement_char_partial_utf8_tokens_never_falsely_collide():
    from src.compiler.cross_tokenizer import build_vocab_piece_table

    tok_stu = MockGreedyTokenizer(["Let ", "\ufffd", "2", "\ufffd"])
    tok_tea = MockGreedyTokenizer(["Let ", "\ufffd", "2"])
    stu_p = build_vocab_piece_table(tok_stu)
    tea_p = build_vocab_piece_table(tok_tea)
    t_map = build_teacher_bytes_to_id(tok_tea, teacher_pieces=tea_p)
    assert "\ufffd".encode("utf-8") not in t_map
    lut = build_student_to_teacher_id_tensor(
        tok_stu, tok_tea, teacher_bytes_to_id=t_map, student_pieces=stu_p, teacher_pieces=tea_p
    )
    assert int(lut[0].item()) == 0
    assert int(lut[1].item()) == -1  # partial UTF-8 replacement char MUST NOT collide
    assert int(lut[2].item()) == 2
    assert int(lut[3].item()) == -1


def test_full_vocab_prop2_mass_distinguished_from_conditional_topk_and_vlm_backbone_resolution():
    from types import SimpleNamespace
    from src.compiler.offline_compiler import compute_auto_lr, resolve_text_backbone_and_lm_head
    from src.compiler.rank_adapter import attach_rank_adapters

    tok_stu = MockGreedyTokenizer(["Let ", "x", "=", "2", "foo"])
    tok_tea = MockGreedyTokenizer(["Let ", "x", "=", "2", "bar"])
    # Simulate top-3 full-vocab log-probs whose sum of exp() is 0.80 (< 1.0, leaving 0.20 outside top-K)
    probs_top3 = torch.tensor([[0.50, 0.20, 0.10]] * 5)
    seqs = [
        {
            "ids": torch.tensor([0, 1, 2, 3, 1, 2], dtype=torch.long),
            "p_len": 1,
            "g_len": 5,
            "ent_m2": torch.tensor([0.1, 0.2, 0.3, 0.4, 1.9]),
            "top_idx": torch.tensor([[0, 1, 4]] * 5, dtype=torch.int32),  # 0 & 1 shared (0.70), 4 unshared (0.10)
            "lp_m2": torch.log(probs_top3),
        }
    ]
    audit = audit_tokenizer_invariance(seqs, tok_stu, tok_tea, fork_frac=0.20)
    # Full-vocab P_M2(S_t) = 0.50 + 0.20 = 0.70, while conditional top-K mass = 0.70 / 0.80 = 0.875!
    assert math.isclose(audit["shared_atomic_mass_full_vocab_forks"], 0.70, abs_tol=1e-4)
    assert math.isclose(audit["shared_atomic_mass_forks"], 0.875, abs_tol=1e-4)
    assert math.isclose(audit["topk_mass_coverage_forks"], 0.80, abs_tol=1e-4)

    # Verify Qwen3.5-style multimodal wrapper resolution + hybrid Gated DeltaNet adapter targeting + skipping visual
    class _MockQwen35VLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=4096, num_hidden_layers=32))
            self.model = nn.Module()
            self.model.visual = nn.Module()
            self.model.visual.q_proj = nn.Linear(16, 16, bias=False)
            self.model.language_model = nn.Module()
            self.model.language_model.in_proj_qkv = nn.Linear(16, 16, bias=False)
            self.model.language_model.out_proj = nn.Linear(16, 16, bias=False)
            self.model.language_model.gate_proj = nn.Linear(16, 16, bias=False)
            self.lm_head = nn.Linear(16, 32, bias=False)

    vlm = _MockQwen35VLM()
    bb, head = resolve_text_backbone_and_lm_head(vlm)
    assert bb is vlm.model.language_model and head is vlm.lm_head
    ads = attach_rank_adapters(vlm, rank=1)
    assert "model.language_model.in_proj_qkv" in ads
    assert "model.language_model.out_proj" in ads
    assert "model.language_model.gate_proj" in ads
    assert "model.visual.q_proj" not in ads
    # Verify text_config muP scaling works on VLM config
    lr_vlm = compute_auto_lr(vlm, kl_init=0.020)
    assert 0.00060 < lr_vlm < 0.00070


def test_kv_cached_bpm_matches_uncached_on_real_hf_qwen2():
    """KV-cached Variant B BPM must match full uncached chain-rule BPM on a real HF Qwen2ForCausalLM."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from src.compiler.cross_tokenizer import (
        score_multitoken_candidates_bpm_batched,
        score_multitoken_candidates_bpm_kv_cached,
    )

    torch.manual_seed(17)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    mdl = Qwen2ForCausalLM(cfg).eval()
    t_ids = torch.tensor([3, 7, 12, 19, 25, 31, 40, 5], dtype=torch.long)

    with torch.no_grad():
        out_seq = mdl(input_ids=t_ids.unsqueeze(0), use_cache=True)
        seq_logits = out_seq.logits[0]
        past_kv = out_seq.past_key_values
        cands = [[4], [8, 9], [11, 14, 15], [20, 21, 22, 23], [], [13, 18]]

        for u_val in (0, 3, len(t_ids) - 1):
            lp_u = F.log_softmax(seq_logits[u_val].float(), dim=-1)
            kv_scores = score_multitoken_candidates_bpm_kv_cached(
                mdl, past_kv, u_val + 1, lp_u, cands, pad_token_id=0, max_cand_batch=2, device="cpu"
            )
            ref_scores = score_multitoken_candidates_bpm_batched(
                mdl, t_ids[: u_val + 1], lp_u, cands, pad_token_id=0, max_cand_batch=2, device="cpu"
            )
            assert len(kv_scores) == len(ref_scores)
            for sc_kv, sc_ref in zip(kv_scores, ref_scores):
                assert math.isclose(sc_kv, sc_ref, abs_tol=1e-4), f"u={u_val}: {sc_kv} vs {sc_ref}"


def test_cross_tokenizer_shift_diagnostics_matches_shared_vocab_and_is_vocab_invariant():
    from src.compiler.cross_tokenizer import compute_cross_tokenizer_shift_diagnostics
    from src.compiler.default_recipe import should_run_round2
    from src.compiler.targets import compute_shift_diagnostics

    torch.manual_seed(23)
    T, K = 20, 8
    lp_m2 = F.log_softmax(torch.randn(T, K), dim=-1)
    lp_m1b = F.log_softmax(torch.randn(T, K), dim=-1)
    # Create a tiny RL shift (< 0.25) so auto Round-2 triggers
    lp_m1r = F.log_softmax(lp_m1b + 0.08 * torch.randn(T, K), dim=-1)
    ent_m2 = torch.linspace(0.05, 1.8, T)
    seqs = [
        {
            "ent_m2": ent_m2,
            "lp_m2": lp_m2,
            "lp_m1_base": lp_m1b,
            "lp_m1_rl": lp_m1r,
            "teacher_pos": torch.arange(T, dtype=torch.int32),
            "shared_mask": torch.ones((T, K), dtype=torch.bool),
        }
    ]
    ct_diag = compute_cross_tokenizer_shift_diagnostics(seqs, fork_frac=0.20)
    sv_diag = compute_shift_diagnostics(seqs, fork_frac=0.20)
    assert math.isclose(ct_diag["median_abs_delta_rl_forks"], sv_diag["median_abs_delta_rl_forks"], abs_tol=1e-4)
    assert math.isclose(ct_diag["mean_abs_delta_rl_forks"], sv_diag["mean_abs_delta_rl_forks"], abs_tol=1e-4)
    assert math.isclose(ct_diag["raw_absorbed_frac_forks"], sv_diag["raw_absorbed_frac_forks"], abs_tol=1e-4)
    assert should_run_round2(ct_diag, tau_delta=0.25) is True

    # Partition shift (-3.1 nats) on both teachers must leave diagnostics identically unchanged
    seqs_shifted = [dict(seqs[0], lp_m1_base=lp_m1b - 3.1, lp_m1_rl=lp_m1r - 3.1)]
    ct_diag_s = compute_cross_tokenizer_shift_diagnostics(seqs_shifted, fork_frac=0.20)
    assert math.isclose(ct_diag["median_abs_delta_rl_forks"], ct_diag_s["median_abs_delta_rl_forks"], abs_tol=1e-5)


def test_cross_tokenizer_round2_proximal_exact_fixed_point_and_invalid_anchor():
    from src.compiler.cross_tokenizer import build_cross_tokenizer_round2_proximal_targets

    torch.manual_seed(31)
    T, K = 10, 6
    lp_m2 = F.log_softmax(torch.randn(T, K), dim=-1)
    lp_m1b = F.log_softmax(torch.randn(T, K), dim=-1)
    lp_m1r = F.log_softmax(lp_m1b + 0.5 * torch.randn(T, K), dim=-1)
    shared = torch.tensor([[True, True, True, True, False, False]] * T)
    # Row 9 is a valid fork; Row 8 is an unaligned fork (teacher_pos = -1); Rows 0..7 are routine
    ent_m2 = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.5, 2.0])
    t_pos = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, -1, 9], dtype=torch.int32)

    seqs = [
        {
            "ent_m2": ent_m2,
            "ent_pi1": ent_m2.clone(),
            "lp_m2": lp_m2,
            "lp_m1_base": lp_m1b,
            "lp_m1_rl": lp_m1r,
            "teacher_pos": t_pos,
            "shared_mask": shared,
        }
    ]
    r1_targets, r1_stats = build_cross_tokenizer_targets(seqs, shift_mode="raw_rl", fork_frac=0.20)
    assert r1_stats["n_forks_total"] == 2
    assert r1_stats["n_forks_shifted"] == 1  # Row 8 is unaligned

    # Suppose Round-1 policy pi_1 already reached the exact Round-1 target on Row 9 and drifted on routine & Row 8
    p_pi1 = r1_targets[0].clone()
    p_pi1[:9] = F.softmax(lp_m2[:9] + 0.4 * torch.randn(9, K), dim=-1)
    seqs[0]["lp_pi1"] = torch.log(p_pi1.clamp_min(1e-12))

    r2_targets, r2_stats = build_cross_tokenizer_round2_proximal_targets(seqs, shift_mode="raw_rl", fork_frac=0.20)
    assert r2_stats["n_forks_total"] == 2
    assert r2_stats["n_forks_shifted"] == 1
    # Exact fixed point on valid fork Row 9: zero double-counting -> KL(r2_target || pi_1) == 0
    assert torch.allclose(r2_targets[0][9], r1_targets[0][9], atol=1e-6)
    assert torch.allclose(r2_targets[0][9], p_pi1[9], atol=1e-6)
    # Routine tokens (0..7) AND unaligned fork (Row 8) must stay strictly anchored to pi_1 (not M2_base!)
    assert torch.allclose(r2_targets[0][:9], p_pi1[:9], atol=1e-6)
    assert not torch.allclose(r2_targets[0][:8], F.softmax(lp_m2[:8], dim=-1), atol=1e-3)


def test_incremental_only_missing_teacher_scoring_bpm_and_rank_adapter_reload(monkeypatch, tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    import src.compiler.cross_tokenizer as ct_mod
    from src.compiler.rank_adapter import attach_rank_adapters, load_rank_adapters, save_rank_adapters

    torch.manual_seed(41)
    # Student has merged token "x=" (non-atomic in teacher -> exercises Variant B KV-cached BPM!)
    tok_stu = MockGreedyTokenizer(["Let ", "x=", "2", "+", "3", " ", "x", "="])
    tok_tea = MockGreedyTokenizer(["Let ", "x", "=", "2", "+", "3", " "])

    cfg_b = Qwen2Config(
        vocab_size=len(tok_tea), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2,
    )
    mdl_base = Qwen2ForCausalLM(cfg_b).eval()
    mdl_rl = Qwen2ForCausalLM(cfg_b).eval()
    models = {"m1_base": mdl_base, "m1_rl": mdl_rl}
    monkeypatch.setattr(ct_mod, "load_text_causal_lm", lambda mid, device="cpu", **kw: models[mid])

    ids1 = torch.tensor(tok_stu.encode("Let x=2+3"), dtype=torch.long)  # len=5: p_len=1, g_len=4
    seqs_b1 = [
        {
            "ids": ids1,
            "p_len": 1,
            "g_len": 4,
            "ent_m2": torch.tensor([0.1, 0.2, 0.3, 1.9]),  # only t=3 is top-25% fork in R1
            "top_idx": torch.tensor([[1, 2, 3], [1, 2, 4], [1, 3, 4], [1, 2, 4]], dtype=torch.int32),
            "lp_m2": F.log_softmax(torch.tensor([[1.0, 0.5, 0.2]] * 4), dim=-1),
        }
    ]
    ct_mod.cache_cross_tokenizer_teacher_on_forks(
        "m1_base", seqs_b1, tok_stu, tok_tea, key="lp_m1_base", fork_frac=0.25, use_bpm=True, device="cpu"
    )
    ct_mod.cache_cross_tokenizer_teacher_on_forks(
        "m1_rl", seqs_b1, tok_stu, tok_tea, key="lp_m1_rl", fork_frac=0.25, use_bpm=True, device="cpu"
    )
    # Token 1 ("x=") is non-atomic in teacher, so Variant B BPM should have scored column 0 at t=3!
    assert bool(seqs_b1[0]["shared_mask"][3, 0].item()) is True
    orig_r1_base_t3 = seqs_b1[0]["lp_m1_base"][3].clone()
    orig_r1_rl_t3 = seqs_b1[0]["lp_m1_rl"][3].clone()

    # Round 2: flip t=0 into fork under ent_pi1 AND append a brand-new P_2 sequence
    seqs_b1[0]["ent_pi1"] = torch.tensor([2.5, 0.1, 0.2, 2.0])
    ids2 = torch.tensor(tok_stu.encode("Let 2+3=2"), dtype=torch.long)  # p_len=1, g_len=5
    seqs_p2 = [
        {
            "ids": ids2,
            "p_len": 1,
            "g_len": 5,
            "ent_m2": torch.tensor([0.1, 0.2, 0.3, 0.4, 1.8]),
            "ent_pi1": torch.tensor([0.1, 0.2, 0.3, 0.4, 2.4]),
            "top_idx": torch.tensor([[1, 2, 3]] * 5, dtype=torch.int32),
            "lp_m2": F.log_softmax(torch.tensor([[1.0, 0.5, 0.2]] * 5), dim=-1),
        }
    ]
    b2 = seqs_b1 + seqs_p2
    ct_mod.cache_cross_tokenizer_teacher_on_forks(
        "m1_base", b2, tok_stu, tok_tea, key="lp_m1_base", fork_frac=0.35, fork_ent_key="ent_pi1",
        only_missing=True, use_bpm=True, device="cpu"
    )
    ct_mod.cache_cross_tokenizer_teacher_on_forks(
        "m1_rl", b2, tok_stu, tok_tea, key="lp_m1_rl", fork_frac=0.35, fork_ent_key="ent_pi1",
        only_missing=True, use_bpm=True, device="cpu"
    )
    # Previously scored t=3 in B_1 must remain bit-for-bit preserved
    assert torch.allclose(b2[0]["lp_m1_base"][3], orig_r1_base_t3, atol=0.0)
    assert torch.allclose(b2[0]["lp_m1_rl"][3], orig_r1_rl_t3, atol=0.0)
    # Newly-flipped t=0 in B_1 AND t=4 in P_2 must now be scored & have clean shared_mask intersection
    assert bool(b2[0]["shared_mask"][0].all().item()) is True
    assert bool(b2[1]["shared_mask"][4].all().item()) is True
    assert torch.equal(b2[0]["shared_mask"], b2[0]["shared_mask_lp_m1_base"] & b2[0]["shared_mask_lp_m1_rl"])
    assert torch.equal(b2[1]["shared_mask"], b2[1]["shared_mask_lp_m1_base"] & b2[1]["shared_mask_lp_m1_rl"])

    # Also verify save_rank_adapters + load_rank_adapters round-trip identically
    m_ad1 = Qwen2ForCausalLM(cfg_b)
    ad1 = attach_rank_adapters(m_ad1, rank=1)
    for v in ad1.values():
        nn.init.normal_(v.lora_B)
    ad_file = tmp_path / "r1.pt"
    save_rank_adapters(ad1, ad_file)

    m_ad2 = Qwen2ForCausalLM(cfg_b)
    ad2 = attach_rank_adapters(m_ad2, rank=1)
    n_loaded = load_rank_adapters(ad2, ad_file)
    assert n_loaded == len(ad1)
    for k in ad1:
        assert torch.equal(ad1[k].lora_A, ad2[k].lora_A)
        assert torch.equal(ad1[k].lora_B, ad2[k].lora_B)


