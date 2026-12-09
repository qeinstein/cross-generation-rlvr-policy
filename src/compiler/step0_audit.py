"""Step-0 Prospective Audit Engine (Phase 4, Steps 11-12).

Computes the canonical Step-0 diagnostics BEFORE any transfer compilation or RELEX training:
  1. Cold-start-hard fraction gamma_CSH on full MATH-500 (N=500), Hard L4-5 (N=262),
     and canonical stratified MATH-500 (N=120), plus frozen-threshold (gamma_CSH* = 0.10)
     out-of-sample regime prediction.
  2. Excess fork absorption over an entropy-matched temperature-sharpening null Delta_temp(T*)
     across all tokens, routine-80% tokens, and top-20% high-entropy decision forks:
       - Same-tokenizer pairs: exact full-vocabulary log-probs and Shannon entropies
         (safely bounds-checking tokens outside shared_vocab, e.g. Qwen3 <think> tokens).
       - Cross-tokenizer pairs: exact Proposition-2 renormalized conditional log-probs on
         byte-aligned atomic shared support S_t = (topK(M2) U {x_t}) cap V_1, strictly
         invariant to vocabulary size (|V_1| != |V_2|) and non-shared partition mass.

Memory & speed optimizations (100% mathematically exact):
  - Backbone runs once per batch; lm_head is projected ONLY on valid response positions in
    small token chunks (128-256 tokens), keeping peak logit VRAM ~150 MB even for 14B models
    (151k vocab) and Qwen3.5-9B (248k vocab) on 40 GB A100 GPUs.
  - Fused logsumexp entropy, zero per-chunk GPU->CPU .item() syncs, T=1.0 reuse, single
    host-to-device transfer per batch, and optional fused same+cross student pass.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cross_tokenizer import (
    align_sequence_byte_boundaries,
    build_student_to_teacher_id_tensor,
    build_vocab_piece_table,
)
from .offline_compiler import resolve_text_backbone_and_lm_head

TEMP_GRID: list[float] = [
    0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10,
    1.20, 1.30, 1.45, 1.60, 1.80, 2.00,
]
FROZEN_GAMMA_CSH_THRESHOLD: float = 0.10


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    if n <= 0 or k <= 0:
        return 0.0
    k_eff = min(k, n)
    if n - c < k_eff:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k_eff / np.arange(n - c + 1, n + 1)))


def compute_absorbed_fraction(delta_rl: np.ndarray, shift: np.ndarray) -> float:
    """Canonical L1 residual-reduction fraction absorbed by `shift` along `delta_rl`."""
    drl = np.asarray(delta_rl, dtype=np.float64)
    sh = np.asarray(shift, dtype=np.float64)
    if drl.size == 0:
        return 0.0
    denom = float(np.mean(np.abs(drl)))
    if denom <= 1e-12:
        return 0.0
    s = np.sign(drl)
    res = s * np.maximum(np.abs(drl) - np.maximum(s * sh, 0.0), 0.0)
    return float(1.0 - float(np.mean(np.abs(res))) / (denom + 1e-12))


def summarize_absorption_metrics(
    *,
    lp_m2: np.ndarray,
    lp_m1_base: np.ndarray,
    lp_m1_rl: np.ndarray,
    ent_m2: np.ndarray,
    ent_m1_base: np.ndarray,
    grid_lp_m1_base: dict[float, np.ndarray],
    grid_ent_m1_base: dict[float, float],
    fork_frac: float = 0.20,
    valid_mask: np.ndarray | None = None,
    ent_m2_for_null: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute canonical Step-0 absorption, matched T*, and excess absorption above null.

    `ent_m2` is always used to partition top-20% decision forks vs bottom-80% routine tokens.
    `ent_m2_for_null` (defaults to `ent_m2`) sets the target entropy matched by `grid_ent_m1_base`.
    """
    lp2 = np.asarray(lp_m2, dtype=np.float64)
    lp1b = np.asarray(lp_m1_base, dtype=np.float64)
    lp1r = np.asarray(lp_m1_rl, dtype=np.float64)
    h2 = np.asarray(ent_m2, dtype=np.float64)
    h1b = np.asarray(ent_m1_base, dtype=np.float64)
    h2_null = h2 if ent_m2_for_null is None else np.asarray(ent_m2_for_null, dtype=np.float64)

    n_raw = int(lp2.size)
    vm = np.ones(n_raw, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool).copy()
    vm = (
        vm
        & np.isfinite(lp2)
        & np.isfinite(lp1b)
        & np.isfinite(lp1r)
        & np.isfinite(h2)
        & np.isfinite(h1b)
        & np.isfinite(h2_null)
    )

    temps = sorted(float(t) for t in grid_lp_m1_base.keys())
    if not temps:
        raise ValueError("grid_lp_m1_base must contain at least one temperature.")

    # Pick matched temperature T* using valid finite tokens
    if int(vm.sum()) == 0:
        raise ValueError("No valid tokens available for Step-0 absorption summary.")
    mean_h2_null = float(np.mean(h2_null[vm]))
    best_t = min(temps, key=lambda T: abs(float(grid_ent_m1_base[T]) - mean_h2_null))
    best_glp = np.asarray(grid_lp_m1_base[best_t], dtype=np.float64)
    vm = vm & np.isfinite(best_glp)

    n_valid = int(vm.sum())
    if n_valid == 0:
        raise ValueError("No valid finite tokens after temperature-null filtering.")

    lp2_v = lp2[vm]
    lp1b_v = lp1b[vm]
    lp1r_v = lp1r[vm]
    h2_v = h2[vm]
    h1b_v = h1b[vm]
    h2_null_v = h2_null[vm]

    mean_h1b = float(np.mean(h1b_v))
    mean_h2 = float(np.mean(h2_v))
    mean_h2_null = float(np.mean(h2_null_v))

    drl = lp1r_v - lp1b_v
    dgen = lp2_v - lp1b_v
    dnull = best_glp[vm] - lp1b_v

    tau80 = float(np.percentile(h2_v, 100.0 * (1.0 - fork_frac)))
    partitions = [
        ("all_tokens", np.ones(n_valid, dtype=bool)),
        ("routine_80pct", h2_v < tau80),
        ("forks_top20pct", h2_v >= tau80),
    ]

    out: dict[str, Any] = {
        "n_total_tokens_raw": n_raw,
        "n_valid_tokens": n_valid,
        "valid_token_frac": round(n_valid / max(1, n_raw), 4),
        "m1_base_mean_entropy": round(mean_h1b, 4),
        "m2_base_mean_entropy": round(mean_h2, 4),
        "m2_null_target_entropy": round(mean_h2_null, 4),
        "matched_null_T": float(best_t),
        "matched_null_entropy": round(float(grid_ent_m1_base[best_t]), 4),
        "matched_null_boundary_saturated": bool(best_t == temps[0] or best_t == temps[-1]),
        "fork_entropy_80pct_threshold": round(tau80, 4),
    }

    for pname, pmask in partitions:
        r_s = drl[pmask]
        g_s = dgen[pmask]
        n_s = dnull[pmask]
        if r_s.size == 0:
            out[pname] = {"n_tokens": 0}
            continue
        ag = compute_absorbed_fraction(r_s, g_s)
        an = compute_absorbed_fraction(r_s, n_s)
        s = np.sign(r_s)
        res = s * np.maximum(np.abs(r_s) - np.maximum(s * g_s, 0.0), 0.0)
        sign_agree = float(np.mean((s * np.sign(g_s)) > 0))
        res_zeroed = float(np.mean(np.abs(res) <= 1e-9))
        if np.std(r_s) > 1e-12 and np.std(g_s) > 1e-12:
            corr = float(np.corrcoef(r_s, g_s)[0, 1])
        else:
            corr = 0.0
        out[pname] = {
            "n_tokens": int(r_s.size),
            "mean_abs_delta_rl": round(float(np.mean(np.abs(r_s))), 5),
            "realized_token_median_abs_delta_rl": round(float(np.median(np.abs(r_s))), 5),
            "mean_abs_delta_gen": round(float(np.mean(np.abs(g_s))), 5),
            "absorbed_frac_gen": round(ag, 4),
            "absorbed_frac_temp_null": round(an, 4),
            "excess_absorption_over_null": round(ag - an, 4),
            "sign_agreement_frac": round(sign_agree, 4),
            "res_zeroed_frac": round(res_zeroed, 4),
            "corr_rl_gen": round(corr, 4),
        }

    return out


def stratified_math500_indices(levels: Sequence[int], per_level: int = 24) -> list[int]:
    """Canonical stratified N=120 MATH-500 index list (24 per level 1..5 in dataset order)."""
    by_lvl: dict[int, list[int]] = defaultdict(list)
    for idx, lvl in enumerate(levels):
        by_lvl[int(lvl)].append(idx)
    out: list[int] = []
    for lvl in sorted(by_lvl):
        out.extend(by_lvl[lvl][:per_level])
    return out


def compute_cold_start_audit(
    m2_correct: Sequence[int],
    m1_rl_correct: Sequence[int],
    *,
    n_samples: int,
    levels: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute gamma_CSH across full N=500, Hard L4-5, and canonical stratified N=120."""
    if len(m2_correct) != len(m1_rl_correct):
        raise ValueError(f"Mismatched problem counts: {len(m2_correct)} vs {len(m1_rl_correct)}")
    n_total = len(m2_correct)

    def _summarize(indices: Sequence[int]) -> dict[str, Any]:
        m2_c = [int(m2_correct[i]) for i in indices]
        m1_c = [int(m1_rl_correct[i]) for i in indices]
        n_p = len(indices)
        if n_p == 0:
            return {"n_problems": 0, "cold_start_hard_frac": 0.0}
        csh = sum(1 for sc, tc in zip(m2_c, m1_c) if sc == 0 and tc > 0)
        m2_only = sum(1 for sc, tc in zip(m2_c, m1_c) if sc > 0 and tc == 0)
        both_zero = sum(1 for sc, tc in zip(m2_c, m1_c) if sc == 0 and tc == 0)
        return {
            "n_problems": n_p,
            "n_samples": int(n_samples),
            "m1_avg_at_k": round(float(np.mean([c / n_samples for c in m1_c])), 4),
            "m2_avg_at_k": round(float(np.mean([c / n_samples for c in m2_c])), 4),
            "m1_pass_at_k": round(float(np.mean([pass_at_k_unbiased(n_samples, c, n_samples) for c in m1_c])), 4),
            "m2_pass_at_k": round(float(np.mean([pass_at_k_unbiased(n_samples, c, n_samples) for c in m2_c])), 4),
            "cold_start_hard_count": int(csh),
            "cold_start_hard_frac": round(csh / n_p, 4),
            "m2_beats_m1_zero_count": int(m2_only),
            "both_zero_count": int(both_zero),
        }

    result: dict[str, Any] = {
        "math500_full": _summarize(list(range(n_total))),
    }
    if levels is not None and len(levels) == n_total:
        hard_idx = [i for i, l in enumerate(levels) if int(l) >= 4]
        strat_idx = stratified_math500_indices(levels, per_level=24)
        result["math500_hard_L4_5"] = _summarize(hard_idx)
        result["math500_120_stratified"] = _summarize(strat_idx)
    return result


def predict_regime(gamma_csh: float, *, threshold: float = FROZEN_GAMMA_CSH_THRESHOLD) -> dict[str, Any]:
    """Binary out-of-sample regime prediction using frozen threshold gamma_CSH* = 0.10."""
    if not np.isfinite(gamma_csh):
        raise ValueError(f"gamma_csh must be finite, got {gamma_csh!r}")
    is_migration = float(gamma_csh) >= float(threshold)
    return {
        "threshold_gamma_csh": float(threshold),
        "observed_gamma_csh": round(float(gamma_csh), 4),
        "predicted_regime": "migration_dominant" if is_migration else "relex_dominant",
        "predicted_winner": "offline_fork_compile" if is_migration else "standalone_relex",
        "description": (
            "Migration-Dominant Regime: Offline Rank-1 ForkCompile-Default predicted > Standalone RELEX"
            if is_migration
            else "Self-Extrapolation Regime: Standalone RELEX predicted >= Offline Rank-1 ForkCompile-Default"
        ),
    }


def _fused_logprob_and_entropy(
    logits: torch.Tensor, target_idx: torch.Tensor, valid_tg: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact (target_logprob, full_vocab_entropy) using logsumexp (saves ~40% HBM bandwidth)."""
    lz = torch.logsumexp(logits, dim=-1, keepdim=True)
    probs = (logits - lz).exp()
    ent = (lz.squeeze(-1) - (probs * logits).sum(dim=-1)).clamp(min=0.0)
    safe_tg = target_idx.clamp(0, logits.shape[-1] - 1)
    lp = logits.gather(-1, safe_tg.unsqueeze(-1)).squeeze(-1) - lz.squeeze(-1)
    lp = torch.where(valid_tg, lp, torch.full_like(lp, float("nan")))
    return lp, ent


def _dedup_candidate_teacher_ids(
    cand_stu: torch.Tensor,
    stu_to_tea: torch.Tensor,
    target_stu_id: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map student candidates (N, K+1) to unique valid atomic teacher IDs (N, K+1)."""
    n_tok, width = cand_stu.shape
    stu_vocab = int(stu_to_tea.shape[0])
    safe_stu = cand_stu.clamp(0, stu_vocab - 1)
    cand_tea = stu_to_tea[safe_stu].to(torch.long)
    cand_tea = torch.where((cand_stu >= 0) & (cand_stu < stu_vocab), cand_tea, torch.full_like(cand_tea, -1))

    # Mask duplicate teacher IDs within each row (keep earliest occurrence)
    eq_pair = (cand_tea.unsqueeze(2) == cand_tea.unsqueeze(1)) & (cand_tea.unsqueeze(1) >= 0)
    lower_tri = torch.tril(torch.ones((width, width), dtype=torch.bool, device=cand_tea.device), diagonal=-1)
    is_dup = (eq_pair & lower_tri.unsqueeze(0)).any(dim=2)
    cand_tea = torch.where(is_dup, torch.full_like(cand_tea, -1), cand_tea)

    safe_t_stu = target_stu_id.clamp(0, stu_vocab - 1)
    tgt_tea = torch.where(
        (target_stu_id >= 0) & (target_stu_id < stu_vocab),
        stu_to_tea[safe_t_stu].to(torch.long),
        torch.full_like(target_stu_id, -1, dtype=torch.long),
    )
    eq_tgt_tea = (cand_tea == tgt_tea.unsqueeze(1)) & (tgt_tea.unsqueeze(1) >= 0)
    has_tgt_tea = eq_tgt_tea.any(dim=1)
    final_tgt_slot = torch.where(
        has_tgt_tea, eq_tgt_tea.to(torch.long).argmax(dim=1), torch.full((n_tok,), -1, dtype=torch.long)
    )
    valid_cand = cand_tea >= 0
    return cand_tea, valid_cand, final_tgt_slot


@torch.inference_mode()
def score_same_tokenizer_tokens(
    model: nn.Module,
    seqs: Sequence[dict[str, Any]],
    *,
    pad_token_id: int,
    shared_vocab: int | None = None,
    temp_grid: Sequence[float] | None = None,
    batch_size: int = 8,
    logit_chunk_tokens: int = 256,
    device: str = "cuda",
) -> dict[str, Any]:
    """Memory-safe, length-sorted full-vocab token log-prob & entropy scorer (works on 14B A100-40GB)."""
    backbone, lm_head = resolve_text_backbone_and_lm_head(model)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]["ids"]), reverse=True)

    per_seq_lp: list[np.ndarray | None] = [None] * len(seqs)
    per_seq_ent: list[np.ndarray | None] = [None] * len(seqs)
    temps = [float(T) for T in (temp_grid or [])]
    per_seq_glp: dict[float, list[np.ndarray | None]] = {T: [None] * len(seqs) for T in temps}
    gent_sum_gpu: dict[float, torch.Tensor] = {
        T: torch.zeros((), dtype=torch.float64, device=device) for T in temps
    }
    valid_tok_gpu = torch.zeros((), dtype=torch.long, device=device)

    for st in range(0, len(order), batch_size):
        b_idx = order[st : st + batch_size]
        b_seqs = [seqs[i] for i in b_idx]
        max_len = max(len(s["ids"]) for s in b_seqs)

        inp_cpu = torch.full((len(b_seqs), max_len), pad_token_id, dtype=torch.long)
        msk_cpu = torch.zeros((len(b_seqs), max_len), dtype=torch.long)
        rmsk_cpu = torch.zeros((len(b_seqs), max_len - 1), dtype=torch.bool)
        lens: list[int] = []
        for bi, s in enumerate(b_seqs):
            ids = s["ids"]
            p_len = int(s["p_len"])
            g_len = int(s["g_len"])
            t_ids = ids.cpu().to(torch.long) if isinstance(ids, torch.Tensor) else torch.tensor(ids, dtype=torch.long)
            l_tot = int(t_ids.shape[0])
            inp_cpu[bi, :l_tot] = t_ids
            msk_cpu[bi, :l_tot] = 1
            rmsk_cpu[bi, p_len - 1 : p_len - 1 + g_len] = True
            lens.append(g_len)

        inp = inp_cpu.to(device, non_blocking=True)
        msk = msk_cpu.to(device, non_blocking=True)
        rmsk = rmsk_cpu.to(device, non_blocking=True)

        hidden = backbone(input_ids=inp, attention_mask=msk, use_cache=False).last_hidden_state
        resp_h = hidden[:, :-1, :][rmsk]
        resp_tg = inp[:, 1:][rmsk]
        del hidden, inp, msk, rmsk

        n_resp = int(resp_h.shape[0])
        lp_chunks: list[np.ndarray] = []
        ent_chunks: list[np.ndarray] = []
        glp_chunks: dict[float, list[np.ndarray]] = {T: [] for T in temps}

        for cs in range(0, n_resp, logit_chunk_tokens):
            ce = min(cs + logit_chunk_tokens, n_resp)
            lg = lm_head(resp_h[cs:ce]).float()
            if shared_vocab is not None and lg.shape[-1] > shared_vocab:
                lg = lg[:, :shared_vocab]
            v_lim = int(lg.shape[-1])
            tg = resp_tg[cs:ce]
            valid_tg = (tg >= 0) & (tg < v_lim)
            valid_f = valid_tg.to(torch.float64)
            valid_tok_gpu += valid_tg.sum()

            lp_t1, ent_t1 = _fused_logprob_and_entropy(lg, tg, valid_tg)
            lp_np = lp_t1.cpu().numpy()
            ent_np = torch.where(valid_tg, ent_t1, torch.full_like(ent_t1, float("nan"))).cpu().numpy()
            lp_chunks.append(lp_np)
            ent_chunks.append(ent_np)

            for T in temps:
                if abs(T - 1.0) < 1e-9:
                    glp_chunks[T].append(lp_np)
                    gent_sum_gpu[T] += (ent_t1.to(torch.float64) * valid_f).sum()
                else:
                    lp_tt, ent_tt = _fused_logprob_and_entropy(lg * (1.0 / T), tg, valid_tg)
                    glp_chunks[T].append(lp_tt.cpu().numpy())
                    gent_sum_gpu[T] += (ent_tt.to(torch.float64) * valid_f).sum()
            del lg

        del resp_h, resp_tg
        flat_lp = np.concatenate(lp_chunks) if lp_chunks else np.empty(0, dtype=np.float32)
        flat_ent = np.concatenate(ent_chunks) if ent_chunks else np.empty(0, dtype=np.float32)

        off = 0
        for orig_i, g_len in zip(b_idx, lens):
            per_seq_lp[orig_i] = flat_lp[off : off + g_len]
            per_seq_ent[orig_i] = flat_ent[off : off + g_len]
            off += g_len
        for T in temps:
            flat_glp = np.concatenate(glp_chunks[T]) if glp_chunks[T] else np.empty(0, dtype=np.float32)
            off = 0
            for orig_i, g_len in zip(b_idx, lens):
                per_seq_glp[T][orig_i] = flat_glp[off : off + g_len]
                off += g_len

    out: dict[str, Any] = {
        "lp": np.concatenate([x for x in per_seq_lp if x is not None]),
        "ent": np.concatenate([x for x in per_seq_ent if x is not None]),
    }
    if temps:
        n_valid_total = max(1, int(valid_tok_gpu.item()))
        out["grid_lp"] = {T: np.concatenate([x for x in per_seq_glp[T] if x is not None]) for T in temps}
        out["grid_ent"] = {T: float(gent_sum_gpu[T].item() / n_valid_total) for T in temps}
    return out


@torch.inference_mode()
def cache_student_audit_single_pass(
    model: nn.Module,
    seqs: Sequence[dict[str, Any]],
    *,
    pad_token_id: int,
    need_same: bool = False,
    same_shared_vocab: int | None = None,
    need_cross: bool = True,
    top_k: int = 64,
    batch_size: int = 8,
    logit_chunk_tokens: int = 256,
    device: str = "cuda",
) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None]:
    """Single-pass student scorer producing same-tokenizer (lp, ent) AND/OR cross-tokenizer audit pack.

    Avoids running the student backbone twice when a student (e.g. Qwen3-8B-Base) participates in
    both same-tokenizer and cross-tokenizer pairs. Keeps candidate logits in float32 for precision.
    """
    backbone, lm_head = resolve_text_backbone_and_lm_head(model)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]["ids"]), reverse=True)

    per_seq_lp: list[np.ndarray | None] = [None] * len(seqs)
    per_seq_ent_same: list[np.ndarray | None] = [None] * len(seqs)
    packs: list[dict[str, Any] | None] = [None] * len(seqs)

    for st in range(0, len(order), batch_size):
        b_idx = order[st : st + batch_size]
        b_seqs = [seqs[i] for i in b_idx]
        max_len = max(len(s["ids"]) for s in b_seqs)

        inp_cpu = torch.full((len(b_seqs), max_len), pad_token_id, dtype=torch.long)
        msk_cpu = torch.zeros((len(b_seqs), max_len), dtype=torch.long)
        rmsk_cpu = torch.zeros((len(b_seqs), max_len - 1), dtype=torch.bool)
        lens: list[int] = []
        for bi, s in enumerate(b_seqs):
            ids = s["ids"]
            p_len = int(s["p_len"])
            g_len = int(s["g_len"])
            t_ids = ids.cpu().to(torch.long) if isinstance(ids, torch.Tensor) else torch.tensor(ids, dtype=torch.long)
            l_tot = int(t_ids.shape[0])
            inp_cpu[bi, :l_tot] = t_ids
            msk_cpu[bi, :l_tot] = 1
            rmsk_cpu[bi, p_len - 1 : p_len - 1 + g_len] = True
            lens.append(g_len)

        inp = inp_cpu.to(device, non_blocking=True)
        msk = msk_cpu.to(device, non_blocking=True)
        rmsk = rmsk_cpu.to(device, non_blocking=True)

        hidden = backbone(input_ids=inp, attention_mask=msk, use_cache=False).last_hidden_state
        resp_h = hidden[:, :-1, :][rmsk]
        resp_tg = inp[:, 1:][rmsk]
        del hidden, inp, msk, rmsk

        n_resp = int(resp_h.shape[0])
        same_lp_chunks: list[np.ndarray] = []
        same_ent_chunks: list[np.ndarray] = []
        cross_ent_chunks: list[torch.Tensor] = []
        cand_id_chunks: list[torch.Tensor] = []
        cand_lg_chunks: list[torch.Tensor] = []
        tg_chunks: list[torch.Tensor] = []

        for cs in range(0, n_resp, logit_chunk_tokens):
            ce = min(cs + logit_chunk_tokens, n_resp)
            lg_full = lm_head(resp_h[cs:ce]).float()
            tg = resp_tg[cs:ce]

            if need_same:
                lg_s = lg_full[:, :same_shared_vocab] if (same_shared_vocab is not None and lg_full.shape[-1] > same_shared_vocab) else lg_full
                v_lim = int(lg_s.shape[-1])
                valid_tg = (tg >= 0) & (tg < v_lim)
                lp_s, ent_s = _fused_logprob_and_entropy(lg_s, tg, valid_tg)
                same_lp_chunks.append(lp_s.cpu().numpy())
                same_ent_chunks.append(torch.where(valid_tg, ent_s, torch.full_like(ent_s, float("nan"))).cpu().numpy())

            if need_cross:
                valid_all = (tg >= 0) & (tg < lg_full.shape[-1])
                _, ent_f = _fused_logprob_and_entropy(lg_full, tg, valid_all)
                cross_ent_chunks.append(ent_f.cpu().to(torch.float32))
                k_eff = min(top_k, lg_full.shape[-1])
                top_vals, top_ids = torch.topk(lg_full, k=k_eff, dim=-1)
                safe_tg = tg.clamp(0, lg_full.shape[-1] - 1)
                tg_val = lg_full.gather(-1, safe_tg.unsqueeze(-1))
                cand_ids = torch.cat([top_ids, tg.unsqueeze(-1)], dim=-1)
                cand_lgs = torch.cat([top_vals, tg_val], dim=-1)
                cand_id_chunks.append(cand_ids.cpu().to(torch.int32))
                cand_lg_chunks.append(cand_lgs.cpu().to(torch.float32))
                tg_chunks.append(tg.cpu().to(torch.int32))

            del lg_full

        del resp_h, resp_tg

        if need_same:
            flat_lp = np.concatenate(same_lp_chunks) if same_lp_chunks else np.empty(0, dtype=np.float32)
            flat_ent = np.concatenate(same_ent_chunks) if same_ent_chunks else np.empty(0, dtype=np.float32)
            off = 0
            for orig_i, g_len in zip(b_idx, lens):
                per_seq_lp[orig_i] = flat_lp[off : off + g_len]
                per_seq_ent_same[orig_i] = flat_ent[off : off + g_len]
                off += g_len

        if need_cross:
            flat_ent_c = torch.cat(cross_ent_chunks, dim=0)
            flat_cids = torch.cat(cand_id_chunks, dim=0)
            flat_clgs = torch.cat(cand_lg_chunks, dim=0)
            flat_tg = torch.cat(tg_chunks, dim=0)
            off = 0
            for orig_i, g_len in zip(b_idx, lens):
                s = seqs[orig_i]
                ids_t = s["ids"].cpu().to(torch.long) if isinstance(s["ids"], torch.Tensor) else torch.tensor(s["ids"], dtype=torch.long)
                packs[orig_i] = {
                    "ids": ids_t,
                    "p_len": int(s["p_len"]),
                    "g_len": g_len,
                    "ent_m2": flat_ent_c[off : off + g_len],
                    "cand_stu_ids": flat_cids[off : off + g_len],
                    "cand_stu_logits": flat_clgs[off : off + g_len],
                    "target_stu_ids": flat_tg[off : off + g_len],
                }
                off += g_len

    same_out = (
        {
            "lp": np.concatenate([x for x in per_seq_lp if x is not None]),
            "ent": np.concatenate([x for x in per_seq_ent_same if x is not None]),
        }
        if need_same
        else None
    )
    cross_out = [p for p in packs if p is not None] if need_cross else None
    return same_out, cross_out


def cache_student_cross_tokenizer_audit_pack(
    model: nn.Module,
    seqs: Sequence[dict[str, Any]],
    *,
    pad_token_id: int,
    top_k: int = 64,
    batch_size: int = 8,
    logit_chunk_tokens: int = 256,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    """Convenience wrapper returning only the cross-tokenizer student audit pack."""
    _, packs = cache_student_audit_single_pass(
        model,
        seqs,
        pad_token_id=pad_token_id,
        need_same=False,
        need_cross=True,
        top_k=top_k,
        batch_size=batch_size,
        logit_chunk_tokens=logit_chunk_tokens,
        device=device,
    )
    assert packs is not None
    return packs


def prepare_cross_tokenizer_alignment_table(
    student_packs: Sequence[dict[str, Any]],
    student_tokenizer,
    teacher_tokenizer,
    *,
    min_shared_tokens: int = 2,
) -> dict[str, Any]:
    """Precompute exact byte-boundary alignment and shared-support S_t student scores once per pair."""
    stu_pieces = build_vocab_piece_table(student_tokenizer)
    tea_pieces = build_vocab_piece_table(teacher_tokenizer)
    stu_to_tea = build_student_to_teacher_id_tensor(
        student_tokenizer,
        teacher_tokenizer,
        student_pieces=stu_pieces,
        teacher_pieces=tea_pieces,
    )

    aligned_seqs: list[dict[str, Any]] = []
    flat_lp_m2_s: list[np.ndarray] = []
    flat_ent_m2_full: list[np.ndarray] = []
    flat_ent_m2_s: list[np.ndarray] = []
    flat_valid: list[np.ndarray] = []

    for p in student_packs:
        al = align_sequence_byte_boundaries(
            student_tokenizer,
            teacher_tokenizer,
            p["ids"].tolist(),
            int(p["p_len"]),
            int(p["g_len"]),
            student_pieces=stu_pieces,
            teacher_pieces=tea_pieces,
        )
        tpos = al["teacher_pos"]
        cand_stu = p["cand_stu_ids"].to(torch.long)
        cand_lgs = p["cand_stu_logits"].float()
        tgt_stu = p["target_stu_ids"].to(torch.long)

        cand_tea, valid_cand, tgt_slot = _dedup_candidate_teacher_ids(cand_stu, stu_to_tea, tgt_stu)
        n_shared = valid_cand.sum(dim=-1)
        valid_tok = (tpos >= 0) & (tgt_slot >= 0) & (n_shared >= min_shared_tokens)

        masked_lgs = cand_lgs.masked_fill(~valid_cand, -1e9)
        lp_s_all = F.log_softmax(masked_lgs, dim=-1)
        p_s_all = lp_s_all.exp().masked_fill(~valid_cand, 0.0)
        ent_s = (-(p_s_all * lp_s_all.masked_fill(~valid_cand, 0.0)).sum(dim=-1)).clamp(min=0.0)
        safe_slot = tgt_slot.clamp(min=0)
        lp_m2_s = lp_s_all.gather(-1, safe_slot.unsqueeze(-1)).squeeze(-1)
        lp_m2_s = torch.where(valid_tok, lp_m2_s, torch.full_like(lp_m2_s, float("nan")))

        aligned_seqs.append(
            {
                "teacher_ids": al["teacher_ids"],
                "teacher_pos": tpos,
                "cand_tea": cand_tea.to(torch.int32),
                "valid_cand": valid_cand,
                "tgt_slot": tgt_slot.to(torch.int16),
                "valid_tok": valid_tok,
            }
        )
        flat_lp_m2_s.append(lp_m2_s.numpy())
        flat_ent_m2_full.append(p["ent_m2"].numpy())
        flat_ent_m2_s.append(ent_s.numpy())
        flat_valid.append(valid_tok.numpy())

    return {
        "aligned_seqs": aligned_seqs,
        "lp_m2_s": np.concatenate(flat_lp_m2_s),
        "ent_m2_full": np.concatenate(flat_ent_m2_full),
        "ent_m2_s": np.concatenate(flat_ent_m2_s),
        "valid_mask": np.concatenate(flat_valid),
    }


@torch.inference_mode()
def score_teacher_cross_tokenizer_shared_support(
    model: nn.Module,
    alignment_table: dict[str, Any],
    *,
    pad_token_id: int,
    temp_grid: Sequence[float] | None = None,
    batch_size: int = 8,
    logit_chunk_tokens: int = 256,
    device: str = "cuda",
) -> dict[str, Any]:
    """Score teacher M1_base (with optional shared-support temp_grid) or M1_RL on aligned S_t.

    Skips unused full-vocab temp-grid softmaxes (5-10x faster) and guards out-of-vocab c_tea
    with explicit row_ok masking so no -1e9 corruption can ever leak into scores or entropies.
    """
    backbone, lm_head = resolve_text_backbone_and_lm_head(model)
    aligned_seqs = alignment_table["aligned_seqs"]
    order = sorted(range(len(aligned_seqs)), key=lambda i: int(aligned_seqs[i]["teacher_ids"].shape[0]), reverse=True)

    temps = [float(T) for T in (temp_grid or [])]
    per_seq_lp: list[np.ndarray | None] = [None] * len(aligned_seqs)
    per_seq_ent_full: list[np.ndarray | None] = [None] * len(aligned_seqs)
    per_seq_ent_s: list[np.ndarray | None] = [None] * len(aligned_seqs)
    per_seq_glp: dict[float, list[np.ndarray | None]] = {T: [None] * len(aligned_seqs) for T in temps}
    gent_s_sum_gpu: dict[float, torch.Tensor] = {
        T: torch.zeros((), dtype=torch.float64, device=device) for T in temps
    }
    valid_rows_gpu = torch.zeros((), dtype=torch.long, device=device)

    for st in range(0, len(order), batch_size):
        b_idx = order[st : st + batch_size]
        b_items = [aligned_seqs[i] for i in b_idx]
        max_len = max(int(x["teacher_ids"].shape[0]) for x in b_items)

        inp_cpu = torch.full((len(b_items), max_len), pad_token_id, dtype=torch.long)
        msk_cpu = torch.zeros((len(b_items), max_len), dtype=torch.long)
        for bi, item in enumerate(b_items):
            t_ids = item["teacher_ids"]
            l_tot = int(t_ids.shape[0])
            inp_cpu[bi, :l_tot] = t_ids
            msk_cpu[bi, :l_tot] = 1

        inp = inp_cpu.to(device, non_blocking=True)
        msk = msk_cpu.to(device, non_blocking=True)
        hidden = backbone(input_ids=inp, attention_mask=msk, use_cache=False).last_hidden_state
        del inp, msk

        b_rows: list[int] = []
        b_cols: list[int] = []
        b_cand_tea: list[torch.Tensor] = []
        b_valid_cand: list[torch.Tensor] = []
        b_tgt_slot: list[torch.Tensor] = []
        counts: list[int] = []

        for bi, item in enumerate(b_items):
            vt = item["valid_tok"]
            idx_v = vt.nonzero(as_tuple=True)[0]
            counts.append(int(idx_v.numel()))
            if idx_v.numel() > 0:
                tpos_v = item["teacher_pos"][idx_v].tolist()
                b_rows.extend([bi] * len(tpos_v))
                b_cols.extend(tpos_v)
                b_cand_tea.append(item["cand_tea"][idx_v])
                b_valid_cand.append(item["valid_cand"][idx_v])
                b_tgt_slot.append(item["tgt_slot"][idx_v])

        n_batch_valid = len(b_rows)
        if n_batch_valid == 0:
            del hidden
            for orig_i, item in zip(b_idx, b_items):
                g_len = int(item["valid_tok"].shape[0])
                nan_arr = np.full(g_len, np.nan, dtype=np.float32)
                per_seq_lp[orig_i] = nan_arr.copy()
                per_seq_ent_full[orig_i] = nan_arr.copy()
                per_seq_ent_s[orig_i] = nan_arr.copy()
                for T in temps:
                    per_seq_glp[T][orig_i] = nan_arr.copy()
            continue

        row_t = torch.tensor(b_rows, dtype=torch.long, device=device)
        col_t = torch.tensor(b_cols, dtype=torch.long, device=device)
        sel_h = hidden[row_t, col_t, :]
        del hidden, row_t, col_t

        all_cand_tea = torch.cat(b_cand_tea, dim=0).to(device=device, dtype=torch.long, non_blocking=True)
        all_valid_cand = torch.cat(b_valid_cand, dim=0).to(device=device, non_blocking=True)
        all_tgt_slot = torch.cat(b_tgt_slot, dim=0).to(device=device, dtype=torch.long, non_blocking=True)

        lp_chunks: list[np.ndarray] = []
        ent_full_chunks: list[np.ndarray] = []
        ent_s_chunks: list[np.ndarray] = []
        glp_chunks: dict[float, list[np.ndarray]] = {T: [] for T in temps}

        for cs in range(0, n_batch_valid, logit_chunk_tokens):
            ce = min(cs + logit_chunk_tokens, n_batch_valid)
            lg = lm_head(sel_h[cs:ce]).float()
            v_size = int(lg.shape[-1])
            c_tea = all_cand_tea[cs:ce]
            v_cand = all_valid_cand[cs:ce] & (c_tea >= 0) & (c_tea < v_size)
            safe_tea = c_tea.clamp(0, v_size - 1)
            t_slot = all_tgt_slot[cs:ce]

            # Guard against out-of-vocab teacher candidates invalidating t_slot or dropping |S_t| < 2
            row_ok = v_cand.gather(-1, t_slot.unsqueeze(-1)).squeeze(-1) & (v_cand.sum(dim=-1) >= 2)
            row_ok_f = row_ok.to(torch.float64)
            valid_rows_gpu += row_ok.sum()

            # Full-vocab entropy once (fused logsumexp)
            lz_full = torch.logsumexp(lg, dim=-1, keepdim=True)
            p_full = (lg - lz_full).exp()
            ent_full = (lz_full.squeeze(-1) - (p_full * lg).sum(dim=-1)).clamp(min=0.0)
            ent_full_chunks.append(torch.where(row_ok, ent_full, torch.full_like(ent_full, float("nan"))).cpu().numpy())
            del lz_full, p_full

            raw_sub = lg.gather(-1, safe_tea)
            sub_lg = raw_sub.masked_fill(~v_cand, -1e9)
            lp_s = F.log_softmax(sub_lg, dim=-1)
            p_s = lp_s.exp().masked_fill(~v_cand, 0.0)
            ent_s = (-(p_s * lp_s.masked_fill(~v_cand, 0.0)).sum(dim=-1)).clamp(min=0.0)
            lp_t1 = lp_s.gather(-1, t_slot.unsqueeze(-1)).squeeze(-1)
            lp_t1_clean = torch.where(row_ok, lp_t1, torch.full_like(lp_t1, float("nan")))
            ent_s_clean = torch.where(row_ok, ent_s, torch.full_like(ent_s, float("nan")))

            lp_np = lp_t1_clean.cpu().numpy()
            lp_chunks.append(lp_np)
            ent_s_chunks.append(ent_s_clean.cpu().numpy())

            for T in temps:
                if abs(T - 1.0) < 1e-9:
                    glp_chunks[T].append(lp_np)
                    gent_s_sum_gpu[T] += (ent_s.to(torch.float64) * row_ok_f).sum()
                else:
                    sub_lg_t = (raw_sub * (1.0 / T)).masked_fill(~v_cand, -1e9)
                    lpt_s = F.log_softmax(sub_lg_t, dim=-1)
                    pt_s = lpt_s.exp().masked_fill(~v_cand, 0.0)
                    ent_st = (-(pt_s * lpt_s.masked_fill(~v_cand, 0.0)).sum(dim=-1)).clamp(min=0.0)
                    gent_s_sum_gpu[T] += (ent_st.to(torch.float64) * row_ok_f).sum()
                    lp_tt = lpt_s.gather(-1, t_slot.unsqueeze(-1)).squeeze(-1)
                    lp_tt_clean = torch.where(row_ok, lp_tt, torch.full_like(lp_tt, float("nan")))
                    glp_chunks[T].append(lp_tt_clean.cpu().numpy())
            del lg

        del sel_h, all_cand_tea, all_valid_cand, all_tgt_slot

        flat_lp = np.concatenate(lp_chunks)
        flat_ef = np.concatenate(ent_full_chunks)
        flat_es = np.concatenate(ent_s_chunks)
        flat_glp = {T: np.concatenate(glp_chunks[T]) for T in temps}

        off = 0
        for orig_i, item, cnt in zip(b_idx, b_items, counts):
            vt_np = item["valid_tok"].numpy()
            g_len = int(vt_np.shape[0])
            arr_lp = np.full(g_len, np.nan, dtype=np.float32)
            arr_ef = np.full(g_len, np.nan, dtype=np.float32)
            arr_es = np.full(g_len, np.nan, dtype=np.float32)
            if cnt > 0:
                arr_lp[vt_np] = flat_lp[off : off + cnt]
                arr_ef[vt_np] = flat_ef[off : off + cnt]
                arr_es[vt_np] = flat_es[off : off + cnt]
            per_seq_lp[orig_i] = arr_lp
            per_seq_ent_full[orig_i] = arr_ef
            per_seq_ent_s[orig_i] = arr_es
            for T in temps:
                arr_g = np.full(g_len, np.nan, dtype=np.float32)
                if cnt > 0:
                    arr_g[vt_np] = flat_glp[T][off : off + cnt]
                per_seq_glp[T][orig_i] = arr_g
            off += cnt

    out: dict[str, Any] = {
        "lp_s": np.concatenate([x for x in per_seq_lp if x is not None]),
        "ent_full": np.concatenate([x for x in per_seq_ent_full if x is not None]),
        "ent_s": np.concatenate([x for x in per_seq_ent_s if x is not None]),
    }
    if temps:
        n_valid_total = max(1, int(valid_rows_gpu.item()))
        out["grid_lp_s"] = {T: np.concatenate([x for x in per_seq_glp[T] if x is not None]) for T in temps}
        out["grid_ent_s"] = {T: float(gent_s_sum_gpu[T].item() / n_valid_total) for T in temps}
    return out
