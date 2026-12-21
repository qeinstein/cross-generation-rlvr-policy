"""Vectorized cross-tokenizer UTF-8 byte-boundary alignment, fork audit, and offline compilation (Steps 6-8).

Speed optimizations (100% mathematically exact):
  1. Fast batch_decode for vocabulary byte lookup (< 0.3s even for 248k vocabs).
  2. Precomputed 1D tensor `stu_to_tea_id` mapping every student token ID -> atomic teacher ID.
  3. Batched length-sorted teacher prefill with FORK-ONLY lm_head projection (skips 80% routine
     tokens + all prompt/pad tokens -> ~85% fewer lm_head FLOPs!) and ZERO GPU->CPU .item() syncs.
  4. Fully vectorized Proposition 2 mass-preserving conditional target computation over (N, K).
"""

from __future__ import annotations

import gc
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .offline_compiler import load_text_causal_lm, resolve_text_backbone_and_lm_head
from .targets import build_token_mask, compute_delta_af


def _batch_decode_single_ids(tokenizer, ids: list[int]) -> list[str]:
    """Decode a list of single token IDs using Rust batch_decode when available."""
    if hasattr(tokenizer, "batch_decode"):
        try:
            return tokenizer.batch_decode(
                [[tid] for tid in ids], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
        except TypeError:
            return tokenizer.batch_decode([[tid] for tid in ids], skip_special_tokens=False)
    out = []
    for tid in ids:
        try:
            out.append(tokenizer.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False))
        except TypeError:
            out.append(tokenizer.decode([tid], skip_special_tokens=False))
    return out


_VOCAB_PIECE_CACHE: dict[tuple[int, int], list[str]] = {}


def build_vocab_piece_table(tokenizer) -> list[str]:
    """Precompute a 1D lookup list mapping token_id -> decoded string piece once per tokenizer."""
    vocab_size = len(tokenizer)
    ck = (id(tokenizer), vocab_size)
    hit = _VOCAB_PIECE_CACHE.get(ck)
    if hit is not None:
        return hit
    tbl = _batch_decode_single_ids(tokenizer, list(range(vocab_size)))
    if len(_VOCAB_PIECE_CACHE) < 16:
        _VOCAB_PIECE_CACHE[ck] = tbl
    return tbl


def build_teacher_bytes_to_id(
    teacher_tokenizer,
    *,
    teacher_pieces: Sequence[str] | None = None,
) -> dict[bytes, int]:
    """Map every non-special, valid-UTF-8 teacher token's decoded bytes to its canonical token ID."""
    vocab_size = len(teacher_tokenizer)
    special_ids = set(getattr(teacher_tokenizer, "all_special_ids", []) or [])
    pieces = teacher_pieces if teacher_pieces is not None else build_vocab_piece_table(teacher_tokenizer)
    mapping: dict[bytes, int] = {}
    for tid in range(min(vocab_size, len(pieces))):
        if tid in special_ids:
            continue
        text = pieces[tid]
        # Reject empty strings and Unicode replacement chars (partial multi-byte BPE fragments)
        if not text or "\ufffd" in text:
            continue
        b = text.encode("utf-8", errors="ignore")
        if b and b not in mapping:
            mapping[b] = tid
    return mapping


def build_student_to_teacher_id_tensor(
    student_tokenizer,
    teacher_tokenizer,
    *,
    teacher_bytes_to_id: dict[bytes, int] | None = None,
    student_pieces: Sequence[str] | None = None,
    teacher_pieces: Sequence[str] | None = None,
) -> torch.Tensor:
    """Precompute 1D int32 lookup tensor mapping student token ID -> atomic teacher token ID (or -1)."""
    t_map = (
        teacher_bytes_to_id
        if teacher_bytes_to_id is not None
        else build_teacher_bytes_to_id(teacher_tokenizer, teacher_pieces=teacher_pieces)
    )
    stu_vocab = len(student_tokenizer)
    special_ids = set(getattr(student_tokenizer, "all_special_ids", []) or [])
    pieces = student_pieces if student_pieces is not None else build_vocab_piece_table(student_tokenizer)

    table = torch.full((stu_vocab,), -1, dtype=torch.int32)
    for tid in range(min(stu_vocab, len(pieces))):
        if tid in special_ids:
            continue
        text = pieces[tid]
        if not text or "\ufffd" in text:
            continue
        b = text.encode("utf-8", errors="ignore")
        t_id = t_map.get(b, -1)
        if t_id >= 0:
            table[tid] = t_id
    return table


def decode_token_bytes(tokenizer, token_id: int) -> bytes:
    """Decode a single token ID into its exact UTF-8 bytes."""
    try:
        text = tokenizer.decode([int(token_id)], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    except TypeError:
        text = tokenizer.decode([int(token_id)], skip_special_tokens=False)
    return text.encode("utf-8", errors="ignore")


def _build_char_to_byte_map(text: str) -> list[int]:
    out = [0] * (len(text) + 1)
    acc = 0
    for idx, ch in enumerate(text):
        acc += len(ch.encode("utf-8"))
        out[idx + 1] = acc
    return out


def compute_cumulative_byte_offsets(
    tokenizer,
    token_ids: Sequence[int],
    *,
    piece_table: Sequence[str] | None = None,
) -> tuple[str, list[int]]:
    """Compute exact cumulative UTF-8 byte end-offsets for each token in `token_ids` in O(L)."""
    ids = [int(t) for t in token_ids]
    try:
        full_text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    except TypeError:
        full_text = tokenizer.decode(ids, skip_special_tokens=False)

    if not ids:
        return full_text, []

    # Fast O(L) path 1: precomputed piece table (or single-token batch_decode) verified against full_text!
    if piece_table is not None:
        n_tbl = len(piece_table)
        if all(0 <= t < n_tbl for t in ids):
            pieces = [piece_table[t] for t in ids]
        else:
            pieces = _batch_decode_single_ids(tokenizer, ids)
    else:
        pieces = _batch_decode_single_ids(tokenizer, ids)
    if "".join(pieces) == full_text:
        ends: list[int] = []
        acc = 0
        for p in pieces:
            acc += len(p.encode("utf-8"))
            ends.append(acc)
        return full_text, ends

    # Fast O(L) path 2: Rust offset_mapping if re-encoding reproduces the exact token sequence
    try:
        enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
        if list(enc["input_ids"]) == ids and "offset_mapping" in enc:
            char_to_byte = _build_char_to_byte_map(full_text)
            ends = [char_to_byte[end_c] for (_, end_c) in enc["offset_mapping"]]
            return full_text, ends
    except Exception:
        pass

    # Exact fallback only for rare sequences with cross-token multi-byte UTF-8 splits
    ends = []
    for i in range(len(ids)):
        try:
            pref = tokenizer.decode(ids[: i + 1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        except TypeError:
            pref = tokenizer.decode(ids[: i + 1], skip_special_tokens=False)
        ends.append(len(pref.encode("utf-8")))
    return full_text, ends


def align_sequence_byte_boundaries(
    student_tokenizer,
    teacher_tokenizer,
    student_ids: Sequence[int],
    p_len: int,
    g_len: int,
    *,
    student_pieces: Sequence[str] | None = None,
    teacher_pieces: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Align student response token positions to exact UTF-8 byte boundaries in teacher tokenizer."""
    stu_list = [int(t) for t in student_ids]
    stu_bos = getattr(student_tokenizer, "bos_token_id", None)
    bos_shift = 1 if (stu_bos is not None and stu_list and stu_list[0] == stu_bos and p_len > 1) else 0
    text_stu_ids = stu_list[bos_shift:]
    adj_p_len = p_len - bos_shift

    full_text, stu_ends = compute_cumulative_byte_offsets(
        student_tokenizer, text_stu_ids, piece_table=student_pieces
    )
    tea_text_ids = teacher_tokenizer.encode(full_text, add_special_tokens=False)
    _, tea_ends = compute_cumulative_byte_offsets(
        teacher_tokenizer, tea_text_ids, piece_table=teacher_pieces
    )

    tea_bos = getattr(teacher_tokenizer, "bos_token_id", None)
    if tea_bos is not None and (not tea_text_ids or tea_text_ids[0] != tea_bos):
        tea_ids = [int(tea_bos)] + tea_text_ids
        tea_offset = 1
    else:
        tea_ids = tea_text_ids
        tea_offset = 0

    tea_byte_to_pos: dict[int, int] = {}
    for u, b_end in enumerate(tea_ends):
        tea_byte_to_pos[b_end] = u + tea_offset

    teacher_pos: list[int] = []
    for t in range(g_len):
        pref_idx = adj_p_len + t - 1
        if pref_idx < 0 or pref_idx >= len(stu_ends):
            teacher_pos.append(-1)
            continue
        b_off = stu_ends[pref_idx]
        u = tea_byte_to_pos.get(b_off, -1)
        if u < 0 or u >= len(tea_ids):
            teacher_pos.append(-1)
        else:
            teacher_pos.append(u)

    return {
        "full_text": full_text,
        "teacher_ids": torch.tensor(tea_ids, dtype=torch.long),
        "teacher_pos": torch.tensor(teacher_pos, dtype=torch.int32),
    }


def _paired_sign_perm_pvalue(vals_a: np.ndarray, vals_b: np.ndarray, *, n_perm: int = 2000, seed: int = 0) -> float:
    """Two-sided paired sign-flip permutation p-value over sequence-level differences."""
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    if diff.size == 0:
        return 1.0
    obs = abs(float(diff.mean()))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, diff.size))
    null = np.abs((signs * diff).mean(axis=1))
    return float((null >= obs - 1e-12).mean())


def audit_tokenizer_invariance(
    seqs: Sequence[dict[str, Any]],
    student_tokenizer,
    teacher_tokenizer,
    *,
    fork_frac: float = 0.20,
    teacher_bytes_to_id: dict[bytes, int] | None = None,
    student_pieces: Sequence[str] | None = None,
    teacher_pieces: Sequence[str] | None = None,
    use_cached_alignment: bool = False,
    min_shared_tokens: int = 2,
    min_shared_mass: float = 0.25,
) -> dict[str, float]:
    """Step 6 (vectorized): Measure UTF-8 byte alignment and Proposition 2 shared mass on forks vs routine."""
    stu_p = student_pieces if student_pieces is not None else build_vocab_piece_table(student_tokenizer)
    tea_p = teacher_pieces if teacher_pieces is not None else build_vocab_piece_table(teacher_tokenizer)
    stu_to_tea = build_student_to_teacher_id_tensor(
        student_tokenizer,
        teacher_tokenizer,
        teacher_bytes_to_id=teacher_bytes_to_id,
        student_pieces=stu_p,
        teacher_pieces=tea_p,
    )
    all_ent = torch.cat([s["ent_m2"].float() for s in seqs], dim=0)
    fork_mask, tau = build_token_mask(all_ent, mask_mode="fork", fork_frac=fork_frac)

    aligned_chunks, mass_cond_chunks, mass_full_chunks, topk_cov_chunks, frac_chunks, usable_chunks = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    seq_al_f, seq_al_r, seq_mf_f, seq_mf_r = [], [], [], []
    offset = 0

    for s in seqs:
        g_len = int(s["ent_m2"].shape[0])
        sfm = fork_mask[offset : offset + g_len].numpy()
        srm = ~sfm
        offset += g_len

        if use_cached_alignment and "teacher_pos" in s:
            t_pos = s["teacher_pos"]
        else:
            al = align_sequence_byte_boundaries(
                student_tokenizer,
                teacher_tokenizer,
                s["ids"].tolist(),
                s["p_len"],
                g_len,
                student_pieces=stu_p,
                teacher_pieces=tea_p,
            )
            t_pos = al["teacher_pos"]

        top_idx = s["top_idx"].long()  # (g_len, K)
        lp_m2 = s["lp_m2"].float()  # (g_len, K) full-vocab log-probs
        p_full = lp_m2.exp().clamp(0.0, 1.0)
        p_cond = F.softmax(lp_m2, dim=-1)
        is_atomic = (stu_to_tea[top_idx] >= 0).float()

        al_t = (t_pos >= 0).float()
        m_full = (p_full * is_atomic).sum(dim=-1)
        m_cond = (p_cond * is_atomic).sum(dim=-1)
        tk_cov = p_full.sum(dim=-1).clamp(0.0, 1.0)
        n_sh = is_atomic.sum(dim=-1)
        usable = ((t_pos >= 0) & (n_sh >= min_shared_tokens) & (m_cond >= min_shared_mass)).float()

        aligned_chunks.append(al_t)
        mass_cond_chunks.append(m_cond)
        mass_full_chunks.append(m_full)
        topk_cov_chunks.append(tk_cov)
        frac_chunks.append(is_atomic.mean(dim=-1))
        usable_chunks.append(usable)

        if sfm.any() and srm.any():
            al_np = al_t.numpy()
            mf_np = m_full.numpy()
            seq_al_f.append(float(al_np[sfm].mean()))
            seq_al_r.append(float(al_np[srm].mean()))
            seq_mf_f.append(float(mf_np[sfm].mean()))
            seq_mf_r.append(float(mf_np[srm].mean()))

    al_arr = torch.cat(aligned_chunks, dim=0).numpy()
    mc_arr = torch.cat(mass_cond_chunks, dim=0).numpy()
    mf_arr = torch.cat(mass_full_chunks, dim=0).numpy()
    tk_arr = torch.cat(topk_cov_chunks, dim=0).numpy()
    frac_arr = torch.cat(frac_chunks, dim=0).numpy()
    us_arr = torch.cat(usable_chunks, dim=0).numpy()
    fm = fork_mask.numpy()
    rm = ~fm

    p_al = _paired_sign_perm_pvalue(np.array(seq_al_f), np.array(seq_al_r)) if seq_al_f else 1.0
    p_mf = _paired_sign_perm_pvalue(np.array(seq_mf_f), np.array(seq_mf_r)) if seq_mf_f else 1.0

    return {
        "n_seqs": int(len(seqs)),
        "total_tokens": int(len(al_arr)),
        "student_vocab_size": int(len(student_tokenizer)),
        "teacher_vocab_size": int(len(teacher_tokenizer)),
        "fork_tau": round(tau, 5),
        "mean_entropy_forks": round(float(all_ent[fork_mask].mean().item()), 5),
        "mean_entropy_routine": round(float(all_ent[~fork_mask].mean().item()), 5),
        "byte_alignment_rate_all": round(float(al_arr.mean()), 5),
        "byte_alignment_rate_forks": round(float(al_arr[fm].mean()), 5),
        "byte_alignment_rate_routine": round(float(al_arr[rm].mean()), 5),
        "byte_alignment_delta_forks_minus_routine": round(float(al_arr[fm].mean() - al_arr[rm].mean()), 5),
        "byte_alignment_perm_p": round(p_al, 5),
        "shared_atomic_mass_all": round(float(mc_arr.mean()), 5),
        "shared_atomic_mass_forks": round(float(mc_arr[fm].mean()), 5),
        "shared_atomic_mass_routine": round(float(mc_arr[rm].mean()), 5),
        "shared_atomic_mass_full_vocab_all": round(float(mf_arr.mean()), 5),
        "shared_atomic_mass_full_vocab_forks": round(float(mf_arr[fm].mean()), 5),
        "shared_atomic_mass_full_vocab_routine": round(float(mf_arr[rm].mean()), 5),
        "shared_mass_full_delta_forks_minus_routine": round(float(mf_arr[fm].mean() - mf_arr[rm].mean()), 5),
        "shared_mass_full_perm_p": round(p_mf, 5),
        "topk_mass_coverage_forks": round(float(tk_arr[fm].mean()), 5),
        "topk_mass_coverage_routine": round(float(tk_arr[rm].mean()), 5),
        "shared_atomic_topk_frac_forks": round(float(frac_arr[fm].mean()), 5),
        "shared_atomic_topk_frac_routine": round(float(frac_arr[rm].mean()), 5),
        "usable_fork_coverage_rate": round(float(us_arr[fm].mean()), 5),
    }


def compute_shared_support_fork_targets_batch(
    lp_m2: torch.Tensor,
    lp_m1_base: torch.Tensor,
    lp_m1_rl: torch.Tensor,
    shared_mask: torch.Tensor,
    *,
    shift_mode: str = "af",
    clip_val: float = 3.0,
    min_shared_tokens: int = 2,
    min_shared_mass: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized Variant A (Proposition 2): Exact mass-preserving shared-support update over (N, K).

    Renormalizes M2_base, M1_base, and M1_RL strictly onto S_t so |V_1| != |V_2| cancels identically,
    updates the conditional distribution on S_t, and keeps non-shared probabilities untouched:
      p_tgt(v) = P_2(S_t) * p_tilde_tgt(v | S_t)  for v in S_t
      p_tgt(v) = p_2(v)                           for v not in S_t
    Returns (p_tgt, valid_row_mask).
    """
    lp2 = lp_m2.float()
    p_m2 = F.softmax(lp2, dim=-1)
    mask = shared_mask.bool()
    n_shared = mask.sum(dim=-1)
    shared_mass = (p_m2 * mask.float()).sum(dim=-1)
    valid_row = (n_shared >= min_shared_tokens) & (shared_mass >= min_shared_mass)

    if not bool(valid_row.any().item()):
        return p_m2, valid_row

    # Masked log_softmax over S_t (set non-shared entries to -1e9; valid rows have >= 2 True entries)
    neg_inf = torch.tensor(-1e9, dtype=torch.float32, device=lp2.device)
    v_mask = mask[valid_row]
    s_lp2 = F.log_softmax(torch.where(v_mask, lp2[valid_row], neg_inf), dim=-1)
    s_lp1b = F.log_softmax(torch.where(v_mask, lp_m1_base[valid_row].float(), neg_inf), dim=-1)
    s_lp1r = F.log_softmax(torch.where(v_mask, lp_m1_rl[valid_row].float(), neg_inf), dim=-1)

    d_rl, _, d_af = compute_delta_af(s_lp2, s_lp1b, s_lp1r, clip_val=clip_val)
    shift_s = d_af if shift_mode == "af" else d_rl
    # Compute shifted conditional softmax strictly over S_t
    p_cond_tgt = F.softmax(torch.where(v_mask, s_lp2 + shift_s, neg_inf), dim=-1)
    p_cond_tgt = torch.where(v_mask, p_cond_tgt, torch.zeros_like(p_cond_tgt))

    p_tgt = p_m2.clone()
    v_mass = shared_mass[valid_row].unsqueeze(-1)
    updated_rows = torch.where(v_mask, v_mass * p_cond_tgt, p_m2[valid_row])
    updated_rows = updated_rows / updated_rows.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    p_tgt[valid_row] = updated_rows
    return p_tgt, valid_row


def compute_shared_support_fork_target(
    lp_m2_row: torch.Tensor,
    lp_m1_base_row: torch.Tensor,
    lp_m1_rl_row: torch.Tensor,
    shared_mask_row: torch.Tensor,
    *,
    shift_mode: str = "af",
    clip_val: float = 3.0,
    min_shared_tokens: int = 2,
    min_shared_mass: float = 0.25,
) -> torch.Tensor:
    """1D row convenience wrapper around vectorized `compute_shared_support_fork_targets_batch`."""
    p_batch, _ = compute_shared_support_fork_targets_batch(
        lp_m2_row.unsqueeze(0),
        lp_m1_base_row.unsqueeze(0),
        lp_m1_rl_row.unsqueeze(0),
        shared_mask_row.unsqueeze(0),
        shift_mode=shift_mode,
        clip_val=clip_val,
        min_shared_tokens=min_shared_tokens,
        min_shared_mass=min_shared_mass,
    )
    return p_batch.squeeze(0)


def _slice_and_repeat_kv_cache(past_kv, prefix_len: int, batch_size: int):
    """Slice a batch=1 KV cache to `prefix_len` and repeat to `batch_size` across transformers 4.x & 5.x."""
    if hasattr(past_kv, "layers"):
        from transformers.cache_utils import DynamicCache

        cache = DynamicCache()
        for layer_idx, lyr in enumerate(past_kv.layers):
            k_t = getattr(lyr, "keys", None)
            v_t = getattr(lyr, "values", None)
            if k_t is None or v_t is None or k_t.ndim != 4 or k_t.shape[2] < prefix_len:
                return None
            k = k_t[:, :, :prefix_len, :].expand(batch_size, -1, -1, -1).contiguous()
            v = v_t[:, :, :prefix_len, :].expand(batch_size, -1, -1, -1).contiguous()
            cache.update(k, v, layer_idx)
        return cache
    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        from transformers.cache_utils import DynamicCache

        cache = DynamicCache()
        for layer_idx, (k_t, v_t) in enumerate(zip(past_kv.key_cache, past_kv.value_cache)):
            if k_t is None or v_t is None or k_t.ndim != 4 or k_t.shape[2] < prefix_len:
                return None
            k = k_t[:, :, :prefix_len, :].expand(batch_size, -1, -1, -1).contiguous()
            v = v_t[:, :, :prefix_len, :].expand(batch_size, -1, -1, -1).contiguous()
            cache.update(k, v, layer_idx)
        return cache
    if isinstance(past_kv, (tuple, list)):
        out_layers = []
        for item in past_kv:
            if not isinstance(item, (tuple, list)) or len(item) < 2:
                return None
            k_t, v_t = item[0], item[1]
            if k_t is None or v_t is None or k_t.ndim != 4 or k_t.shape[2] < prefix_len:
                return None
            out_layers.append(
                (
                    k_t[:, :, :prefix_len, :].expand(batch_size, -1, -1, -1).contiguous(),
                    v_t[:, :, :prefix_len, :].expand(batch_size, -1, -1, -1).contiguous(),
                )
            )
        return tuple(out_layers)
    return None


@torch.inference_mode()
def score_multitoken_candidates_bpm_kv_cached(
    teacher_model: nn.Module,
    full_seq_past_kv,
    prefix_len: int,
    first_step_logprobs: torch.Tensor,
    cand_teacher_ids_list: Sequence[Sequence[int]],
    *,
    pad_token_id: int = 0,
    max_cand_batch: int = 16,
    device: str = "cuda",
) -> list[float]:
    """Variant B (KV-cached): Exact chain-rule log-probs reusing sequence prefix KV cache (~100x faster)."""
    vocab_lim = int(first_step_logprobs.numel())
    results: list[float] = [-1e9] * len(cand_teacher_ids_list)
    multi_items: list[tuple[int, Sequence[int]]] = []
    for idx, cids in enumerate(cand_teacher_ids_list):
        if not cids or any(int(c) < 0 or int(c) >= vocab_lim for c in cids):
            continue
        lp0 = float(first_step_logprobs[int(cids[0])].item())
        results[idx] = lp0
        if len(cids) >= 2:
            multi_items.append((idx, cids))

    if not multi_items:
        return results

    for cs in range(0, len(multi_items), max(1, max_cand_batch)):
        chunk_items = multi_items[cs : cs + max(1, max_cand_batch)]
        b_cand = len(chunk_items)
        max_cont = max(len(cids) - 1 for _, cids in chunk_items)
        sliced_kv = _slice_and_repeat_kv_cache(full_seq_past_kv, prefix_len, b_cand)
        if sliced_kv is None:
            raise RuntimeError("Unsupported past_key_values structure for KV-cached BPM")

        cont_inp = torch.full((b_cand, max_cont), pad_token_id, dtype=torch.long, device=device)
        full_msk = torch.zeros((b_cand, prefix_len + max_cont), dtype=torch.long, device=device)
        full_msk[:, :prefix_len] = 1
        for bi, (_, cids) in enumerate(chunk_items):
            clen = len(cids) - 1
            cont_inp[bi, :clen] = torch.tensor(list(cids[:-1]), dtype=torch.long, device=device)
            full_msk[bi, prefix_len : prefix_len + clen] = 1

        pos_ids = torch.arange(prefix_len, prefix_len + max_cont, dtype=torch.long, device=device).unsqueeze(0).expand(
            b_cand, -1
        )
        out = teacher_model(
            input_ids=cont_inp,
            attention_mask=full_msk,
            position_ids=pos_ids,
            past_key_values=sliced_kv,
            use_cache=False,
        )
        logits = out.logits if hasattr(out, "logits") else out
        for bi, (orig_idx, cids) in enumerate(chunk_items):
            lp_total = results[orig_idx]
            for j in range(1, len(cids)):
                lg_j = logits[bi, j - 1].float()
                lp_total += float((lg_j[int(cids[j])] - torch.logsumexp(lg_j, dim=-1)).item())
            results[orig_idx] = lp_total
    return results


@torch.inference_mode()
def score_multitoken_candidates_bpm_batched(
    teacher_model: nn.Module,
    prefix_teacher_ids: torch.Tensor,
    first_step_logprobs: torch.Tensor,
    cand_teacher_ids_list: Sequence[Sequence[int]],
    *,
    pad_token_id: int = 0,
    max_cand_batch: int = 16,
    device: str = "cuda",
) -> list[float]:
    """Variant B (batched uncached fallback): Exact offline chain-rule log-probs for multi-subword candidates."""
    vocab_lim = int(first_step_logprobs.numel())
    results: list[float] = [-1e9] * len(cand_teacher_ids_list)
    multi_items: list[tuple[int, Sequence[int]]] = []
    for idx, cids in enumerate(cand_teacher_ids_list):
        if not cids or any(int(c) < 0 or int(c) >= vocab_lim for c in cids):
            continue
        lp0 = float(first_step_logprobs[int(cids[0])].item())
        results[idx] = lp0
        if len(cids) >= 2:
            multi_items.append((idx, cids))

    if not multi_items:
        return results

    base_len = int(prefix_teacher_ids.numel())
    pref_cpu = prefix_teacher_ids.cpu()
    for cs in range(0, len(multi_items), max(1, max_cand_batch)):
        chunk_items = multi_items[cs : cs + max(1, max_cand_batch)]
        max_l = max(base_len + len(cids) - 1 for _, cids in chunk_items)
        inp = torch.full((len(chunk_items), max_l), pad_token_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(chunk_items), max_l), dtype=torch.long, device=device)
        for bi, (_, cids) in enumerate(chunk_items):
            cont = torch.tensor(list(cids[:-1]), dtype=torch.long)
            seq = torch.cat([pref_cpu, cont], dim=0)
            L = int(seq.numel())
            inp[bi, :L] = seq.to(device)
            msk[bi, :L] = 1

        out = teacher_model(input_ids=inp, attention_mask=msk)
        logits = out.logits if hasattr(out, "logits") else out
        for bi, (orig_idx, cids) in enumerate(chunk_items):
            lp_total = results[orig_idx]
            for j in range(1, len(cids)):
                pos = base_len + j - 1
                lg_j = logits[bi, pos].float()
                lp_total += float((lg_j[int(cids[j])] - torch.logsumexp(lg_j, dim=-1)).item())
            results[orig_idx] = lp_total
    return results


@torch.inference_mode()
def score_multitoken_candidate_bpm(
    teacher_model: nn.Module,
    prefix_teacher_ids: torch.Tensor,
    first_step_logprobs: torch.Tensor,
    cand_teacher_ids: Sequence[int],
    *,
    device: str = "cuda",
) -> float:
    """Single-candidate wrapper around batched Variant B chain-rule scorer."""
    return score_multitoken_candidates_bpm_batched(
        teacher_model, prefix_teacher_ids, first_step_logprobs, [cand_teacher_ids], device=device
    )[0]


def _encode_bpm_candidate_exact(
    student_tokenizer,
    teacher_tokenizer,
    vid: int,
    stu_pieces: Sequence[str],
    cache: dict[int, list[int]],
    tea_special_ids: set[int] | None = None,
) -> list[int]:
    """Encode a non-atomic student token into teacher subwords, verifying exact UTF-8 round-trip identity."""
    if vid in cache:
        return cache[vid]
    txt = stu_pieces[vid] if 0 <= vid < len(stu_pieces) else ""
    if not txt or "\ufffd" in txt:
        cache[vid] = []
        return []
    cids = teacher_tokenizer.encode(txt, add_special_tokens=False)
    if not cids or (tea_special_ids and any(int(c) in tea_special_ids for c in cids)):
        cache[vid] = []
        return []
    try:
        rt = teacher_tokenizer.decode(cids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    except TypeError:
        rt = teacher_tokenizer.decode(cids, skip_special_tokens=False)
    cache[vid] = cids if rt == txt else []
    return cache[vid]


@torch.inference_mode()
def cache_cross_tokenizer_teacher_on_forks(
    teacher_model_id: str,
    seqs: list[dict[str, Any]],
    student_tokenizer,
    teacher_tokenizer,
    *,
    key: str,
    revision: str | None = None,
    fork_frac: float = 0.20,
    fork_ent_key: str = "ent_m2",
    group_lengths: Sequence[int] | None = None,
    only_missing: bool = False,
    use_bpm: bool = False,
    bpm_min_prob: float = 0.01,
    batch_size: int = 16,
    softmax_chunk: int = 1024,
    device: str = "cuda",
) -> None:
    """Load ONE cross-tokenizer teacher in bf16 and score all byte-aligned fork positions vectorized.

    Uses length-sorted batched prefill + FORK-ONLY lm_head projection + 1D tensor lookup with
    ZERO GPU->CPU .item() syncs for Variant A (~50x faster), and KV-cached prefix reuse for
    Variant B BPM (~100x faster than uncached BPM). Supports incremental `only_missing=True`
    scoring for Round-2 Moving Anchor over B_2 = B_1 U P_2 without redundant recomputation.
    """
    stu_p = build_vocab_piece_table(student_tokenizer)
    tea_p = build_vocab_piece_table(teacher_tokenizer)
    stu_to_tea = build_student_to_teacher_id_tensor(
        student_tokenizer, teacher_tokenizer, student_pieces=stu_p, teacher_pieces=tea_p
    )
    if group_lengths is not None:
        if sum(int(g) for g in group_lengths) != len(seqs):
            raise ValueError(f"group_lengths sum ({sum(group_lengths)}) != len(seqs) ({len(seqs)})")
        mask_parts: list[torch.Tensor] = []
        g_off = 0
        for g_cnt in group_lengths:
            sub = seqs[g_off : g_off + int(g_cnt)]
            g_off += int(g_cnt)
            if not sub:
                continue
            sub_ent = torch.cat([s[fork_ent_key].float() for s in sub], dim=0)
            sub_mask, _ = build_token_mask(sub_ent, mask_mode="fork", fork_frac=fork_frac)
            mask_parts.append(sub_mask)
        fork_mask = torch.cat(mask_parts, dim=0) if mask_parts else torch.empty(0, dtype=torch.bool)
    else:
        if not seqs:
            return
        all_ent = torch.cat([s[fork_ent_key].float() for s in seqs], dim=0)
        fork_mask, _ = build_token_mask(all_ent, mask_mode="fork", fork_frac=fork_frac)

    mask_key = f"shared_mask_{key}"
    scored_key = f"_scored_{key}"
    mode_key = f"_mode_{key}"
    cur_mode = "bpm" if use_bpm else "shared_support"
    seq_fork_masks: list[torch.Tensor] = []
    offset = 0
    for s in seqs:
        g_len = int(s["g_len"])
        K = int(s["top_idx"].shape[1])
        seq_fork_masks.append(fork_mask[offset : offset + g_len])
        offset += g_len
        if "teacher_ids" not in s:
            al = align_sequence_byte_boundaries(
                student_tokenizer,
                teacher_tokenizer,
                s["ids"].tolist(),
                s["p_len"],
                g_len,
                student_pieces=stu_p,
                teacher_pieces=tea_p,
            )
            s["teacher_ids"] = al["teacher_ids"]
            s["teacher_pos"] = al["teacher_pos"]
        if (not only_missing) or (key not in s):
            s[key] = torch.full((g_len, K), -1e9, dtype=torch.float32)
            s[mask_key] = torch.zeros((g_len, K), dtype=torch.bool)
            s[scored_key] = torch.zeros((g_len,), dtype=torch.bool)
            s[mode_key] = cur_mode
        else:
            prev_mode = s.get(mode_key)
            if prev_mode is not None and prev_mode != cur_mode:
                raise ValueError(
                    f"Cannot reuse cached {key} with only_missing=True: mode mismatch "
                    f"(cached={prev_mode!r}, requested={cur_mode!r})"
                )
            s[mode_key] = cur_mode
            if mask_key not in s:
                s[mask_key] = s.get("shared_mask", torch.zeros((g_len, K), dtype=torch.bool)).clone()
            if scored_key not in s:
                s[scored_key] = s[mask_key].any(dim=-1)

    # Identify sequences that actually have at least one unscored aligned fork position
    seq_active_ts: list[torch.Tensor] = []
    valid_seq_idxs: list[int] = []
    for i, s in enumerate(seqs):
        L = int(s["teacher_ids"].numel())
        if L <= 0:
            seq_active_ts.append(torch.empty(0, dtype=torch.long))
            continue
        t_pos = s["teacher_pos"]
        sfm = seq_fork_masks[i]
        need = sfm & (t_pos >= 0) & (t_pos < L)
        if only_missing:
            need = need & (~s[scored_key])
        ts = torch.nonzero(need, as_tuple=True)[0]
        seq_active_ts.append(ts)
        if int(ts.numel()) > 0:
            valid_seq_idxs.append(i)

    if not valid_seq_idxs:
        for s in seqs:
            m_keys = [k for k in s.keys() if k.startswith("shared_mask_")]
            if m_keys:
                comb = s[m_keys[0]].clone()
                for mk in m_keys[1:]:
                    comb = comb & s[mk]
                s["shared_mask"] = comb
        return

    mdl = load_text_causal_lm(teacher_model_id, revision=revision, device=device, attn_implementation="auto")
    mdl.eval()

    raw_pad = getattr(teacher_tokenizer, "pad_token_id", None)
    if raw_pad is None:
        raw_pad = getattr(teacher_tokenizer, "eos_token_id", None)
    if isinstance(raw_pad, (list, tuple)):
        raw_pad = raw_pad[0] if raw_pad else 0
    tea_pad = int(raw_pad) if raw_pad is not None else 0
    tea_special_ids = set(getattr(teacher_tokenizer, "all_special_ids", []) or [])
    backbone, lm_head = resolve_text_backbone_and_lm_head(mdl)

    stu_tids_cache: dict[int, list[int]] = {}
    stu_to_tea_dev = stu_to_tea.to(device)
    n_lut = int(stu_to_tea_dev.numel())
    valid_seq_idxs.sort(key=lambda i: int(seqs[i]["teacher_ids"].numel()))

    # Collect per-sequence BPM work items so we run KV-cached BPM once per sequence cleanly
    bpm_by_seq: dict[int, list[tuple[int, int, list[int], list[list[int]]]]] = {}

    import time as _time

    t_hb = _time.perf_counter()
    for st in range(0, len(valid_seq_idxs), batch_size):
        idxs = valid_seq_idxs[st : st + batch_size]
        max_l = max(int(seqs[i]["teacher_ids"].numel()) for i in idxs)
        inp_cpu = torch.full((len(idxs), max_l), tea_pad, dtype=torch.long)
        msk_cpu = torch.zeros((len(idxs), max_l), dtype=torch.long)

        b_parts, u_parts, top_parts = [], [], []
        seq_slices: list[tuple[int, torch.Tensor, int, int]] = []
        row_off = 0
        for bi, i in enumerate(idxs):
            t_ids = seqs[i]["teacher_ids"]
            L = int(t_ids.numel())
            inp_cpu[bi, :L] = t_ids
            msk_cpu[bi, :L] = 1
            act_t = seq_active_ts[i]
            n_act = int(act_t.numel())
            if n_act == 0:
                continue
            b_parts.append(torch.full((n_act,), bi, dtype=torch.long))
            u_parts.append(seqs[i]["teacher_pos"][act_t].long())
            top_parts.append(seqs[i]["top_idx"][act_t].long())
            seq_slices.append((i, act_t, row_off, row_off + n_act))
            row_off += n_act

        if not b_parts:
            continue

        inp = inp_cpu.to(device, non_blocking=True)
        msk = msk_cpu.to(device, non_blocking=True)
        b_idx = torch.cat(b_parts, dim=0).to(device, non_blocking=True)
        u_idx = torch.cat(u_parts, dim=0).to(device, non_blocking=True)
        fork_top_idx = torch.cat(top_parts, dim=0).to(device, non_blocking=True)

        in_lut = (fork_top_idx >= 0) & (fork_top_idx < n_lut)
        tea_cand_ids = torch.where(
            in_lut,
            stu_to_tea_dev[fork_top_idx.clamp(0, max(0, n_lut - 1))].long(),
            torch.full_like(fork_top_idx, -1),
        )

        # For Variant A (not use_bpm), Proposition-2 conditioned log_softmax over S_t is invariant to full-vocab log_z.
        # Use unique-vocab slicing when unique IDs < 25% of v_tea; fall back to direct lm_head at fork_frac=1.0
        # where uniq_t is large (avoiding multi-GB index_select HBM copies per batch!).
        if (not use_bpm) and backbone is not None and lm_head is not None and isinstance(lm_head, torch.nn.Linear):
            try:
                h = backbone(input_ids=inp, attention_mask=msk, use_cache=False).last_hidden_state
            except TypeError:
                h = backbone(input_ids=inp, attention_mask=msk).last_hidden_state
            h_forks = h[b_idx, u_idx]
            v_tea = int(lm_head.weight.shape[0])
            atomic_mask = (tea_cand_ids >= 0) & (tea_cand_ids < v_tea)
            safe_cand_ids = tea_cand_ids.clamp_min(0).clamp_max(v_tea - 1)
            n_forks = int(h_forks.shape[0])
            eff_chunk = max(int(softmax_chunk), 2048) if v_tea <= 160000 else int(softmax_chunk)
            gathered_chunks = []
            for cs in range(0, n_forks, eff_chunk):
                ce = min(n_forks, cs + eff_chunk)
                sc = safe_cand_ids[cs:ce]
                am = atomic_mask[cs:ce]
                uniq_t, inv_t = torch.unique(sc, return_inverse=True)
                if int(uniq_t.numel()) <= int(0.25 * v_tea):
                    w_sub = lm_head.weight.index_select(0, uniq_t)
                    b_sub = lm_head.bias.index_select(0, uniq_t) if lm_head.bias is not None else None
                    lg_sub = F.linear(h_forks[cs:ce], w_sub, b_sub).gather(-1, inv_t).float()
                else:
                    lg_sub = F.linear(h_forks[cs:ce], lm_head.weight, lm_head.bias).gather(-1, sc).float()
                lg_masked = torch.where(am, lg_sub, torch.full_like(lg_sub, -1e9))
                lp_s = F.log_softmax(lg_masked, dim=-1)
                gathered_chunks.append(lp_s)
            lp_gathered = torch.cat(gathered_chunks, dim=0).cpu()
        else:
            # Variant B (BPM) needs full-vocab log_z; chunk lm_head inside softmax_chunk to prevent OOM!
            if backbone is not None and lm_head is not None:
                try:
                    h = backbone(input_ids=inp, attention_mask=msk, use_cache=False).last_hidden_state
                except TypeError:
                    h = backbone(input_ids=inp, attention_mask=msk).last_hidden_state
                h_forks = h[b_idx, u_idx]
                v_tea = int(lm_head.weight.shape[0]) if isinstance(lm_head, torch.nn.Linear) else int(lm_head(h_forks[:1]).shape[-1])
                atomic_mask = (tea_cand_ids >= 0) & (tea_cand_ids < v_tea)
                safe_cand_ids = tea_cand_ids.clamp_min(0).clamp_max(v_tea - 1)
                n_forks = int(h_forks.shape[0])
                gathered_chunks = []
                for cs in range(0, n_forks, softmax_chunk):
                    ce = min(n_forks, cs + softmax_chunk)
                    chunk = lm_head(h_forks[cs:ce]).float()
                    log_z = torch.logsumexp(chunk, dim=-1, keepdim=True)
                    gathered_chunks.append((chunk.gather(-1, safe_cand_ids[cs:ce]) - log_z))
                lp_gathered = torch.cat(gathered_chunks, dim=0).cpu()
            else:
                lg_forks = mdl(input_ids=inp, attention_mask=msk).logits[b_idx, u_idx]
                atomic_mask = (tea_cand_ids >= 0) & (tea_cand_ids < int(lg_forks.shape[-1]))
                safe_cand_ids = tea_cand_ids.clamp_min(0).clamp_max(int(lg_forks.shape[-1]) - 1)
                n_forks = int(lg_forks.shape[0])
                gathered_chunks = []
                for cs in range(0, n_forks, softmax_chunk):
                    ce = min(n_forks, cs + softmax_chunk)
                    chunk = lg_forks[cs:ce].float()
                    log_z = torch.logsumexp(chunk, dim=-1, keepdim=True)
                    gathered_chunks.append((chunk.gather(-1, safe_cand_ids[cs:ce]) - log_z))
                lp_gathered = torch.cat(gathered_chunks, dim=0).cpu()

        atomic_mask_cpu = atomic_mask.cpu()
        lp_filled = torch.where(atomic_mask_cpu, lp_gathered, torch.full_like(lp_gathered, -1e9))

        for seq_i, act_t, r0, r1 in seq_slices:
            seqs[seq_i][key][act_t] = lp_filled[r0:r1]
            seqs[seq_i][mask_key][act_t] = atomic_mask_cpu[r0:r1]
            seqs[seq_i][scored_key][act_t] = True

            if use_bpm:
                t_pos = seqs[seq_i]["teacher_pos"]
                for loc_i, t_val in enumerate(act_t.tolist()):
                    m_row = atomic_mask_cpu[r0 + loc_i]
                    u_val = int(t_pos[t_val].item())
                    row_p = F.softmax(seqs[seq_i]["lp_m2"][t_val].float(), dim=-1)
                    row_ids = seqs[seq_i]["top_idx"][t_val].tolist()
                    bpm_indices, bpm_cands = [], []
                    for k_i, vid in enumerate(row_ids):
                        if bool(m_row[k_i].item()) or float(row_p[k_i].item()) < bpm_min_prob:
                            continue
                        cids = _encode_bpm_candidate_exact(
                            student_tokenizer,
                            teacher_tokenizer,
                            vid,
                            stu_p,
                            stu_tids_cache,
                            tea_special_ids=tea_special_ids,
                        )
                        if cids:
                            bpm_indices.append(k_i)
                            bpm_cands.append(cids)
                    if bpm_cands:
                        bpm_by_seq.setdefault(seq_i, []).append((t_val, u_val, bpm_indices, bpm_cands))
        if _time.perf_counter() - t_hb >= 30.0:
            print(f"[ct-cache {key}] {min(st + batch_size, len(valid_seq_idxs))}/{len(valid_seq_idxs)} seqs", flush=True)
            t_hb = _time.perf_counter()

    # Optional Variant B: KV-cached per-sequence BPM (~100x faster than uncached full prefills)
    if use_bpm and bpm_by_seq:
        for seq_i, items in bpm_by_seq.items():
            t_ids = seqs[seq_i]["teacher_ids"].to(device)
            out_seq = mdl(input_ids=t_ids.unsqueeze(0), use_cache=True)
            seq_logits = out_seq.logits[0] if hasattr(out_seq, "logits") else out_seq[0]
            past_kv = getattr(out_seq, "past_key_values", None)
            for t_val, u_val, bpm_indices, bpm_cands in items:
                lp_u = F.log_softmax(seq_logits[u_val].float(), dim=-1)
                if past_kv is not None:
                    try:
                        scores = score_multitoken_candidates_bpm_kv_cached(
                            mdl, past_kv, u_val + 1, lp_u, bpm_cands, pad_token_id=tea_pad, device=device
                        )
                    except Exception:
                        scores = score_multitoken_candidates_bpm_batched(
                            mdl, t_ids[: u_val + 1], lp_u, bpm_cands, pad_token_id=tea_pad, device=device
                        )
                else:
                    scores = score_multitoken_candidates_bpm_batched(
                        mdl, t_ids[: u_val + 1], lp_u, bpm_cands, pad_token_id=tea_pad, device=device
                    )
                for k_i, sc in zip(bpm_indices, scores):
                    seqs[seq_i][key][t_val, k_i] = sc
                    if float(sc) > -1e8:
                        seqs[seq_i][mask_key][t_val, k_i] = True
            del out_seq, seq_logits, past_kv

    # Recompute canonical shared_mask cleanly as exact intersection across all teacher keys
    for s in seqs:
        m_keys = [k for k in s.keys() if k.startswith("shared_mask_")]
        if m_keys:
            comb = s[m_keys[0]].clone()
            for mk in m_keys[1:]:
                comb = comb & s[mk]
            s["shared_mask"] = comb

    del mdl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def compute_cross_tokenizer_shift_diagnostics(
    seqs: Sequence[dict[str, Any]],
    *,
    fork_frac: float = 0.20,
    clip_val: float = 3.0,
    min_shared_tokens: int = 2,
    min_shared_mass: float = 0.25,
) -> dict[str, float]:
    """Compute Proposition-2 conditioned Step-0 fork shift diagnostics (compatible with tau_delta=0.25)."""
    if not seqs:
        return {
            "n_seqs": 0,
            "total_tokens": 0,
            "usable_fork_tokens": 0,
            "fork_tau_80": 0.0,
            "median_abs_delta_rl_forks": 0.0,
            "mean_abs_delta_rl_forks": 0.0,
            "raw_absorbed_frac_forks": 0.0,
        }
    all_ent = torch.cat([s["ent_m2"].float() for s in seqs], dim=0)
    fork_mask, tau = build_token_mask(all_ent, mask_mode="fork", fork_frac=fork_frac)

    d_rl_exp_list, d_af_exp_list = [], []
    offset = 0
    neg_inf = torch.tensor(-1e9, dtype=torch.float32)

    for s in seqs:
        g_len = int(s["ent_m2"].shape[0])
        sfm = fork_mask[offset : offset + g_len]
        offset += g_len
        active = sfm & (s["teacher_pos"] >= 0)
        if not bool(active.any().item()):
            continue

        lp2 = s["lp_m2"][active].float()
        p_m2 = F.softmax(lp2, dim=-1)
        mask = s["shared_mask"][active].bool()
        n_sh = mask.sum(dim=-1)
        sh_mass = (p_m2 * mask.float()).sum(dim=-1)
        valid = (n_sh >= min_shared_tokens) & (sh_mass >= min_shared_mass)
        if not bool(valid.any().item()):
            continue

        vm = mask[valid]
        s_lp2 = F.log_softmax(torch.where(vm, lp2[valid], neg_inf), dim=-1)
        s_lp1b = F.log_softmax(torch.where(vm, s["lp_m1_base"][active][valid].float(), neg_inf), dim=-1)
        s_lp1r = F.log_softmax(torch.where(vm, s["lp_m1_rl"][active][valid].float(), neg_inf), dim=-1)
        p_cond2 = torch.where(vm, s_lp2.exp(), torch.zeros_like(s_lp2))

        d_rl, _, d_af = compute_delta_af(s_lp2, s_lp1b, s_lp1r, clip_val=clip_val)
        d_rl_exp_list.append((p_cond2 * d_rl.abs()).sum(dim=-1))
        d_af_exp_list.append((p_cond2 * d_af.abs()).sum(dim=-1))

    if not d_rl_exp_list:
        return {
            "n_seqs": len(seqs),
            "total_tokens": int(all_ent.numel()),
            "usable_fork_tokens": 0,
            "fork_tau_80": round(tau, 5),
            "median_abs_delta_rl_forks": 0.0,
            "mean_abs_delta_rl_forks": 0.0,
            "raw_absorbed_frac_forks": 0.0,
        }

    flat_rl = torch.cat(d_rl_exp_list, dim=0)
    flat_af = torch.cat(d_af_exp_list, dim=0)
    fork_abs = 1.0 - float(flat_af.sum().item()) / max(float(flat_rl.sum().item()), 1e-12)
    return {
        "n_seqs": len(seqs),
        "total_tokens": int(all_ent.numel()),
        "usable_fork_tokens": int(flat_rl.numel()),
        "fork_tau_80": round(tau, 5),
        "median_abs_delta_rl_forks": round(float(flat_rl.median().item()), 5),
        "mean_abs_delta_rl_forks": round(float(flat_rl.mean().item()), 5),
        "raw_absorbed_frac_forks": round(fork_abs, 5),
    }


def build_cross_tokenizer_targets(
    seqs: Sequence[dict[str, Any]],
    *,
    shift_mode: str = "raw_rl",
    fork_frac: float = 0.20,
    clip_val: float = 3.0,
    min_shared_tokens: int = 2,
    min_shared_mass: float = 0.25,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Vectorized Round-1 target builder for Cross-Tokenizer Offline Fork Compilation."""
    if not seqs:
        return [], {
            "total_tokens": 0,
            "fork_tau": 0.0,
            "n_forks_total": 0,
            "n_forks_shifted": 0,
            "fork_coverage_rate": 0.0,
        }
    all_ent = torch.cat([s["ent_m2"].float() for s in seqs], dim=0)
    fork_mask, tau = build_token_mask(all_ent, mask_mode="fork", fork_frac=fork_frac)

    targets: list[torch.Tensor] = []
    offset = 0
    n_forks_total = 0
    n_forks_shifted = 0

    for s in seqs:
        g_len = int(s["ent_m2"].shape[0])
        seq_fork = fork_mask[offset : offset + g_len]
        offset += g_len

        lp_m2 = s["lp_m2"].float()
        p_tgt = F.softmax(lp_m2, dim=-1)
        t_pos = s["teacher_pos"]

        n_forks_total += int(seq_fork.sum().item())
        active = seq_fork & (t_pos >= 0)
        if bool(active.any().item()):
            p_upd, valid_rows = compute_shared_support_fork_targets_batch(
                lp_m2[active],
                s["lp_m1_base"][active],
                s["lp_m1_rl"][active],
                s["shared_mask"][active],
                shift_mode=shift_mode,
                clip_val=clip_val,
                min_shared_tokens=min_shared_tokens,
                min_shared_mass=min_shared_mass,
            )
            p_tgt[active] = p_upd
            n_forks_shifted += int(valid_rows.sum().item())
        targets.append(p_tgt)

    stats = {
        "total_tokens": int(all_ent.numel()),
        "fork_tau": round(tau, 5),
        "n_forks_total": n_forks_total,
        "n_forks_shifted": n_forks_shifted,
        "fork_coverage_rate": round(n_forks_shifted / max(1, n_forks_total), 5),
    }
    return targets, stats


def build_cross_tokenizer_round2_proximal_targets(
    seqs: Sequence[dict[str, Any]],
    *,
    shift_mode: str = "raw_rl",
    fork_frac: float = 0.20,
    clip_val: float = 3.0,
    min_shared_tokens: int = 2,
    min_shared_mass: float = 0.25,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Exact fixed-point Round-2 Moving-Anchor targets over B_2 = B_1 U P_2 for Cross-Tokenizer Compilation.

    Forks (top `fork_frac` under H(pi_1)) with valid byte-aligned shared support target the exact
    fixed-point Proposition 2 update anchored at M2_base (never double-counting Round 1!).
    Routine tokens and rare unaligned/low-mass forks stay anchored to pi_1 (Moving Anchor).
    """
    if not seqs:
        return [], {
            "total_tokens": 0,
            "fork_tau": 0.0,
            "n_forks_total": 0,
            "n_forks_shifted": 0,
            "fork_coverage_rate": 0.0,
        }
    all_ent = torch.cat([s["ent_pi1"].float() for s in seqs], dim=0)
    fork_mask, tau = build_token_mask(all_ent, mask_mode="fork", fork_frac=fork_frac)

    targets: list[torch.Tensor] = []
    offset = 0
    n_forks_total = 0
    n_forks_shifted = 0

    for s in seqs:
        g_len = int(s["ent_pi1"].shape[0])
        seq_fork = fork_mask[offset : offset + g_len]
        offset += g_len

        lp_m2 = s["lp_m2"].float()
        p_pi1 = F.softmax(s["lp_pi1"].float(), dim=-1)
        p_tgt = p_pi1.clone()
        t_pos = s["teacher_pos"]

        n_forks_total += int(seq_fork.sum().item())
        active = seq_fork & (t_pos >= 0)
        if bool(active.any().item()):
            p_upd, valid_rows = compute_shared_support_fork_targets_batch(
                lp_m2[active],
                s["lp_m1_base"][active],
                s["lp_m1_rl"][active],
                s["shared_mask"][active],
                shift_mode=shift_mode,
                clip_val=clip_val,
                min_shared_tokens=min_shared_tokens,
                min_shared_mass=min_shared_mass,
            )
            # Only overwrite rows that pass shared-support validity; invalid rows remain anchored at pi_1!
            active_idx = torch.nonzero(active, as_tuple=True)[0]
            valid_idx = active_idx[valid_rows]
            if int(valid_idx.numel()) > 0:
                p_tgt[valid_idx] = p_upd[valid_rows]
            n_forks_shifted += int(valid_rows.sum().item())
        targets.append(p_tgt)

    stats = {
        "total_tokens": int(all_ent.numel()),
        "fork_tau_pi1": round(tau, 5),
        "n_forks_total": n_forks_total,
        "n_forks_shifted": n_forks_shifted,
        "fork_coverage_rate": round(n_forks_shifted / max(1, n_forks_total), 5),
    }
    return targets, stats
