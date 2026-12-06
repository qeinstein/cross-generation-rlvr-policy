"""Cross-tokenizer UTF-8 byte-boundary alignment, fork-invariance audit, and offline compilation (Steps 6-8).

Implements:
  - Step 6: Tokenizer Invariance of Decision Forks audit (byte-boundary alignment rate &
    shared top-K probability mass on top-20% forks vs. routine 80% tokens).
  - Step 7 Variant A: Exact Shared-Support Fork Projection (Proposition 2 vocab-size invariant
    renormalization onto shared atomic top-K candidates S_t, routine-80% anchored to M2_base).
  - Step 7 Variant B: Offline Byte-Prefix Marginalization on Forks (exact chain-rule teacher
    scoring for non-atomic multi-subword student candidates on cached fork positions only).
"""

from __future__ import annotations

import gc
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .targets import build_token_mask, compute_delta_af


def build_teacher_bytes_to_id(teacher_tokenizer) -> dict[bytes, int]:
    """Map every non-special teacher token's decoded UTF-8 bytes to its canonical token ID."""
    vocab_size = len(teacher_tokenizer)
    special_ids = set(getattr(teacher_tokenizer, "all_special_ids", []) or [])
    mapping: dict[bytes, int] = {}
    for tid in range(vocab_size):
        if tid in special_ids:
            continue
        try:
            text = teacher_tokenizer.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        except TypeError:
            text = teacher_tokenizer.decode([tid], skip_special_tokens=False)
        if not text:
            continue
        b = text.encode("utf-8", errors="ignore")
        if b and b not in mapping:
            mapping[b] = tid
    return mapping


def decode_token_bytes(tokenizer, token_id: int) -> bytes:
    """Decode a single token ID into its exact UTF-8 bytes."""
    try:
        text = tokenizer.decode([int(token_id)], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    except TypeError:
        text = tokenizer.decode([int(token_id)], skip_special_tokens=False)
    return text.encode("utf-8", errors="ignore")


def compute_cumulative_byte_offsets(tokenizer, token_ids: Sequence[int]) -> tuple[str, list[int]]:
    """Compute exact cumulative UTF-8 byte end-offsets for each token in `token_ids`.

    Uses fast incremental decoding of prefix slices so BPE/SentencePiece leading-space
    merges are respected identically to full-string decoding.
    """
    ids = [int(t) for t in token_ids]
    try:
        full_text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    except TypeError:
        full_text = tokenizer.decode(ids, skip_special_tokens=False)

    # Fast path: use Rust offset_mapping if re-encoding reproduces the exact token sequence
    try:
        enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
        if list(enc["input_ids"]) == ids and "offset_mapping" in enc:
            char_to_byte = _build_char_to_byte_map(full_text)
            ends = [char_to_byte[end_c] for (_, end_c) in enc["offset_mapping"]]
            return full_text, ends
    except Exception:
        pass

    # Exact fallback: decode token prefixes
    ends = []
    for i in range(len(ids)):
        try:
            pref = tokenizer.decode(ids[: i + 1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        except TypeError:
            pref = tokenizer.decode(ids[: i + 1], skip_special_tokens=False)
        ends.append(len(pref.encode("utf-8")))
    return full_text, ends


def _build_char_to_byte_map(text: str) -> list[int]:
    """Map character index i in [0, len(text)] to UTF-8 byte offset."""
    out = [0] * (len(text) + 1)
    acc = 0
    for idx, ch in enumerate(text):
        acc += len(ch.encode("utf-8"))
        out[idx + 1] = acc
    return out


def align_sequence_byte_boundaries(
    student_tokenizer,
    teacher_tokenizer,
    student_ids: Sequence[int],
    p_len: int,
    g_len: int,
) -> dict[str, Any]:
    """Align student response token positions to exact UTF-8 byte boundaries in teacher tokenizer.

    For each response step t in [0, g_len - 1], student predicts token `student_ids[p_len + t]`
    conditioned on prefix `student_ids[:p_len + t]`. That prefix ends at UTF-8 byte offset
    `stu_ends[p_len + t - 1]`. Position t is byte-aligned iff the teacher tokenization of the
    same string has a token ending at that exact same UTF-8 byte offset `u`, so teacher logits
    at index `u` condition on the exact same prefix string.
    """
    # Strip leading BOS token so cross-family special token strings (e.g. <|begin_of_text|>)
    # do not get re-tokenized as literal text by the teacher tokenizer.
    stu_list = [int(t) for t in student_ids]
    stu_bos = getattr(student_tokenizer, "bos_token_id", None)
    bos_shift = 1 if (stu_bos is not None and stu_list and stu_list[0] == stu_bos and p_len > 1) else 0
    text_stu_ids = stu_list[bos_shift:]
    adj_p_len = p_len - bos_shift

    full_text, stu_ends = compute_cumulative_byte_offsets(student_tokenizer, text_stu_ids)
    tea_text_ids = teacher_tokenizer.encode(full_text, add_special_tokens=False)
    _, tea_ends = compute_cumulative_byte_offsets(teacher_tokenizer, tea_text_ids)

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

    # teacher_pos[t] = u (>=0) if student response step t is byte-aligned, else -1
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


def audit_tokenizer_invariance(
    seqs: Sequence[dict[str, Any]],
    student_tokenizer,
    teacher_tokenizer,
    *,
    fork_frac: float = 0.20,
    teacher_bytes_to_id: dict[bytes, int] | None = None,
) -> dict[str, float]:
    """Step 6: Measure UTF-8 byte-boundary alignment and shared top-K mass on forks vs routine tokens."""
    t_map = teacher_bytes_to_id if teacher_bytes_to_id is not None else build_teacher_bytes_to_id(teacher_tokenizer)

    all_ent = torch.cat([s["ent_m2"].float() for s in seqs], dim=0)
    fork_mask, tau = build_token_mask(all_ent, mask_mode="fork", fork_frac=fork_frac)

    # Cache student token ID -> whether its UTF-8 string exists atomically in teacher vocab
    stu_atomic_cache: dict[int, bool] = {}

    aligned_flags: list[bool] = []
    shared_masses: list[float] = []
    shared_fracs: list[float] = []

    for s in seqs:
        if "teacher_pos" not in s:
            al = align_sequence_byte_boundaries(
                student_tokenizer, teacher_tokenizer, s["ids"].tolist(), s["p_len"], s["g_len"]
            )
            t_pos = al["teacher_pos"]
        else:
            t_pos = s["teacher_pos"]

        top_idx = s["top_idx"]  # (g_len, K)
        p_m2 = F.softmax(s["lp_m2"].float(), dim=-1)  # (g_len, K)
        g_len, K = top_idx.shape

        for t in range(g_len):
            is_al = bool(int(t_pos[t].item()) >= 0)
            aligned_flags.append(is_al)
            row_ids = top_idx[t].tolist()
            row_p = p_m2[t].tolist()
            mass = 0.0
            n_shared = 0
            for vid, prob in zip(row_ids, row_p):
                if vid not in stu_atomic_cache:
                    stu_atomic_cache[vid] = decode_token_bytes(student_tokenizer, vid) in t_map
                if stu_atomic_cache[vid]:
                    mass += prob
                    n_shared += 1
            shared_masses.append(mass)
            shared_fracs.append(n_shared / max(1, K))

    al_arr = np.asarray(aligned_flags, dtype=np.float64)
    mass_arr = np.asarray(shared_masses, dtype=np.float64)
    frac_arr = np.asarray(shared_fracs, dtype=np.float64)
    fm = fork_mask.numpy()
    rm = ~fm

    return {
        "total_tokens": int(len(al_arr)),
        "fork_tau": round(tau, 5),
        "byte_alignment_rate_all": round(float(al_arr.mean()), 5),
        "byte_alignment_rate_forks": round(float(al_arr[fm].mean()), 5),
        "byte_alignment_rate_routine": round(float(al_arr[rm].mean()), 5),
        "shared_atomic_mass_all": round(float(mass_arr.mean()), 5),
        "shared_atomic_mass_forks": round(float(mass_arr[fm].mean()), 5),
        "shared_atomic_mass_routine": round(float(mass_arr[rm].mean()), 5),
        "shared_atomic_topk_frac_forks": round(float(frac_arr[fm].mean()), 5),
        "shared_atomic_topk_frac_routine": round(float(frac_arr[rm].mean()), 5),
    }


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
    """Variant A (Proposition 2): Vocab-size-invariant shared-support renormalization on S_t.

    Renormalizes M2_base, M1_base, and M1_RL onto the shared support S_t so differences in
    vocabulary size (|V_1| != |V_2|) and unshared partition mass cancel identically.
    Non-shared candidates outside S_t receive zero shift (Delta = 0).
    """
    p_m2 = F.softmax(lp_m2_row.float(), dim=-1)
    n_shared = int(shared_mask_row.sum().item())
    if n_shared < min_shared_tokens:
        return p_m2

    shared_mass = float(p_m2[shared_mask_row].sum().item())
    if shared_mass < min_shared_mass:
        return p_m2

    # Renormalize all three distributions strictly onto S_t (strictly invariant to |V_1| vs |V_2|)
    s_lp_m2 = F.log_softmax(lp_m2_row[shared_mask_row].float(), dim=-1)
    s_lp_m1b = F.log_softmax(lp_m1_base_row[shared_mask_row].float(), dim=-1)
    s_lp_m1r = F.log_softmax(lp_m1_rl_row[shared_mask_row].float(), dim=-1)

    d_rl, _, d_af = compute_delta_af(
        s_lp_m2.unsqueeze(0), s_lp_m1b.unsqueeze(0), s_lp_m1r.unsqueeze(0), clip_val=clip_val
    )
    shift_s = d_af.squeeze(0) if shift_mode == "af" else d_rl.squeeze(0)

    # Exact mass-preserving conditional update:
    #   p_tgt(v) = P_2(S_t) * p_tilde_tgt(v | S_t)  for v in S_t
    #   p_tgt(v) = p_2(v)                           for v not in S_t
    # Keeps non-shared token probabilities strictly untouched and sums to 1 identically.
    p_cond_tgt = F.softmax(s_lp_m2 + shift_s, dim=-1)
    p_tgt = p_m2.clone()
    p_tgt[shared_mask_row] = shared_mass * p_cond_tgt
    return p_tgt / p_tgt.sum().clamp_min(1e-12)


@torch.inference_mode()
def score_multitoken_candidates_bpm_batched(
    teacher_model: nn.Module,
    prefix_teacher_ids: torch.Tensor,
    first_step_logprobs: torch.Tensor,
    cand_teacher_ids_list: Sequence[Sequence[int]],
    *,
    pad_token_id: int = 0,
    device: str = "cuda",
) -> list[float]:
    """Variant B (batched): Exact offline chain-rule log-probs for multiple multi-subword candidates.

    Runs a single batched forward pass for all candidates with length >= 2 at fork position u.
    """
    results: list[float] = [-1e9] * len(cand_teacher_ids_list)
    multi_items: list[tuple[int, Sequence[int]]] = []
    for idx, cids in enumerate(cand_teacher_ids_list):
        if not cids:
            continue
        lp0 = float(first_step_logprobs[int(cids[0])].item())
        results[idx] = lp0
        if len(cids) >= 2:
            multi_items.append((idx, cids))

    if not multi_items:
        return results

    base_len = int(prefix_teacher_ids.numel())
    pref_cpu = prefix_teacher_ids.cpu()
    max_l = max(base_len + len(cids) - 1 for _, cids in multi_items)
    inp = torch.full((len(multi_items), max_l), pad_token_id, dtype=torch.long, device=device)
    msk = torch.zeros((len(multi_items), max_l), dtype=torch.long, device=device)
    for bi, (_, cids) in enumerate(multi_items):
        cont = torch.tensor(list(cids[:-1]), dtype=torch.long)
        seq = torch.cat([pref_cpu, cont], dim=0)
        L = int(seq.numel())
        inp[bi, :L] = seq.to(device)
        msk[bi, :L] = 1

    out = teacher_model(input_ids=inp, attention_mask=msk)
    logits = out.logits if hasattr(out, "logits") else out
    for bi, (orig_idx, cids) in enumerate(multi_items):
        lp_total = results[orig_idx]
        for j in range(1, len(cids)):
            pos = base_len + j - 1
            lp_j = F.log_softmax(logits[bi, pos].float(), dim=-1)
            lp_total += float(lp_j[int(cids[j])].item())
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


@torch.inference_mode()
def cache_cross_tokenizer_teacher_on_forks(
    teacher_model_id: str,
    seqs: list[dict[str, Any]],
    student_tokenizer,
    teacher_tokenizer,
    *,
    key: str,
    fork_frac: float = 0.20,
    use_bpm: bool = False,
    bpm_min_prob: float = 0.01,
    device: str = "cuda",
) -> None:
    """Load ONE cross-tokenizer teacher in bf16 and score all byte-aligned fork positions.

    Variant A (`use_bpm=False`): gathers teacher log-probs for all atomic shared candidates in S_t.
    Variant B (`use_bpm=True`): additionally scores non-atomic multi-subword candidates on forks
    via exact offline chain-rule continuation (`score_multitoken_candidate_bpm`).
    """
    from transformers import AutoModelForCausalLM

    t_map = build_teacher_bytes_to_id(teacher_tokenizer)
    all_ent = torch.cat([s["ent_m2"].float() for s in seqs], dim=0)
    fork_mask, _ = build_token_mask(all_ent, mask_mode="fork", fork_frac=fork_frac)

    # Precompute byte-boundary alignments once per sequence
    for s in seqs:
        if "teacher_ids" not in s:
            al = align_sequence_byte_boundaries(
                student_tokenizer, teacher_tokenizer, s["ids"].tolist(), s["p_len"], s["g_len"]
            )
            s["teacher_ids"] = al["teacher_ids"]
            s["teacher_pos"] = al["teacher_pos"]

    mdl = AutoModelForCausalLM.from_pretrained(
        teacher_model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)
    mdl.eval()

    stu_bytes_cache: dict[int, bytes] = {}
    stu_tids_cache: dict[int, list[int]] = {}

    offset = 0
    for s in seqs:
        g_len = int(s["g_len"])
        seq_fork = fork_mask[offset : offset + g_len]
        offset += g_len

        top_idx = s["top_idx"]  # (g_len, K)
        K = int(top_idx.shape[1])
        t_ids = s["teacher_ids"]
        t_pos = s["teacher_pos"]

        lp_out = torch.full((g_len, K), -1e9, dtype=torch.float32)
        valid_mask = torch.zeros((g_len, K), dtype=torch.bool)

        if int(t_ids.numel()) == 0:
            s[key] = lp_out
            s["shared_mask"] = valid_mask
            continue

        logits = mdl(input_ids=t_ids.unsqueeze(0).to(device)).logits[0]  # (L_tea, V_tea)

        for t in range(g_len):
            if not bool(seq_fork[t].item()):
                continue
            u = int(t_pos[t].item())
            if u < 0 or u >= int(logits.shape[0]):
                continue
            lp_u = F.log_softmax(logits[u].float(), dim=-1)
            row_ids = top_idx[t].tolist()
            row_p = F.softmax(s["lp_m2"][t].float(), dim=-1).tolist()

            bpm_indices: list[int] = []
            bpm_cands: list[list[int]] = []

            for k_i, (vid, prob) in enumerate(zip(row_ids, row_p)):
                if vid not in stu_bytes_cache:
                    stu_bytes_cache[vid] = decode_token_bytes(student_tokenizer, vid)
                b_v = stu_bytes_cache[vid]
                if not b_v:
                    continue
                if b_v in t_map:
                    lp_out[t, k_i] = float(lp_u[t_map[b_v]].item())
                    valid_mask[t, k_i] = True
                elif use_bpm and prob >= bpm_min_prob:
                    if vid not in stu_tids_cache:
                        txt = b_v.decode("utf-8", errors="ignore")
                        stu_tids_cache[vid] = teacher_tokenizer.encode(txt, add_special_tokens=False) if txt else []
                    cand_tids = stu_tids_cache[vid]
                    if cand_tids:
                        bpm_indices.append(k_i)
                        bpm_cands.append(cand_tids)

            if bpm_cands:
                tea_pad = teacher_tokenizer.pad_token_id if teacher_tokenizer.pad_token_id is not None else 0
                bpm_scores = score_multitoken_candidates_bpm_batched(
                    mdl, t_ids[: u + 1], lp_u, bpm_cands, pad_token_id=tea_pad, device=device
                )
                for k_i, sc in zip(bpm_indices, bpm_scores):
                    lp_out[t, k_i] = sc
                    valid_mask[t, k_i] = True

        s[key] = lp_out
        if "shared_mask" not in s:
            s["shared_mask"] = valid_mask
        else:
            s["shared_mask"] = s["shared_mask"] & valid_mask

    del mdl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_cross_tokenizer_targets(
    seqs: Sequence[dict[str, Any]],
    *,
    shift_mode: str = "af",
    fork_frac: float = 0.20,
    clip_val: float = 3.0,
    min_shared_tokens: int = 2,
    min_shared_mass: float = 0.25,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Build per-sequence top-K target probabilities for Cross-Tokenizer Offline Fork Compilation."""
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
        lp_m1b = s["lp_m1_base"].float()
        lp_m1r = s["lp_m1_rl"].float()
        sh_mask = s["shared_mask"]
        t_pos = s["teacher_pos"]

        p_rows = []
        for t in range(g_len):
            if bool(seq_fork[t].item()):
                n_forks_total += 1
                if int(t_pos[t].item()) >= 0:
                    p_t = compute_shared_support_fork_target(
                        lp_m2[t],
                        lp_m1b[t],
                        lp_m1r[t],
                        sh_mask[t],
                        shift_mode=shift_mode,
                        clip_val=clip_val,
                        min_shared_tokens=min_shared_tokens,
                        min_shared_mass=min_shared_mass,
                    )
                    if int(sh_mask[t].sum().item()) >= min_shared_tokens:
                        n_forks_shifted += 1
                    p_rows.append(p_t)
                    continue
            # Routine 80% tokens (and any unaligned fork) stay strictly anchored to M2_base
            p_rows.append(F.softmax(lp_m2[t], dim=-1))
        targets.append(torch.stack(p_rows, dim=0))

    stats = {
        "total_tokens": int(all_ent.numel()),
        "fork_tau": round(tau, 5),
        "n_forks_total": n_forks_total,
        "n_forks_shifted": n_forks_shifted,
        "fork_coverage_rate": round(n_forks_shifted / max(1, n_forks_total), 5),
    }
    return targets, stats
