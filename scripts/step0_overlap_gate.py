# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.4.0",
#   "transformers>=4.51.0",
#   "datasets>=3.0.0",
#   "accelerate>=1.0.0",
#   "huggingface_hub>=0.30.0",
#   "sympy>=1.13.0",
#   "numpy>=1.26.0",
# ]
# ///
"""
Step 0 Falsification Gate (~$1.25 / 15-30 min on 1x A100 80GB):
Measures Pretraining-RL Overlap vs. Temperature-Sharpening Null (Delta_temp),
Magnitude Ratio |Delta_Gen|/|Delta_RL|, Off-Policy Teacher Prefix Drift (SCOUT),
and Cold-Start-Hard Pass@k gap before committing training compute.
"""

import argparse
import json
import math
import os
import re
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# Minimal, self-contained MATH answer extraction & equivalence grading
# ---------------------------------------------------------------------------

def extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return None


def normalize_answer(ans: str | None) -> str:
    if not ans:
        return ""
    s = ans.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\$", "").replace("$", "").replace(",", "").replace(" ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return s.strip(".")


def answers_match(pred: str | None, gold: str) -> bool:
    p = normalize_answer(pred)
    g = normalize_answer(gold)
    if not p:
        return False
    if p == g:
        return True
    try:
        import sympy as sp
        from sympy.parsing.latex import parse_latex  # optional if antlr present
        pe = parse_latex(p)
        ge = parse_latex(g)
        return bool(sp.simplify(pe - ge) == 0)
    except Exception:
        pass
    try:
        # Simple numeric fallback (integers, decimals, simple fractions)
        def to_float(x: str) -> float | None:
            m = re.fullmatch(r"-?\\frac\{(-?\d+)\}\{(-?\d+)\}", x)
            if m:
                val = float(m.group(1)) / float(m.group(2))
                return -val if x.startswith("-") else val
            return float(x)

        pf, gf = to_float(p), to_float(g)
        if pf is not None and gf is not None:
            return math.isclose(pf, gf, rel_tol=1e-4, abs_tol=1e-4)
    except Exception:
        pass
    return False


def format_math_prompt(problem: str) -> str:
    return (
        "Solve the following math problem step by step. "
        "Put your final answer within \\boxed{}.\n\n"
        f"Problem: {problem}\n\nSolution:"
    )


# ---------------------------------------------------------------------------
# Tokenizer shared-vocabulary intersection check
# ---------------------------------------------------------------------------

def build_shared_vocab_mask(tok_a, tok_b) -> tuple[torch.Tensor, dict]:
    va = tok_a.get_vocab()
    vb = tok_b.get_vocab()
    inv_a = {i: t for t, i in va.items()}
    inv_b = {i: t for t, i in vb.items()}
    max_id = min(max(inv_a.keys()), max(inv_b.keys())) + 1
    shared = []
    mismatched_sample = []
    for i in range(max_id):
        ta, tb = inv_a.get(i), inv_b.get(i)
        if ta is not None and ta == tb:
            shared.append(True)
        else:
            shared.append(False)
            if len(mismatched_sample) < 10:
                mismatched_sample.append((i, ta, tb))
    mask = torch.tensor(shared, dtype=torch.bool)
    stats = {
        "len_tok_a": len(va),
        "len_tok_b": len(vb),
        "checked_range": max_id,
        "shared_exact_id_count": int(mask.sum().item()),
        "shared_fraction": float(mask.float().mean().item()),
        "mismatched_examples": mismatched_sample,
    }
    return mask, stats


# ---------------------------------------------------------------------------
# Batched rollout generation
# ---------------------------------------------------------------------------

@torch.inference_mode()
def generate_rollouts(
    model_id: str,
    prompts: list[str],
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    batch_size: int,
    device: str,
) -> tuple[list[list[str]], float]:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)
    model.eval()

    flat_prompts = [p for p in prompts for _ in range(num_samples)]
    flat_outputs: list[str] = []

    for start in range(0, len(flat_prompts), batch_size):
        batch_p = flat_prompts[start : start + batch_size]
        enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature if temperature > 0 else None,
            top_p=0.95 if temperature > 0 else None,
            pad_token_id=tok.pad_token_id,
        )
        gen_ids = out[:, in_len:]
        texts = tok.batch_decode(gen_ids, skip_special_tokens=True)
        flat_outputs.extend(texts)

    del model
    torch.cuda.empty_cache()
    elapsed = time.time() - t0

    grouped = [
        flat_outputs[i * num_samples : (i + 1) * num_samples]
        for i in range(len(prompts))
    ]
    return grouped, elapsed


# ---------------------------------------------------------------------------
# Exact token-level log-prob & entropy scoring over shared vocabulary V_cap
# ---------------------------------------------------------------------------

@torch.inference_mode()
def score_sequences_with_model(
    model,
    prompt_texts: list[str],
    response_texts: list[str],
    ref_tokenizer,
    shared_vocab_size: int,
    shared_mask_np: np.ndarray,
    batch_size: int,
    device: str,
    compute_temp_curve: list[float] | None = None,
) -> dict:
    """
    Tokenizes (prompt + response) with ref_tokenizer (guaranteed shared IDs),
    runs forward pass on an already-loaded model, and returns per-token:
      - sampled_logp: log pi(y_t | s_t) normalized over V_cap
      - entropy: H(pi(. | s_t)) over V_cap
      - pos: token position within response
      - temp_logp / temp_entropy (optional, for M1_base sharpening null)
    """
    shared_mask_t = torch.from_numpy(shared_mask_np).to(device)
    pad_id = ref_tokenizer.pad_token_id if ref_tokenizer.pad_token_id is not None else ref_tokenizer.eos_token_id

    all_logp = []
    all_ent = []
    all_pos = []
    all_temp_logp = {T: [] for T in (compute_temp_curve or [])}
    all_temp_ent = {T: [] for T in (compute_temp_curve or [])}

    # Pre-tokenize pairs
    encoded_pairs = []
    for p, r in zip(prompt_texts, response_texts):
        p_ids = ref_tokenizer.encode(p, add_special_tokens=False)
        r_ids = ref_tokenizer.encode(r, add_special_tokens=False)
        if len(r_ids) == 0:
            continue
        full_ids = (p_ids + r_ids)[:1536]
        r_start = len(p_ids)
        if r_start >= len(full_ids):
            continue
        encoded_pairs.append((full_ids, r_start))

    for start in range(0, len(encoded_pairs), batch_size):
        batch = encoded_pairs[start : start + batch_size]
        max_len = max(len(x[0]) for x in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
        for bi, (ids, _) in enumerate(batch):
            input_ids[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            attn_mask[bi, : len(ids)] = 1

        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
        # Restrict logits to shared vocab range & mask non-shared IDs to -inf
        logits = logits[:, :, :shared_vocab_size].float()
        logits.masked_fill_(~shared_mask_t.view(1, 1, -1), float("-inf"))

        for bi, (ids, r_start) in enumerate(batch):
            seq_len = len(ids)
            # Predict token at index t from logits at index t-1
            pred_logits = logits[bi, r_start - 1 : seq_len - 1, :]  # [L, V]
            target_ids = input_ids[bi, r_start:seq_len]  # [L]
            valid = (target_ids < shared_vocab_size) & shared_mask_t[target_ids.clamp(max=shared_vocab_size - 1)]
            if valid.sum() == 0:
                continue

            pred_logits = pred_logits[valid]
            target_ids = target_ids[valid]
            positions = torch.arange(seq_len - r_start, device=device)[valid]

            log_probs = F.log_softmax(pred_logits, dim=-1)
            probs = log_probs.exp()
            # Avoid 0 * -inf = nan on masked vocab entries
            ent = -(probs * torch.where(probs > 0, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)
            tok_logp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

            all_logp.append(tok_logp.cpu().numpy())
            all_ent.append(ent.cpu().numpy())
            all_pos.append(positions.cpu().numpy())

            if compute_temp_curve:
                for T in compute_temp_curve:
                    lp_t = F.log_softmax(pred_logits / T, dim=-1)
                    pr_t = lp_t.exp()
                    ent_t = -(pr_t * torch.where(pr_t > 0, lp_t, torch.zeros_like(lp_t))).sum(dim=-1)
                    tok_lp_t = lp_t.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                    all_temp_logp[T].append(tok_lp_t.cpu().numpy())
                    all_temp_ent[T].append(ent_t.cpu().numpy())

    out = {
        "logp": np.concatenate(all_logp) if all_logp else np.array([]),
        "entropy": np.concatenate(all_ent) if all_ent else np.array([]),
        "pos": np.concatenate(all_pos) if all_pos else np.array([]),
    }
    if compute_temp_curve:
        out["temp_logp"] = {T: np.concatenate(v) for T, v in all_temp_logp.items() if v}
        out["temp_entropy"] = {T: np.concatenate(v) for T, v in all_temp_ent.items() if v}
    return out


# ---------------------------------------------------------------------------
# Overlap, Sharpening Null, Magnitude Ratio & Fork Stratification Analytics
# ---------------------------------------------------------------------------

def compute_overlap_metrics(
    logp_m1_base: np.ndarray,
    logp_m1_rl: np.ndarray,
    logp_m2_base: np.ndarray,
    ent_m1_base: np.ndarray,
    ent_m2_base: np.ndarray,
    temp_logp_map: dict[float, np.ndarray],
    temp_ent_map: dict[float, np.ndarray],
    positions: np.ndarray,
) -> dict:
    delta_rl = logp_m1_rl - logp_m1_base
    delta_gen = logp_m2_base - logp_m1_base

    # Pick temperature T* whose mean entropy on M1_base is closest to M2_base's mean entropy
    target_ent = float(np.mean(ent_m2_base))
    best_T = min(temp_ent_map.keys(), key=lambda T: abs(float(np.mean(temp_ent_map[T])) - target_ent))
    delta_temp = temp_logp_map[best_T] - logp_m1_base

    def _subset_stats(mask: np.ndarray) -> dict:
        d_rl = delta_rl[mask]
        d_gen = delta_gen[mask]
        d_tmp = delta_temp[mask]
        if len(d_rl) == 0:
            return {}

        abs_rl = np.abs(d_rl)
        abs_gen = np.abs(d_gen)
        sign_rl = np.sign(d_rl)

        aligned_gen = np.maximum(0.0, sign_rl * d_gen)
        aligned_tmp = np.maximum(0.0, sign_rl * d_tmp)

        absorbed_gen = np.minimum(abs_rl, aligned_gen)
        absorbed_tmp = np.minimum(abs_rl, aligned_tmp)

        denom = float(np.sum(abs_rl)) + 1e-12
        frac_gen = float(np.sum(absorbed_gen) / denom)
        frac_tmp = float(np.sum(absorbed_tmp) / denom)

        # Res-OPD residual shift
        d_res = sign_rl * np.maximum(0.0, abs_rl - aligned_gen)
        zeroed_frac = float(np.mean(d_res == 0.0))
        sign_agree_frac = float(np.mean((d_rl * d_gen) > 0))
        # Among sign-agreeing tokens, fraction completely zeroed (|d_gen| >= |d_rl|)
        agree_mask = (d_rl * d_gen) > 0
        swamped_given_agree = float(np.mean(abs_gen[agree_mask] >= abs_rl[agree_mask])) if np.any(agree_mask) else 0.0

        corr_gen = float(np.corrcoef(d_rl, d_gen)[0, 1]) if np.std(d_rl) > 0 and np.std(d_gen) > 0 else 0.0
        corr_tmp = float(np.corrcoef(d_rl, d_tmp)[0, 1]) if np.std(d_rl) > 0 and np.std(d_tmp) > 0 else 0.0

        return {
            "n_tokens": int(len(d_rl)),
            "mean_abs_delta_rl": float(np.mean(abs_rl)),
            "mean_abs_delta_gen": float(np.mean(abs_gen)),
            "median_abs_ratio_gen_over_rl": float(np.median(abs_gen / (abs_rl + 1e-6))),
            "mean_abs_delta_res": float(np.mean(np.abs(d_res))),
            "res_over_rl_norm_ratio": float(np.mean(np.abs(d_res)) / (np.mean(abs_rl) + 1e-12)),
            "absorbed_frac_gen": frac_gen,
            "absorbed_frac_temp_null": frac_tmp,
            "excess_absorption_over_null": frac_gen - frac_tmp,
            "corr_rl_gen": corr_gen,
            "corr_rl_temp_null": corr_tmp,
            "sign_agreement_frac": sign_agree_frac,
            "res_zeroed_frac": zeroed_frac,
            "swamped_given_sign_agree": swamped_given_agree,
        }

    # Stratify into bottom 80% routine execution tokens vs top 20% high-entropy forks
    ent_thresh = float(np.quantile(ent_m1_base, 0.80))
    all_mask = np.ones_like(delta_rl, dtype=bool)
    routine_mask = ent_m1_base < ent_thresh
    fork_mask = ent_m1_base >= ent_thresh

    # Prefix-length buckets (SCOUT check: teacher surprise & delta_rl std vs length)
    len_buckets = {}
    for lo, hi in [(0, 128), (128, 256), (256, 512), (512, 1024)]:
        bm = (positions >= lo) & (positions < hi)
        if np.any(bm):
            len_buckets[f"{lo}-{hi}"] = {
                "n_tokens": int(bm.sum()),
                "m1_rl_nll": float(-np.mean(logp_m1_rl[bm])),
                "m2_base_nll": float(-np.mean(logp_m2_base[bm])),
                "delta_rl_std": float(np.std(delta_rl[bm])),
                "absorbed_frac_gen": float(
                    np.sum(np.minimum(np.abs(delta_rl[bm]), np.maximum(0.0, np.sign(delta_rl[bm]) * delta_gen[bm])))
                    / (np.sum(np.abs(delta_rl[bm])) + 1e-12)
                ),
            }

    return {
        "m1_base_mean_entropy": float(np.mean(ent_m1_base)),
        "m2_base_mean_entropy": target_ent,
        "matched_null_T": float(best_T),
        "matched_null_mean_entropy": float(np.mean(temp_ent_map[best_T])),
        "fork_entropy_80pct_threshold": ent_thresh,
        "all_tokens": _subset_stats(all_mask),
        "routine_80pct": _subset_stats(routine_mask),
        "forks_top20pct": _subset_stats(fork_mask),
        "by_prefix_length": len_buckets,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m1-base", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--m1-rl", default="hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo")
    parser.add_argument("--m2-same", default="Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--m2-cross", default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--num-problems", type=int, default=120)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--gen-batch-size", type=int, default=64)
    parser.add_argument("--score-batch-size", type=int, default=16)
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--hf-upload-path", default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()

    print(f"[Step 0] Device={device}, GPU={torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}")

    # 1. Load stratified MATH-500 subset (equal count per level 1..5)
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_level = defaultdict(list)
    for row in ds:
        by_level[int(row["level"])].append(row)
    per_level = max(1, args.num_problems // 5)
    selected = []
    for lvl in sorted(by_level.keys()):
        selected.extend(by_level[lvl][:per_level])
    prompts = [format_math_prompt(r["problem"]) for r in selected]
    golds = [r["answer"] for r in selected]
    levels = [int(r["level"]) for r in selected]
    print(f"[Step 0] Loaded {len(selected)} MATH-500 problems across levels 1..5 ({per_level}/level)")

    # 2. Verify shared vocabulary intersection
    tok_m1 = AutoTokenizer.from_pretrained(args.m1_base, trust_remote_code=True)
    tok_m2_cross = AutoTokenizer.from_pretrained(args.m2_cross, trust_remote_code=True)
    shared_mask_t, vocab_stats = build_shared_vocab_mask(tok_m1, tok_m2_cross)
    shared_vocab_size = len(shared_mask_t)
    shared_mask_np = shared_mask_t.numpy()
    print("[Step 0] Vocab intersection:", json.dumps(vocab_stats, indent=2))

    # 3. Generate rollouts from M1_RL, (optional) M2_same, and M2_cross for Pass@k & Cold-Start audit
    target_labels = ["m2_cross"] if not args.m2_same else ["m2_same", "m2_cross"]
    gen_specs = [("m1_rl", args.m1_rl)] + ([("m2_same", args.m2_same)] if args.m2_same else []) + [("m2_cross", args.m2_cross)]
    rollouts = {}
    gen_times = {}
    pass_rates = {}
    for label, mid in gen_specs:
        print(f"[Step 0] Generating {len(prompts)}x{args.num_samples} rollouts for {label} ({mid})...")
        outs, dt = generate_rollouts(
            mid, prompts, args.num_samples, args.max_new_tokens, 0.7, args.gen_batch_size, device
        )
        rollouts[label] = outs
        gen_times[label] = round(dt, 1)
        correct_counts = [
            sum(answers_match(extract_boxed(resp), g) for resp in resps)
            for resps, g in zip(outs, golds)
        ]
        pass_rates[label] = correct_counts
        p1 = float(np.mean([c / args.num_samples for c in correct_counts]))
        pk = float(np.mean([1.0 if c > 0 else 0.0 for c in correct_counts]))
        hard_idx = [i for i, l in enumerate(levels) if l >= 4]
        p1_h = float(np.mean([correct_counts[i] / args.num_samples for i in hard_idx]))
        pk_h = float(np.mean([1.0 if correct_counts[i] > 0 else 0.0 for i in hard_idx]))
        print(f"  -> {label}: {dt:.1f}s | avg@{args.num_samples}={p1:.3f}, Pass@{args.num_samples}={pk:.3f} | Hard(L4-5) avg={p1_h:.3f}, Pass@k={pk_h:.3f}")

    # Cold-start-hard counts: Pass@k(M2) == 0 and Pass@k(M1_RL) > 0
    cold_start_summary = {}
    for target_label in target_labels:
        c_m1 = pass_rates["m1_rl"]
        c_m2 = pass_rates[target_label]
        cold_all = sum(1 for a, b in zip(c_m1, c_m2) if b == 0 and a > 0)
        both_zero = sum(1 for a, b in zip(c_m1, c_m2) if b == 0 and a == 0)
        m2_only = sum(1 for a, b in zip(c_m1, c_m2) if b > 0 and a == 0)
        cold_l45 = sum(1 for a, b, l in zip(c_m1, c_m2, levels) if l >= 4 and b == 0 and a > 0)
        cold_start_summary[target_label] = {
            "total_problems": len(selected),
            "m1_avg_at_k": float(np.mean([c / args.num_samples for c in c_m1])),
            "m2_avg_at_k": float(np.mean([c / args.num_samples for c in c_m2])),
            "m1_pass_at_k": float(np.mean([c > 0 for c in c_m1])),
            "m2_pass_at_k": float(np.mean([c > 0 for c in c_m2])),
            "cold_start_hard_count": cold_all,
            "cold_start_hard_frac": cold_all / len(selected),
            "cold_start_hard_L4_5_count": cold_l45,
            "m2_beats_m1_zero_count": m2_only,
            "both_zero_count": both_zero,
        }

    # 4. Score rollouts (2 samples per problem = 240 traces per rollout source).
    # Load each model ONCE and score only the trace sets it is needed for.
    temp_grid = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.92, 1.0]
    all_sources = ["m1_rl"] + target_labels
    trace_sets = {}
    for source_label in all_sources:
        p_flat, r_flat = [], []
        for p, resps in zip(prompts, rollouts[source_label]):
            for r in resps[:2]:
                p_flat.append(p)
                r_flat.append(r)
        trace_sets[source_label] = (p_flat, r_flat)

    scored = {src: {} for src in all_sources}
    score_plan = [
        ("m1_base", args.m1_base, all_sources, temp_grid),
        ("m1_rl", args.m1_rl, all_sources, None),
    ]
    if args.m2_same:
        score_plan.append(("m2_same", args.m2_same, ["m1_rl", "m2_same"], None))
    score_plan.append(("m2_cross", args.m2_cross, ["m1_rl", "m2_cross"], None))
    for model_label, model_id, needed_sources, t_grid in score_plan:
        print(f"[Step 0] Loading {model_label} ({model_id}) once to score {needed_sources}...")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
        ).to(device)
        model.eval()
        for src in needed_sources:
            p_flat, r_flat = trace_sets[src]
            scored[src][model_label] = score_sequences_with_model(
                model, p_flat, r_flat, tok_m1, shared_vocab_size, shared_mask_np,
                args.score_batch_size, device, compute_temp_curve=t_grid
            )
        del model
        torch.cuda.empty_cache()

    # 5. Compute overlap metrics vs. sharpening null on BOTH on-policy M2 rollouts and M1 rollouts
    overlap_results = {}
    for target_label in target_labels:
        overlap_results[f"{target_label}_on_m2_rollouts"] = compute_overlap_metrics(
            scored[target_label]["m1_base"]["logp"],
            scored[target_label]["m1_rl"]["logp"],
            scored[target_label][target_label]["logp"],
            scored[target_label]["m1_base"]["entropy"],
            scored[target_label][target_label]["entropy"],
            scored[target_label]["m1_base"]["temp_logp"],
            scored[target_label]["m1_base"]["temp_entropy"],
            scored[target_label]["m1_base"]["pos"],
        )
        overlap_results[f"{target_label}_on_m1_rollouts"] = compute_overlap_metrics(
            scored["m1_rl"]["m1_base"]["logp"],
            scored["m1_rl"]["m1_rl"]["logp"],
            scored["m1_rl"][target_label]["logp"],
            scored["m1_rl"]["m1_base"]["entropy"],
            scored["m1_rl"][target_label]["entropy"],
            scored["m1_rl"]["m1_base"]["temp_logp"],
            scored["m1_rl"]["m1_base"]["temp_entropy"],
            scored["m1_rl"]["m1_base"]["pos"],
        )

    total_sec = time.time() - t_start
    report = {
        "meta": {
            "models": {
                "m1_base": args.m1_base,
                "m1_rl": args.m1_rl,
                "m2_same": args.m2_same,
                "m2_cross": args.m2_cross,
            },
            "num_problems": len(selected),
            "num_samples": args.num_samples,
            "max_new_tokens": args.max_new_tokens,
            "total_wall_seconds": round(total_sec, 1),
            "estimated_a100_cost_usd": round((total_sec / 3600.0) * 2.50, 3),
            "gen_seconds": gen_times,
        },
        "vocab_intersection": vocab_stats,
        "cold_start_audit": cold_start_summary,
        "overlap_vs_sharpening_null": overlap_results,
    }

    if args.hf_upload_path:
        from huggingface_hub import HfApi
        out_f = "/tmp/step0_report_upload.json"
        with open(out_f, "w") as f:
            json.dump(report, f, indent=2)
        HfApi().upload_file(path_or_fileobj=out_f, path_in_repo=args.hf_upload_path, repo_id=args.hf_repo, repo_type="dataset")
        print(f"[Step 0] Uploaded report to {args.hf_repo}/{args.hf_upload_path}", flush=True)

    print("\n=== STEP0_REPORT_JSON_BEGIN ===")
    print(json.dumps(report, indent=2))
    print("=== STEP0_REPORT_JSON_END ===")


if __name__ == "__main__":
    main()
