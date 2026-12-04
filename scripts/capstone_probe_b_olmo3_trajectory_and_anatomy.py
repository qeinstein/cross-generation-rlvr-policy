# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.4.0",
#   "transformers>=4.51.0",
#   "datasets>=3.0.0",
#   "accelerate>=1.0.0",
#   "huggingface_hub>=0.30.0",
#   "numpy>=1.26.0",
# ]
# ///
"""
Capstone Probe B — OLMo 3 Multi-Checkpoint Absorption Curve & Fork Token Anatomy (Zero Training):

Part 1: Continuous Pretraining -> Midtraining Absorption Curve on allenai/Olmo-3-1025-7B
  6 ordered checkpoints:
    1. stage1-step300000  (~21.2% Stage 1, earliest anchor)
    2. stage1-step750000  (~53.0% Stage 1)
    3. stage1-step1413814 (100% Stage 1 end)
    4. stage2-step24000   (~50.3% Stage 2 Dolmino)
    5. stage2-step47684   (100% Stage 2 end)
    6. main               (stage3-step11921, final base before RL-Zero)
  Evaluated on 120 stratified MATH-500 (allenai/Olmo-3-7B-RL-Zero-Math) and
  120 HumanEval (allenai/Olmo-3-7B-RLZero-Code), loading ONE 7B model at a time.
  Measures at every checkpoint transition relative to stage1-step300000 (and stage1-end):
    H_t, matched T*_t, raw absorption, entropy-matched sharpening null Delta_temp,
    excess absorption above null (All / Routine 80% / Top-20% Forks), and r(Delta_stage, Delta_RL).

Part 2: Token-Level Fork Anatomy (Absorbed Forks vs. Irreducible / Orthogonal Forks)
  Across:
    - OLMo 3 Stage-1 -> Stage-2 Math (120 MATH-500)
    - OLMo 3 Stage-1 -> Stage-2 Code (120 HumanEval)
    - Qwen2.5-7B-SimpleRL-Zoo -> Qwen3-1.7B-Base Math (120 MATH-500)
  Partitions top-20% high-entropy fork tokens into:
    - Absorbed Forks: sign(d_gen) == sign(d_rl) and |d_gen| >= 0.5 * |d_rl|
    - Irreducible / Orthogonal Forks: |d_rl| in top quartile of forks AND
      (sign(d_gen) != sign(d_rl) or |d_gen| < 0.2 * |d_rl|)
  Extracts top-50 most frequent tokens, category breakdown, mean entropy, and mean |Delta_RL|.

Uploads incrementally with resume to:
  Fluxx08/res-opd-artifacts/evals/capstone_probe_b_olmo3_trajectory_and_anatomy.json
"""

import argparse
import gc
import json
import re
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

OLMO_CHECKPOINTS = [
    ("stage1_300k", "stage1-step300000", 0.212),
    ("stage1_750k", "stage1-step750000", 0.530),
    ("stage1_end", "stage1-step1413814", 1.000),
    ("stage2_mid", "stage2-step24000", 1.503),
    ("stage2_end", "stage2-step47684", 2.000),
    ("main_stage3", "main", 3.000),
]

TEMP_GRID = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10]

DISCOURSE_WORDS = {
    "wait", "alternatively", "however", "let", "lets", "let's", "check", "therefore",
    "first", "second", "third", "next", "now", "notice", "note", "since", "thus",
    "hence", "so", "but", "because", "then", "also", "actually", "hmm", "hold",
    "step", "suppose", "assume", "consider", "given", "recall", "find", "solve",
    "try", "verify", "answer", "final", "we", "to", "instead", "otherwise", "still",
    "yet", "clearly", "obviously", "finally", "simpler", "easier", "another",
    "method", "approach", "way", "case", "cases", "double", "recheck", "wait,",
    "well", "okay", "ok", "oh", "ah", "right", "yes", "no", "maybe", "perhaps",
}

CODE_KEYWORDS = {
    "def", "return", "if", "elif", "else", "for", "while", "in", "import", "from",
    "class", "try", "except", "finally", "with", "as", "lambda", "yield", "break",
    "continue", "pass", "raise", "assert", "and", "or", "not", "is", "none",
    "true", "false", "len", "range", "enumerate", "zip", "map", "filter", "list",
    "dict", "set", "tuple", "str", "int", "float", "bool", "sorted", "sum", "min",
    "max", "abs", "append", "extend", "join", "split", "strip", "replace", "self",
    "print", "isinstance", "any", "all", "math", "re", "collections", "itertools",
}


def format_math_prompt(problem: str) -> str:
    return (
        "Solve the following math problem step by step. "
        "Put your final answer within \\boxed{}.\n\n"
        f"Problem: {problem}\n\nSolution:"
    )


def format_code_prompt(prompt: str) -> str:
    return f"Complete the following Python function accurately and cleanly.\n\n{prompt}"


def load_math_120():
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_lvl = defaultdict(list)
    for r in ds:
        by_lvl[int(r["level"])].append(r)
    sel = [r for lvl in sorted(by_lvl) for r in by_lvl[lvl][:24]]
    return [format_math_prompt(r["problem"]) for r in sel]


def load_code_120():
    ds = load_dataset("openai/openai_humaneval", split="test")
    rows = list(ds)[:120]
    return [format_code_prompt(r["prompt"]) for r in rows]


def classify_token(raw_tok: str, domain: str) -> str:
    if not raw_tok:
        return "punctuation_formatting_newlines"
    if "\n" in raw_tok or "\r" in raw_tok or "\t" in raw_tok or raw_tok.strip() == "":
        return "punctuation_formatting_newlines"
    s = raw_tok.strip()
    s_low = s.lower()

    # Pure punctuation / brackets / quotes
    if re.fullmatch(r"[\.,;:!\?\"'`~@#\$%\^&\*\(\)\[\]\{\}\\_\|/<>=\+\-]+", s):
        if any(c in s for c in "+-*/=<>^%"):
            return "math_algebra_digits"
        return "punctuation_formatting_newlines"

    # Code keywords (prioritize in code domain, also catch unmistakable Python keywords)
    if domain == "code" and s_low in CODE_KEYWORDS:
        return "code_control_api"
    if s_low in {"def", "return", "elif", "import", "lambda", "isinstance", "enumerate", "append", "self"}:
        return "code_control_api"

    # Discourse / planning / backtracking pivots
    if s_low in DISCOURSE_WORDS:
        return "discourse_planning_backtracking"

    # Math / algebraic / LaTeX / digits / single-letter vars
    if (
        re.fullmatch(r"-?\d+(\.\d+)?", s)
        or s.startswith("\\")
        or s_low in {"boxed", "frac", "sqrt", "cdot", "times", "pi", "theta", "alpha", "beta", "mod", "gcd", "lcm", "log", "sin", "cos", "tan"}
        or (domain == "math" and re.fullmatch(r"[a-zA-Z]", s) and s_low not in {"a", "i"})
    ):
        return "math_algebra_digits"

    # In code domain, also check snake_case / camelCase identifiers as code_control_api if containing '_'
    if domain == "code" and "_" in s:
        return "code_control_api"

    return "other_content_words"


def analyze_fork_anatomy(
    tok,
    target_ids: np.ndarray,
    delta_rl: np.ndarray,
    delta_gen: np.ndarray,
    fork_ent: np.ndarray,
    domain: str,
) -> dict:
    thresh_ent = float(np.percentile(fork_ent, 80.0))
    fork_mask = fork_ent >= thresh_ent

    f_ids = target_ids[fork_mask]
    f_drl = delta_rl[fork_mask]
    f_dgen = delta_gen[fork_mask]
    f_ent = fork_ent[fork_mask]

    abs_drl = np.abs(f_drl)
    abs_dgen = np.abs(f_dgen)
    sign_agree = (np.sign(f_drl) * np.sign(f_dgen)) > 0

    drl_q75 = float(np.percentile(abs_drl, 75.0))

    absorbed_mask = sign_agree & (abs_dgen >= 0.5 * abs_drl) & (abs_drl > 1e-6)
    irreducible_mask = (abs_drl >= drl_q75) & ((~sign_agree) | (abs_dgen < 0.2 * abs_drl))

    def summarize_partition(mask: np.ndarray) -> dict:
        n = int(mask.sum())
        if n == 0:
            return {"count": 0}
        ids_sub = f_ids[mask]
        drl_sub = f_drl[mask]
        dgen_sub = f_dgen[mask]
        ent_sub = f_ent[mask]

        # Decode unique token IDs once
        uniq_ids = np.unique(ids_sub)
        id_to_str = {int(tid): tok.decode([int(tid)]) for tid in uniq_ids}
        id_to_cat = {tid: classify_token(s, domain) for tid, s in id_to_str.items()}

        counts = Counter(ids_sub.tolist())
        cat_counts = Counter()
        for tid, cnt in counts.items():
            cat_counts[id_to_cat[tid]] += cnt

        top50 = []
        for tid, cnt in counts.most_common(50):
            m_tid = ids_sub == tid
            raw = id_to_str[tid]
            top50.append({
                "token_id": int(tid),
                "token": raw,
                "token_repr": repr(raw),
                "category": id_to_cat[tid],
                "count": int(cnt),
                "frac_of_partition": round(cnt / n, 5),
                "mean_abs_delta_rl": round(float(np.mean(np.abs(drl_sub[m_tid]))), 4),
                "mean_delta_rl": round(float(np.mean(drl_sub[m_tid])), 4),
                "mean_delta_gen": round(float(np.mean(dgen_sub[m_tid])), 4),
                "mean_entropy": round(float(np.mean(ent_sub[m_tid])), 4),
            })

        cat_breakdown = {
            cat: {
                "count": int(cat_counts[cat]),
                "frac": round(cat_counts[cat] / n, 4),
            }
            for cat in [
                "discourse_planning_backtracking",
                "math_algebra_digits",
                "code_control_api",
                "punctuation_formatting_newlines",
                "other_content_words",
            ]
        }

        return {
            "count": n,
            "frac_of_top20_forks": round(n / max(1, len(f_ids)), 4),
            "mean_entropy": round(float(np.mean(ent_sub)), 4),
            "mean_abs_delta_rl": round(float(np.mean(np.abs(drl_sub))), 5),
            "mean_abs_delta_gen": round(float(np.mean(np.abs(dgen_sub))), 5),
            "sign_agreement_frac": round(float(np.mean((np.sign(drl_sub) * np.sign(dgen_sub)) > 0)), 4),
            "category_breakdown": cat_breakdown,
            "top50_tokens": top50,
        }

    return {
        "n_total_tokens": int(len(target_ids)),
        "n_top20_forks": int(len(f_ids)),
        "fork_entropy_80pct_threshold": round(thresh_ent, 4),
        "fork_abs_delta_rl_q75_threshold": round(drl_q75, 5),
        "all_top20_forks": summarize_partition(np.ones(len(f_ids), dtype=bool)),
        "absorbed_forks": summarize_partition(absorbed_mask),
        "irreducible_orthogonal_forks": summarize_partition(irreducible_mask),
    }


@torch.inference_mode()
def generate_rollouts(model_id: str, revision: str | None, prompts: list[str], n_samples: int, max_new_tokens: int, batch_size: int, device: str):
    kw = {"revision": revision} if revision else {}
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, **kw)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True, **kw
    ).to(device)
    model.eval()

    flat_prompts = [p for p in prompts for _ in range(n_samples)]
    seqs, r_starts = [], []
    for start in range(0, len(flat_prompts), batch_size):
        batch_p = flat_prompts[start : start + batch_size]
        enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        for bi in range(out.shape[0]):
            p_ids = enc["input_ids"][bi][enc["attention_mask"][bi] == 1].tolist()
            g_ids = out[bi, in_len:].tolist()
            if tok.eos_token_id in g_ids:
                g_ids = g_ids[: g_ids.index(tok.eos_token_id) + 1]
            if len(g_ids) > 2:
                seqs.append(p_ids + g_ids)
                r_starts.append(len(p_ids))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return seqs, r_starts, tok


@torch.inference_mode()
def score_model_on_seqs(
    model_id: str,
    revision: str | None,
    seqs: list[list[int]],
    r_starts: list[int],
    pad_id: int,
    batch_size: int,
    device: str,
    shared_vocab: int | None = None,
    compute_temp_grid: list[float] | None = None,
):
    kw = {"revision": revision} if revision else {}
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True, **kw
    ).to(device)
    model.eval()

    all_lp, all_ent, all_tgt = [], [], []
    grid_lp = {T: [] for T in (compute_temp_grid or [])}
    grid_ent = {T: [] for T in (compute_temp_grid or [])}

    for start in range(0, len(seqs), batch_size):
        mb_s = seqs[start : start + batch_size]
        mb_rs = r_starts[start : start + batch_size]
        max_len = max(len(s) for s in mb_s)
        input_ids = torch.full((len(mb_s), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(mb_s), max_len), dtype=torch.long, device=device)
        resp_mask = torch.zeros((len(mb_s), max_len - 1), dtype=torch.bool, device=device)
        for bi, (s, rs) in enumerate(zip(mb_s, mb_rs)):
            input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[bi, : len(s)] = 1
            resp_mask[bi, rs - 1 : len(s) - 1] = True

        logits_full = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :]
        if shared_vocab is not None:
            logits_full = logits_full[:, :, :shared_vocab]
        logits = logits_full[resp_mask].float()
        targets = input_ids[:, 1:][resp_mask]
        if shared_vocab is not None:
            valid = targets < shared_vocab
            logits = logits[valid]
            targets = targets[valid]

        lp_full = F.log_softmax(logits, dim=-1)
        tok_lp = lp_full.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        ent = -(lp_full.exp() * lp_full).sum(dim=-1)
        all_lp.append(tok_lp.cpu().numpy())
        all_ent.append(ent.cpu().numpy())
        all_tgt.append(targets.cpu().numpy())

        if compute_temp_grid:
            for T in compute_temp_grid:
                lp_t = F.log_softmax(logits / T, dim=-1)
                tok_lp_t = lp_t.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                ent_t = -(lp_t.exp() * lp_t).sum(dim=-1)
                grid_lp[T].append(tok_lp_t.cpu().numpy())
                grid_ent[T].append(ent_t.cpu().numpy())

        del logits_full, logits, lp_full

    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "lp": np.concatenate(all_lp),
        "ent": np.concatenate(all_ent),
        "targets": np.concatenate(all_tgt),
    }
    if compute_temp_grid:
        res["grid_lp"] = {T: np.concatenate(grid_lp[T]) for T in compute_temp_grid}
        res["grid_ent"] = {T: float(np.mean(np.concatenate(grid_ent[T]))) for T in compute_temp_grid}
    return res


def summarize_absorption(delta_rl: np.ndarray, delta_gen: np.ndarray, delta_null: np.ndarray, fork_ent: np.ndarray):
    thresh = float(np.percentile(fork_ent, 80.0))
    masks = {
        "all_tokens": np.ones_like(fork_ent, dtype=bool),
        "routine_80pct": fork_ent < thresh,
        "forks_top20pct": fork_ent >= thresh,
    }
    out = {"fork_entropy_80pct_threshold": round(thresh, 4)}
    for name, m in masks.items():
        drl = delta_rl[m]
        dgen = delta_gen[m]
        dnull = delta_null[m]

        def absorb_frac(shift):
            s = np.sign(drl)
            aligned = np.maximum(s * shift, 0.0)
            res = s * np.maximum(np.abs(drl) - aligned, 0.0)
            denom = float(np.mean(np.abs(drl))) + 1e-12
            abs_frac = 1.0 - float(np.mean(np.abs(res))) / denom
            zeroed = float(np.mean(res == 0.0))
            sign_agree = float(np.mean((s * shift) > 0))
            return abs_frac, zeroed, sign_agree

        abs_gen, zero_gen, agree_gen = absorb_frac(dgen)
        abs_null, _, _ = absorb_frac(dnull)
        corr = float(np.corrcoef(drl, dgen)[0, 1]) if len(drl) > 2 and np.std(drl) > 0 and np.std(dgen) > 0 else 0.0
        cos_sim = float(np.dot(drl, dgen) / (np.linalg.norm(drl) * np.linalg.norm(dgen) + 1e-12))
        out[name] = {
            "n_tokens": int(m.sum()),
            "mean_abs_delta_rl": round(float(np.mean(np.abs(drl))), 5),
            "mean_abs_delta_stage": round(float(np.mean(np.abs(dgen))), 5),
            "absorbed_frac_raw": round(abs_gen, 4),
            "absorbed_frac_temp_null": round(abs_null, 4),
            "excess_absorption_over_null": round(abs_gen - abs_null, 4),
            "sign_agreement_frac": round(agree_gen, 4),
            "res_zeroed_frac": round(zero_gen, 4),
            "pearson_r_stage_rl": round(corr, 4),
            "cosine_stage_rl": round(cos_sim, 4),
        }
    return out


def run_olmo3_domain(domain: str, prompts: list[str], rl_repo: str, batch_gen: int, batch_score: int, device: str):
    base_repo = "allenai/Olmo-3-1025-7B"
    print(f"\n[OLMo3 {domain.upper()}] Generating 2 rollouts/prompt from {base_repo}@stage2-step47684...", flush=True)
    seqs, r_starts, tok = generate_rollouts(base_repo, "stage2-step47684", prompts, 2, 512, batch_gen, device)
    pad_id = tok.pad_token_id
    print(f"  Generated {len(seqs)} rollouts.", flush=True)

    scores = {}
    for idx, (label, rev, progress) in enumerate(OLMO_CHECKPOINTS):
        need_grid = label in ("stage1_300k", "stage1_end")
        print(f"  [OLMo3 {domain.upper()}] Scoring {idx + 1}/{len(OLMO_CHECKPOINTS) + 1}: {base_repo}@{rev} (temp_grid={need_grid})...", flush=True)
        scores[label] = score_model_on_seqs(
            base_repo, rev, seqs, r_starts, pad_id, batch_score, device,
            compute_temp_grid=TEMP_GRID if need_grid else None,
        )

    print(f"  [OLMo3 {domain.upper()}] Scoring {len(OLMO_CHECKPOINTS) + 1}/{len(OLMO_CHECKPOINTS) + 1}: {rl_repo}@main...", flush=True)
    sc_rl = score_model_on_seqs(rl_repo, "main", seqs, r_starts, pad_id, batch_score, device)

    anchor = scores["stage1_300k"]
    sc_s1_end = scores["stage1_end"]
    sc_s2_end = scores["stage2_end"]
    sc_main = scores["main_stage3"]

    delta_rl_pure = sc_rl["lp"] - sc_main["lp"]
    delta_rl_from_anchor = sc_rl["lp"] - anchor["lp"]
    delta_rl_from_s1end = sc_rl["lp"] - sc_s1_end["lp"]

    entropies = {lbl: round(float(np.mean(scores[lbl]["ent"])), 4) for lbl, _, _ in OLMO_CHECKPOINTS}
    entropies["rl_zero"] = round(float(np.mean(sc_rl["ent"])), 4)

    # Trajectory relative to earliest anchor (stage1-step300000)
    trajectory_from_s1_300k = {}
    for label, rev, progress in OLMO_CHECKPOINTS[1:]:
        sc_t = scores[label]
        h_t = float(np.mean(sc_t["ent"]))
        best_T = min(TEMP_GRID, key=lambda T: abs(anchor["grid_ent"][T] - h_t))
        delta_stage = sc_t["lp"] - anchor["lp"]
        delta_null = anchor["grid_lp"][best_T] - anchor["lp"]

        pure_sum = summarize_absorption(delta_rl_pure, delta_stage, delta_null, sc_t["ent"])
        cum_sum = summarize_absorption(delta_rl_from_anchor, delta_stage, delta_null, sc_t["ent"])
        trajectory_from_s1_300k[label] = {
            "revision": rev,
            "stage_progress": progress,
            "mean_entropy": round(h_t, 4),
            "matched_null_T": best_T,
            "matched_null_entropy": round(anchor["grid_ent"][best_T], 4),
            "vs_pure_rl": pure_sum,
            "vs_cumulative_rl_from_s1_300k": cum_sum,
        }
        pf = pure_sum["forks_top20pct"]
        cf = cum_sum["forks_top20pct"]
        print(
            f"  [{domain.upper()} s1_300k->{label}] H={h_t:.3f} T*={best_T:.2f} | "
            f"PureRL(forks): raw={pf['absorbed_frac_raw']:.3f} null={pf['absorbed_frac_temp_null']:.3f} excess={pf['excess_absorption_over_null']:+.3f} r={pf['pearson_r_stage_rl']:+.3f} | "
            f"CumulRL(forks): raw={cf['absorbed_frac_raw']:.3f} excess={cf['excess_absorption_over_null']:+.3f} r={cf['pearson_r_stage_rl']:+.3f}",
            flush=True,
        )

    # Also compute stage1_end -> stage2_mid, stage2_end, main (pure midtraining trajectory)
    trajectory_from_s1_end = {}
    for label, rev, progress in OLMO_CHECKPOINTS[3:]:
        sc_t = scores[label]
        h_t = float(np.mean(sc_t["ent"]))
        best_T = min(TEMP_GRID, key=lambda T: abs(sc_s1_end["grid_ent"][T] - h_t))
        delta_stage = sc_t["lp"] - sc_s1_end["lp"]
        delta_null = sc_s1_end["grid_lp"][best_T] - sc_s1_end["lp"]
        trajectory_from_s1_end[label] = {
            "revision": rev,
            "mean_entropy": round(h_t, 4),
            "matched_null_T": best_T,
            "vs_pure_rl": summarize_absorption(delta_rl_pure, delta_stage, delta_null, sc_t["ent"]),
            "vs_cumulative_rl_from_s1_end": summarize_absorption(delta_rl_from_s1end, delta_stage, delta_null, sc_t["ent"]),
        }

    # Token-level fork anatomy for Stage-1 -> Stage-2
    delta_mid = sc_s2_end["lp"] - sc_s1_end["lp"]
    anatomy_pure_rl = analyze_fork_anatomy(tok, sc_s2_end["targets"], delta_rl_pure, delta_mid, sc_s2_end["ent"], domain)
    anatomy_cumul_rl = analyze_fork_anatomy(tok, sc_s2_end["targets"], delta_rl_from_s1end, delta_mid, sc_s2_end["ent"], domain)

    return {
        "n_rollouts": len(seqs),
        "n_tokens": int(len(anchor["lp"])),
        "entropies": entropies,
        "trajectory_from_s1_300k": trajectory_from_s1_300k,
        "trajectory_from_s1_end": trajectory_from_s1_end,
        "fork_anatomy_s1_to_s2_pure_rl": anatomy_pure_rl,
        "fork_anatomy_s1_to_s2_cumulative_rl": anatomy_cumul_rl,
    }


def run_qwen_anatomy(prompts: list[str], batch_gen: int, batch_score: int, device: str):
    m2_id = "Qwen/Qwen3-1.7B-Base"
    m1_base_id = "Qwen/Qwen2.5-7B"
    m1_rl_id = "hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo"
    shared_vocab = 151665

    print(f"\n[QWEN2.5-7B -> QWEN3-1.7B] Generating 2 rollouts/prompt from {m2_id}...", flush=True)
    seqs, r_starts, tok = generate_rollouts(m2_id, None, prompts, 2, 512, batch_gen, device)
    pad_id = tok.pad_token_id
    print(f"  Generated {len(seqs)} rollouts.", flush=True)

    print(f"  [QWEN] Scoring 1/3: {m2_id}...", flush=True)
    sc_m2 = score_model_on_seqs(m2_id, None, seqs, r_starts, pad_id, batch_score, device, shared_vocab=shared_vocab)
    print(f"  [QWEN] Scoring 2/3: {m1_base_id}...", flush=True)
    sc_m1b = score_model_on_seqs(m1_base_id, None, seqs, r_starts, pad_id, batch_score, device, shared_vocab=shared_vocab)
    print(f"  [QWEN] Scoring 3/3: {m1_rl_id}...", flush=True)
    sc_m1r = score_model_on_seqs(m1_rl_id, None, seqs, r_starts, pad_id, batch_score, device, shared_vocab=shared_vocab)

    delta_rl = sc_m1r["lp"] - sc_m1b["lp"]
    delta_gen = sc_m2["lp"] - sc_m1b["lp"]
    anatomy = analyze_fork_anatomy(tok, sc_m2["targets"], delta_rl, delta_gen, sc_m2["ent"], "math")

    ab = anatomy["absorbed_forks"]
    ir = anatomy["irreducible_orthogonal_forks"]
    print(
        f"  [QWEN ANATOMY] forks={anatomy['n_top20_forks']} | "
        f"Absorbed={ab['count']} ({ab['frac_of_top20_forks']:.3f}, H={ab['mean_entropy']:.3f}, |dRL|={ab['mean_abs_delta_rl']:.3f}) | "
        f"Irreducible={ir['count']} ({ir['frac_of_top20_forks']:.3f}, H={ir['mean_entropy']:.3f}, |dRL|={ir['mean_abs_delta_rl']:.3f})",
        flush=True,
    )
    return {
        "models": {"m1_base": m1_base_id, "m1_rl": m1_rl_id, "m2_base": m2_id},
        "n_rollouts": len(seqs),
        "n_tokens": int(len(sc_m2["lp"])),
        "mean_entropy": {
            "m1_base": round(float(np.mean(sc_m1b["ent"])), 4),
            "m1_rl": round(float(np.mean(sc_m1r["ent"])), 4),
            "m2_base": round(float(np.mean(sc_m2["ent"])), 4),
        },
        "fork_anatomy": anatomy,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--batch-gen", type=int, default=64)
    parser.add_argument("--batch-score", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    t0 = time.time()

    math_prompts = load_math_120()
    code_prompts = load_code_120()

    results = {}
    try:
        prev = hf_hub_download(args.hf_repo, "evals/capstone_probe_b_olmo3_trajectory_and_anatomy.json", repo_type="dataset")
        results = json.load(open(prev)).get("results", {})
        print(f"[Resume] Loaded completed sections: {list(results.keys())}", flush=True)
    except Exception:
        pass

    def upload():
        sec = time.time() - t0
        rep = {
            "eval_name": "capstone_probe_b_olmo3_trajectory_and_anatomy",
            "olmo3_checkpoints": [c[1] for c in OLMO_CHECKPOINTS],
            "total_wall_sec": round(sec, 1),
            "estimated_a100_cost_usd": round((sec / 3600.0) * 2.50, 3),
            "results": results,
        }
        out_f = "/tmp/capstone_probe_b_olmo3_trajectory_and_anatomy.json"
        with open(out_f, "w") as f:
            json.dump(rep, f, indent=2)
        HfApi().upload_file(
            path_or_fileobj=out_f,
            path_in_repo="evals/capstone_probe_b_olmo3_trajectory_and_anatomy.json",
            repo_id=args.hf_repo,
            repo_type="dataset",
        )
        return rep

    if "olmo3_math" not in results:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        results["olmo3_math"] = run_olmo3_domain("math", math_prompts, "allenai/Olmo-3-7B-RL-Zero-Math", args.batch_gen, args.batch_score, device)
        upload()

    if "olmo3_code" not in results:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        results["olmo3_code"] = run_olmo3_domain("code", code_prompts, "allenai/Olmo-3-7B-RLZero-Code", args.batch_gen, args.batch_score, device)
        upload()

    if "qwen25_7b_to_qwen3_17b_math" not in results:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        results["qwen25_7b_to_qwen3_17b_math"] = run_qwen_anatomy(math_prompts, args.batch_gen, args.batch_score, device)
        upload()

    rep = upload()
    print("\n=== CAPSTONE_PROBE_B_JSON_BEGIN ===")
    print(json.dumps(rep, indent=2))
    print("=== CAPSTONE_PROBE_B_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
