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
Job 5A-0 — Scale + AIME Step 0 Falsification Gate:
  M1_base = Qwen/Qwen2.5-14B
  M1_RL   = hkust-nlp/Qwen-2.5-14B-SimpleRL-Zoo
  M2_base = Qwen/Qwen3-4B-Base
Evaluates 120 stratified MATH-500 + 30 AIME 2025 + 30 AIME 2026 (k=8 rollouts),
strictly loading ONE model at a time in bfloat16 on 1x A100 80GB.
Reports vocab intersection, avg@8 / Pass@8 / gamma_CSH (by subset), and
generational absorption vs. entropy-matched sharpening null (Delta_temp).
Uploads to Fluxx08/res-opd-artifacts/evals/phase5a_step0_14b_to_qwen3_4b.json.
"""

import argparse
import gc
import json
import math
import re
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer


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
    s = str(ans).strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\$", "").replace("$", "").replace(",", "").replace(" ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return s.strip(".")


def answers_match(pred: str | None, gold: str) -> bool:
    p = normalize_answer(pred)
    g = normalize_answer(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    try:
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


def check_vocab_intersection(m1_base_id: str, m1_rl_id: str, m2_base_id: str) -> dict:
    toks = [AutoTokenizer.from_pretrained(m, trust_remote_code=True) for m in [m1_base_id, m1_rl_id, m2_base_id]]
    n = min(len(t) for t in toks)
    id2tok = [{v: k for k, v in t.get_vocab().items()} for t in toks]
    shared = sum(1 for i in range(n) if id2tok[0].get(i) == id2tok[1].get(i) == id2tok[2].get(i))
    return {
        "lens": [len(t) for t in toks],
        "checked_range": n,
        "shared_exact_id_count": shared,
        "shared_fraction": round(shared / n, 6),
    }


@torch.inference_mode()
def generate_k_rollouts(model_id: str, prompts: list[str], golds: list[str], k: int, max_new_tokens: int, batch_size: int, device: str):
    ts = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    model.eval()

    flat_prompts = [p for p in prompts for _ in range(k)]
    flat_texts = []
    # Keep first 2 rollouts per problem for exact Step 0 absorption scoring (360 sequences)
    score_seqs = []
    score_rstarts = []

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
        gen_ids = out[:, in_len:]
        flat_texts.extend(tok.batch_decode(gen_ids, skip_special_tokens=True))
        for bi in range(out.shape[0]):
            g_idx = start + bi
            if (g_idx % k) < 2:
                p_ids = enc["input_ids"][bi][enc["attention_mask"][bi] == 1].tolist()
                g_list = gen_ids[bi].tolist()
                if tok.eos_token_id in g_list:
                    g_list = g_list[: g_list.index(tok.eos_token_id) + 1]
                if len(g_list) > 2:
                    score_seqs.append(p_ids + g_list)
                    score_rstarts.append(len(p_ids))

    grouped = [flat_texts[i * k : (i + 1) * k] for i in range(len(prompts))]
    counts = [sum(answers_match(extract_boxed(r), g) for r in resps) for resps, g in zip(grouped, golds)]
    pad_id = tok.pad_token_id

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return counts, score_seqs, score_rstarts, pad_id, round(time.time() - ts, 1)


@torch.inference_mode()
def score_model(
    model_id: str,
    seqs: list[list[int]],
    r_starts: list[int],
    pad_id: int,
    shared_vocab: int,
    batch_size: int,
    device: str,
    temp_grid: list[float] | None = None,
):
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    model.eval()

    all_lp, all_ent = [], []
    grid_lp = {T: [] for T in (temp_grid or [])}
    grid_ent = {T: [] for T in (temp_grid or [])}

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

        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :shared_vocab][resp_mask].float()
        targets = input_ids[:, 1:][resp_mask].clamp(max=shared_vocab - 1)

        lp_full = F.log_softmax(logits, dim=-1)
        tok_lp = lp_full.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        ent = -(lp_full.exp() * lp_full).sum(dim=-1)
        all_lp.append(tok_lp.cpu().numpy())
        all_ent.append(ent.cpu().numpy())

        if temp_grid:
            for T in temp_grid:
                lp_t = F.log_softmax(logits / T, dim=-1)
                grid_lp[T].append(lp_t.gather(-1, targets.unsqueeze(-1)).squeeze(-1).cpu().numpy())
                grid_ent[T].append((-(lp_t.exp() * lp_t).sum(dim=-1)).cpu().numpy())

        del logits, lp_full

    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {"lp": np.concatenate(all_lp), "ent": np.concatenate(all_ent)}
    if temp_grid:
        res["grid_lp"] = {T: np.concatenate(grid_lp[T]) for T in temp_grid}
        res["grid_ent"] = {T: float(np.mean(np.concatenate(grid_ent[T]))) for T in temp_grid}
    return res


def summarize_cold_start(c_m1: list[int], c_m2: list[int], k: int, mask: list[bool]) -> dict:
    m1 = [c for c, m in zip(c_m1, mask) if m]
    m2 = [c for c, m in zip(c_m2, mask) if m]
    n = len(m1)
    csh = sum(1 for a, b in zip(m1, m2) if b == 0 and a > 0)
    m2_only = sum(1 for a, b in zip(m1, m2) if a == 0 and b > 0)
    both_zero = sum(1 for a, b in zip(m1, m2) if a == 0 and b == 0)
    return {
        "n_problems": n,
        "m1_avg_at_k": round(float(np.mean([c / k for c in m1])), 4),
        "m2_avg_at_k": round(float(np.mean([c / k for c in m2])), 4),
        "m1_pass_at_k": round(float(np.mean([1.0 if c > 0 else 0.0 for c in m1])), 4),
        "m2_pass_at_k": round(float(np.mean([1.0 if c > 0 else 0.0 for c in m2])), 4),
        "cold_start_hard_count": csh,
        "cold_start_hard_frac": round(csh / max(1, n), 4),
        "m2_beats_m1_zero_count": m2_only,
        "both_zero_count": both_zero,
    }


def summarize_absorption(sc_m1_base: dict, sc_m1_rl: dict, sc_m2_base: dict, temp_grid: list[float]) -> dict:
    h_m1 = float(np.mean(sc_m1_base["ent"]))
    h_m2 = float(np.mean(sc_m2_base["ent"]))
    if h_m2 >= h_m1:
        best_T = 1.0
    else:
        best_T = min(temp_grid, key=lambda T: abs(sc_m1_base["grid_ent"][T] - h_m2))

    delta_rl = sc_m1_rl["lp"] - sc_m1_base["lp"]
    delta_gen = sc_m2_base["lp"] - sc_m1_base["lp"]
    delta_null = sc_m1_base["grid_lp"][best_T] - sc_m1_base["lp"]
    fork_ent = sc_m2_base["ent"]
    thresh = float(np.percentile(fork_ent, 80.0))

    masks = {
        "all_tokens": np.ones_like(fork_ent, dtype=bool),
        "routine_80pct": fork_ent < thresh,
        "forks_top20pct": fork_ent >= thresh,
    }
    out = {
        "m1_base_mean_entropy": round(h_m1, 4),
        "m2_base_mean_entropy": round(h_m2, 4),
        "matched_null_T": best_T,
        "matched_null_mean_entropy": round(sc_m1_base["grid_ent"][best_T], 4),
        "fork_entropy_80pct_threshold": round(thresh, 4),
    }
    for name, m in masks.items():
        drl, dgen, dnull = delta_rl[m], delta_gen[m], delta_null[m]

        def absorb(shift):
            s = np.sign(drl)
            aligned = np.maximum(s * shift, 0.0)
            res = s * np.maximum(np.abs(drl) - aligned, 0.0)
            abs_frac = 1.0 - float(np.mean(np.abs(res))) / (float(np.mean(np.abs(drl))) + 1e-12)
            zeroed = float(np.mean(res == 0.0))
            agree = float(np.mean((s * shift) > 0))
            return abs_frac, zeroed, agree

        abs_g, zero_g, agree_g = absorb(dgen)
        abs_n, _, _ = absorb(dnull)
        corr = float(np.corrcoef(drl, dgen)[0, 1]) if len(drl) > 2 and np.std(drl) > 0 and np.std(dgen) > 0 else 0.0
        out[name] = {
            "n_tokens": int(m.sum()),
            "mean_abs_delta_rl": round(float(np.mean(np.abs(drl))), 5),
            "mean_abs_delta_gen": round(float(np.mean(np.abs(dgen))), 5),
            "absorbed_frac_gen": round(abs_g, 4),
            "absorbed_frac_temp_null": round(abs_n, 4),
            "excess_absorption_over_null": round(abs_g - abs_n, 4),
            "sign_agreement_frac": round(agree_g, 4),
            "res_zeroed_frac": round(zero_g, 4),
            "corr_rl_gen": round(corr, 4),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    t0 = time.time()

    m1_base_id = "Qwen/Qwen2.5-14B"
    m1_rl_id = "hkust-nlp/Qwen-2.5-14B-SimpleRL-Zoo"
    m2_base_id = "Qwen/Qwen3-4B-Base"
    temp_grid = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]

    print("[Step 0] Checking vocabulary intersection...", flush=True)
    vocab_info = check_vocab_intersection(m1_base_id, m1_rl_id, m2_base_id)
    shared_vocab = vocab_info["shared_exact_id_count"]
    print(f"  Vocab: {vocab_info}", flush=True)

    # Build combined benchmark: 120 stratified MATH-500 + 30 AIME 2025 + 30 AIME 2026
    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_lvl = defaultdict(list)
    for r in m500:
        by_lvl[int(r["level"])].append(r)
    math_sel = [r for lvl in sorted(by_lvl) for r in by_lvl[lvl][:24]]

    aime25 = list(load_dataset("MathArena/aime_2025", split="train"))
    aime26 = list(load_dataset("MathArena/aime_2026", split="train"))

    prompts, golds, tags = [], [], []
    for r in math_sel:
        prompts.append(format_math_prompt(r["problem"]))
        golds.append(str(r["answer"]))
        tags.append(f"math_L{int(r['level'])}")
    for r in aime25:
        prompts.append(format_math_prompt(r["problem"]))
        golds.append(str(r["answer"]))
        tags.append("aime25")
    for r in aime26:
        prompts.append(format_math_prompt(r["problem"]))
        golds.append(str(r["answer"]))
        tags.append("aime26")

    print(f"[Init] Total problems={len(prompts)} (MATH-500={len(math_sel)}, AIME25={len(aime25)}, AIME26={len(aime26)})", flush=True)

    print(f"[1/5] Generating k=8 rollouts from M2_base ({m2_base_id})...", flush=True)
    c_m2, m2_seqs, m2_rs, pad_id, dt_m2 = generate_k_rollouts(m2_base_id, prompts, golds, 8, 768, 96, device)
    print(f"  M2_base done ({dt_m2}s), score_seqs={len(m2_seqs)}", flush=True)

    print(f"[2/5] Generating k=8 rollouts from M1_RL ({m1_rl_id})...", flush=True)
    c_m1, m1_seqs, m1_rs, _, dt_m1 = generate_k_rollouts(m1_rl_id, prompts, golds, 8, 768, 48, device)
    print(f"  M1_RL done ({dt_m1}s), score_seqs={len(m1_seqs)}", flush=True)

    cold_start = {
        "math500_120": summarize_cold_start(c_m1, c_m2, 8, [t.startswith("math_") for t in tags]),
        "math500_hard_L4_5": summarize_cold_start(c_m1, c_m2, 8, [t in ("math_L4", "math_L5") for t in tags]),
        "aime_2025": summarize_cold_start(c_m1, c_m2, 8, [t == "aime25" for t in tags]),
        "aime_2026": summarize_cold_start(c_m1, c_m2, 8, [t == "aime26" for t in tags]),
        "aime_25_26_combined": summarize_cold_start(c_m1, c_m2, 8, [t.startswith("aime") for t in tags]),
        "all_180": summarize_cold_start(c_m1, c_m2, 8, [True for _ in tags]),
    }
    print("[Cold-Start Audit]", json.dumps(cold_start, indent=2), flush=True)

    print("[3/5] Scoring M1_base (14B) with temp grid on M2 & M1 rollouts...", flush=True)
    sc_m1b_on_m2 = score_model(m1_base_id, m2_seqs, m2_rs, pad_id, shared_vocab, 4, device, temp_grid=temp_grid)
    sc_m1b_on_m1 = score_model(m1_base_id, m1_seqs, m1_rs, pad_id, shared_vocab, 4, device, temp_grid=temp_grid)

    print("[4/5] Scoring M1_RL (14B) on M2 & M1 rollouts...", flush=True)
    sc_m1r_on_m2 = score_model(m1_rl_id, m2_seqs, m2_rs, pad_id, shared_vocab, 4, device)
    sc_m1r_on_m1 = score_model(m1_rl_id, m1_seqs, m1_rs, pad_id, shared_vocab, 4, device)

    print("[5/5] Scoring M2_base (4B) on M2 & M1 rollouts...", flush=True)
    sc_m2b_on_m2 = score_model(m2_base_id, m2_seqs, m2_rs, pad_id, shared_vocab, 8, device)
    sc_m2b_on_m1 = score_model(m2_base_id, m1_seqs, m1_rs, pad_id, shared_vocab, 8, device)

    overlap = {
        "m2_on_m2_rollouts": summarize_absorption(sc_m1b_on_m2, sc_m1r_on_m2, sc_m2b_on_m2, temp_grid),
        "m2_on_m1_rollouts": summarize_absorption(sc_m1b_on_m1, sc_m1r_on_m1, sc_m2b_on_m1, temp_grid),
    }

    total_sec = time.time() - t0
    report = {
        "eval_name": "phase5a_step0_14b_to_qwen3_4b",
        "models": {"m1_base": m1_base_id, "m1_rl": m1_rl_id, "m2_base": m2_base_id},
        "total_wall_sec": round(total_sec, 1),
        "estimated_a100_cost_usd": round((total_sec / 3600.0) * 2.50, 3),
        "gen_seconds": {"m2_base": dt_m2, "m1_rl": dt_m1},
        "vocab_intersection": vocab_info,
        "cold_start_audit": cold_start,
        "overlap_vs_sharpening_null": overlap,
    }
    out_file = "/tmp/phase5a_step0_14b_to_qwen3_4b.json"
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)
    HfApi().upload_file(
        path_or_fileobj=out_file,
        path_in_repo="evals/phase5a_step0_14b_to_qwen3_4b.json",
        repo_id=args.hf_repo,
        repo_type="dataset",
    )
    print("\n=== PHASE5A_STEP0_JSON_BEGIN ===")
    print(json.dumps(report, indent=2))
    print("=== PHASE5A_STEP0_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
