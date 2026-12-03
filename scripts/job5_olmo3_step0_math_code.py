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
Phase 5 & 6 Gate — OLMo 3 Non-Qwen, Causal Midtraining & Multi-Domain Step 0 Audit:
Zero-training absorption vs. entropy-matched sharpening null (Delta_temp) on:
  - Base lineage: allenai/Olmo-3-1025-7B
      * stage1_end = revision 'stage1-step1413814'
      * stage2_end = revision 'stage2-step47684'
      * main       = revision 'main' (final base before RL-Zero)
  - Math RLVR: allenai/Olmo-3-7B-RL-Zero-Math on 120 stratified MATH-500 prompts
  - Code RLVR: allenai/Olmo-3-7B-RLZero-Code on 120 HumanEval prompts
Loads ONE 7B model at a time on 1x A100 80GB.
Saves incrementally to Fluxx08/res-opd-artifacts/evals/phase5_olmo3_step0_math_code.json.
"""

import argparse
import gc
import json
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer


def format_math_prompt(problem: str) -> str:
    return (
        "Solve the following math problem step by step. "
        "Put your final answer within \\boxed{}.\n\n"
        f"Problem: {problem}\n\nSolution:"
    )


def format_code_prompt(prompt: str) -> str:
    return (
        "Complete the following Python function accurately and cleanly.\n\n"
        f"{prompt}"
    )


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


@torch.inference_mode()
def generate_rollouts(model_id: str, revision: str, prompts: list[str], n_samples: int, max_new_tokens: int, batch_size: int, device: str):
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    model.eval()

    flat_prompts = [p for p in prompts for _ in range(n_samples)]
    seqs = []
    r_starts = []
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
    return seqs, r_starts, tok.pad_token_id


@torch.inference_mode()
def score_model_on_seqs(
    model_id: str,
    revision: str,
    seqs: list[list[int]],
    r_starts: list[int],
    pad_id: int,
    batch_size: int,
    device: str,
    compute_temp_grid: list[float] | None = None,
):
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    model.eval()

    all_lp = []
    all_ent = []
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

        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :][resp_mask].float()
        targets = input_ids[:, 1:][resp_mask]

        lp_full = F.log_softmax(logits, dim=-1)
        tok_lp = lp_full.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        ent = -(lp_full.exp() * lp_full).sum(dim=-1)
        all_lp.append(tok_lp.cpu().numpy())
        all_ent.append(ent.cpu().numpy())

        if compute_temp_grid:
            for T in compute_temp_grid:
                lp_t = F.log_softmax(logits / T, dim=-1)
                tok_lp_t = lp_t.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                ent_t = -(lp_t.exp() * lp_t).sum(dim=-1)
                grid_lp[T].append(tok_lp_t.cpu().numpy())
                grid_ent[T].append(ent_t.cpu().numpy())

        del logits, lp_full

    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "lp": np.concatenate(all_lp),
        "ent": np.concatenate(all_ent),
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
        out[name] = {
            "n_tokens": int(m.sum()),
            "mean_abs_delta_rl": round(float(np.mean(np.abs(drl))), 5),
            "mean_abs_delta_mid": round(float(np.mean(np.abs(dgen))), 5),
            "absorbed_frac_mid": round(abs_gen, 4),
            "absorbed_frac_temp_null": round(abs_null, 4),
            "excess_absorption_over_null": round(abs_gen - abs_null, 4),
            "sign_agreement_frac": round(agree_gen, 4),
            "res_zeroed_frac": round(zero_gen, 4),
            "corr_rl_mid": round(corr, 4),
        }
    return out


def run_domain(domain: str, prompts: list[str], rl_repo: str, batch_gen: int, batch_score: int, device: str):
    base_repo = "allenai/Olmo-3-1025-7B"
    s1_rev = "stage1-step1413814"
    s2_rev = "stage2-step47684"
    temp_grid = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10]

    print(f"\n[{domain.upper()}] Generating 2 rollouts/prompt from {base_repo}@{s2_rev}...", flush=True)
    seqs, r_starts, pad_id = generate_rollouts(base_repo, s2_rev, prompts, 2, 512, batch_gen, device)
    print(f"  Generated {len(seqs)} rollouts.", flush=True)

    print(f"[{domain.upper()}] Scoring 1/4: {base_repo}@{s1_rev} (with temp grid)...", flush=True)
    sc_s1 = score_model_on_seqs(base_repo, s1_rev, seqs, r_starts, pad_id, batch_score, device, compute_temp_grid=temp_grid)
    print(f"[{domain.upper()}] Scoring 2/4: {base_repo}@{s2_rev}...", flush=True)
    sc_s2 = score_model_on_seqs(base_repo, s2_rev, seqs, r_starts, pad_id, batch_score, device)
    print(f"[{domain.upper()}] Scoring 3/4: {base_repo}@main...", flush=True)
    sc_main = score_model_on_seqs(base_repo, "main", seqs, r_starts, pad_id, batch_score, device)
    print(f"[{domain.upper()}] Scoring 4/4: {rl_repo}@main...", flush=True)
    sc_rl = score_model_on_seqs(rl_repo, "main", seqs, r_starts, pad_id, batch_score, device)

    h_s1 = float(np.mean(sc_s1["ent"]))
    h_s2 = float(np.mean(sc_s2["ent"]))
    h_main = float(np.mean(sc_main["ent"]))
    h_rl = float(np.mean(sc_rl["ent"]))

    # Match temperature T* on stage1 so mean entropy matches stage2
    best_T = min(temp_grid, key=lambda T: abs(sc_s1["grid_ent"][T] - h_s2))
    delta_mid = sc_s2["lp"] - sc_s1["lp"]
    delta_null = sc_s1["grid_lp"][best_T] - sc_s1["lp"]

    # Mode A: Pure RLVR shift (RL-Zero - main) vs Pure Stage-2 midtraining (stage2 - stage1)
    delta_rl_pure = sc_rl["lp"] - sc_main["lp"]
    # Mode B: Cumulative RLVR shift from stage1 (RL-Zero - stage1) absorbed by Stage-2 midtraining
    delta_rl_from_s1 = sc_rl["lp"] - sc_s1["lp"]

    res = {
        "n_rollouts": len(seqs),
        "n_tokens": int(len(sc_s1["lp"])),
        "mean_entropy": {
            "stage1_end": round(h_s1, 4),
            "stage2_end": round(h_s2, 4),
            "main": round(h_main, 4),
            "rl_zero": round(h_rl, 4),
        },
        "matched_null_T": best_T,
        "matched_null_entropy": round(sc_s1["grid_ent"][best_T], 4),
        "pure_rl_vs_stage2_midtraining": summarize_absorption(delta_rl_pure, delta_mid, delta_null, sc_s2["ent"]),
        "cumulative_rl_from_s1_vs_stage2_midtraining": summarize_absorption(delta_rl_from_s1, delta_mid, delta_null, sc_s2["ent"]),
    }
    p_f = res["pure_rl_vs_stage2_midtraining"]["forks_top20pct"]
    c_f = res["cumulative_rl_from_s1_vs_stage2_midtraining"]["forks_top20pct"]
    print(
        f"  [{domain.upper()} SUMMARY] H_s1={h_s1:.3f} H_s2={h_s2:.3f} T*={best_T} | "
        f"Pure RL vs Mid (forks): abs={p_f['absorbed_frac_mid']:.3f} null={p_f['absorbed_frac_temp_null']:.3f} excess={p_f['excess_absorption_over_null']:+.3f} | "
        f"Cumul RL vs Mid (forks): abs={c_f['absorbed_frac_mid']:.3f} null={c_f['absorbed_frac_temp_null']:.3f} excess={c_f['excess_absorption_over_null']:+.3f}",
        flush=True,
    )
    return res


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

    def upload():
        sec = time.time() - t0
        rep = {
            "eval_name": "phase5_olmo3_step0_math_code",
            "models": {
                "base_repo": "allenai/Olmo-3-1025-7B",
                "stage1_rev": "stage1-step1413814",
                "stage2_rev": "stage2-step47684",
                "math_rl": "allenai/Olmo-3-7B-RL-Zero-Math",
                "code_rl": "allenai/Olmo-3-7B-RLZero-Code",
            },
            "total_wall_sec": round(sec, 1),
            "estimated_a100_cost_usd": round((sec / 3600.0) * 2.50, 3),
            "results": results,
        }
        with open("/tmp/phase5_olmo3_step0_math_code.json", "w") as f:
            json.dump(rep, f, indent=2)
        HfApi().upload_file(
            path_or_fileobj="/tmp/phase5_olmo3_step0_math_code.json",
            path_in_repo="evals/phase5_olmo3_step0_math_code.json",
            repo_id=args.hf_repo,
            repo_type="dataset",
        )
        return rep

    results["math"] = run_domain("math", math_prompts, "allenai/Olmo-3-7B-RL-Zero-Math", args.batch_gen, args.batch_score, device)
    upload()
    results["code"] = run_domain("code", code_prompts, "allenai/Olmo-3-7B-RLZero-Code", args.batch_gen, args.batch_score, device)
    rep = upload()

    print("\n=== PHASE5_OLMO3_STEP0_JSON_BEGIN ===")
    print(json.dumps(rep, indent=2))
    print("=== PHASE5_OLMO3_STEP0_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
