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
Large-k Pass@k Support Diagnostic (Step 1 of Stage 2):
Evaluates Pass@{1, 2, 4, 8, 16, 32, 64} on AMC23 (40 problems x 64 samples)
and Pass@{1, 2, 4, 8, 16, 32} on MATH-500 Hard Levels 4-5 (60 problems x 32 samples)
across existing Stage 1 Qwen3-1.7B checkpoints to test whether RELEX / OPD / Res-OPD
expand or shrink support at large k (Yue et al., 2025).
"""

import argparse
import json
import math
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download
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


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


@torch.inference_mode()
def eval_large_k(model, tok, prompts, golds, n_samples, ks, max_new_tokens, batch_size, device):
    tok.padding_side = "left"
    flat_prompts = [p for p in prompts for _ in range(n_samples)]
    flat_outputs = []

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
        flat_outputs.extend(tok.batch_decode(out[:, in_len:], skip_special_tokens=True))

    grouped = [flat_outputs[i * n_samples : (i + 1) * n_samples] for i in range(len(prompts))]
    counts = [sum(answers_match(extract_boxed(r), g) for r in resps) for resps, g in zip(grouped, golds)]

    curve = {f"pass@{k}": round(float(np.mean([pass_at_k_unbiased(n_samples, c, k) for c in counts])), 4) for k in ks if k <= n_samples}
    return {
        "n_problems": len(prompts),
        "n_samples": n_samples,
        "avg": round(float(np.mean([c / n_samples for c in counts])), 4),
        "curve": curve,
        "zero_solve_count": int(sum(1 for c in counts if c == 0)),
        "per_problem_correct": counts,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--targets",
        default="hub:Qwen/Qwen3-1.7B-Base,ckpt:qwen3_scratch_grpo_s42/step_20,ckpt:qwen3_relex_25_s42/final,ckpt:qwen3_direct_opd_25_s42/final,ckpt:qwen3_res_opd_25_s42/final",
    )
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--amc-k", type=int, default=64)
    parser.add_argument("--hard-k", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda"
    t0 = time.time()

    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_lvl = defaultdict(list)
    for row in m500:
        by_lvl[int(row["level"])].append(row)
    hard_sel = by_lvl[4][:30] + by_lvl[5][:30]
    hard_prompts = [format_math_prompt(r["problem"]) for r in hard_sel]
    hard_golds = [r["answer"] for r in hard_sel]

    amc = load_dataset("math-ai/amc23", split="test")
    amc_prompts = [format_math_prompt(r["question"]) for r in amc]
    amc_golds = [str(r["answer"]) for r in amc]

    results = {}
    for spec in [s.strip() for s in args.targets.split(",") if s.strip()]:
        ts = time.time()
        cleanup_dir = None
        if spec.startswith("ckpt:"):
            rel = spec[len("ckpt:") :]
            dl = snapshot_download(repo_id=args.hf_repo, repo_type="dataset", allow_patterns=[f"checkpoints/{rel}/*"], local_dir="/tmp/eval_p64")
            model_path = str(Path(dl) / "checkpoints" / rel)
            cleanup_dir = model_path
        elif spec.startswith("hub:"):
            model_path = spec[len("hub:") :]
        else:
            model_path = spec

        print(f"[Pass@k Gate] Loading {spec}...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to(device)
        model.eval()

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        r_amc = eval_large_k(model, tok, amc_prompts, amc_golds, args.amc_k, [1, 2, 4, 8, 16, 32, 64], 768, args.batch_size, device)
        r_hard = eval_large_k(model, tok, hard_prompts, hard_golds, args.hard_k, [1, 2, 4, 8, 16, 32], 768, args.batch_size, device)
        esec = round(time.time() - ts, 1)

        results[spec] = {"amc23_k64": r_amc, "math500_hard60_k32": r_hard, "eval_sec": esec}
        print(
            f"  -> {spec} ({esec}s)\n"
            f"     AMC23 (k=64):   {r_amc['curve']} | zero_solved={r_amc['zero_solve_count']}/40\n"
            f"     Hard45 (k=32):  {r_hard['curve']} | zero_solved={r_hard['zero_solve_count']}/60",
            flush=True,
        )

        del model
        torch.cuda.empty_cache()
        if cleanup_dir:
            shutil.rmtree(cleanup_dir, ignore_errors=True)

        report = {
            "eval_name": "pass64_support_gate",
            "total_wall_sec": round(time.time() - t0, 1),
            "estimated_a100_cost_usd": round(((time.time() - t0) / 3600.0) * 2.50, 3),
            "results": results,
        }
        out_f = "/tmp/pass64_support_gate.json"
        with open(out_f, "w") as f:
            json.dump(report, f, indent=2)
        HfApi().upload_file(path_or_fileobj=out_f, path_in_repo="evals/pass64_support_gate.json", repo_id=args.hf_repo, repo_type="dataset")

    print("\n=== PASS64_REPORT_JSON_BEGIN ===")
    print(json.dumps(report, indent=2))
    print("=== PASS64_REPORT_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
