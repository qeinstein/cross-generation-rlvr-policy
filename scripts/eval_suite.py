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
Unified Batched Evaluation Suite:
Evaluates a list of checkpoints (HF model IDs or paths inside Fluxx08/res-opd-artifacts) on:
  - MATH-500 (200 stratified problems: 40/level -> overall, Hard L4-5, avg@k, Pass@k)
  - AMC23 (40 problems -> avg@16, Pass@16)
  - GSM8K (100 problems -> avg@4, Pass@4 sanity check)
Also computes mean generated-token policy entropy H(pi) on MATH-500 responses.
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
import torch.nn.functional as F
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


def extract_gsm8k_gold(ans: str) -> str:
    if "####" in ans:
        return ans.split("####")[-1].strip()
    return ans.strip()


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
def eval_benchmark(
    model,
    tok,
    prompts: list[str],
    golds: list[str],
    levels: list[int] | None,
    n_samples: int,
    max_new_tokens: int,
    batch_size: int,
    device: str,
    measure_entropy: bool = False,
) -> dict:
    tok.padding_side = "left"
    flat_prompts = [p for p in prompts for _ in range(n_samples)]
    flat_outputs = []
    ent_sum = 0.0
    ent_toks = 0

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
        texts = tok.batch_decode(gen_ids, skip_special_tokens=True)
        flat_outputs.extend(texts)

        # Stratified, pad-masked policy entropy across every batch (valid generated tokens only)
        if measure_entropy:
            n_sub = min(4, out.shape[0])
            max_g = min(256, gen_ids.shape[1])
            if max_g > 1:
                sub_ids = out[:n_sub, : in_len + max_g]
                sub_gen = sub_ids[:, in_len:]
                valid_gen = torch.zeros_like(sub_gen, dtype=torch.bool)
                for r in range(n_sub):
                    eos_pos = (sub_gen[r] == tok.eos_token_id).nonzero(as_tuple=True)[0]
                    end_idx = int(eos_pos[0].item()) + 1 if len(eos_pos) > 0 else max_g
                    valid_gen[r, :end_idx] = True
                sub_mask = torch.cat([enc["attention_mask"][:n_sub], valid_gen.long()], dim=1)
                logits = model(input_ids=sub_ids, attention_mask=sub_mask).logits[:, in_len - 1 : -1, :].float()
                lp = F.log_softmax(logits, dim=-1)
                ent = -(lp.exp() * lp).sum(dim=-1)
                ent_sum += float((ent * valid_gen.float()).sum().item())
                ent_toks += int(valid_gen.sum().item())

    grouped = [flat_outputs[i * n_samples : (i + 1) * n_samples] for i in range(len(prompts))]
    counts = [sum(answers_match(extract_boxed(r), g) for r in resps) for resps, g in zip(grouped, golds)]

    res = {
        "n_problems": len(prompts),
        "n_samples": n_samples,
        "avg_at_k": round(float(np.mean([c / n_samples for c in counts])), 4),
        "pass_at_1": round(float(np.mean([pass_at_k_unbiased(n_samples, c, 1) for c in counts])), 4),
        "pass_at_4": round(float(np.mean([pass_at_k_unbiased(n_samples, c, min(4, n_samples)) for c in counts])), 4),
        "pass_at_k": round(float(np.mean([pass_at_k_unbiased(n_samples, c, n_samples) for c in counts])), 4),
        "per_problem_correct": counts,
    }
    if levels is not None:
        hard_idx = [i for i, l in enumerate(levels) if l >= 4]
        res["hard_L4_5_avg_at_k"] = round(float(np.mean([counts[i] / n_samples for i in hard_idx])), 4)
        res["hard_L4_5_pass_at_k"] = round(float(np.mean([pass_at_k_unbiased(n_samples, counts[i], n_samples) for i in hard_idx])), 4)
    if ent_toks > 0:
        res["sample_mean_entropy"] = round(ent_sum / ent_toks, 4)
        res["entropy_valid_tokens"] = ent_toks
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", required=True, help="Comma-separated list of model specs: hub:org/model OR ckpt:run_name/final")
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--eval-name", required=True)
    parser.add_argument("--math-n", type=int, default=200)
    parser.add_argument("--math-k", type=int, default=8)
    parser.add_argument("--amc-k", type=int, default=16)
    parser.add_argument("--gsm-n", type=int, default=100)
    parser.add_argument("--gsm-k", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    t0 = time.time()

    # Load benchmarks once
    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_lvl = defaultdict(list)
    for row in m500:
        by_lvl[int(row["level"])].append(row)
    per_lvl = max(1, args.math_n // 5)
    m500_sel = [r for lvl in sorted(by_lvl) for r in by_lvl[lvl][:per_lvl]]
    m500_prompts = [format_math_prompt(r["problem"]) for r in m500_sel]
    m500_golds = [r["answer"] for r in m500_sel]
    m500_levels = [int(r["level"]) for r in m500_sel]

    amc = load_dataset("math-ai/amc23", split="test")
    amc_prompts = [format_math_prompt(r["question"]) for r in amc]
    amc_golds = [str(r["answer"]) for r in amc]

    gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_sel = list(gsm)[: args.gsm_n]
    gsm_prompts = [format_math_prompt(r["question"]) for r in gsm_sel]
    gsm_golds = [extract_gsm8k_gold(r["answer"]) for r in gsm_sel]

    results = {}
    for spec in [s.strip() for s in args.targets.split(",") if s.strip()]:
        ts = time.time()
        cleanup_dir = None
        if spec.startswith("ckpt:"):
            rel = spec[len("ckpt:") :]
            dl = snapshot_download(
                repo_id=args.hf_repo,
                repo_type="dataset",
                allow_patterns=[f"checkpoints/{rel}/*"],
                local_dir="/tmp/eval_dl",
            )
            model_path = str(Path(dl) / "checkpoints" / rel)
            cleanup_dir = model_path
        elif spec.startswith("hub:"):
            model_path = spec[len("hub:") :]
        else:
            model_path = spec

        print(f"[Eval] Loading {spec} ({model_path})...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to(device)
        model.eval()

        r_math = eval_benchmark(model, tok, m500_prompts, m500_golds, m500_levels, args.math_k, 768, args.batch_size, device, measure_entropy=True)
        r_amc = eval_benchmark(model, tok, amc_prompts, amc_golds, None, args.amc_k, 768, args.batch_size, device)
        r_gsm = eval_benchmark(model, tok, gsm_prompts, gsm_golds, None, args.gsm_k, 512, args.batch_size, device)

        results[spec] = {
            "math500": r_math,
            "amc23": r_amc,
            "gsm8k": r_gsm,
            "eval_sec": round(time.time() - ts, 1),
        }
        print(
            f"  -> {spec}: MATH500 avg@{args.math_k}={r_math['avg_at_k']:.3f} Pass@{args.math_k}={r_math['pass_at_k']:.3f} "
            f"(Hard L4-5: avg={r_math['hard_L4_5_avg_at_k']:.3f}, Pass@k={r_math['hard_L4_5_pass_at_k']:.3f}) | "
            f"AMC23 avg@{args.amc_k}={r_amc['avg_at_k']:.3f} Pass@{args.amc_k}={r_amc['pass_at_k']:.3f} | "
            f"GSM8K avg@{args.gsm_k}={r_gsm['avg_at_k']:.3f} | H={r_math.get('sample_mean_entropy', 0):.3f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()
        if cleanup_dir:
            shutil.rmtree(cleanup_dir, ignore_errors=True)

        # Incremental checkpoint upload so partial progress is never lost on timeout
        partial_sec = time.time() - t0
        partial_report = {
            "eval_name": args.eval_name,
            "total_wall_sec": round(partial_sec, 1),
            "estimated_a100_cost_usd": round((partial_sec / 3600.0) * 2.50, 3),
            "results": results,
        }
        out_file = f"/tmp/eval_{args.eval_name}.json"
        with open(out_file, "w") as f:
            json.dump(partial_report, f, indent=2)
        HfApi().upload_file(path_or_fileobj=out_file, path_in_repo=f"evals/{args.eval_name}.json", repo_id=args.hf_repo, repo_type="dataset")

    total_sec = time.time() - t0
    report = {
        "eval_name": args.eval_name,
        "total_wall_sec": round(total_sec, 1),
        "estimated_a100_cost_usd": round((total_sec / 3600.0) * 2.50, 3),
        "results": results,
    }
    out_file = f"/tmp/eval_{args.eval_name}.json"
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)
    HfApi().upload_file(path_or_fileobj=out_file, path_in_repo=f"evals/{args.eval_name}.json", repo_id=args.hf_repo, repo_type="dataset")
    print("\n=== EVAL_REPORT_JSON_BEGIN ===")
    print(json.dumps(report, indent=2))
    print("=== EVAL_REPORT_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
