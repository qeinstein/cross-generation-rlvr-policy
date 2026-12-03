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
Job 4B — Phase 4 Pass@64 Solution Diversity Audit:
On AMC23 (k=64) and MATH-500 Hard L4-5 (k=32) for:
  - Base (Qwen/Qwen3-1.7B-Base)
  - 25% Scratch GRPO (ckpt:qwen3_scratch_grpo_s42/step_20)
  - 25% Online Direct-OPD (ckpt:qwen3_direct_opd_25_s42/final)
  - r1_alltok_direct_opd (adapters/r1_alltok_direct_opd_s42.pt, alpha=1.0)
  - r1_fork_compiler (adapters/r1_fork_compiler_s42.pt, alpha=1.0)
Computes trajectory diversity on solved problems (mean Distinct-4, 1 - self-BLEU,
1 - pairwise 4-gram Jaccard across correct completions) and average distinct
final-answer candidates explored among failed attempts.
Saves incrementally with resume to Fluxx08/res-opd-artifacts/evals/phase4_diversity_audit.json.
"""

import argparse
import json
import math
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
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


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def sentence_bleu4(hyp: list[str], ref: list[str]) -> float:
    if not hyp or not ref:
        return 0.0
    # Smoothed BLEU-4 (method 1: +1 smoothing on n>=2)
    precisions = []
    for n in range(1, 5):
        h_ng = Counter(ngrams(hyp, n))
        r_ng = Counter(ngrams(ref, n))
        if not h_ng:
            precisions.append(1e-9)
            continue
        overlap = sum(min(cnt, r_ng[g]) for g, cnt in h_ng.items())
        total = sum(h_ng.values())
        if n == 1:
            p = overlap / max(1, total)
        else:
            p = (overlap + 1.0) / (total + 1.0)
        precisions.append(max(p, 1e-9))
    bp = 1.0 if len(hyp) >= len(ref) else math.exp(1.0 - len(ref) / max(1, len(hyp)))
    return float(bp * math.exp(sum(math.log(p) for p in precisions) / 4.0))


def compute_diversity_metrics(grouped_outputs: list[list[str]], golds: list[str], n_samples: int, ks: list[int]):
    counts = []
    distinct4_correct = []
    inv_selfbleu_correct = []
    inv_jaccard4_correct = []
    distinct_failed_ans = []
    distinct_failed_ratio = []
    distinct_all_ans = []

    for resps, g in zip(grouped_outputs, golds):
        corr_texts = []
        fail_answers = []
        all_answers = []
        for r in resps:
            ext = normalize_answer(extract_boxed(r))
            if ext:
                all_answers.append(ext)
            if answers_match(ext, g):
                corr_texts.append(r)
            else:
                if ext:
                    fail_answers.append(ext)

        counts.append(len(corr_texts))
        distinct_all_ans.append(len(set(all_answers)))

        if len(fail_answers) >= 2:
            distinct_failed_ans.append(len(set(fail_answers)))
            distinct_failed_ratio.append(len(set(fail_answers)) / len(fail_answers))

        if len(corr_texts) >= 2:
            # Cap at 16 correct trajectories per problem for fast, uniform pairwise metrics
            sub = corr_texts[:16]
            tok_lists = [t.split() for t in sub]
            all_4g = [ng for tl in tok_lists for ng in ngrams(tl, 4)]
            if all_4g:
                distinct4_correct.append(len(set(all_4g)) / len(all_4g))

            sets4 = [set(ngrams(tl, 4)) for tl in tok_lists]
            pair_jacc = []
            pair_bleu = []
            for i in range(len(sub)):
                for j in range(i + 1, len(sub)):
                    u = len(sets4[i] | sets4[j])
                    if u > 0:
                        pair_jacc.append(1.0 - len(sets4[i] & sets4[j]) / u)
                    b = 0.5 * (sentence_bleu4(tok_lists[i], tok_lists[j]) + sentence_bleu4(tok_lists[j], tok_lists[i]))
                    pair_bleu.append(1.0 - b)
            if pair_jacc:
                inv_jaccard4_correct.append(float(np.mean(pair_jacc)))
            if pair_bleu:
                inv_selfbleu_correct.append(float(np.mean(pair_bleu)))

    curve = {f"pass@{k}": round(float(np.mean([pass_at_k_unbiased(n_samples, c, k) for c in counts])), 4) for k in ks if k <= n_samples}
    return {
        "n_problems": len(golds),
        "n_samples": n_samples,
        "curve": curve,
        "zero_solve_count": int(sum(1 for c in counts if c == 0)),
        "solved_ge2_count": len(distinct4_correct),
        "mean_distinct4_correct": round(float(np.mean(distinct4_correct)), 4) if distinct4_correct else 0.0,
        "mean_1_minus_selfbleu_correct": round(float(np.mean(inv_selfbleu_correct)), 4) if inv_selfbleu_correct else 0.0,
        "mean_1_minus_jaccard4_correct": round(float(np.mean(inv_jaccard4_correct)), 4) if inv_jaccard4_correct else 0.0,
        "mean_distinct_failed_answers": round(float(np.mean(distinct_failed_ans)), 4) if distinct_failed_ans else 0.0,
        "mean_distinct_failed_ratio": round(float(np.mean(distinct_failed_ratio)), 4) if distinct_failed_ratio else 0.0,
        "mean_distinct_all_answers": round(float(np.mean(distinct_all_ans)), 4) if distinct_all_ans else 0.0,
    }


TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class Rank1Linear(nn.Module):
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.lora_A = nn.Parameter(torch.empty(1, self.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, 1, dtype=torch.float32, device=base.weight.device))
        self.scale = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.scale == 0.0:
            return out
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def attach_rank1_adapters(model: nn.Module) -> dict[str, Rank1Linear]:
    adapters = {}
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in TARGET_SUFFIXES:
                wrapped = Rank1Linear(child)
                setattr(module, child_name, wrapped)
                full_name = f"{name}.{child_name}" if name else child_name
                adapters[full_name] = wrapped
    return adapters


@torch.inference_mode()
def generate_grouped(model, tok, prompts: list[str], n_samples: int, max_new_tokens: int, batch_size: int, device: str):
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
    return [flat_outputs[i * n_samples : (i + 1) * n_samples] for i in range(len(prompts))]


def upload_report(results: dict, t0: float, hf_repo: str):
    sec = time.time() - t0
    report = {
        "eval_name": "phase4_diversity_audit",
        "total_wall_sec": round(sec, 1),
        "estimated_a100_cost_usd": round((sec / 3600.0) * 2.50, 3),
        "results": results,
    }
    out_file = "/tmp/phase4_diversity_audit.json"
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)
    HfApi().upload_file(
        path_or_fileobj=out_file,
        path_in_repo="evals/phase4_diversity_audit.json",
        repo_id=hf_repo,
        repo_type="dataset",
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--batch-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda"
    t0 = time.time()
    m2_base_id = "Qwen/Qwen3-1.7B-Base"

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
    try:
        prev = hf_hub_download(args.hf_repo, "evals/phase4_diversity_audit.json", repo_type="dataset")
        with open(prev) as f:
            results = json.load(f).get("results", {})
        print(f"[Resume] Loaded {len(results)} existing models: {list(results.keys())}", flush=True)
    except Exception:
        pass

    full_targets = [
        ("qwen3_base", None),
        ("scratch_grpo_25_s42", "checkpoints/qwen3_scratch_grpo_s42/step_20"),
        ("online_direct_opd_25_s42", "checkpoints/qwen3_direct_opd_25_s42/final"),
    ]
    for label, ckpt_rel in full_targets:
        if label in results:
            print(f"[Skip] {label} already done.", flush=True)
            continue
        print(f"[Diversity] Evaluating {label}...", flush=True)
        ts = time.time()
        cleanup = None
        if ckpt_rel is None:
            model_path = m2_base_id
        else:
            dl = snapshot_download(
                repo_id=args.hf_repo,
                repo_type="dataset",
                allow_patterns=[f"{ckpt_rel}/*"],
                local_dir="/tmp/eval_div",
            )
            model_path = str(Path(dl) / ckpt_rel)
            cleanup = model_path
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to(device)
        model.eval()
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        amc_out = generate_grouped(model, tok, amc_prompts, 64, 768, args.batch_size, device)
        hard_out = generate_grouped(model, tok, hard_prompts, 32, 768, args.batch_size, device)
        r_amc = compute_diversity_metrics(amc_out, amc_golds, 64, [1, 8, 16, 32, 64])
        r_hard = compute_diversity_metrics(hard_out, hard_golds, 32, [1, 8, 16, 32])
        results[label] = {"amc23": r_amc, "math500_hard_L4_5": r_hard, "eval_sec": round(time.time() - ts, 1)}
        print(
            f"  -> {label}: AMC23 P@64={r_amc['curve']['pass@64']} D4={r_amc['mean_distinct4_correct']} "
            f"1-sBLEU={r_amc['mean_1_minus_selfbleu_correct']} FailAns={r_amc['mean_distinct_failed_answers']} | "
            f"Hard P@32={r_hard['curve']['pass@32']} D4={r_hard['mean_distinct4_correct']} FailAns={r_hard['mean_distinct_failed_answers']}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()
        if cleanup:
            shutil.rmtree(cleanup, ignore_errors=True)
        upload_report(results, t0, args.hf_repo)

    # Rank-1 adapters
    adapter_targets = [
        ("r1_alltok_direct_opd_a1.0", "adapters/r1_alltok_direct_opd_s42.pt", 1.0),
        ("r1_fork_compiler_a1.0", "adapters/r1_fork_compiler_s42.pt", 1.0),
    ]
    if any(lbl not in results for lbl, _, _ in adapter_targets):
        tok = AutoTokenizer.from_pretrained(m2_base_id, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        base_model = AutoModelForCausalLM.from_pretrained(
            m2_base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to(device)
        adapters = attach_rank1_adapters(base_model)
        base_model.eval()
        for label, repo_path, scale in adapter_targets:
            if label in results:
                continue
            print(f"[Diversity] Evaluating {label}...", flush=True)
            ts = time.time()
            pt = hf_hub_download(args.hf_repo, repo_path, repo_type="dataset")
            state = torch.load(pt, map_location=device)
            for name, mod in adapters.items():
                mod.lora_A.data.copy_(state[name]["lora_A"].to(device))
                mod.lora_B.data.copy_(state[name]["lora_B"].to(device))
                mod.scale = scale
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            amc_out = generate_grouped(base_model, tok, amc_prompts, 64, 768, args.batch_size, device)
            hard_out = generate_grouped(base_model, tok, hard_prompts, 32, 768, args.batch_size, device)
            r_amc = compute_diversity_metrics(amc_out, amc_golds, 64, [1, 8, 16, 32, 64])
            r_hard = compute_diversity_metrics(hard_out, hard_golds, 32, [1, 8, 16, 32])
            results[label] = {"amc23": r_amc, "math500_hard_L4_5": r_hard, "eval_sec": round(time.time() - ts, 1)}
            print(
                f"  -> {label}: AMC23 P@64={r_amc['curve']['pass@64']} D4={r_amc['mean_distinct4_correct']} "
                f"1-sBLEU={r_amc['mean_1_minus_selfbleu_correct']} FailAns={r_amc['mean_distinct_failed_answers']} | "
                f"Hard P@32={r_hard['curve']['pass@32']} D4={r_hard['mean_distinct4_correct']} FailAns={r_hard['mean_distinct_failed_answers']}",
                flush=True,
            )
            upload_report(results, t0, args.hf_repo)

    report = upload_report(results, t0, args.hf_repo)
    print("\n=== PHASE4_DIVERSITY_JSON_BEGIN ===")
    print(json.dumps(report, indent=2))
    print("=== PHASE4_DIVERSITY_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
