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
Job 2B Pass@64 Support Comparison (7B -> 1.7B):
Runs exact eval_pass64_gate.py protocol (AMC23 Pass@{1,2,4,8,16,32,64} +
MATH-500 Hard L4-5 Pass@{1,2,4,8,16,32} + fixed stratified pad-masked entropy) on:
  1. ckpt:online_7b_direct_opd_25_s42/final
  2. adapters/r1_7b_alltok_direct_opd_s42.pt (scale=1.0)
  3. adapters/r1_7b_fork_2round_moving_s42.pt (scale=1.0)
Incremental JSON upload to Fluxx08/res-opd-artifacts/evals/job2b_pass64_compare.json.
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
def eval_large_k(model, tok, prompts, golds, n_samples, ks, max_new_tokens, batch_size, device, measure_entropy=False):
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
        flat_outputs.extend(tok.batch_decode(gen_ids, skip_special_tokens=True))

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

    curve = {f"pass@{k}": round(float(np.mean([pass_at_k_unbiased(n_samples, c, k) for c in counts])), 4) for k in ks if k <= n_samples}
    res = {
        "n_problems": len(prompts),
        "n_samples": n_samples,
        "avg": round(float(np.mean([c / n_samples for c in counts])), 4),
        "curve": curve,
        "zero_solve_count": int(sum(1 for c in counts if c == 0)),
        "per_problem_correct": counts,
    }
    if ent_toks > 0:
        res["sample_mean_entropy"] = round(ent_sum / ent_toks, 4)
        res["entropy_valid_tokens"] = ent_toks
    return res


def upload_report(results: dict, t0: float, hf_repo: str):
    sec = time.time() - t0
    report = {
        "eval_name": "job2b_pass64_compare",
        "total_wall_sec": round(sec, 1),
        "estimated_a100_cost_usd": round((sec / 3600.0) * 2.50, 3),
        "results": results,
    }
    out_file = "/tmp/job2b_pass64_compare.json"
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)
    HfApi().upload_file(
        path_or_fileobj=out_file,
        path_in_repo="evals/job2b_pass64_compare.json",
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
        prev_path = hf_hub_download(args.hf_repo, "evals/job2b_pass64_compare.json", repo_type="dataset")
        with open(prev_path) as f:
            results = json.load(f).get("results", {})
        print(f"[Resume] Loaded {len(results)} existing models: {list(results.keys())}", flush=True)
    except Exception:
        pass

    # 1. Online 7B Direct-OPD checkpoint
    if "online_7b_direct_opd_25_s42" not in results:
        print("[1/3] Evaluating ckpt:online_7b_direct_opd_25_s42/final...", flush=True)
        ts = time.time()
        dl = snapshot_download(
            repo_id=args.hf_repo,
            repo_type="dataset",
            allow_patterns=["checkpoints/online_7b_direct_opd_25_s42/final/*"],
            local_dir="/tmp/eval_dl_p64",
        )
        ckpt_path = str(Path(dl) / "checkpoints" / "online_7b_direct_opd_25_s42" / "final")
        tok = AutoTokenizer.from_pretrained(ckpt_path, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            ckpt_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to(device)
        model.eval()
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        r_amc = eval_large_k(model, tok, amc_prompts, amc_golds, 64, [1, 2, 4, 8, 16, 32, 64], 768, args.batch_size, device, measure_entropy=False)
        r_hard = eval_large_k(model, tok, hard_prompts, hard_golds, 32, [1, 2, 4, 8, 16, 32], 768, args.batch_size, device, measure_entropy=True)
        results["online_7b_direct_opd_25_s42"] = {"amc23": r_amc, "math500_hard_L4_5": r_hard, "eval_sec": round(time.time() - ts, 1)}
        print(f"  -> online_7b_direct_opd_25_s42: AMC23={r_amc['curve']} | Hard={r_hard['curve']} | H={r_hard.get('sample_mean_entropy')}", flush=True)
        del model
        torch.cuda.empty_cache()
        shutil.rmtree(ckpt_path, ignore_errors=True)
        upload_report(results, t0, args.hf_repo)

    # 2 & 3. Offline 7B Rank-1 Adapters on Qwen3-1.7B-Base
    tok = AutoTokenizer.from_pretrained(m2_base_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base_model = AutoModelForCausalLM.from_pretrained(
        m2_base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    adapters = attach_rank1_adapters(base_model)
    base_model.eval()

    for idx, (label, repo_path) in enumerate(
        [
            ("r1_7b_alltok_direct_opd_a1.0", "adapters/r1_7b_alltok_direct_opd_s42.pt"),
            ("r1_7b_fork_2round_moving_a1.0", "adapters/r1_7b_fork_2round_moving_s42.pt"),
        ],
        start=2,
    ):
        if label in results:
            print(f"[{idx}/3] Skipping already-completed {label}", flush=True)
            continue
        print(f"[{idx}/3] Evaluating {label} ({repo_path})...", flush=True)
        ts = time.time()
        pt_path = hf_hub_download(args.hf_repo, repo_path, repo_type="dataset")
        state = torch.load(pt_path, map_location=device)
        for name, mod in adapters.items():
            mod.lora_A.data.copy_(state[name]["lora_A"].to(device))
            mod.lora_B.data.copy_(state[name]["lora_B"].to(device))
            mod.scale = 1.0
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        r_amc = eval_large_k(base_model, tok, amc_prompts, amc_golds, 64, [1, 2, 4, 8, 16, 32, 64], 768, args.batch_size, device, measure_entropy=False)
        r_hard = eval_large_k(base_model, tok, hard_prompts, hard_golds, 32, [1, 2, 4, 8, 16, 32], 768, args.batch_size, device, measure_entropy=True)
        results[label] = {"amc23": r_amc, "math500_hard_L4_5": r_hard, "eval_sec": round(time.time() - ts, 1)}
        print(f"  -> {label}: AMC23={r_amc['curve']} | Hard={r_hard['curve']} | H={r_hard.get('sample_mean_entropy')}", flush=True)
        upload_report(results, t0, args.hf_repo)

    report = upload_report(results, t0, args.hf_repo)
    print("\n=== JOB2B_PASS64_JSON_BEGIN ===")
    print(json.dumps(report, indent=2))
    print("=== JOB2B_PASS64_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
