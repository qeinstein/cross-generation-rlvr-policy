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
Job 5A-3 — Phase 5A 4B Large-k Support Check (14B -> Qwen3-4B-Base):
Runs AMC23 Pass@{1,2,4,8,16,32,64} + MATH-500 Hard L4-5 Pass@{1,2,4,8,16,32} +
fixed stratified pad-masked entropy on:
  1. qwen3_4b_base
  2. qwen3_4b_relex_25_s42 (ckpt:qwen3_4b_relex_25_s42/final)
  3. r1_14b_to_4b_alltok_direct_opd_a1.0 (adapters/r1_14b_to_4b_alltok_direct_opd_s42.pt)
  4. top_fork_compiler (CLI-specified adapter & scale)
Incremental upload + resume to Fluxx08/res-opd-artifacts/evals/phase5a_4b_pass64.json.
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

TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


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
    p, g = normalize_answer(pred), normalize_answer(gold)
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


class Rank1Linear(nn.Module):
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_A = nn.Parameter(torch.empty(1, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, 1, dtype=torch.float32, device=base.weight.device))
        self.scale = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.scale == 0.0:
            return out
        return out + (F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale).to(out.dtype)


def attach_rank1_adapters(model: nn.Module) -> dict[str, Rank1Linear]:
    adapters = {}
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in TARGET_SUFFIXES:
                wrapped = Rank1Linear(child)
                setattr(module, child_name, wrapped)
                adapters[f"{name}.{child_name}" if name else child_name] = wrapped
    return adapters


@torch.inference_mode()
def eval_large_k(model, tok, prompts, golds, n_samples, ks, max_new_tokens, batch_size, device, measure_entropy=False):
    tok.padding_side = "left"
    flat_p = [p for p in prompts for _ in range(n_samples)]
    flat_out = []
    ent_sum, ent_toks = 0.0, 0
    for st in range(0, len(flat_p), batch_size):
        enc = tok(flat_p[st : st + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.95,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        )
        gen_ids = out[:, in_len:]
        flat_out.extend(tok.batch_decode(gen_ids, skip_special_tokens=True))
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

    grouped = [flat_out[i * n_samples : (i + 1) * n_samples] for i in range(len(prompts))]
    counts = [sum(answers_match(extract_boxed(r), g) for r in resps) for resps, g in zip(grouped, golds)]
    curve = {f"pass@{k}": round(float(np.mean([pass_at_k_unbiased(n_samples, c, k) for c in counts])), 4) for k in ks if k <= n_samples}
    res = {
        "n_problems": len(prompts),
        "n_samples": n_samples,
        "avg": round(float(np.mean([c / n_samples for c in counts])), 4),
        "curve": curve,
        "zero_solve_count": int(sum(1 for c in counts if c == 0)),
    }
    if ent_toks > 0:
        res["sample_mean_entropy"] = round(ent_sum / ent_toks, 4)
        res["entropy_valid_tokens"] = ent_toks
    return res


def upload_report(results: dict, t0: float, hf_repo: str):
    sec = time.time() - t0
    rep = {
        "eval_name": "phase5a_4b_pass64",
        "total_wall_sec": round(sec, 1),
        "estimated_a100_cost_usd": round((sec / 3600.0) * 2.50, 3),
        "results": results,
    }
    with open("/tmp/phase5a_4b_pass64.json", "w") as f:
        json.dump(rep, f, indent=2)
    HfApi().upload_file(
        path_or_fileobj="/tmp/phase5a_4b_pass64.json",
        path_in_repo="evals/phase5a_4b_pass64.json",
        repo_id=hf_repo,
        repo_type="dataset",
    )
    return rep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--top-fork-label", default="r1_14b_to_4b_fork_2round_moving_a1.0")
    parser.add_argument("--top-fork-adapter", default="adapters/r1_14b_to_4b_fork_2round_moving_s42.pt")
    parser.add_argument("--top-fork-scale", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda"
    t0 = time.time()
    m2_id = "Qwen/Qwen3-4B-Base"

    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_lvl = defaultdict(list)
    for row in m500:
        by_lvl[int(row["level"])].append(row)
    hard_sel = by_lvl[4][:30] + by_lvl[5][:30]
    hard_p = [format_math_prompt(r["problem"]) for r in hard_sel]
    hard_g = [str(r["answer"]) for r in hard_sel]

    amc = list(load_dataset("math-ai/amc23", split="test"))
    amc_p = [format_math_prompt(r["question"]) for r in amc]
    amc_g = [str(r["answer"]) for r in amc]

    results = {}
    try:
        prev = hf_hub_download(args.hf_repo, "evals/phase5a_4b_pass64.json", repo_type="dataset")
        results = json.load(open(prev)).get("results", {})
        print(f"[Resume] Loaded {len(results)} models: {list(results.keys())}", flush=True)
    except Exception:
        pass

    tok = AutoTokenizer.from_pretrained(m2_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    adapter_specs = [
        ("qwen3_4b_base", None, 0.0),
        ("r1_14b_to_4b_alltok_direct_opd_a1.0", "adapters/r1_14b_to_4b_alltok_direct_opd_s42.pt", 1.0),
        (args.top_fork_label, args.top_fork_adapter, args.top_fork_scale),
    ]
    if any(lbl not in results for lbl, _, _ in adapter_specs):
        base_model = AutoModelForCausalLM.from_pretrained(m2_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
        adapters = attach_rank1_adapters(base_model)
        base_model.eval()
        for lbl, repo_path, scale in adapter_specs:
            if lbl in results:
                continue
            print(f"[4B Pass@64] Evaluating {lbl}...", flush=True)
            ts = time.time()
            if repo_path is None:
                for m in adapters.values():
                    m.scale = 0.0
                torch.manual_seed(args.seed); np.random.seed(args.seed)
                r_amc = eval_large_k(base_model, tok, amc_p, amc_g, 64, [1, 2, 4, 8, 16, 32, 64], 768, args.batch_size, device, False)
                r_hard = eval_large_k(base_model, tok, hard_p, hard_g, 32, [1, 2, 4, 8, 16, 32], 768, args.batch_size, device, True)
            else:
                pt = hf_hub_download(args.hf_repo, repo_path, repo_type="dataset")
                state = torch.load(pt, map_location=device)
                with torch.no_grad():
                    for name, mod in adapters.items():
                        mod.lora_A.data.copy_(state[name]["lora_A"].to(device))
                        mod.lora_B.data.copy_(state[name]["lora_B"].to(device))
                        mod.base.weight.data.add_((scale * (mod.lora_B @ mod.lora_A)).to(mod.base.weight.dtype))
                        mod.scale = 0.0
                try:
                    torch.manual_seed(args.seed); np.random.seed(args.seed)
                    r_amc = eval_large_k(base_model, tok, amc_p, amc_g, 64, [1, 2, 4, 8, 16, 32, 64], 768, args.batch_size, device, False)
                    r_hard = eval_large_k(base_model, tok, hard_p, hard_g, 32, [1, 2, 4, 8, 16, 32], 768, args.batch_size, device, True)
                finally:
                    with torch.no_grad():
                        for mod in adapters.values():
                            mod.base.weight.data.sub_((scale * (mod.lora_B @ mod.lora_A)).to(mod.base.weight.dtype))
            results[lbl] = {"amc23": r_amc, "math500_hard_L4_5": r_hard, "eval_sec": round(time.time() - ts, 1)}
            print(f"  -> {lbl}: AMC23={r_amc['curve']} | Hard={r_hard['curve']} | H={r_hard.get('sample_mean_entropy')}", flush=True)
            upload_report(results, t0, args.hf_repo)
        del base_model
        torch.cuda.empty_cache()

    if "qwen3_4b_relex_25_s42" not in results:
        print("[4B Pass@64] Evaluating qwen3_4b_relex_25_s42...", flush=True)
        ts = time.time()
        ckpt_rel = "checkpoints/qwen3_4b_relex_25_s42/final"
        dl = snapshot_download(repo_id=args.hf_repo, repo_type="dataset", allow_patterns=[f"{ckpt_rel}/*"], local_dir="/tmp/eval_4b_p64")
        ckpt_path = str(Path(dl) / ckpt_rel)
        m = AutoModelForCausalLM.from_pretrained(ckpt_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
        m.eval()
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        r_amc = eval_large_k(m, tok, amc_p, amc_g, 64, [1, 2, 4, 8, 16, 32, 64], 768, args.batch_size, device, False)
        r_hard = eval_large_k(m, tok, hard_p, hard_g, 32, [1, 2, 4, 8, 16, 32], 768, args.batch_size, device, True)
        results["qwen3_4b_relex_25_s42"] = {"amc23": r_amc, "math500_hard_L4_5": r_hard, "eval_sec": round(time.time() - ts, 1)}
        print(f"  -> qwen3_4b_relex_25_s42: AMC23={r_amc['curve']} | Hard={r_hard['curve']} | H={r_hard.get('sample_mean_entropy')}", flush=True)
        del m
        torch.cuda.empty_cache()
        shutil.rmtree(ckpt_path, ignore_errors=True)
        upload_report(results, t0, args.hf_repo)

    rep = upload_report(results, t0, args.hf_repo)
    print("\n=== PHASE5A_4B_PASS64_JSON_BEGIN ===")
    print(json.dumps(rep, indent=2))
    print("=== PHASE5A_4B_PASS64_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
