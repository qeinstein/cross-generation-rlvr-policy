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
Job 4A — Phase 4 Non-Math Catastrophic Forgetting Audit:
Evaluates 500 stratified non-math MMLU questions (humanities, social sciences,
biology, CS, law) + 500 ARC-Challenge questions via 0-shot log-likelihood MC on:
  - Base (Qwen/Qwen3-1.7B-Base)
  - 25% Scratch GRPO (ckpt:qwen3_scratch_grpo_s42/step_20)
  - 25% GRPO + RELEX (ckpt:qwen3_relex_25_s42/final)
  - 25% Online Direct-OPD (ckpt:qwen3_direct_opd_25_s42/final)
  - r1_alltok_direct_opd (adapters/r1_alltok_direct_opd_s42.pt, alpha=1.0)
  - r1_fork_compiler (adapters/r1_fork_compiler_s42.pt, alpha=1.0 and alpha=1.5)
Saves incrementally to Fluxx08/res-opd-artifacts/evals/phase4_forgetting_audit.json.
"""

import argparse
import json
import random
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

NON_MATH_MMLU_SUBJECTS = [
    # Humanities
    "philosophy", "world_religions", "high_school_world_history", "high_school_european_history",
    # Social sciences
    "high_school_psychology", "sociology", "high_school_macroeconomics", "high_school_government_and_politics",
    # Biology
    "college_biology", "high_school_biology", "anatomy", "clinical_knowledge",
    # Computer Science
    "college_computer_science", "high_school_computer_science", "computer_security", "machine_learning",
    # Law
    "international_law", "jurisprudence", "professional_law",
]

DOMAIN_MAP = {
    "philosophy": "humanities", "world_religions": "humanities",
    "high_school_world_history": "humanities", "high_school_european_history": "humanities",
    "high_school_psychology": "social_sciences", "sociology": "social_sciences",
    "high_school_macroeconomics": "social_sciences", "high_school_government_and_politics": "social_sciences",
    "college_biology": "biology", "high_school_biology": "biology",
    "anatomy": "biology", "clinical_knowledge": "biology",
    "college_computer_science": "cs", "high_school_computer_science": "cs",
    "computer_security": "cs", "machine_learning": "cs",
    "international_law": "law", "jurisprudence": "law", "professional_law": "law",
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
def eval_mc_first_token(model, tok, prompts: list[str], gold_indices: list[int], choice_letters: list[str], batch_size: int, device: str):
    tok.padding_side = "left"
    # Precompute token IDs for " A", " B", " C", " D" (and fallback "A", "B", ...)
    choice_ids = []
    for L in choice_letters:
        ids_sp = tok.encode(" " + L, add_special_tokens=False)
        ids_raw = tok.encode(L, add_special_tokens=False)
        choice_ids.append(ids_sp[-1] if len(ids_sp) == 1 else ids_raw[-1])
    choice_ids_t = torch.tensor(choice_ids, dtype=torch.long, device=device)

    preds = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        logits = model(**enc).logits[:, -1, :]  # left-padded -> last position is final prompt token
        scores = logits.index_select(-1, choice_ids_t)
        preds.extend(scores.argmax(dim=-1).tolist())

    correct = [int(p == g) for p, g in zip(preds, gold_indices)]
    return float(np.mean(correct)), correct


def load_mmlu_500(seed: int = 42):
    ds = load_dataset("cais/mmlu", "all", split="test")
    by_domain = defaultdict(list)
    for row in ds:
        subj = row["subject"]
        if subj in DOMAIN_MAP:
            by_domain[DOMAIN_MAP[subj]].append(row)
    rng = random.Random(seed)
    sel = []
    for dom in sorted(by_domain.keys()):
        rows = by_domain[dom]
        rng.shuffle(rows)
        sel.extend([(dom, r) for r in rows[:100]])

    letters = ["A", "B", "C", "D"]
    prompts, golds, domains = [], [], []
    for dom, r in sel:
        choices_str = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(r["choices"]))
        p = f"Question: {r['question']}\n{choices_str}\nAnswer:"
        prompts.append(p)
        golds.append(int(r["answer"]))
        domains.append(dom)
    return prompts, golds, domains


def load_arc_challenge(n: int = 500, seed: int = 42):
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    rows = [r for r in ds if len(r["choices"]["text"]) == 4]
    rng = random.Random(seed)
    rng.shuffle(rows)
    rows = rows[:n]
    letters = ["A", "B", "C", "D"]
    prompts, golds = [], []
    for r in rows:
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        key = r["answerKey"]
        if key in labels:
            gold_idx = labels.index(key)
        elif key.isdigit() and 1 <= int(key) <= 4:
            gold_idx = int(key) - 1
        else:
            continue
        choices_str = "\n".join(f"{letters[i]}. {texts[i]}" for i in range(4))
        prompts.append(f"Question: {r['question']}\n{choices_str}\nAnswer:")
        golds.append(gold_idx)
    return prompts, golds


def upload_report(results: dict, t0: float, hf_repo: str):
    sec = time.time() - t0
    report = {
        "eval_name": "phase4_forgetting_audit",
        "total_wall_sec": round(sec, 1),
        "estimated_a100_cost_usd": round((sec / 3600.0) * 2.50, 3),
        "results": results,
    }
    out_file = "/tmp/phase4_forgetting_audit.json"
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)
    HfApi().upload_file(
        path_or_fileobj=out_file,
        path_in_repo="evals/phase4_forgetting_audit.json",
        repo_id=hf_repo,
        repo_type="dataset",
    )
    return report


def eval_one(model, tok, mmlu_p, mmlu_g, mmlu_dom, arc_p, arc_g, batch_size, device):
    ts = time.time()
    mmlu_acc, mmlu_corr = eval_mc_first_token(model, tok, mmlu_p, mmlu_g, ["A", "B", "C", "D"], batch_size, device)
    dom_acc = {}
    for dom in sorted(set(mmlu_dom)):
        vals = [c for c, d in zip(mmlu_corr, mmlu_dom) if d == dom]
        dom_acc[dom] = round(float(np.mean(vals)), 4)
    arc_acc, _ = eval_mc_first_token(model, tok, arc_p, arc_g, ["A", "B", "C", "D"], batch_size, device)
    return {
        "mmlu_nonmath_500": round(mmlu_acc, 4),
        "mmlu_by_domain": dom_acc,
        "arc_challenge_500": round(arc_acc, 4),
        "n_mmlu": len(mmlu_p),
        "n_arc": len(arc_p),
        "eval_sec": round(time.time() - ts, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda"
    t0 = time.time()
    m2_base_id = "Qwen/Qwen3-1.7B-Base"

    print("[Init] Loading 500 stratified non-math MMLU + 500 ARC-Challenge...", flush=True)
    mmlu_p, mmlu_g, mmlu_dom = load_mmlu_500(args.seed)
    arc_p, arc_g = load_arc_challenge(500, args.seed)
    print(f"  Loaded MMLU={len(mmlu_p)}, ARC-Challenge={len(arc_p)}", flush=True)

    results = {}

    # Full-parameter checkpoints
    full_targets = [
        ("qwen3_base", None),
        ("scratch_grpo_25_s42", "checkpoints/qwen3_scratch_grpo_s42/step_20"),
        ("relex_25_s42", "checkpoints/qwen3_relex_25_s42/final"),
        ("online_direct_opd_25_s42", "checkpoints/qwen3_direct_opd_25_s42/final"),
    ]
    for label, ckpt_rel in full_targets:
        print(f"[Eval] {label}...", flush=True)
        cleanup = None
        if ckpt_rel is None:
            model_path = m2_base_id
        else:
            dl = snapshot_download(
                repo_id=args.hf_repo,
                repo_type="dataset",
                allow_patterns=[f"{ckpt_rel}/*"],
                local_dir="/tmp/eval_forget",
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
        results[label] = eval_one(model, tok, mmlu_p, mmlu_g, mmlu_dom, arc_p, arc_g, args.batch_size, device)
        print(f"  -> {label}: MMLU={results[label]['mmlu_nonmath_500']:.4f} | ARC-C={results[label]['arc_challenge_500']:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()
        if cleanup:
            shutil.rmtree(cleanup, ignore_errors=True)
        upload_report(results, t0, args.hf_repo)

    # Rank-1 adapters on Qwen3-1.7B-Base
    tok = AutoTokenizer.from_pretrained(m2_base_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base_model = AutoModelForCausalLM.from_pretrained(
        m2_base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    adapters = attach_rank1_adapters(base_model)
    base_model.eval()

    for label, repo_path, scale in [
        ("r1_alltok_direct_opd_a1.0", "adapters/r1_alltok_direct_opd_s42.pt", 1.0),
        ("r1_fork_compiler_a1.0", "adapters/r1_fork_compiler_s42.pt", 1.0),
        ("r1_fork_compiler_a1.5", "adapters/r1_fork_compiler_s42.pt", 1.5),
    ]:
        print(f"[Eval] {label} (scale={scale})...", flush=True)
        pt = hf_hub_download(args.hf_repo, repo_path, repo_type="dataset")
        state = torch.load(pt, map_location=device)
        for name, mod in adapters.items():
            mod.lora_A.data.copy_(state[name]["lora_A"].to(device))
            mod.lora_B.data.copy_(state[name]["lora_B"].to(device))
            mod.scale = scale
        results[label] = eval_one(base_model, tok, mmlu_p, mmlu_g, mmlu_dom, arc_p, arc_g, args.batch_size, device)
        print(f"  -> {label}: MMLU={results[label]['mmlu_nonmath_500']:.4f} | ARC-C={results[label]['arc_challenge_500']:.4f}", flush=True)
        upload_report(results, t0, args.hf_repo)

    report = upload_report(results, t0, args.hf_repo)
    print("\n=== PHASE4_FORGETTING_JSON_BEGIN ===")
    print(json.dumps(report, indent=2))
    print("=== PHASE4_FORGETTING_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
