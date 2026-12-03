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
Job 2B-1 — Phase 4 Effective-Rank SVD Audit (~5m, zero training):
On the EXACT same 256 static Qwen3-1.7B-Base prefixes (seed=42, 1.5B teacher), computes
the first-order accumulated weight-gradient matrix G_l across attention and MLP projections
at theta_{M2_base} for 5 losses:
  1. raw_endpoint_kd        (r1_naive_alltok_kd, 100% tokens)
  2. alltok_direct_opd      (Delta_RL, 100% tokens)
  3. rand20_direct_opd      (Random-20% token mask null control for token-count rank reduction)
  4. alltok_af_resopd       (Delta_AF, 100% tokens)
  5. fork_af_resopd_anchor  (r1_fork_compiler, top-20% forks + routine anchor)

Reports per-layer and mean:
  - Top-1 Spectral Energy: sigma_1^2 / sum(sigma_i^2)
  - Top-4 Spectral Energy: sum_{i<=4} sigma_i^2 / sum(sigma_i^2)
  - Stable Rank:           ||G_l||_F^2 / ||G_l||_2^2 = sum(sigma_i^2) / sigma_1^2
  - Effective Rank:        exp(-sum(p_i * log(p_i))), p_i = sigma_i^2 / sum(sigma_j^2)
"""

import argparse
import json
import math
import random
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer


TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def format_math_prompt(problem: str) -> str:
    return (
        "Solve the following math problem step by step. "
        "Put your final answer within \\boxed{}.\n\n"
        f"Problem: {problem}\n\nSolution:"
    )


def load_unlabeled_calibration_prompts(n_prompts: int = 256, seed: int = 42) -> list[str]:
    test_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    test_problems = {re.sub(r"\s+", " ", r["problem"].strip()) for r in test_ds}
    train_ds = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")
    prompts = []
    for row in train_ds:
        prob_norm = re.sub(r"\s+", " ", row["problem"].strip())
        if prob_norm in test_problems:
            continue
        lvl_str = str(row.get("level", "Level 3"))
        m = re.search(r"(\d+)", lvl_str)
        lvl = int(m.group(1)) if m else 3
        if lvl < 2:
            continue
        prompts.append(format_math_prompt(row["problem"]))
    rng = random.Random(seed)
    rng.shuffle(prompts)
    return prompts[:n_prompts]


def spectral_metrics(G: torch.Tensor) -> dict:
    s = torch.linalg.svdvals(G.float())
    s2 = s * s
    tot = float(s2.sum().item())
    if tot <= 1e-20:
        return {"top1_energy": 0.0, "top4_energy": 0.0, "stable_rank": 0.0, "effective_rank": 0.0, "fro_norm": 0.0}
    p = (s2 / tot).clamp_min(1e-15)
    top1 = float(p[0].item())
    top4 = float(p[: min(4, len(p))].sum().item())
    stable_rank = 1.0 / max(top1, 1e-12)
    eff_rank = float(torch.exp(-(p * torch.log(p)).sum()).item())
    return {
        "top1_energy": round(top1, 6),
        "top4_energy": round(top4, 6),
        "stable_rank": round(stable_rank, 4),
        "effective_rank": round(eff_rank, 4),
        "fro_norm": round(math.sqrt(tot), 6),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-calib", type=int, default=256)
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = "cuda"
    t0 = time.time()

    m1_base_id = "Qwen/Qwen2.5-1.5B"
    m1_rl_id = "hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo"
    m2_base_id = "Qwen/Qwen3-1.7B-Base"
    shared_vocab = 151665

    print("[SVD Audit 1/3] Generating exact same 256 static prefixes from Qwen3-1.7B-Base...", flush=True)
    calib_prompts = load_unlabeled_calibration_prompts(args.n_calib, args.seed)
    tok = AutoTokenizer.from_pretrained(m2_base_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    m2 = AutoModelForCausalLM.from_pretrained(
        m2_base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    m2.eval()
    sequences = []
    with torch.inference_mode():
        for st in range(0, len(calib_prompts), 128):
            bp = calib_prompts[st : st + 128]
            enc = tok(bp, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            in_len = enc["input_ids"].shape[1]
            out = m2.generate(
                **enc, max_new_tokens=640, do_sample=True, temperature=1.0, top_p=0.95,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
            for b in range(out.shape[0]):
                prompt_nonpad = enc["attention_mask"][b].nonzero(as_tuple=True)[0]
                p_start = int(prompt_nonpad[0].item())
                p_len = in_len - p_start
                gen_part = out[b, in_len:]
                eos_pos = (gen_part == tok.eos_token_id).nonzero(as_tuple=True)[0]
                g_len = int(eos_pos[0].item()) + 1 if len(eos_pos) > 0 else gen_part.shape[0]
                if g_len < 8:
                    continue
                full_ids = torch.cat([out[b, p_start:in_len], gen_part[:g_len]], dim=0).cpu()
                sequences.append({"ids": full_ids, "p_len": p_len, "g_len": g_len})

        for s in sequences:
            ids = s["ids"].unsqueeze(0).to(device)
            p_len, g_len = s["p_len"], s["g_len"]
            logits = m2(input_ids=ids).logits[0, p_len - 1 : p_len + g_len - 1, :shared_vocab].float()
            lp = F.log_softmax(logits, dim=-1)
            ent = -(lp.exp() * lp).sum(dim=-1)
            top_lp, top_idx = torch.topk(lp, k=32, dim=-1)
            s["ent_m2"] = ent.cpu()
            s["top_idx"] = top_idx.to(torch.int32).cpu()
            s["lp_m2"] = top_lp.cpu()
    del m2
    torch.cuda.empty_cache()

    print("[SVD Audit 2/3] Caching M1_base & M1_RL top-32 distributions...", flush=True)
    for model_id, key in [(m1_base_id, "lp_m1_base"), (m1_rl_id, "lp_m1_rl")]:
        mdl = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to(device)
        mdl.eval()
        with torch.inference_mode():
            for s in sequences:
                ids = s["ids"].clone()
                ids[ids >= shared_vocab] = tok.eos_token_id
                ids = ids.unsqueeze(0).to(device)
                p_len, g_len = s["p_len"], s["g_len"]
                logits = mdl(input_ids=ids).logits[0, p_len - 1 : p_len + g_len - 1, :shared_vocab].float()
                lp = F.log_softmax(logits, dim=-1)
                t_idx = s["top_idx"].long().to(device)
                s[key] = lp.gather(-1, t_idx).cpu()
        del mdl
        torch.cuda.empty_cache()

    all_ents = torch.cat([s["ent_m2"] for s in sequences])
    tau_80 = float(torch.quantile(all_ents, 0.80).item())
    gen_rng = torch.Generator().manual_seed(args.seed)

    for s in sequences:
        lp_m2, lp_m1b, lp_m1r, ent = s["lp_m2"], s["lp_m1_base"], s["lp_m1_rl"], s["ent_m2"]
        is_fork = (ent >= tau_80).unsqueeze(-1)
        is_rand20 = (torch.rand(ent.shape[0], generator=gen_rng) < 0.20).unsqueeze(-1)
        g_gate = torch.clamp(ent / max(tau_80, 1e-5), 0.0, 1.0).unsqueeze(-1)
        p_m2 = F.softmax(lp_m2, dim=-1)

        d_rl = torch.clamp(lp_m1r - lp_m1b, -3.0, 3.0)
        d_gen = lp_m2 - lp_m1b
        same_sign = (d_gen * d_rl) > 0
        d_same = torch.sign(d_rl) * torch.clamp(d_rl.abs() - d_gen.abs(), min=0.0)
        d_af = torch.clamp(torch.where(same_sign, d_same, g_gate * d_rl), -3.0, 3.0)

        p_dir = F.softmax(lp_m2 + d_rl, dim=-1)
        p_af = F.softmax(lp_m2 + d_af, dim=-1)

        s["tgt_raw_endpoint_kd"] = F.softmax(lp_m1r, dim=-1)
        s["tgt_alltok_direct_opd"] = p_dir
        s["tgt_rand20_direct_opd"] = torch.where(is_rand20, p_dir, p_m2)
        s["tgt_alltok_af_resopd"] = p_af
        s["tgt_fork_af_resopd_anchor"] = torch.where(is_fork, p_af, p_m2)

    print("[SVD Audit 3/3] Accumulating exact weight gradients G_l at theta_{M2_base} & computing SVDs...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        m2_base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    model.config.use_cache = False
    model.eval()  # deterministic, no dropout

    target_params = []
    for name, param in model.named_parameters():
        if param.ndim == 2 and any(name.endswith(f".{sfx}.weight") for sfx in TARGET_SUFFIXES):
            param.requires_grad = True
            target_params.append((name, param))
        else:
            param.requires_grad = False
    print(f"  Tracking {len(target_params)} 2D attention/MLP weight matrices", flush=True)

    loss_specs = [
        ("raw_endpoint_kd", "tgt_raw_endpoint_kd"),
        ("alltok_direct_opd", "tgt_alltok_direct_opd"),
        ("rand20_direct_opd", "tgt_rand20_direct_opd"),
        ("alltok_af_resopd", "tgt_alltok_af_resopd"),
        ("fork_af_resopd_anchor", "tgt_fork_af_resopd_anchor"),
    ]

    report = {
        "meta": {
            "n_calib": len(sequences),
            "total_tokens": sum(s["g_len"] for s in sequences),
            "tau_80": round(tau_80, 4),
            "n_matrices": len(target_params),
        },
        "summary": {},
        "by_projection_type": {},
        "per_layer": {},
    }

    total_toks_all = sum(s["g_len"] for s in sequences)
    for lname, tkey in loss_specs:
        ts = time.time()
        model.zero_grad(set_to_none=True)
        for st in range(0, len(sequences), 4):
            sub = sequences[st : st + 4]
            max_l = max(x["ids"].shape[0] for x in sub)
            inp = torch.full((len(sub), max_l), tok.pad_token_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
            for bi, x in enumerate(sub):
                L = x["ids"].shape[0]
                inp[bi, :L] = x["ids"].to(device)
                msk[bi, :L] = 1
            logits_all = model(input_ids=inp, attention_mask=msk).logits
            mb_loss = 0.0
            for bi, x in enumerate(sub):
                p_len, g_len = x["p_len"], x["g_len"]
                t_idx = x["top_idx"].long().to(device)
                lg_k = logits_all[bi, p_len - 1 : p_len + g_len - 1, :shared_vocab].gather(-1, t_idx).float()
                lp_stu_k = F.log_softmax(lg_k, dim=-1)
                p_tgt = x[tkey].to(device)
                kl = (p_tgt * (torch.log(p_tgt.clamp_min(1e-8)) - lp_stu_k)).sum(dim=-1)
                mb_loss = mb_loss + kl.sum()
            (mb_loss / total_toks_all).backward()

        per_m = {}
        by_proj = {sfx: [] for sfx in TARGET_SUFFIXES}
        for name, p in target_params:
            m = spectral_metrics(p.grad)
            per_m[name] = m
            for sfx in TARGET_SUFFIXES:
                if name.endswith(f".{sfx}.weight"):
                    by_proj[sfx].append(m)

        def agg(ms):
            return {
                "mean_top1_energy": round(float(np.mean([x["top1_energy"] for x in ms])), 5),
                "mean_top4_energy": round(float(np.mean([x["top4_energy"] for x in ms])), 5),
                "mean_stable_rank": round(float(np.mean([x["stable_rank"] for x in ms])), 3),
                "mean_effective_rank": round(float(np.mean([x["effective_rank"] for x in ms])), 3),
                "median_effective_rank": round(float(np.median([x["effective_rank"] for x in ms])), 3),
                "mean_fro_norm": round(float(np.mean([x["fro_norm"] for x in ms])), 5),
            }

        all_ms = list(per_m.values())
        report["summary"][lname] = agg(all_ms)
        report["by_projection_type"][lname] = {sfx: agg(v) for sfx, v in by_proj.items() if v}
        report["per_layer"][lname] = per_m
        s_agg = report["summary"][lname]
        print(
            f"  -> {lname:24s} ({time.time()-ts:.1f}s) | "
            f"Top1={s_agg['mean_top1_energy']:.4f} | Top4={s_agg['mean_top4_energy']:.4f} | "
            f"StableRank={s_agg['mean_stable_rank']:.2f} | EffRank={s_agg['mean_effective_rank']:.2f} "
            f"(med={s_agg['median_effective_rank']:.2f}) | Fro={s_agg['mean_fro_norm']:.5f}",
            flush=True,
        )

    report["meta"]["total_wall_sec"] = round(time.time() - t0, 1)
    report["meta"]["estimated_a100_cost_usd"] = round(((time.time() - t0) / 3600.0) * 2.50, 3)
    out_f = "/tmp/phase4_effective_rank_svd.json"
    with open(out_f, "w") as f:
        json.dump(report, f, indent=2)
    HfApi().upload_file(path_or_fileobj=out_f, path_in_repo="evals/phase4_effective_rank_svd.json", repo_id=args.hf_repo, repo_type="dataset")
    print("\n=== SVD_AUDIT_SUMMARY_BEGIN ===")
    print(json.dumps(report["summary"], indent=2))
    print("=== SVD_AUDIT_SUMMARY_END ===", flush=True)


if __name__ == "__main__":
    main()
