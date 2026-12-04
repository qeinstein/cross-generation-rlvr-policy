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
Job U4b — OLMo 3 7B Stage-2 Zero-Migration Baseline (25% Scratch GRPO + CPU RELEX):
Runs completely independently in Wave 1 (zero dependency on U4a!):
  1. Trains 20-step (25% budget) r=64 LoRA Dr. GRPO on allenai/Olmo-3-1025-7B @ stage2-step47684,
     saving step_15 and step_20 LoRA states.
  2. Applies CPU RELEX extrapolating step_15, step_20 -> target step 80 (olmo3_s2_relex_25_s42),
     logging rank-1 explained variance and uploading both compact delta state
     (adapters/relex_delta_olmo3_s2_25_s42.pt) and merged checkpoint (checkpoints/olmo3_s2_relex_25_s42/final).
  3. Evaluates stage2_scratch_grpo_25_s42 and olmo3_s2_relex_25_s42 with merged bf16 weights
     (saving per_problem_correct) on MATH-500 (150), Hard L4-5, AMC23 (40), and fixed masked entropy.

Saves to Fluxx08/res-opd-artifacts/evals/upgrade4b_olmo3_relex.json.
"""

import argparse
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import gc
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
BASE_REPO = "allenai/Olmo-3-1025-7B"
S2_REV = "stage2-step47684"


def extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    depth, start = 0, idx + len("\\boxed{")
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
    s = str(ans).strip().replace("\\left", "").replace("\\right", "")
    s = s.replace("\\$", "").replace("$", "").replace(",", "").replace(" ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    return s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").strip(".")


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
    return f"Solve the following math problem step by step. Put your final answer within \\boxed{{}}.\n\nProblem: {problem}\n\nSolution:"


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 64):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, dtype=torch.float32, device=base.weight.device))
        self.scale = 1.0
        nn.init.normal_(self.lora_A, mean=0.0, std=1.0 / math.sqrt(self.in_features))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.scale == 0.0:
            return out
        return out + (F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale).to(out.dtype)


def attach_lora(model: nn.Module, rank: int = 64):
    adapters, base_cpu = {}, {}
    for name, module in list(model.named_modules()):
        for cname, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and cname in TARGET_SUFFIXES:
                fn = f"{name}.{cname}" if name else cname
                base_cpu[fn] = child.weight.detach().cpu().clone()
                w = LoRALinear(child, rank=rank)
                setattr(module, cname, w)
                adapters[fn] = w
    return adapters, base_cpu


def extract_state(adapters):
    return {k: {"lora_A": m.lora_A.detach().cpu().clone(), "lora_B": m.lora_B.detach().cpu().clone()} for k, m in adapters.items()}


@torch.no_grad()
def merge_lora(adapters, base_cpu, state_dict, device: str):
    for name, mod in adapters.items():
        w = base_cpu[name].to(device, torch.float32)
        if state_dict is not None:
            w.add_(state_dict[name]["lora_B"].to(device, torch.float32) @ state_dict[name]["lora_A"].to(device, torch.float32))
        mod.base.weight.data.copy_(w.to(mod.base.weight.dtype))
        mod.scale = 0.0


@torch.no_grad()
def restore_base(adapters, base_cpu, device: str, active_scale: float = 0.0):
    for name, mod in adapters.items():
        mod.base.weight.data.copy_(base_cpu[name].to(device, mod.base.weight.dtype))
        mod.scale = active_scale


@torch.inference_mode()
def eval_math(model, tok, prompts, golds, levels, n_samples, max_new, batch_size, device, measure_ent=False):
    tok.padding_side = "left"
    flat_p = [p for p in prompts for _ in range(n_samples)]
    flat_out = []
    ent_s, ent_t = 0.0, 0
    for st in range(0, len(flat_p), batch_size):
        enc = tok(flat_p[st : st + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.95, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        gen = out[:, in_len:]
        flat_out.extend(tok.batch_decode(gen, skip_special_tokens=True))
        if measure_ent:
            ns, mg = min(4, out.shape[0]), min(256, gen.shape[1])
            if mg > 1:
                sub = out[:ns, : in_len + mg]
                sgen = sub[:, in_len:]
                vgen = torch.zeros_like(sgen, dtype=torch.bool)
                for r in range(ns):
                    ep = (sgen[r] == tok.eos_token_id).nonzero(as_tuple=True)[0]
                    vgen[r, : (int(ep[0].item()) + 1 if len(ep) > 0 else mg)] = True
                smsk = torch.cat([enc["attention_mask"][:ns], vgen.long()], dim=1)
                lp = F.log_softmax(model(input_ids=sub, attention_mask=smsk).logits[:, in_len - 1 : -1, :].float(), dim=-1)
                ent_s += float(((-(lp.exp() * lp).sum(-1)) * vgen.float()).sum().item())
                ent_t += int(vgen.sum().item())
    counts = [int(sum(answers_match(extract_boxed(r), g) for r in flat_out[i * n_samples : (i + 1) * n_samples])) for i, g in enumerate(golds)]
    res = {
        "n_problems": len(prompts), "n_samples": n_samples,
        "avg_at_k": round(float(np.mean([c / n_samples for c in counts])), 4),
        "pass_at_1": round(float(np.mean([pass_at_k_unbiased(n_samples, c, 1) for c in counts])), 4),
        "pass_at_4": round(float(np.mean([pass_at_k_unbiased(n_samples, c, min(4, n_samples)) for c in counts])), 4),
        "pass_at_k": round(float(np.mean([pass_at_k_unbiased(n_samples, c, n_samples) for c in counts])), 4),
        "per_problem_correct": counts,
    }
    if levels is not None:
        hi = [i for i, l in enumerate(levels) if l >= 4]
        res["hard_L4_5_avg_at_k"] = round(float(np.mean([counts[i] / n_samples for i in hi])), 4)
        res["hard_L4_5_pass_at_k"] = round(float(np.mean([pass_at_k_unbiased(n_samples, counts[i], n_samples) for i in hi])), 4)
    if ent_t > 0:
        res["sample_mean_entropy"] = round(ent_s / ent_t, 4)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--grpo-steps", type=int, default=20)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda"
    t0 = time.time()

    m500 = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    by_lvl = defaultdict(list)
    for r in m500:
        by_lvl[int(r["level"])].append(r)
    m500_sel = [r for l in sorted(by_lvl) for r in by_lvl[l][:30]]
    m500_p = [format_math_prompt(r["problem"]) for r in m500_sel]
    m500_g = [str(r["answer"]) for r in m500_sel]
    m500_l = [int(r["level"]) for r in m500_sel]
    amc = list(load_dataset("math-ai/amc23", split="test"))
    amc_p = [format_math_prompt(r["question"]) for r in amc]
    amc_g = [str(r["answer"]) for r in amc]

    test_probs = {re.sub(r"\s+", " ", r["problem"].strip()) for r in m500}
    train_ds = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")
    grpo_items = []
    for row in train_ds:
        if re.sub(r"\s+", " ", row["problem"].strip()) in test_probs:
            continue
        ans = extract_boxed(row.get("solution", "")) or str(row.get("answer", ""))
        if ans:
            grpo_items.append({"prompt": format_math_prompt(row["problem"]), "gold": ans})
    rng = random.Random(args.seed)
    rng.shuffle(grpo_items)

    tok = AutoTokenizer.from_pretrained(BASE_REPO, revision=S2_REV, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = tok.pad_token_id

    model = AutoModelForCausalLM.from_pretrained(BASE_REPO, revision=S2_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
    adapters, base_cpu = attach_lora(model, rank=64)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    trainable = [p for m in adapters.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(trainable, lr=5e-5, weight_decay=0.0)
    prompts_per_step, group_size, micro_bs = 16, 8, 2
    st_15, st_20 = None, None
    idx = 0

    print(f"[1/3] Running {args.grpo_steps}-step r=64 LoRA Dr. GRPO on OLMo 3 Stage-2...", flush=True)
    for step in range(1, args.grpo_steps + 1):
        ts = time.time()
        batch = [grpo_items[(idx + i) % len(grpo_items)] for i in range(prompts_per_step)]
        idx += prompts_per_step
        flat_p = [x["prompt"] for x in batch for _ in range(group_size)]
        golds = [x["gold"] for x in batch for _ in range(group_size)]

        cur_st = extract_state(adapters)
        merge_lora(adapters, base_cpu, cur_st, device)
        model.gradient_checkpointing_disable()
        model.eval()
        model.config.use_cache = True
        tok.padding_side = "left"
        p_ids_l, r_ids_l, r_txts = [], [], []
        with torch.no_grad():
            for st in range(0, len(flat_p), 64):
                enc = tok(flat_p[st : st + 64], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
                in_len = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=512, do_sample=True, temperature=0.8, top_p=0.95, pad_token_id=pad_id, eos_token_id=tok.eos_token_id)
                for bi in range(out.shape[0]):
                    p_ids = enc["input_ids"][bi][enc["attention_mask"][bi] == 1].tolist()
                    r_ids = out[bi, in_len:].tolist()
                    if tok.eos_token_id in r_ids:
                        r_ids = r_ids[: r_ids.index(tok.eos_token_id) + 1]
                    if not r_ids:
                        r_ids = [tok.eos_token_id]
                    p_ids_l.append(p_ids)
                    r_ids_l.append(r_ids)
                    r_txts.append(tok.decode(r_ids, skip_special_tokens=True))

        restore_base(adapters, base_cpu, device, active_scale=1.0)
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

        rewards = np.array([1.0 if answers_match(extract_boxed(t), g) else 0.0 for t, g in zip(r_txts, golds)], dtype=np.float32)
        adv = np.zeros_like(rewards)
        nz = 0
        for pi in range(prompts_per_step):
            sl = slice(pi * group_size, (pi + 1) * group_size)
            grp = rewards[sl]
            adv[sl] = grp - grp.mean()
            if grp.std() > 0:
                nz += 1

        active_idx = [i for i, a in enumerate(adv) if abs(a) > 1e-8]
        if active_idx:
            opt.zero_grad(set_to_none=True)
            n_total = len(p_ids_l)
            for mb_st in range(0, len(active_idx), micro_bs):
                sub = active_idx[mb_st : mb_st + micro_bs]
                mb_p, mb_r = [p_ids_l[i] for i in sub], [r_ids_l[i] for i in sub]
                mb_adv = torch.tensor([adv[i] for i in sub], dtype=torch.float32, device=device)
                seqs = [p + r for p, r in zip(mb_p, mb_r)]
                rs = [len(p) for p in mb_p]
                ml = max(len(s) for s in seqs)
                inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
                rmsk = torch.zeros((len(seqs), ml - 1), dtype=torch.bool, device=device)
                amap = torch.zeros((len(seqs), ml - 1), dtype=torch.float32, device=device)
                for bi, (s, r0) in enumerate(zip(seqs, rs)):
                    inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    msk[bi, : len(s)] = 1
                    rmsk[bi, r0 - 1 : len(s) - 1] = True
                    amap[bi, r0 - 1 : len(s) - 1] = mb_adv[bi]
                tg = inp[:, 1:][rmsk]
                if tg.numel() == 0:
                    continue
                model.eval()
                for m in adapters.values():
                    m.scale = 0.0
                with torch.no_grad():
                    ref_lp = F.log_softmax(model(input_ids=inp, attention_mask=msk).logits[:, :-1, :][rmsk].float(), dim=-1).gather(-1, tg.unsqueeze(-1)).squeeze(-1)
                for m in adapters.values():
                    m.scale = 1.0
                model.train()
                lg_flat = model(input_ids=inp, attention_mask=msk).logits[:, :-1, :][rmsk].float()
                tok_lp = F.log_softmax(lg_flat, dim=-1).gather(-1, tg.unsqueeze(-1)).squeeze(-1)
                lr_ref = (ref_lp - tok_lp).clamp(-10.0, 10.0)
                kl_loss = (torch.exp(lr_ref) - lr_ref - 1.0).mean()
                pg_loss = -(amap[rmsk] * tok_lp).mean()
                ((pg_loss + 0.01 * kl_loss) * (len(sub) / n_total)).backward()
                del lg_flat, tok_lp
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()

        if step % 5 == 0 or step == 1:
            print(f"  [S2 GRPO {step}/{args.grpo_steps}] rew={rewards.mean():.3f} nz={nz}/16 dt={time.time()-ts:.1f}s", flush=True)
        if step == 15:
            st_15 = extract_state(adapters)
            torch.save(st_15, "/tmp/lora64_olmo3_s2_step15.pt")
            HfApi().upload_file(path_or_fileobj="/tmp/lora64_olmo3_s2_step15.pt", path_in_repo="adapters/lora64_olmo3_s2_step15.pt", repo_id=args.hf_repo, repo_type="dataset")
        if step == 20:
            st_20 = extract_state(adapters)
            torch.save(st_20, "/tmp/lora64_olmo3_s2_step20.pt")
            HfApi().upload_file(path_or_fileobj="/tmp/lora64_olmo3_s2_step20.pt", path_in_repo="adapters/lora64_olmo3_s2_step20.pt", repo_id=args.hf_repo, repo_type="dataset")

    del opt; gc.collect(); torch.cuda.empty_cache()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()

    results = {}
    meta = {"base_repo": BASE_REPO, "stage2_rev": S2_REV, "grpo_steps": args.grpo_steps, "lora_rank": 64}

    def upload_rep():
        sec = time.time() - t0
        rep = {"eval_name": "upgrade4b_olmo3_relex", "meta": meta, "total_wall_sec": round(sec, 1), "estimated_a100_cost_usd": round((sec / 3600.0) * 2.50, 3), "results": results}
        p = "/tmp/upgrade4b_olmo3_relex.json"
        with open(p, "w") as f:
            json.dump(rep, f, indent=2)
        HfApi().upload_file(path_or_fileobj=p, path_in_repo="evals/upgrade4b_olmo3_relex.json", repo_id=args.hf_repo, repo_type="dataset")

    # 2. Eval 25% Scratch GRPO (step_20)
    print("[2/3] Evaluating OLMo 3 Stage-2 25% Scratch GRPO (step_20)...", flush=True)
    merge_lora(adapters, base_cpu, st_20, device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    results["stage2_scratch_grpo_25_s42"] = {
        "math500": eval_math(model, tok, m500_p, m500_g, m500_l, 8, 768, args.eval_batch_size, device, True),
        "amc23": eval_math(model, tok, amc_p, amc_g, None, 16, 768, args.eval_batch_size, device),
    }
    print(f"  -> S2 GRPO 25%: M500={results['stage2_scratch_grpo_25_s42']['math500']['avg_at_k']} AMC={results['stage2_scratch_grpo_25_s42']['amc23']['avg_at_k']}", flush=True)
    upload_rep()

    # 3. CPU RELEX extrapolating step_15, step_20 -> step 80
    print("[3/3] Applying CPU RELEX (15,20 -> 80) and evaluating olmo3_s2_relex_25_s42...", flush=True)
    ts_vec = torch.tensor([15.0, 20.0], dtype=torch.float32)
    denom_t = float((ts_vec * ts_vec).sum().item())
    relex_deltas, exp_vars = {}, []
    for name in sorted(adapters.keys()):
        d1 = (st_15[name]["lora_B"].float() @ st_15[name]["lora_A"].float()).reshape(-1)
        d2 = (st_20[name]["lora_B"].float() @ st_20[name]["lora_A"].float()).reshape(-1)
        M = torch.stack([d1, d2], dim=0)
        evals, evecs = torch.linalg.eigh(M @ M.T)
        v1 = (evecs[:, -1].unsqueeze(0) @ M).squeeze(0)
        vn = v1.norm()
        if vn > 1e-12:
            v1_u = v1 / vn
            slope = float((ts_vec * (M @ v1_u)).sum().item()) / denom_t
            relex_deltas[name] = ((slope * 80.0) * v1_u.reshape(base_cpu[name].shape)).to(torch.bfloat16)
            exp_vars.append(float(evals[-1].item()) / (float(evals.sum().item()) + 1e-12))
        else:
            relex_deltas[name] = torch.zeros_like(base_cpu[name], dtype=torch.bfloat16)

    meta["relex_rank1_explained_variance"] = round(float(np.mean(exp_vars)), 5)
    print(f"  OLMo3 Stage-2 RELEX rank-1 explained variance = {meta['relex_rank1_explained_variance']}", flush=True)

    torch.save(relex_deltas, "/tmp/relex_delta_olmo3_s2_25_s42.pt")
    HfApi().upload_file(path_or_fileobj="/tmp/relex_delta_olmo3_s2_25_s42.pt", path_in_repo="adapters/relex_delta_olmo3_s2_25_s42.pt", repo_id=args.hf_repo, repo_type="dataset")

    with torch.no_grad():
        for name, mod in adapters.items():
            w = base_cpu[name].to(device, torch.float32) + relex_deltas[name].to(device, torch.float32)
            mod.base.weight.data.copy_(w.to(mod.base.weight.dtype))
            mod.scale = 0.0

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    results["olmo3_s2_relex_25_s42"] = {
        "math500": eval_math(model, tok, m500_p, m500_g, m500_l, 8, 768, args.eval_batch_size, device, True),
        "amc23": eval_math(model, tok, amc_p, amc_g, None, 16, 768, args.eval_batch_size, device),
    }
    print(f"  -> S2 RELEX 25%: M500={results['olmo3_s2_relex_25_s42']['math500']['avg_at_k']} AMC={results['olmo3_s2_relex_25_s42']['amc23']['avg_at_k']}", flush=True)
    upload_rep()

    # Also upload merged bf16 folder
    for name, module in list(model.named_modules()):
        for cname, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, cname, child.base)
    ckpt_dir = Path("/tmp/olmo3_s2_relex_25_s42")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir, max_shard_size="5GB")
    tok.save_pretrained(ckpt_dir)
    HfApi().upload_folder(folder_path=str(ckpt_dir), path_in_repo="checkpoints/olmo3_s2_relex_25_s42/final", repo_id=args.hf_repo, repo_type="dataset")
    upload_rep()
    print("=== UPGRADE4B_DONE ===", flush=True)


if __name__ == "__main__":
    main()
