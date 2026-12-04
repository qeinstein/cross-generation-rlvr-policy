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
Job U4a — Non-Qwen 7B Causal Migration (OLMo 3 Stage 1 -> Stage 2) + Out-of-Sample Theorem 2 Test:
  M1_base: allenai/Olmo-3-1025-7B @ stage1-step1413814
  M1_RL:   40-step LoRA (r=64) Dr. GRPO trained on M1_base on MATH train -> ckpt:olmo3_s1_rl_teacher
  M2_base: allenai/Olmo-3-1025-7B @ stage2-step47684

Steps (all with incremental HF Hub upload + automatic resume, loading strictly ONE 7B model at a time):
  1. Train 40-step r=64 LoRA Dr. GRPO teacher on stage1-step1413814 (merged rollout generation,
     enable_input_require_grads + grad checkpointing, mb=2). Upload LoRA state + merged bf16 model
     to Fluxx08/res-opd-artifacts (adapters/lora64_olmo3_s1_rl_teacher.pt & checkpoints/olmo3_s1_rl_teacher).
     Evaluate stage1-base and olmo3_s1_rl_teacher on MATH-500 (150) & AMC23 (40) to verify RLVR gain.
  2. Run Step-0 Gate on 120 MATH-500 (stage1-base -> olmo3_s1_rl_teacher -> stage2-step47684):
     compute gamma_CSH and excess fork absorption over Delta_temp(T*), and LOCK & UPLOAD the
     pre-registered Theorem 2 out-of-sample regime prediction (threshold gamma_CSH = 10.0%) BEFORE
     compiling or evaluating any Stage-2 migration!
  3. Offline Rank-1 Compilation onto stage2-step47684 (256 static unlabeled prefixes, zero verifiers):
     - r1_olmo3_alltok_direct_opd (alpha=1.0)
     - r1_olmo3_fork_compiler (alpha=1.0, 1.5)
     - r1_olmo3_fork_2round_moving (alpha=1.0)
  4. Merged-weight bf16 evaluation (saving per_problem_correct) of stage2-base + all 4 offline variants
     on MATH-500 (150, k=8), Hard L4-5, AMC23 (40, k=16), and fixed masked entropy.

Saves to Fluxx08/res-opd-artifacts/evals/upgrade4a_olmo3_offline.json.
"""

import argparse
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import datetime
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
TEMP_GRID = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10]
BASE_REPO = "allenai/Olmo-3-1025-7B"
S1_REV = "stage1-step1413814"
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
    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, dtype=torch.float32, device=base.weight.device))
        self.scale = 1.0
        self.reset_adapter()

    def reset_adapter(self):
        nn.init.normal_(self.lora_A, mean=0.0, std=1.0 / math.sqrt(self.in_features))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.scale == 0.0:
            return out
        return out + (F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale).to(out.dtype)


def attach_lora(model: nn.Module, rank: int):
    adapters, base_cpu = {}, {}
    for name, module in list(model.named_modules()):
        for cname, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and cname in TARGET_SUFFIXES:
                fn = f"{name}.{cname}" if name else cname
                base_cpu[fn] = child.weight.detach().cpu().clone()
                w = LoRALinear(child, rank=rank)
                setattr(module, cname, w)
                adapters[fn] = w
    assert len(adapters) > 0, "No target linear layers matched on OLMo 3!"
    return adapters, base_cpu


@torch.no_grad()
def merge_lora_inplace(adapters, base_cpu, state_dict, alpha: float, device: str):
    for name, mod in adapters.items():
        w = base_cpu[name].to(device=device, dtype=torch.float32)
        if state_dict is not None and alpha != 0.0:
            A = state_dict[name]["lora_A"].to(device, torch.float32)
            B = state_dict[name]["lora_B"].to(device, torch.float32)
            w.add_(B @ A, alpha=alpha)
        mod.base.weight.data.copy_(w.to(mod.base.weight.dtype))
        mod.scale = 0.0


@torch.no_grad()
def restore_pristine_base(adapters, base_cpu, device: str, active_scale: float = 0.0):
    for name, mod in adapters.items():
        mod.base.weight.data.copy_(base_cpu[name].to(device=device, dtype=mod.base.weight.dtype))
        mod.scale = active_scale


def extract_lora_state(adapters) -> dict:
    return {k: {"lora_A": m.lora_A.detach().cpu().clone(), "lora_B": m.lora_B.detach().cpu().clone()} for k, m in adapters.items()}


def load_math_data(seed: int = 42):
    m500 = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    by_lvl = defaultdict(list)
    for r in m500:
        by_lvl[int(r["level"])].append(r)
    m500_150 = [r for l in sorted(by_lvl) for r in by_lvl[l][:30]]
    m500_120 = [r for l in sorted(by_lvl) for r in by_lvl[l][:24]]
    amc = list(load_dataset("math-ai/amc23", split="test"))

    test_probs = {re.sub(r"\s+", " ", r["problem"].strip()) for r in m500}
    train_ds = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")
    grpo_items, unlabeled_pool = [], []
    for row in train_ds:
        if re.sub(r"\s+", " ", row["problem"].strip()) in test_probs:
            continue
        ans = extract_boxed(row.get("solution", "")) or str(row.get("answer", ""))
        p_txt = format_math_prompt(row["problem"])
        if ans:
            grpo_items.append({"prompt": p_txt, "gold": ans})
        m_lv = re.search(r"(\d+)", str(row.get("level", "Level 3")))
        if (int(m_lv.group(1)) if m_lv else 3) >= 2:
            unlabeled_pool.append(p_txt)
    rng = random.Random(seed)
    rng.shuffle(grpo_items)
    rng.shuffle(unlabeled_pool)
    return grpo_items, unlabeled_pool[:512], m500_150, m500_120, amc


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


def train_s1_rl_teacher(tok, grpo_items, steps: int, hf_repo: str, seed: int, device: str) -> dict:
    """Train 40-step r=64 LoRA Dr. GRPO on stage1-step1413814 and upload LoRA + merged checkpoint."""
    try:
        local_p = hf_hub_download(hf_repo, "adapters/lora64_olmo3_s1_rl_teacher.pt", repo_type="dataset")
        print(f"[Resume] Found existing olmo3_s1_rl_teacher LoRA at {local_p}!", flush=True)
        return torch.load(local_p, map_location="cpu", weights_only=True)
    except Exception:
        pass

    print(f"[1/4] Training {steps}-step r=64 LoRA Dr. GRPO teacher on {BASE_REPO}@{S1_REV}...", flush=True)
    torch.manual_seed(seed); np.random.seed(seed)
    model = AutoModelForCausalLM.from_pretrained(BASE_REPO, revision=S1_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
    adapters, base_cpu = attach_lora(model, rank=64)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    trainable = [p for m in adapters.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(trainable, lr=5e-5, weight_decay=0.0)
    prompts_per_step, group_size, micro_bs = 16, 8, 2
    pad_id = tok.pad_token_id
    idx = 0

    for step in range(1, steps + 1):
        ts = time.time()
        batch = [grpo_items[(idx + i) % len(grpo_items)] for i in range(prompts_per_step)]
        idx += prompts_per_step
        flat_p = [x["prompt"] for x in batch for _ in range(group_size)]
        golds = [x["gold"] for x in batch for _ in range(group_size)]

        # Fast merged bf16 rollout generation (batch=64 for OLMo3 MHA KV cache)
        cur_state = extract_lora_state(adapters)
        merge_lora_inplace(adapters, base_cpu, cur_state, 1.0, device)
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

        # Restore unmerged base + active LoRA for gradient step
        restore_pristine_base(adapters, base_cpu, device, active_scale=1.0)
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
            print(f"  [S1 Teacher GRPO {step}/{steps}] rew={rewards.mean():.3f} nz={nz}/16 dt={time.time()-ts:.1f}s", flush=True)

    final_lora = extract_lora_state(adapters)
    tmp_lora = "/tmp/lora64_olmo3_s1_rl_teacher.pt"
    torch.save(final_lora, tmp_lora)
    HfApi().upload_file(path_or_fileobj=tmp_lora, path_in_repo="adapters/lora64_olmo3_s1_rl_teacher.pt", repo_id=hf_repo, repo_type="dataset")
    print("[Uploaded] adapters/lora64_olmo3_s1_rl_teacher.pt", flush=True)

    # Also unwrap, merge into clean Olmo3ForCausalLM, and upload merged checkpoint folder
    merge_lora_inplace(adapters, base_cpu, final_lora, 1.0, device)
    for name, module in list(model.named_modules()):
        for cname, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, cname, child.base)
    ckpt_dir = Path("/tmp/olmo3_s1_rl_teacher")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir, max_shard_size="5GB")
    tok.save_pretrained(ckpt_dir)
    HfApi().upload_folder(folder_path=str(ckpt_dir), path_in_repo="checkpoints/olmo3_s1_rl_teacher", repo_id=hf_repo, repo_type="dataset")
    print("[Uploaded] checkpoints/olmo3_s1_rl_teacher", flush=True)

    del model, adapters, base_cpu, opt
    gc.collect(); torch.cuda.empty_cache()
    return final_lora


@torch.inference_mode()
def generate_prefixes(model, tok, prompts, max_new, batch_size, device):
    tok.padding_side = "left"
    seqs, rs = [], []
    for st in range(0, len(prompts), batch_size):
        enc = tok(prompts[st : st + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=640).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.95, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        for bi in range(out.shape[0]):
            p_ids = enc["input_ids"][bi][enc["attention_mask"][bi] == 1].tolist()
            g_ids = out[bi, in_len:].tolist()
            if tok.eos_token_id in g_ids:
                g_ids = g_ids[: g_ids.index(tok.eos_token_id) + 1]
            if len(g_ids) > 2:
                seqs.append(p_ids + g_ids)
                rs.append(len(p_ids))
    return seqs, rs


@torch.inference_mode()
def cache_topk_and_gather(model, seqs, rs, pad_id, topk, batch_size, device):
    idx_l, lp_l, ent_l = [], [], []
    for st in range(0, len(seqs), batch_size):
        mb_s, mb_r = seqs[st : st + batch_size], rs[st : st + batch_size]
        ml = max(len(x) for x in mb_s)
        inp = torch.full((len(mb_s), ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(mb_s), ml), dtype=torch.long, device=device)
        for bi, x in enumerate(mb_s):
            inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, : len(x)] = 1
        lg = model(input_ids=inp, attention_mask=msk).logits[:, :-1, :]
        for bi, (x, r0) in enumerate(zip(mb_s, mb_r)):
            sl = lg[bi, r0 - 1 : len(x) - 1, :].float()
            lp = F.log_softmax(sl, dim=-1)
            vals, inds = torch.topk(lp, k=topk, dim=-1)
            idx_l.append(inds.cpu())
            lp_l.append(vals.to(torch.float16).cpu())
            ent_l.append((-(lp.exp() * lp).sum(dim=-1)).to(torch.float16).cpu())
        del lg
    return idx_l, lp_l, ent_l


@torch.inference_mode()
def gather_at_indices(model, seqs, rs, topk_idx, pad_id, batch_size, device):
    out_lp = []
    for st in range(0, len(seqs), batch_size):
        mb_s, mb_r = seqs[st : st + batch_size], rs[st : st + batch_size]
        ml = max(len(x) for x in mb_s)
        inp = torch.full((len(mb_s), ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(mb_s), ml), dtype=torch.long, device=device)
        for bi, x in enumerate(mb_s):
            inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, : len(x)] = 1
        lg = model(input_ids=inp, attention_mask=msk).logits[:, :-1, :]
        for bi, (x, r0) in enumerate(zip(mb_s, mb_r)):
            lp = F.log_softmax(lg[bi, r0 - 1 : len(x) - 1, :].float(), dim=-1)
            out_lp.append(lp.gather(-1, topk_idx[st + bi].to(device)).to(torch.float16).cpu())
        del lg
    return out_lp


def build_targets(anchor_lp, m1b_lp, m1r_lp, anchor_ent, mode: str):
    tau_80 = float(torch.quantile(torch.cat([e.float() for e in anchor_ent]), 0.80).item())
    targets = []
    for lp_a, lp_b, lp_r, ent in zip(anchor_lp, m1b_lp, m1r_lp, anchor_ent):
        a, b, r, h = lp_a.float(), lp_b.float(), lp_r.float(), ent.float()
        d_rl = (r - b).clamp(-3.0, 3.0)
        if mode == "alltok_direct_opd":
            tgt = F.softmax(a + d_rl, dim=-1)
        else:
            d_gen = a - b
            same = (d_gen * d_rl) > 0
            mag = (d_rl.abs() - d_gen.abs()).clamp(min=0.0)
            g = (h / max(tau_80, 1e-6)).clamp(0.0, 1.0).unsqueeze(-1)
            d_af = torch.where(same, torch.sign(d_rl) * mag, g * d_rl).clamp(-3.0, 3.0)
            tgt = torch.where((h >= tau_80).unsqueeze(-1), F.softmax(a + d_af, dim=-1), F.softmax(a, dim=-1))
        targets.append(tgt.to(torch.float16))
    return targets


def fit_rank1(model, adapters, seqs, rs, topk_idx, target_probs, pad_id, steps, batch_size, lr, device, seed, micro_bs: int = 2):
    ts = time.time()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    for m in adapters.values():
        m.reset_adapter()
        m.scale = 1.0
    params = [p for m in adapters.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    model.train()
    model.config.use_cache = False
    n = len(seqs)
    order = list(range(n))
    f_kl, l_kl = None, None
    for step in range(steps):
        if (step * batch_size) % n < batch_size:
            rng.shuffle(order)
        idxs = [order[(step * batch_size + j) % n] for j in range(batch_size)]
        opt.zero_grad(set_to_none=True)
        step_val = 0.0
        for mst in range(0, batch_size, micro_bs):
            sub_idxs = idxs[mst : mst + micro_bs]
            mb_s, mb_r = [seqs[i] for i in sub_idxs], [rs[i] for i in sub_idxs]
            ml = max(len(x) for x in mb_s)
            inp = torch.full((len(sub_idxs), ml), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(sub_idxs), ml), dtype=torch.long, device=device)
            for bi, x in enumerate(mb_s):
                inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                msk[bi, : len(x)] = 1
            lg = model(input_ids=inp, attention_mask=msk).logits[:, :-1, :]
            loss_sum = torch.tensor(0.0, device=device)
            for bi, (i, x, r0) in enumerate(zip(sub_idxs, mb_s, mb_r)):
                sl = lg[bi, r0 - 1 : len(x) - 1, :].float()
                stu_lp = F.log_softmax(sl.gather(-1, topk_idx[i].to(device)), dim=-1)
                tp = target_probs[i].to(device).float()
                loss_sum = loss_sum + (tp * (torch.log(tp.clamp(min=1e-8)) - stu_lp)).sum(dim=-1).mean()
            mb_loss = loss_sum / batch_size
            mb_loss.backward()
            step_val += float(mb_loss.item())
            del lg, mb_loss
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if f_kl is None:
            f_kl = step_val
        l_kl = step_val
    model.eval()
    model.config.use_cache = True
    return {"n_seqs": n, "steps": steps, "fit_sec": round(time.time() - ts, 2), "first_kl": round(f_kl, 5), "last_kl": round(l_kl, 5)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--teacher-steps", type=int, default=40)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE_REPO, revision=S2_REV, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    grpo_items, cal_prompts, m500_150, m500_120, amc = load_math_data(args.seed)
    m500_p = [format_math_prompt(r["problem"]) for r in m500_150]
    m500_g = [str(r["answer"]) for r in m500_150]
    m500_l = [int(r["level"]) for r in m500_150]
    amc_p = [format_math_prompt(r["question"]) for r in amc]
    amc_g = [str(r["answer"]) for r in amc]

    report = {
        "eval_name": "upgrade4a_olmo3_offline",
        "models": {"base_repo": BASE_REPO, "stage1_rev": S1_REV, "stage2_rev": S2_REV, "teacher_ckpt": "checkpoints/olmo3_s1_rl_teacher"},
        "step0_and_locked_prediction": None,
        "variants": {},
    }
    try:
        prev = json.load(open(hf_hub_download(args.hf_repo, "evals/upgrade4a_olmo3_offline.json", repo_type="dataset")))
        report["step0_and_locked_prediction"] = prev.get("step0_and_locked_prediction")
        report["variants"] = prev.get("variants", {})
        print(f"[Resume] step0={report['step0_and_locked_prediction'] is not None}, variants={list(report['variants'].keys())}", flush=True)
    except Exception:
        pass

    def upload():
        report["total_wall_sec"] = round(time.time() - t0, 1)
        report["estimated_a100_cost_usd"] = round((report["total_wall_sec"] / 3600.0) * 2.50, 3)
        p = "/tmp/upgrade4a_olmo3_offline.json"
        with open(p, "w") as f:
            json.dump(report, f, indent=2)
        HfApi().upload_file(path_or_fileobj=p, path_in_repo="evals/upgrade4a_olmo3_offline.json", repo_id=args.hf_repo, repo_type="dataset")

    # 1. Train (or resume) Stage-1 RL Teacher
    s1_lora_state = train_s1_rl_teacher(tok, grpo_items, args.teacher_steps, args.hf_repo, args.seed, device)

    # Evaluate Stage-1 Base and Stage-1 RL Teacher (using single Stage-1 model + merge!)
    if "olmo3_stage1_base" not in report["variants"] or "olmo3_s1_rl_teacher" not in report["variants"]:
        m_s1 = AutoModelForCausalLM.from_pretrained(BASE_REPO, revision=S1_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device).eval()
        ad_s1, base_s1_cpu = attach_lora(m_s1, rank=64)
        if "olmo3_stage1_base" not in report["variants"]:
            restore_pristine_base(ad_s1, base_s1_cpu, device, 0.0)
            torch.manual_seed(args.seed); np.random.seed(args.seed)
            rm = eval_math(m_s1, tok, m500_p, m500_g, m500_l, 8, 768, args.eval_batch_size, device, True)
            ra = eval_math(m_s1, tok, amc_p, amc_g, None, 16, 768, args.eval_batch_size, device)
            report["variants"]["olmo3_stage1_base"] = {"eval": {"math500": rm, "amc23": ra}}
            print(f"  -> Stage-1 Base: M500={rm['avg_at_k']} AMC={ra['avg_at_k']}", flush=True)
            upload()
        if "olmo3_s1_rl_teacher" not in report["variants"]:
            merge_lora_inplace(ad_s1, base_s1_cpu, s1_lora_state, 1.0, device)
            torch.manual_seed(args.seed); np.random.seed(args.seed)
            rm = eval_math(m_s1, tok, m500_p, m500_g, m500_l, 8, 768, args.eval_batch_size, device, True)
            ra = eval_math(m_s1, tok, amc_p, amc_g, None, 16, 768, args.eval_batch_size, device)
            report["variants"]["olmo3_s1_rl_teacher"] = {"eval": {"math500": rm, "amc23": ra}}
            print(f"  -> Stage-1 RL Teacher: M500={rm['avg_at_k']} AMC={ra['avg_at_k']}", flush=True)
            upload()
        del m_s1, ad_s1, base_s1_cpu; gc.collect(); torch.cuda.empty_cache()

    # 2. Step-0 Gate & Pre-Registered Theorem 2 Prediction (LOCKED BEFORE ANY STAGE-2 EVAL/COMPILE!)
    if report["step0_and_locked_prediction"] is None:
        print("[2/4] Running Step-0 Gate on 120 MATH-500 & locking Theorem 2 prediction...", flush=True)
        p120 = [format_math_prompt(r["problem"]) for r in m500_120]
        g120 = [str(r["answer"]) for r in m500_120]

        # Stage-2 rollouts + cold-start k=8
        m_s2 = AutoModelForCausalLM.from_pretrained(BASE_REPO, revision=S2_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device).eval()
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        s2_cs = eval_math(m_s2, tok, p120, g120, None, 8, 640, args.eval_batch_size, device, False)
        seqs0, rs0 = generate_prefixes(m_s2, tok, [p for p in p120 for _ in range(2)], 512, 64, device)

        def score_full(mod, temp_grid=None):
            lps, ents = [], []
            glp = {T: [] for T in (temp_grid or [])}
            gent = {T: [] for T in (temp_grid or [])}
            with torch.no_grad():
                for st in range(0, len(seqs0), 8):
                    mb_s, mb_r = seqs0[st : st + 8], rs0[st : st + 8]
                    ml = max(len(x) for x in mb_s)
                    inp = torch.full((len(mb_s), ml), tok.pad_token_id, dtype=torch.long, device=device)
                    msk = torch.zeros((len(mb_s), ml), dtype=torch.long, device=device)
                    rmsk = torch.zeros((len(mb_s), ml - 1), dtype=torch.bool, device=device)
                    for bi, (x, r0) in enumerate(zip(mb_s, mb_r)):
                        inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                        msk[bi, : len(x)] = 1
                        rmsk[bi, r0 - 1 : len(x) - 1] = True
                    lg = mod(input_ids=inp, attention_mask=msk).logits[:, :-1, :][rmsk].float()
                    tg = inp[:, 1:][rmsk]
                    lpf = F.log_softmax(lg, dim=-1)
                    lps.append(lpf.gather(-1, tg.unsqueeze(-1)).squeeze(-1).cpu().numpy())
                    ents.append((-(lpf.exp() * lpf).sum(-1)).cpu().numpy())
                    if temp_grid:
                        for T in temp_grid:
                            lpt = F.log_softmax(lg / T, dim=-1)
                            glp[T].append(lpt.gather(-1, tg.unsqueeze(-1)).squeeze(-1).cpu().numpy())
                            gent[T].append((-(lpt.exp() * lpt).sum(-1)).cpu().numpy())
                    del lg, lpf
            out = {"lp": np.concatenate(lps), "ent": np.concatenate(ents)}
            if temp_grid:
                out["grid_lp"] = {T: np.concatenate(glp[T]) for T in temp_grid}
                out["grid_ent"] = {T: float(np.mean(np.concatenate(gent[T]))) for T in temp_grid}
            return out

        sc_s2 = score_full(m_s2)
        del m_s2; gc.collect(); torch.cuda.empty_cache()

        # Score Stage-1 base + Stage-1 RL teacher on single Stage-1 model
        m_s1 = AutoModelForCausalLM.from_pretrained(BASE_REPO, revision=S1_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device).eval()
        ad_s1, base_s1_cpu = attach_lora(m_s1, rank=64)
        restore_pristine_base(ad_s1, base_s1_cpu, device, 0.0)
        sc_s1b = score_full(m_s1, temp_grid=TEMP_GRID)

        merge_lora_inplace(ad_s1, base_s1_cpu, s1_lora_state, 1.0, device)
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        t_cs = eval_math(m_s1, tok, p120, g120, None, 8, 640, args.eval_batch_size, device, False)
        sc_s1r = score_full(m_s1)
        del m_s1, ad_s1, base_s1_cpu; gc.collect(); torch.cuda.empty_cache()

        csh = sum(1 for sc, tc in zip(s2_cs["per_problem_correct"], t_cs["per_problem_correct"]) if sc == 0 and tc > 0)
        gamma_csh = round(csh / 120.0, 4)

        h_s1, h_s2 = float(np.mean(sc_s1b["ent"])), float(np.mean(sc_s2["ent"]))
        best_T = min(TEMP_GRID, key=lambda T: abs(sc_s1b["grid_ent"][T] - h_s2))
        drl = sc_s1r["lp"] - sc_s1b["lp"]
        dgen = sc_s2["lp"] - sc_s1b["lp"]
        dnull = sc_s1b["grid_lp"][best_T] - sc_s1b["lp"]
        tau80 = float(np.percentile(sc_s2["ent"], 80.0))

        ov = {"s1_mean_entropy": round(h_s1, 4), "s2_mean_entropy": round(h_s2, 4), "matched_null_T": best_T}
        for mname, msk in [("all_tokens", np.ones_like(drl, dtype=bool)), ("routine_80pct", sc_s2["ent"] < tau80), ("forks_top20pct", sc_s2["ent"] >= tau80)]:
            r_s, g_s, n_s = drl[msk], dgen[msk], dnull[msk]
            def abf(sh):
                s = np.sign(r_s)
                res = s * np.maximum(np.abs(r_s) - np.maximum(s * sh, 0.0), 0.0)
                return 1.0 - float(np.mean(np.abs(res))) / (float(np.mean(np.abs(r_s))) + 1e-12)
            ag, an = abf(g_s), abf(n_s)
            ov[mname] = {
                "n_tokens": int(msk.sum()),
                "mean_abs_delta_rl": round(float(np.mean(np.abs(r_s))), 5),
                "absorbed_frac_mid": round(ag, 4),
                "absorbed_frac_temp_null": round(an, 4),
                "excess_absorption_over_null": round(ag - an, 4),
            }

        pred_regime = (
            "Migration-Required Regime (Offline Rank-1 predicted > Standalone Stage-2 RELEX)"
            if gamma_csh >= 0.10
            else "Self-Extrapolation Regime (Standalone Stage-2 RELEX predicted >= Offline Rank-1)"
        )
        report["step0_and_locked_prediction"] = {
            "locked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "theorem2_threshold_gamma_csh": 0.10,
            "observed_gamma_csh": gamma_csh,
            "cold_start_hard_count_of_120": csh,
            "s1_rl_teacher_avg_at_8_on_120": t_cs["avg_at_k"],
            "s2_base_avg_at_8_on_120": s2_cs["avg_at_k"],
            "locked_out_of_sample_prediction": pred_regime,
            "overlap_vs_sharpening_null": ov,
        }
        print(f"  [LOCKED PREDICTION] gamma_CSH={gamma_csh} -> {pred_regime} | forks_excess={ov['forks_top20pct']['excess_absorption_over_null']}", flush=True)
        upload()

    # 3 & 4. Stage-2 Base Eval + Offline Rank-1 Compilation & Merged-Weight Eval
    m_s2 = AutoModelForCausalLM.from_pretrained(BASE_REPO, revision=S2_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device).eval()
    ad_r1, base_s2_cpu = attach_lora(m_s2, rank=1)
    restore_pristine_base(ad_r1, base_s2_cpu, device, 0.0)

    def eval_s2_variant(state_dict, alpha: float):
        merge_lora_inplace(ad_r1, base_s2_cpu, state_dict, alpha, device)
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        rm = eval_math(m_s2, tok, m500_p, m500_g, m500_l, 8, 768, args.eval_batch_size, device, True)
        ra = eval_math(m_s2, tok, amc_p, amc_g, None, 16, 768, args.eval_batch_size, device)
        restore_pristine_base(ad_r1, base_s2_cpu, device, 0.0)
        return {"math500": rm, "amc23": ra}

    if "olmo3_stage2_base" not in report["variants"]:
        ev_b = eval_s2_variant(None, 0.0)
        report["variants"]["olmo3_stage2_base"] = {"eval": ev_b}
        print(f"  -> Stage-2 Base: M500={ev_b['math500']['avg_at_k']} Hard={ev_b['math500']['hard_L4_5_avg_at_k']} AMC={ev_b['amc23']['avg_at_k']}", flush=True)
        upload()

    need_off = any(k not in report["variants"] for k in [
        "r1_olmo3_alltok_direct_opd_a1.0",
        "r1_olmo3_fork_compiler_a1.0",
        "r1_olmo3_fork_compiler_a1.5",
        "r1_olmo3_fork_2round_moving_a1.0",
    ])
    if need_off:
        print("[3/4] Compiling Offline Rank-1 variants onto OLMo 3 Stage-2 (one 7B model in VRAM at a time)...", flush=True)
        restore_pristine_base(ad_r1, base_s2_cpu, device, 0.0)
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        seqs1, rs1 = generate_prefixes(m_s2, tok, cal_prompts[:256], 512, 64, device)
        idx1, lp_m2_1, ent1 = cache_topk_and_gather(m_s2, seqs1, rs1, tok.pad_token_id, 32, 8, device)
        m_s2.to("cpu"); torch.cuda.empty_cache()

        # Gather Stage-1 base & Stage-1 RL teacher using single Stage-1 model
        m_s1 = AutoModelForCausalLM.from_pretrained(BASE_REPO, revision=S1_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device).eval()
        ad_s1, base_s1_cpu = attach_lora(m_s1, rank=64)
        restore_pristine_base(ad_s1, base_s1_cpu, device, 0.0)
        lp_m1b_1 = gather_at_indices(m_s1, seqs1, rs1, idx1, tok.pad_token_id, 8, device)
        merge_lora_inplace(ad_s1, base_s1_cpu, s1_lora_state, 1.0, device)
        lp_m1r_1 = gather_at_indices(m_s1, seqs1, rs1, idx1, tok.pad_token_id, 8, device)
        del m_s1, ad_s1, base_s1_cpu; gc.collect(); torch.cuda.empty_cache()
        m_s2.to(device)

        def save_r1(st, rpath):
            tmp = "/tmp/r1_olmo3.pt"
            torch.save(st, tmp)
            HfApi().upload_file(path_or_fileobj=tmp, path_in_repo=rpath, repo_id=args.hf_repo, repo_type="dataset")

        # AllTok
        t_all = build_targets(lp_m2_1, lp_m1b_1, lp_m1r_1, ent1, "alltok_direct_opd")
        c_all = fit_rank1(m_s2, ad_r1, seqs1, rs1, idx1, t_all, tok.pad_token_id, 96, 8, 5e-4, device, args.seed)
        st_all = extract_lora_state(ad_r1)
        save_r1(st_all, "adapters/r1_olmo3_alltok_direct_opd_s42.pt")
        if "r1_olmo3_alltok_direct_opd_a1.0" not in report["variants"]:
            ev = eval_s2_variant(st_all, 1.0)
            report["variants"]["r1_olmo3_alltok_direct_opd_a1.0"] = {"compile": c_all, "eval": ev}
            print(f"  -> OLMo3 AllTok: M500={ev['math500']['avg_at_k']} AMC={ev['amc23']['avg_at_k']}", flush=True)
            upload()

        # Fork 1-round
        restore_pristine_base(ad_r1, base_s2_cpu, device, 0.0)
        t_fk = build_targets(lp_m2_1, lp_m1b_1, lp_m1r_1, ent1, "fork_af")
        c_fk = fit_rank1(m_s2, ad_r1, seqs1, rs1, idx1, t_fk, tok.pad_token_id, 96, 8, 5e-4, device, args.seed)
        st_fk = extract_lora_state(ad_r1)
        save_r1(st_fk, "adapters/r1_olmo3_fork_compiler_s42.pt")
        for alpha in [1.0, 1.5]:
            lbl = f"r1_olmo3_fork_compiler_a{alpha}"
            if lbl not in report["variants"]:
                ev = eval_s2_variant(st_fk, alpha)
                report["variants"][lbl] = {"compile": c_fk, "eval": ev}
                print(f"  -> {lbl}: M500={ev['math500']['avg_at_k']} AMC={ev['amc23']['avg_at_k']}", flush=True)
                upload()

        # Fork 2-round moving
        if "r1_olmo3_fork_2round_moving_a1.0" not in report["variants"]:
            merge_lora_inplace(ad_r1, base_s2_cpu, st_fk, 1.0, device)
            torch.manual_seed(args.seed + 1000); np.random.seed(args.seed + 1000)
            seqs2, rs2 = generate_prefixes(m_s2, tok, cal_prompts[256:512], 512, 64, device)
            s_all, r_all = seqs1 + seqs2, rs1 + rs2
            idx_all, lp_pi1_all, ent_pi1_all = cache_topk_and_gather(m_s2, s_all, r_all, tok.pad_token_id, 32, 8, device)
            restore_pristine_base(ad_r1, base_s2_cpu, device, 0.0)
            m_s2.to("cpu"); torch.cuda.empty_cache()

            m_s1 = AutoModelForCausalLM.from_pretrained(BASE_REPO, revision=S1_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device).eval()
            ad_s1, base_s1_cpu = attach_lora(m_s1, rank=64)
            restore_pristine_base(ad_s1, base_s1_cpu, device, 0.0)
            lp_m1b_all = gather_at_indices(m_s1, s_all, r_all, idx_all, tok.pad_token_id, 8, device)
            merge_lora_inplace(ad_s1, base_s1_cpu, s1_lora_state, 1.0, device)
            lp_m1r_all = gather_at_indices(m_s1, s_all, r_all, idx_all, tok.pad_token_id, 8, device)
            del m_s1, ad_s1, base_s1_cpu; gc.collect(); torch.cuda.empty_cache()
            m_s2.to(device)

            t_mov = build_targets(lp_pi1_all, lp_m1b_all, lp_m1r_all, ent_pi1_all, "fork_af")
            c_mov = fit_rank1(m_s2, ad_r1, s_all, r_all, idx_all, t_mov, tok.pad_token_id, 128, 8, 5e-4, device, args.seed)
            st_mov = extract_lora_state(ad_r1)
            save_r1(st_mov, "adapters/r1_olmo3_fork_2round_moving_s42.pt")
            ev = eval_s2_variant(st_mov, 1.0)
            report["variants"]["r1_olmo3_fork_2round_moving_a1.0"] = {"compile": c_mov, "eval": ev}
            print(f"  -> OLMo3 Fork 2R Moving: M500={ev['math500']['avg_at_k']} AMC={ev['amc23']['avg_at_k']}", flush=True)
            upload()

    upload()
    print("=== UPGRADE4A_DONE ===", flush=True)


if __name__ == "__main__":
    main()
