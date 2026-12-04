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
Job U4c (Wave 2) — OLMo 3 7B Online Direct-OPD (25% budget) & Pass@64 Support Check:
  1. Trains 25%-budget Online Direct-OPD (online_olmo3_direct_opd_25_s42: 9 OPD + 10 Dr. GRPO steps
     using r=64 LoRA from olmo3_s1_rl_teacher onto stage2-step47684, verified grad accumulation)
     and evaluates on MATH-500 (150), Hard L4-5, AMC23 (40) + fixed masked entropy.
  2. Runs AMC23 Pass@64 (40 x 64) + MATH-500 Hard L4-5 Pass@32 (60 x 32) with merged bf16 weights
     (saving per_problem_correct) across:
     - olmo3_stage2_base
     - olmo3_s2_relex_25_s42
     - online_olmo3_direct_opd_25_s42
     - r1_olmo3_alltok_direct_opd_a1.0
     - top r1_olmo3_fork_* variant from U4a

Incremental upload + auto-resume to Fluxx08/res-opd-artifacts/evals/upgrade4c_olmo3_online_and_pass64.json.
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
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
def apply_lora_or_delta(adapters, base_cpu, state_or_delta, alpha: float, device: str, is_full_delta: bool = False):
    for name, mod in adapters.items():
        w = base_cpu[name].to(device, torch.float32)
        if state_or_delta is not None and alpha != 0.0:
            if is_full_delta:
                w.add_(state_or_delta[name].to(device, torch.float32), alpha=alpha)
            else:
                A = state_or_delta[name]["lora_A"].to(device, torch.float32)
                B = state_or_delta[name]["lora_B"].to(device, torch.float32)
                w.add_(B @ A, alpha=alpha)
        mod.base.weight.data.copy_(w.to(mod.base.weight.dtype))
        mod.scale = 0.0


@torch.no_grad()
def restore_base(adapters, base_cpu, device: str, active_scale: float = 0.0):
    for name, mod in adapters.items():
        mod.base.weight.data.copy_(base_cpu[name].to(device, mod.base.weight.dtype))
        mod.scale = active_scale


@torch.inference_mode()
def eval_math(model, tok, prompts, golds, levels, n_samples, max_new, batch_size, device, measure_ent=False, curve_ks=None):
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
        "pass_at_k": round(float(np.mean([pass_at_k_unbiased(n_samples, c, n_samples) for c in counts])), 4),
        "zero_solve_count": int(sum(1 for c in counts if c == 0)),
        "per_problem_correct": counts,
    }
    if curve_ks:
        res["curve"] = {f"pass@{kk}": round(float(np.mean([pass_at_k_unbiased(n_samples, c, kk) for c in counts])), 4) for kk in curve_ks}
    if levels is not None:
        hi = [i for i, l in enumerate(levels) if l >= 4]
        res["hard_L4_5_avg_at_k"] = round(float(np.mean([counts[i] / n_samples for i in hi])), 4)
        res["hard_L4_5_pass_at_k"] = round(float(np.mean([pass_at_k_unbiased(n_samples, counts[i], n_samples) for i in hi])), 4)
    if ent_t > 0:
        res["sample_mean_entropy"] = round(ent_s / ent_t, 4)
    return res


def train_online_direct_opd(tok, train_items, s1_lora_state, opd_steps, grpo_steps, hf_repo, seed, device):
    try:
        lp = hf_hub_download(hf_repo, "adapters/lora64_online_olmo3_direct_opd_25_s42.pt", repo_type="dataset")
        print(f"[Resume] Found existing online_olmo3_direct_opd_25_s42 LoRA at {lp}!", flush=True)
        return torch.load(lp, map_location="cpu", weights_only=True)
    except Exception:
        pass

    print(f"[1/3] Training Online Direct-OPD ({opd_steps} OPD + {grpo_steps} GRPO steps) on OLMo 3 Stage-2...", flush=True)
    torch.manual_seed(seed); np.random.seed(seed)
    pad_id = tok.pad_token_id

    # Load Student (Stage-2 + r=64 LoRA; toggling scale=0 gives m2_base!)
    stu = AutoModelForCausalLM.from_pretrained(BASE_REPO, revision=S2_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
    ad_stu, base_s2_cpu = attach_lora(stu, rank=64)
    stu.enable_input_require_grads()
    stu.gradient_checkpointing_enable()

    # Load Teacher (Stage-1 + s1_lora_state; toggling scale=0 gives m1_base, scale=1 gives m1_rl!)
    tea = AutoModelForCausalLM.from_pretrained(BASE_REPO, revision=S1_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device).eval()
    ad_tea, _ = attach_lora(tea, rank=64)
    with torch.no_grad():
        for name, mod in ad_tea.items():
            mod.lora_A.copy_(s1_lora_state[name]["lora_A"].to(device))
            mod.lora_B.copy_(s1_lora_state[name]["lora_B"].to(device))
    for p in tea.parameters():
        p.requires_grad = False

    trainable = [p for m in ad_stu.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(trainable, lr=5e-5, weight_decay=0.0)
    prompts_per_step, group_size, micro_bs = 16, 8, 2
    idx = 0

    # Stage 1: 9 steps Online Direct-OPD
    for step in range(1, opd_steps + 1):
        ts = time.time()
        batch = [train_items[(idx + i) % len(train_items)] for i in range(prompts_per_step)]
        idx += prompts_per_step
        flat_p = [x["prompt"] for x in batch for _ in range(group_size)]

        cur_st = extract_state(ad_stu)
        apply_lora_or_delta(ad_stu, base_s2_cpu, cur_st, 1.0, device)
        stu.gradient_checkpointing_disable()
        stu.eval(); stu.config.use_cache = True
        tok.padding_side = "left"
        p_ids_l, r_ids_l = [], []
        with torch.no_grad():
            for st in range(0, len(flat_p), 64):
                enc = tok(flat_p[st : st + 64], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
                in_len = enc["input_ids"].shape[1]
                out = stu.generate(**enc, max_new_tokens=640, do_sample=True, temperature=0.8, top_p=0.95, pad_token_id=pad_id, eos_token_id=tok.eos_token_id)
                for bi in range(out.shape[0]):
                    p_ids = enc["input_ids"][bi][enc["attention_mask"][bi] == 1].tolist()
                    r_ids = out[bi, in_len:].tolist()
                    if tok.eos_token_id in r_ids:
                        r_ids = r_ids[: r_ids.index(tok.eos_token_id) + 1]
                    if not r_ids:
                        r_ids = [tok.eos_token_id]
                    p_ids_l.append(p_ids); r_ids_l.append(r_ids)

        restore_base(ad_stu, base_s2_cpu, device, active_scale=1.0)
        stu.gradient_checkpointing_enable(); stu.config.use_cache = False
        opt.zero_grad(set_to_none=True)
        n_seq = len(p_ids_l)
        num_micros = math.ceil(n_seq / micro_bs)
        kl_sum, n_toks = 0.0, 0

        for mb_st in range(0, n_seq, micro_bs):
            mb_p, mb_r = p_ids_l[mb_st : mb_st + micro_bs], r_ids_l[mb_st : mb_st + micro_bs]
            seqs = [p + r for p, r in zip(mb_p, mb_r)]
            rs = [len(p) for p in mb_p]
            ml = max(len(s) for s in seqs)
            inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
            rmsk = torch.zeros((len(seqs), ml - 1), dtype=torch.bool, device=device)
            for bi, (s, r0) in enumerate(zip(seqs, rs)):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                msk[bi, : len(s)] = 1
                rmsk[bi, r0 - 1 : len(s) - 1] = True
            if int(rmsk.sum().item()) == 0:
                continue

            with torch.no_grad():
                for m in ad_tea.values():
                    m.scale = 1.0
                lp_1r = F.log_softmax(tea(input_ids=inp, attention_mask=msk).logits[:, :-1, :][rmsk].float(), dim=-1)
                for m in ad_tea.values():
                    m.scale = 0.0
                lp_1b = F.log_softmax(tea(input_ids=inp, attention_mask=msk).logits[:, :-1, :][rmsk].float(), dim=-1)
                stu.eval()
                for m in ad_stu.values():
                    m.scale = 0.0
                lp_2b = F.log_softmax(stu(input_ids=inp, attention_mask=msk).logits[:, :-1, :][rmsk].float(), dim=-1)
                tgt_lp = F.log_softmax(lp_2b + (lp_1r - lp_1b).clamp(-10.0, 10.0), dim=-1)
                del lp_1r, lp_1b, lp_2b

            for m in ad_stu.values():
                m.scale = 1.0
            stu.train()
            stu_flat = stu(input_ids=inp, attention_mask=msk).logits[:, :-1, :][rmsk].float()
            stu_lp = F.log_softmax(stu_flat, dim=-1)
            rev_kl = (stu_lp.exp() * (stu_lp - tgt_lp)).sum(dim=-1).mean()
            (rev_kl / num_micros).backward()
            kl_sum += float(rev_kl.item()) * stu_flat.shape[0]
            n_toks += stu_flat.shape[0]
            del stu_flat, stu_lp, tgt_lp

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % 3 == 0 or step == 1 or step == opd_steps:
            print(f"  [OLMo3 Online OPD {step}/{opd_steps}] kl={kl_sum/max(1,n_toks):.4f} dt={time.time()-ts:.1f}s", flush=True)

    del tea, ad_tea; gc.collect(); torch.cuda.empty_cache()

    # Stage 2: 10 steps Dr. GRPO
    for step in range(1, grpo_steps + 1):
        ts = time.time()
        batch = [train_items[(idx + i) % len(train_items)] for i in range(prompts_per_step)]
        idx += prompts_per_step
        flat_p = [x["prompt"] for x in batch for _ in range(group_size)]
        golds = [x["gold"] for x in batch for _ in range(group_size)]

        cur_st = extract_state(ad_stu)
        apply_lora_or_delta(ad_stu, base_s2_cpu, cur_st, 1.0, device)
        stu.gradient_checkpointing_disable()
        stu.eval(); stu.config.use_cache = True
        p_ids_l, r_ids_l, r_txts = [], [], []
        with torch.no_grad():
            for st in range(0, len(flat_p), 64):
                enc = tok(flat_p[st : st + 64], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
                in_len = enc["input_ids"].shape[1]
                out = stu.generate(**enc, max_new_tokens=640, do_sample=True, temperature=0.8, top_p=0.95, pad_token_id=pad_id, eos_token_id=tok.eos_token_id)
                for bi in range(out.shape[0]):
                    p_ids = enc["input_ids"][bi][enc["attention_mask"][bi] == 1].tolist()
                    r_ids = out[bi, in_len:].tolist()
                    if tok.eos_token_id in r_ids:
                        r_ids = r_ids[: r_ids.index(tok.eos_token_id) + 1]
                    if not r_ids:
                        r_ids = [tok.eos_token_id]
                    p_ids_l.append(p_ids); r_ids_l.append(r_ids)
                    r_txts.append(tok.decode(r_ids, skip_special_tokens=True))

        restore_base(ad_stu, base_s2_cpu, device, active_scale=1.0)
        stu.gradient_checkpointing_enable(); stu.config.use_cache = False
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
            for mb_st in range(0, len(active_idx), 2):
                sub = active_idx[mb_st : mb_st + 2]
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
                stu.eval()
                for m in ad_stu.values():
                    m.scale = 0.0
                with torch.no_grad():
                    ref_lp = F.log_softmax(stu(input_ids=inp, attention_mask=msk).logits[:, :-1, :][rmsk].float(), dim=-1).gather(-1, tg.unsqueeze(-1)).squeeze(-1)
                for m in ad_stu.values():
                    m.scale = 1.0
                stu.train()
                lg_flat = stu(input_ids=inp, attention_mask=msk).logits[:, :-1, :][rmsk].float()
                tok_lp = F.log_softmax(lg_flat, dim=-1).gather(-1, tg.unsqueeze(-1)).squeeze(-1)
                lr_ref = (ref_lp - tok_lp).clamp(-10.0, 10.0)
                kl_loss = (torch.exp(lr_ref) - lr_ref - 1.0).mean()
                pg_loss = -(amap[rmsk] * tok_lp).mean()
                ((pg_loss + 0.01 * kl_loss) * (len(sub) / n_total)).backward()
                del lg_flat, tok_lp
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
        if step % 5 == 0 or step == 1:
            print(f"  [OLMo3 Online GRPO {step}/{grpo_steps}] rew={rewards.mean():.3f} nz={nz}/16 dt={time.time()-ts:.1f}s", flush=True)

    final_st = extract_state(ad_stu)
    torch.save(final_st, "/tmp/lora64_online_olmo3_direct_opd_25_s42.pt")
    HfApi().upload_file(path_or_fileobj="/tmp/lora64_online_olmo3_direct_opd_25_s42.pt", path_in_repo="adapters/lora64_online_olmo3_direct_opd_25_s42.pt", repo_id=hf_repo, repo_type="dataset")
    del stu, ad_stu, base_s2_cpu, opt; gc.collect(); torch.cuda.empty_cache()
    return final_st


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE_REPO, revision=S2_REV, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    m500 = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    by_lvl = defaultdict(list)
    for r in m500:
        by_lvl[int(r["level"])].append(r)
    m500_150 = [r for l in sorted(by_lvl) for r in by_lvl[l][:30]]
    m500_p = [format_math_prompt(r["problem"]) for r in m500_150]
    m500_g = [str(r["answer"]) for r in m500_150]
    m500_l = [int(r["level"]) for r in m500_150]
    hard_60 = [r for r in m500_150 if int(r["level"]) >= 4]
    hard_p = [format_math_prompt(r["problem"]) for r in hard_60]
    hard_g = [str(r["answer"]) for r in hard_60]

    amc = list(load_dataset("math-ai/amc23", split="test"))
    amc_p = [format_math_prompt(r["question"]) for r in amc]
    amc_g = [str(r["answer"]) for r in amc]

    test_probs = {re.sub(r"\s+", " ", r["problem"].strip()) for r in m500}
    train_ds = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")
    train_items = []
    for row in train_ds:
        if re.sub(r"\s+", " ", row["problem"].strip()) in test_probs:
            continue
        ans = extract_boxed(row.get("solution", "")) or str(row.get("answer", ""))
        if ans:
            train_items.append({"prompt": format_math_prompt(row["problem"]), "gold": ans})
    rng = random.Random(args.seed)
    rng.shuffle(train_items)

    report = {"eval_name": "upgrade4c_olmo3_online_and_pass64", "online_eval": None, "pass64": {}}
    try:
        prev = json.load(open(hf_hub_download(args.hf_repo, "evals/upgrade4c_olmo3_online_and_pass64.json", repo_type="dataset")))
        report["online_eval"] = prev.get("online_eval")
        report["pass64"] = prev.get("pass64", {})
        print(f"[Resume] online_eval={report['online_eval'] is not None}, pass64={list(report['pass64'].keys())}", flush=True)
    except Exception:
        pass

    def upload():
        report["total_wall_sec"] = round(time.time() - t0, 1)
        report["estimated_a100_cost_usd"] = round((report["total_wall_sec"] / 3600.0) * 2.50, 3)
        p = "/tmp/upgrade4c_olmo3_online_and_pass64.json"
        with open(p, "w") as f:
            json.dump(report, f, indent=2)
        HfApi().upload_file(path_or_fileobj=p, path_in_repo="evals/upgrade4c_olmo3_online_and_pass64.json", repo_id=args.hf_repo, repo_type="dataset")

    # Download Wave 1 artifacts
    s1_lora = torch.load(hf_hub_download(args.hf_repo, "adapters/lora64_olmo3_s1_rl_teacher.pt", repo_type="dataset"), map_location="cpu", weights_only=True)
    relex_delta = torch.load(hf_hub_download(args.hf_repo, "adapters/relex_delta_olmo3_s2_25_s42.pt", repo_type="dataset"), map_location="cpu", weights_only=True)
    r1_alltok = torch.load(hf_hub_download(args.hf_repo, "adapters/r1_olmo3_alltok_direct_opd_s42.pt", repo_type="dataset"), map_location="cpu", weights_only=True)
    r1_fork1 = torch.load(hf_hub_download(args.hf_repo, "adapters/r1_olmo3_fork_compiler_s42.pt", repo_type="dataset"), map_location="cpu", weights_only=True)
    r1_fork2 = torch.load(hf_hub_download(args.hf_repo, "adapters/r1_olmo3_fork_2round_moving_s42.pt", repo_type="dataset"), map_location="cpu", weights_only=True)
    u4a_json = json.load(open(hf_hub_download(args.hf_repo, "evals/upgrade4a_olmo3_offline.json", repo_type="dataset")))["variants"]

    # 1. Train Online Direct-OPD (9 OPD + 10 GRPO)
    online_lora = train_online_direct_opd(tok, train_items, s1_lora, 9, 10, args.hf_repo, args.seed, device)

    # Load single Stage-2 model for unified online eval + all 5 Pass@64 runs
    m_s2 = AutoModelForCausalLM.from_pretrained(BASE_REPO, revision=S2_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device).eval()
    m_s2.config.use_cache = True
    ad_s2, base_s2_cpu = attach_lora(m_s2, rank=1)
    restore_base(ad_s2, base_s2_cpu, device, 0.0)

    if report["online_eval"] is None:
        print("[2/3] Evaluating online_olmo3_direct_opd_25_s42 on MATH-500 & AMC23...", flush=True)
        apply_lora_or_delta(ad_s2, base_s2_cpu, online_lora, 1.0, device, is_full_delta=False)
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        rm = eval_math(m_s2, tok, m500_p, m500_g, m500_l, 8, 768, args.eval_batch_size, device, measure_ent=True)
        ra = eval_math(m_s2, tok, amc_p, amc_g, None, 16, 768, args.eval_batch_size, device)
        restore_base(ad_s2, base_s2_cpu, device, 0.0)
        report["online_eval"] = {"math500": rm, "amc23": ra}
        print(f"  -> Online Direct-OPD: M500={rm['avg_at_k']} Hard={rm['hard_L4_5_avg_at_k']} AMC={ra['avg_at_k']}", flush=True)
        upload()

    # Pick top r1_olmo3_fork variant from U4a
    fk_cands = [
        ("r1_olmo3_fork_compiler_a1.0", r1_fork1, 1.0),
        ("r1_olmo3_fork_compiler_a1.5", r1_fork1, 1.5),
        ("r1_olmo3_fork_2round_moving_a1.0", r1_fork2, 1.0),
    ]
    top_fk = max(fk_cands, key=lambda x: u4a_json.get(x[0], {}).get("eval", {}).get("math500", {}).get("avg_at_k", -1.0))
    print(f"[Pass@64] Selected top fork compiler from U4a: {top_fk[0]}", flush=True)

    p64_specs = [
        ("olmo3_stage2_base", None, 0.0, False),
        ("olmo3_s2_relex_25_s42", relex_delta, 1.0, True),
        ("online_olmo3_direct_opd_25_s42", online_lora, 1.0, False),
        ("r1_olmo3_alltok_direct_opd_a1.0", r1_alltok, 1.0, False),
        (top_fk[0], top_fk[1], top_fk[2], False),
    ]
    for name, st_obj, alpha, is_delta in p64_specs:
        if name in report["pass64"]:
            continue
        print(f"[3/3 Pass@64] Evaluating {name} on AMC23 (k=64) + Hard L4-5 (k=32)...", flush=True)
        apply_lora_or_delta(ad_s2, base_s2_cpu, st_obj, alpha, device, is_full_delta=is_delta)
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        r_amc = eval_math(m_s2, tok, amc_p, amc_g, None, 64, 768, args.eval_batch_size, device, curve_ks=[1, 2, 4, 8, 16, 32, 64])
        r_hrd = eval_math(m_s2, tok, hard_p, hard_g, None, 32, 768, args.eval_batch_size, device, curve_ks=[1, 2, 4, 8, 16, 32])
        restore_base(ad_s2, base_s2_cpu, device, 0.0)
        report["pass64"][name] = {"amc23": r_amc, "math500_hard_L4_5": r_hrd}
        print(f"  -> {name}: AMC23 Pass@64={r_amc['curve']['pass@64']} | Hard Pass@32={r_hrd['curve']['pass@32']}", flush=True)
        upload()

    upload()
    print("=== UPGRADE4C_DONE ===", flush=True)


if __name__ == "__main__":
    main()
