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
Job 2B-3b — Option A Hybrid Baseline:
105s r1_7b_to_06b_fork_compiler warm-start -> 19-step pure GRPO (25% total compute budget) ->
Decoupled RELEX extrapolated STRICTLY on (theta_GRPO - theta_OPD) only (never extrapolating
teacher distillation drift theta_OPD - theta_0!).

Evaluates BOTH pre-RELEX (r1_7b_to_06b_fork_plus_grpo) and post-decoupled-RELEX
(r1_7b_to_06b_fork_plus_grpo_relex) on MATH-500 (150, k=8), AMC23 (40, k=16), GSM8K (100, k=4)
with FIXED stratified pad-masked entropy, and uploads checkpoints & JSON to HF Hub.
"""

import argparse
import copy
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
from huggingface_hub import HfApi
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


def load_math_train_items(seed: int = 42) -> list[dict]:
    test_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    test_problems = {re.sub(r"\s+", " ", r["problem"].strip()) for r in test_ds}
    train_ds = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")
    items = []
    for row in train_ds:
        prob_norm = re.sub(r"\s+", " ", row["problem"].strip())
        if prob_norm in test_problems:
            continue
        lvl_str = str(row.get("level", "Level 3"))
        m = re.search(r"(\d+)", lvl_str)
        lvl = int(m.group(1)) if m else 3
        if lvl < 2:
            continue
        gold = extract_boxed(row["solution"])
        if not gold:
            continue
        items.append({"prompt": format_math_prompt(row["problem"]), "gold": gold})
    rng = random.Random(seed)
    rng.shuffle(items)
    return items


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
        nn.init.normal_(self.lora_A, mean=0.0, std=1.0 / math.sqrt(self.in_features))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.scale == 0.0:
            return out
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def attach_and_merge_r1(model: nn.Module) -> dict[str, Rank1Linear]:
    adapters = {}
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in TARGET_SUFFIXES:
                wrapped = Rank1Linear(child)
                setattr(module, child_name, wrapped)
                adapters[f"{name}.{child_name}" if name else child_name] = wrapped
    return adapters


def merge_and_unwrap(model: nn.Module):
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, Rank1Linear):
                with torch.no_grad():
                    delta_w = (child.lora_B @ child.lora_A) * child.scale
                    child.base.weight.data.add_(delta_w.to(child.base.weight.dtype))
                for p in child.base.parameters():
                    p.requires_grad = True
                setattr(module, child_name, child.base)


def apply_decoupled_relex(model: nn.Module, sd_opd: dict, sd_mid: dict, sd_end: dict, t_mid: int = 14, t_end: int = 19, alpha: float = 3.0) -> float:
    """Rank-1 RELEX strictly on (theta_GRPO - theta_OPD), anchored at theta_OPD."""
    t_target = t_end * alpha
    evs = []
    with torch.no_grad():
        for name, param in model.named_parameters():
            w0 = sd_opd[name].float()
            d1 = sd_mid[name].float() - w0
            d2 = sd_end[name].float() - w0
            # 2-snapshot rank-1 subspace in time: M = [d1_flat, d2_flat]
            f1 = d1.reshape(-1)
            f2 = d2.reshape(-1)
            n1 = float(torch.dot(f1, f1).item())
            n2 = float(torch.dot(f2, f2).item())
            if n1 + n2 < 1e-18:
                param.data.copy_(sd_end[name].to(param.device, dtype=param.dtype))
                continue
            dot12 = float(torch.dot(f1, f2).item())
            gram = torch.tensor([[n1, dot12], [dot12, n2]], dtype=torch.float64)
            evals, evecs = torch.linalg.eigh(gram)
            ev = float(evals[-1].item() / max(evals.sum().item(), 1e-18))
            evs.append(ev)
            v = evecs[:, -1]  # leading right singular vector
            u = (v[0].item() * f1 + v[1].item() * f2)
            u_norm = float(u.norm().item())
            if u_norm < 1e-12:
                param.data.copy_(sd_end[name].to(param.device, dtype=param.dtype))
                continue
            u = u / u_norm
            c1 = float(torch.dot(f1, u).item())
            c2 = float(torch.dot(f2, u).item())
            # Zero-intercept linear regression c(t) = slope * t
            slope = (t_mid * c1 + t_end * c2) / (t_mid * t_mid + t_end * t_end)
            c_target = slope * t_target
            w_ext = w0 + (c_target * u).reshape_as(w0)
            param.data.copy_(w_ext.to(param.device, dtype=param.dtype))
    return round(float(np.mean(evs)), 5) if evs else 0.0


@torch.inference_mode()
def eval_benchmark(model, tok, prompts, golds, levels, n_samples, max_new_tokens, batch_size, device, measure_entropy=False):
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
            **enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.95,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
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

    res = {
        "n_problems": len(prompts),
        "n_samples": n_samples,
        "avg_at_k": round(float(np.mean([c / n_samples for c in counts])), 4),
        "pass_at_1": round(float(np.mean([pass_at_k_unbiased(n_samples, c, 1) for c in counts])), 4),
        "pass_at_4": round(float(np.mean([pass_at_k_unbiased(n_samples, c, min(4, n_samples)) for c in counts])), 4),
        "pass_at_k": round(float(np.mean([pass_at_k_unbiased(n_samples, c, n_samples) for c in counts])), 4),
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
    parser.add_argument("--grpo-steps", type=int, default=19)
    parser.add_argument("--relex-alpha", type=float, default=3.0)
    parser.add_argument("--eval-batch-size", type=int, default=224)
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = "cuda"
    t0 = time.time()

    m1_base_id = "Qwen/Qwen2.5-7B"
    m1_rl_id = "hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo"
    m2_base_id = "Qwen/Qwen3-0.6B-Base"
    shared_vocab = 151665

    train_items = load_math_train_items(args.seed)
    calib_prompts = [x["prompt"] for x in train_items[:256]]
    grpo_items = train_items[256:]

    tok = AutoTokenizer.from_pretrained(m2_base_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    # ---------------- STAGE 1: 105s r1_7b_to_06b_fork_compiler Warm-Start ----------------
    print("[Hybrid 1/4] Compiling 105s r1_7b_to_06b_fork_compiler warm-start...", flush=True)
    student = AutoModelForCausalLM.from_pretrained(
        m2_base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    student.eval()

    sequences = []
    with torch.inference_mode():
        for st in range(0, len(calib_prompts), 128):
            bp = calib_prompts[st : st + 128]
            enc = tok(bp, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            in_len = enc["input_ids"].shape[1]
            out = student.generate(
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
            logits = student(input_ids=ids).logits[0, p_len - 1 : p_len + g_len - 1, :shared_vocab].float()
            lp = F.log_softmax(logits, dim=-1)
            ent = -(lp.exp() * lp).sum(dim=-1)
            top_lp, top_idx = torch.topk(lp, k=32, dim=-1)
            s["ent_m2"] = ent.cpu()
            s["top_idx"] = top_idx.to(torch.int32).cpu()
            s["lp_m2"] = top_lp.cpu()

    student.to("cpu")
    torch.cuda.empty_cache()

    for mid, key in [(m1_base_id, "lp_m1_base"), (m1_rl_id, "lp_m1_rl")]:
        mdl = AutoModelForCausalLM.from_pretrained(
            mid, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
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

    tau_80 = float(torch.quantile(torch.cat([s["ent_m2"] for s in sequences]), 0.80).item())
    for s in sequences:
        lp_m2, lp_m1b, lp_m1r, ent = s["lp_m2"], s["lp_m1_base"], s["lp_m1_rl"], s["ent_m2"]
        is_fork = (ent >= tau_80).unsqueeze(-1)
        g_gate = torch.clamp(ent / max(tau_80, 1e-5), 0.0, 1.0).unsqueeze(-1)
        d_rl = torch.clamp(lp_m1r - lp_m1b, -3.0, 3.0)
        d_gen = lp_m2 - lp_m1b
        d_af = torch.clamp(
            torch.where((d_gen * d_rl) > 0, torch.sign(d_rl) * torch.clamp(d_rl.abs() - d_gen.abs(), min=0.0), g_gate * d_rl),
            -3.0, 3.0,
        )
        s["tgt_fork"] = torch.where(is_fork, F.softmax(lp_m2 + d_af, dim=-1), F.softmax(lp_m2, dim=-1))

    student.to(device)
    for p in student.parameters():
        p.requires_grad = False
    torch.manual_seed(args.seed)
    adapters_dict = attach_and_merge_r1(student)
    trainable_r1 = [p for a in adapters_dict.values() for p in (a.lora_A, a.lora_B)]
    opt_r1 = torch.optim.AdamW(trainable_r1, lr=1e-3, weight_decay=0.0)
    sched_r1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r1, T_max=6 * math.ceil(len(sequences) / 16), eta_min=1e-4)
    student.train()
    student.config.use_cache = False
    order = list(range(len(sequences)))
    rng = random.Random(args.seed)
    for ep in range(6):
        rng.shuffle(order)
        for st in range(0, len(order), 16):
            batch_idxs = order[st : st + 16]
            opt_r1.zero_grad(set_to_none=True)
            for mst in range(0, len(batch_idxs), 4):
                sub = [sequences[i] for i in batch_idxs[mst : mst + 4]]
                max_l = max(x["ids"].shape[0] for x in sub)
                inp = torch.full((len(sub), max_l), tok.pad_token_id, dtype=torch.long, device=device)
                msk = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
                for bi, x in enumerate(sub):
                    L = x["ids"].shape[0]
                    inp[bi, :L] = x["ids"].to(device)
                    msk[bi, :L] = 1
                logits_all = student(input_ids=inp, attention_mask=msk).logits
                mb_loss, tot_toks = 0.0, 0
                for bi, x in enumerate(sub):
                    p_len, g_len = x["p_len"], x["g_len"]
                    t_idx = x["top_idx"].long().to(device)
                    lg_k = logits_all[bi, p_len - 1 : p_len + g_len - 1, :shared_vocab].gather(-1, t_idx).float()
                    lp_stu_k = F.log_softmax(lg_k, dim=-1)
                    p_tgt = x["tgt_fork"].to(device)
                    kl = (p_tgt * (torch.log(p_tgt.clamp_min(1e-8)) - lp_stu_k)).sum(dim=-1)
                    mb_loss = mb_loss + kl.sum()
                    tot_toks += g_len
                ((mb_loss / max(1, tot_toks)) * (len(sub) / len(batch_idxs))).backward()
            torch.nn.utils.clip_grad_norm_(trainable_r1, 1.0)
            opt_r1.step()
            sched_r1.step()
    del opt_r1, sched_r1, sequences
    merge_and_unwrap(student)
    for p in student.parameters():
        p.requires_grad = True
    torch.cuda.empty_cache()

    # Save theta_OPD on CPU for Decoupled RELEX
    sd_opd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    # ---------------- STAGE 2: 19-Step Pure GRPO ----------------
    print(f"[Hybrid 2/4] Running {args.grpo_steps} steps of on-policy GRPO from theta_OPD...", flush=True)
    ref_m2 = AutoModelForCausalLM.from_pretrained(
        m2_base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    ref_m2.eval()
    for p in ref_m2.parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW(student.parameters(), lr=1e-6, weight_decay=0.0)
    sd_mid = None
    grpo_logs = []
    p_ptr = 0
    for step in range(1, args.grpo_steps + 1):
        ts_step = time.time()
        batch_items = grpo_items[p_ptr : p_ptr + 16]
        p_ptr += 16
        flat_prompts = [x["prompt"] for x in batch_items for _ in range(8)]
        flat_golds = [x["gold"] for x in batch_items for _ in range(8)]

        student.eval()
        student.config.use_cache = True
        tok.padding_side = "left"
        enc = tok(flat_prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = student.generate(
                **enc, max_new_tokens=768, do_sample=True, temperature=1.0, top_p=0.95,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
        gen_ids = out[:, in_len:]
        texts = tok.batch_decode(gen_ids, skip_special_tokens=True)
        rewards = [1.0 if answers_match(extract_boxed(t), g) else 0.0 for t, g in zip(texts, flat_golds)]

        # Group-normalized advantages
        advs = []
        nonzero_groups = 0
        for gi in range(16):
            grp = rewards[gi * 8 : (gi + 1) * 8]
            m_r = float(np.mean(grp))
            s_r = float(np.std(grp))
            if s_r > 1e-6:
                nonzero_groups += 1
                advs.extend([(r - m_r) / (s_r + 1e-6) for r in grp])
            else:
                advs.extend([0.0] * 8)

        # Build valid token masks
        valid_mask = torch.zeros_like(gen_ids, dtype=torch.bool)
        for bi in range(gen_ids.shape[0]):
            eos_pos = (gen_ids[bi] == tok.eos_token_id).nonzero(as_tuple=True)[0]
            end_idx = int(eos_pos[0].item()) + 1 if len(eos_pos) > 0 else gen_ids.shape[1]
            valid_mask[bi, :end_idx] = True

        full_mask = torch.cat([enc["attention_mask"], valid_mask.long()], dim=1)
        student.train()
        student.config.use_cache = False
        opt.zero_grad(set_to_none=True)

        total_valid = max(1, int(valid_mask.sum().item()))
        step_ent_sum = 0.0
        step_kl_sum = 0.0

        # Microbatch of 4 sequences
        for mb_start in range(0, out.shape[0], 4):
            mb_ids = out[mb_start : mb_start + 4]
            mb_fmask = full_mask[mb_start : mb_start + 4]
            mb_vmask = valid_mask[mb_start : mb_start + 4]
            mb_adv = torch.tensor(advs[mb_start : mb_start + 4], dtype=torch.float32, device=device).unsqueeze(-1)
            if not mb_vmask.any():
                continue

            logits_s = student(input_ids=mb_ids, attention_mask=mb_fmask).logits[:, in_len - 1 : -1, :].float()
            lp_s = F.log_softmax(logits_s, dim=-1)
            tok_lp_s = lp_s.gather(-1, mb_ids[:, in_len:].unsqueeze(-1)).squeeze(-1)

            with torch.no_grad():
                logits_r = ref_m2(input_ids=mb_ids, attention_mask=mb_fmask).logits[:, in_len - 1 : -1, :].float()
                lp_r = F.log_softmax(logits_r, dim=-1)
                tok_lp_r = lp_r.gather(-1, mb_ids[:, in_len:].unsqueeze(-1)).squeeze(-1)

            # Policy gradient + Schulman k3 KL penalty to M2_base
            log_ratio_base = tok_lp_r - tok_lp_s
            kl_k3 = (torch.exp(log_ratio_base.clamp(-10, 10)) - log_ratio_base - 1.0).clamp(0.0, 10.0)
            pg_loss = -(mb_adv * tok_lp_s) + 0.01 * kl_k3
            mb_loss = (pg_loss * mb_vmask.float()).sum() / total_valid
            mb_loss.backward()

            with torch.no_grad():
                ent_t = -(lp_s.exp() * lp_s).sum(dim=-1)
                step_ent_sum += float((ent_t * mb_vmask.float()).sum().item())
                step_kl_sum += float((kl_k3 * mb_vmask.float()).sum().item())

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

        log_row = {
            "step": step,
            "mean_reward": round(float(np.mean(rewards)), 4),
            "nonzero_groups": nonzero_groups,
            "entropy": round(step_ent_sum / total_valid, 4),
            "kl_to_base": round(step_kl_sum / total_valid, 4),
            "step_sec": round(time.time() - ts_step, 1),
        }
        grpo_logs.append(log_row)
        print(f"  [GRPO {step}/{args.grpo_steps}] rew={log_row['mean_reward']:.3f} nz={nonzero_groups} H={log_row['entropy']:.3f} kl={log_row['kl_to_base']:.4f} ({log_row['step_sec']}s)", flush=True)

        if step == 14:
            sd_mid = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    sd_end = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    del ref_m2, opt
    torch.cuda.empty_cache()

    # Benchmarks
    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_lvl = defaultdict(list)
    for row in m500:
        by_lvl[int(row["level"])].append(row)
    m500_sel = [r for lvl in sorted(by_lvl) for r in by_lvl[lvl][:30]]
    m500_prompts = [format_math_prompt(r["problem"]) for r in m500_sel]
    m500_golds = [r["answer"] for r in m500_sel]
    m500_levels = [int(r["level"]) for r in m500_sel]

    amc = load_dataset("math-ai/amc23", split="test")
    amc_prompts = [format_math_prompt(r["question"]) for r in amc]
    amc_golds = [str(r["answer"]) for r in amc]

    gsm = list(load_dataset("openai/gsm8k", "main", split="test"))[:100]
    gsm_prompts = [format_math_prompt(r["question"]) for r in gsm]
    gsm_golds = [extract_gsm8k_gold(r["answer"]) for r in gsm]

    report = {"meta": {"grpo_steps": args.grpo_steps, "relex_alpha": args.relex_alpha, "seed": args.seed}, "grpo_logs": grpo_logs, "variants": {}}

    def save_partial():
        report["meta"]["total_wall_sec"] = round(time.time() - t0, 1)
        report["meta"]["estimated_a100_cost_usd"] = round(((time.time() - t0) / 3600.0) * 2.50, 3)
        out_f = "/tmp/job3c_06b_hybrid_grpo_relex.json"
        with open(out_f, "w") as f:
            json.dump(report, f, indent=2)
        HfApi().upload_file(path_or_fileobj=out_f, path_in_repo="evals/job3c_06b_hybrid_grpo_relex.json", repo_id=args.hf_repo, repo_type="dataset")

    # ---------------- STAGE 3: Evaluate pre-RELEX ----------------
    print("[Hybrid 3/4] Evaluating r1_7b_to_06b_fork_plus_grpo (pre-RELEX)...", flush=True)
    ts = time.time()
    student.eval()
    student.config.use_cache = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rm = eval_benchmark(student, tok, m500_prompts, m500_golds, m500_levels, 8, 768, args.eval_batch_size, device, measure_entropy=True)
    ra = eval_benchmark(student, tok, amc_prompts, amc_golds, None, 16, 768, args.eval_batch_size, device)
    rg = eval_benchmark(student, tok, gsm_prompts, gsm_golds, None, 4, 512, args.eval_batch_size, device)
    print(
        f"  -> r1_7b_to_06b_fork_plus_grpo: MATH500 avg@8={rm['avg_at_k']:.3f} Pass@8={rm['pass_at_k']:.3f} "
        f"(Hard L4-5: avg={rm['hard_L4_5_avg_at_k']:.3f}, Pass@8={rm['hard_L4_5_pass_at_k']:.3f}) | "
        f"AMC23 avg@16={ra['avg_at_k']:.3f} Pass@16={ra['pass_at_k']:.3f} | GSM8K={rg['avg_at_k']:.3f} | H={rm.get('sample_mean_entropy',0):.4f}",
        flush=True,
    )
    report["variants"]["r1_7b_to_06b_fork_plus_grpo"] = {"math500": rm, "amc23": ra, "gsm8k": rg, "eval_sec": round(time.time() - ts, 1)}
    save_partial()

    # ---------------- STAGE 4: Decoupled RELEX on (theta_GRPO - theta_OPD) & Evaluate ----------------
    print(f"[Hybrid 4/4] Applying Decoupled RELEX (alpha={args.relex_alpha}) strictly to theta_GRPO - theta_OPD...", flush=True)
    mean_ev = apply_decoupled_relex(student, sd_opd, sd_mid, sd_end, t_mid=14, t_end=args.grpo_steps, alpha=args.relex_alpha)
    report["meta"]["decoupled_relex_rank1_ev"] = mean_ev
    print(f"  Decoupled RELEX rank-1 explained variance = {mean_ev:.5f}", flush=True)

    ts = time.time()
    student.eval()
    student.config.use_cache = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rm = eval_benchmark(student, tok, m500_prompts, m500_golds, m500_levels, 8, 768, args.eval_batch_size, device, measure_entropy=True)
    ra = eval_benchmark(student, tok, amc_prompts, amc_golds, None, 16, 768, args.eval_batch_size, device)
    rg = eval_benchmark(student, tok, gsm_prompts, gsm_golds, None, 4, 512, args.eval_batch_size, device)
    print(
        f"  -> r1_7b_to_06b_fork_plus_grpo_relex: MATH500 avg@8={rm['avg_at_k']:.3f} Pass@8={rm['pass_at_k']:.3f} "
        f"(Hard L4-5: avg={rm['hard_L4_5_avg_at_k']:.3f}, Pass@8={rm['hard_L4_5_pass_at_k']:.3f}) | "
        f"AMC23 avg@16={ra['avg_at_k']:.3f} Pass@16={ra['pass_at_k']:.3f} | GSM8K={rg['avg_at_k']:.3f} | H={rm.get('sample_mean_entropy',0):.4f}",
        flush=True,
    )
    report["variants"]["r1_7b_to_06b_fork_plus_grpo_relex"] = {"math500": rm, "amc23": ra, "gsm8k": rg, "eval_sec": round(time.time() - ts, 1)}
    save_partial()

    # Upload final hybrid checkpoint to HF Hub for any follow-up Pass@64 check
    ckpt_dir = "/tmp/r1_7b_to_06b_fork_plus_grpo_relex_final"
    student.save_pretrained(ckpt_dir)
    tok.save_pretrained(ckpt_dir)
    HfApi().upload_folder(folder_path=ckpt_dir, path_in_repo="checkpoints/r1_7b_to_06b_fork_plus_grpo_relex_s42/final", repo_id=args.hf_repo, repo_type="dataset")
    print("  Uploaded checkpoints/r1_7b_to_06b_fork_plus_grpo_relex_s42/final!", flush=True)


if __name__ == "__main__":
    main()
