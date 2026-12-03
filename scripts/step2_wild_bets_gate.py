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
Step 2 Wild-Bets Falsification Gate:
Tests two zero-RL-rollout paradigm-shift hypotheses on Qwen3-1.7B-Base using a single
static batch of 256 unlabeled prompts (ZERO verifiers, ZERO answer keys, ZERO online RL loop):

  0. Control (`r1_naive_alltok_kd`):
     Rank-1 LoRA matching raw M1_RL across 100% of tokens (tests Morris et al. 2026 claim
     that naive Rank-1 distillation fails).

  1. Wild Bet #1 (`r1_fork_compiler`, alpha=1.0 & 1.5):
     "90-Second Zero-RL Spectral Policy Compiler" — Dual-filtered Rank-1 operator fit ONLY
     to Asymmetric Fork Residuals (AF-ResOPD) on top-20% high-entropy reasoning forks, with
     explicit M2_base anchoring on routine 80% tokens.

  2. Wild Bet #2 (`r1_gen_arrow`, alpha=0.8 & 1.5):
     "Extrapolating the Generational Arrow" — Uses ONLY two untuned base models
     (Qwen2.5-1.5B -> Qwen3-1.7B-Base), ZERO RL checkpoints, ZERO verifiers. Extracts the
     de-sharpened generational shift (subtracting T*=0.92 sharpening null) strictly on
     top-20% reasoning forks, compiles into a Rank-1 operator, and extrapolates forward.
"""

import argparse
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


# ---------------------------------------------------------------------------
# Benchmark formatting & answer verification (identical to eval_suite.py)
# ---------------------------------------------------------------------------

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


def load_unlabeled_calibration_prompts(n_prompts: int = 256, seed: int = 42) -> list[str]:
    """Load strictly deduplicated unlabeled prompts (answers discarded!)."""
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


# ---------------------------------------------------------------------------
# Pure-PyTorch Rank-1 Spectral Adapter (r=1 per linear projection)
# ---------------------------------------------------------------------------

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
        self.reset_adapter()

    def reset_adapter(self):
        nn.init.normal_(self.lora_A, mean=0.0, std=1.0 / math.sqrt(self.in_features))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.scale == 0.0:
            return out
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def attach_rank1_adapters(model: nn.Module) -> list[Rank1Linear]:
    adapters = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in TARGET_SUFFIXES:
                wrapped = Rank1Linear(child)
                setattr(module, child_name, wrapped)
                adapters.append(wrapped)
    return adapters


def set_adapter_scale(adapters: list[Rank1Linear], scale: float):
    for a in adapters:
        a.scale = scale


def reset_all_adapters(adapters: list[Rank1Linear], seed: int = 42):
    torch.manual_seed(seed)
    for a in adapters:
        a.reset_adapter()


# ---------------------------------------------------------------------------
# Evaluation helper (exact Stage 1 protocol)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def eval_benchmark(model, tok, prompts, golds, levels, n_samples, max_new_tokens, batch_size, device, measure_entropy=False):
    tok.padding_side = "left"
    flat_prompts = [p for p in prompts for _ in range(n_samples)]
    flat_outputs = []
    ent_values = []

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

        if measure_entropy and start == 0:
            sub_ids = out[:16, : in_len + min(256, gen_ids.shape[1])]
            sub_mask = (sub_ids != tok.pad_token_id).long()
            logits = model(input_ids=sub_ids, attention_mask=sub_mask).logits[:, in_len - 1 : -1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            ent = -(lp.exp() * lp).sum(dim=-1)
            ent_values.append(float(ent.mean().item()))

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
    if ent_values:
        res["sample_mean_entropy"] = round(float(np.mean(ent_values)), 4)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-calib", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-batch-size", type=int, default=160)
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--only-gen-arrow", action="store_true", help="Run ONLY Wild Bet #2 (zero-RL base-model generational arrow)")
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

    print(f"[1/5] Loading unlabeled calibration prompts (n={args.n_calib})...", flush=True)
    calib_prompts = load_unlabeled_calibration_prompts(args.n_calib, args.seed)

    # Generate ONE static batch of unlabeled prefixes from M2_base
    print(f"[2/5] Generating static unlabeled prefixes from {m2_base_id} (ZERO verifier/answers)...", flush=True)
    t_gen = time.time()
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
                **enc,
                max_new_tokens=640,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for b in range(out.shape[0]):
                # Strip left-padding and right-padding after EOS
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

    gen_sec = round(time.time() - t_gen, 2)
    total_gen_tokens = sum(s["g_len"] for s in sequences)
    print(f"  Generated {len(sequences)} static prefixes ({total_gen_tokens} tokens) in {gen_sec}s", flush=True)

    # Extract M2_base top-K candidates & entropies
    print(f"[3/5] Caching top-{args.top_k} distributions across M2_base, M1_base, M1_RL...", flush=True)
    t_cache = time.time()
    with torch.inference_mode():
        for s in sequences:
            ids = s["ids"].unsqueeze(0).to(device)
            p_len, g_len = s["p_len"], s["g_len"]
            logits = m2(input_ids=ids).logits[0, p_len - 1 : p_len + g_len - 1, :shared_vocab].float()
            lp = F.log_softmax(logits, dim=-1)
            ent = -(lp.exp() * lp).sum(dim=-1)
            top_lp, top_idx = torch.topk(lp, k=args.top_k, dim=-1)
            s["ent_m2"] = ent.cpu()
            s["top_idx"] = top_idx.to(torch.int32).cpu()
            s["lp_m2"] = top_lp.cpu()

    del m2
    torch.cuda.empty_cache()

    # M1_base (and T*=0.92 sharpening null)
    m1_b = AutoModelForCausalLM.from_pretrained(
        m1_base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    m1_b.eval()
    with torch.inference_mode():
        for s in sequences:
            ids = s["ids"].clone()
            ids[ids >= shared_vocab] = tok.eos_token_id
            ids = ids.unsqueeze(0).to(device)
            p_len, g_len = s["p_len"], s["g_len"]
            logits = m1_b(input_ids=ids).logits[0, p_len - 1 : p_len + g_len - 1, :shared_vocab].float()
            lp_base = F.log_softmax(logits, dim=-1)
            lp_temp = F.log_softmax(logits / 0.92, dim=-1)
            t_idx = s["top_idx"].long().to(device)
            s["lp_m1_base"] = lp_base.gather(-1, t_idx).cpu()
            s["lp_m1_temp"] = lp_temp.gather(-1, t_idx).cpu()
    del m1_b
    torch.cuda.empty_cache()

    # M1_RL (used ONLY for Control 0 and Wild Bet #1; NEVER touched by Wild Bet #2!)
    if not args.only_gen_arrow:
        m1_rl = AutoModelForCausalLM.from_pretrained(
            m1_rl_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to(device)
        m1_rl.eval()
        with torch.inference_mode():
            for s in sequences:
                ids = s["ids"].clone()
                ids[ids >= shared_vocab] = tok.eos_token_id
                ids = ids.unsqueeze(0).to(device)
                p_len, g_len = s["p_len"], s["g_len"]
                logits = m1_rl(input_ids=ids).logits[0, p_len - 1 : p_len + g_len - 1, :shared_vocab].float()
                lp_rl = F.log_softmax(logits, dim=-1)
                t_idx = s["top_idx"].long().to(device)
                s["lp_m1_rl"] = lp_rl.gather(-1, t_idx).cpu()
        del m1_rl
        torch.cuda.empty_cache()
    else:
        for s in sequences:
            s["lp_m1_rl"] = s["lp_m2"].clone()
    cache_sec = round(time.time() - t_cache, 2)

    all_ents = torch.cat([s["ent_m2"] for s in sequences])
    tau_80 = float(torch.quantile(all_ents, 0.80).item())
    print(f"  Cached all 3 models in {cache_sec}s | Fork 80th-pct entropy tau_80={tau_80:.4f}", flush=True)

    # Precompute normalized top-K target distributions for all 3 training objectives
    for s in sequences:
        lp_m2 = s["lp_m2"]            # [G, K]
        lp_m1b = s["lp_m1_base"]      # [G, K]
        lp_m1t = s["lp_m1_temp"]      # [G, K]
        lp_m1r = s["lp_m1_rl"]        # [G, K]
        ent = s["ent_m2"]             # [G]
        is_fork = (ent >= tau_80).unsqueeze(-1)  # [G, 1]
        g_gate = torch.clamp(ent / max(tau_80, 1e-5), 0.0, 1.0).unsqueeze(-1)  # [G, 1]

        p_m2 = F.softmax(lp_m2, dim=-1)

        # Target 0: Naive all-token KD from M1_RL (Morris et al. control)
        s["tgt_naive"] = F.softmax(lp_m1r, dim=-1)

        # Target 1: Wild Bet #1 — Dual-Filtered Asymmetric Fork Residual (routine -> exact p_m2)
        d_rl = lp_m1r - lp_m1b
        d_gen = lp_m2 - lp_m1b
        same_sign = (d_gen * d_rl) > 0
        d_same = torch.sign(d_rl) * torch.clamp(d_rl.abs() - d_gen.abs(), min=0.0)
        d_opp = g_gate * d_rl
        d_af = torch.where(same_sign, d_same, d_opp)
        d_af = torch.clamp(d_af, -3.0, 3.0)
        p_af_fork = F.softmax(lp_m2 + d_af, dim=-1)
        s["tgt_fork_compiler"] = torch.where(is_fork, p_af_fork, p_m2)

        # Target 2: Wild Bet #2 — Zero-RL Generational Arrow (M2_base vs T*=0.92 M1_base on forks ONLY)
        d_gen_pure = torch.clamp(lp_m2 - lp_m1t, -2.5, 2.5)
        p_arrow_fork = F.softmax(lp_m2 + d_gen_pure, dim=-1)
        s["tgt_gen_arrow"] = torch.where(is_fork, p_arrow_fork, p_m2)

    # Reload student M2_base & attach Rank-1 adapters
    print(f"[4/5] Attaching Rank-1 Spectral Adapters to {m2_base_id}...", flush=True)
    student = AutoModelForCausalLM.from_pretrained(
        m2_base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    student.config.use_cache = False
    for p in student.parameters():
        p.requires_grad = False
    adapters = attach_rank1_adapters(student)
    trainable_params = [p for a in adapters for p in (a.lora_A, a.lora_B)]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in student.parameters())
    print(f"  Attached {len(adapters)} Rank-1 adapters: {n_trainable:,} trainable / {n_total:,} total ({100*n_trainable/n_total:.4f}%)", flush=True)

    # Load evaluation benchmarks once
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

    def train_rank1_variant(tgt_key: str, variant_label: str) -> dict:
        reset_all_adapters(adapters, seed=args.seed)
        set_adapter_scale(adapters, 1.0)
        student.train()
        student.config.use_cache = False
        opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.0)
        total_steps = args.epochs * math.ceil(len(sequences) / 16)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr * 0.1)

        t_fit = time.time()
        order = list(range(len(sequences)))
        rng = random.Random(args.seed)
        first_loss, last_loss = None, None
        step_idx = 0

        for ep in range(args.epochs):
            rng.shuffle(order)
            for st in range(0, len(order), 16):
                batch_idxs = order[st : st + 16]
                opt.zero_grad(set_to_none=True)
                batch_loss_val = 0.0
                # Microbatch of 4 sequences to keep peak VRAM low during full-vocab log_softmax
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
                    mb_loss = 0.0
                    tot_toks = 0
                    for bi, x in enumerate(sub):
                        p_len, g_len = x["p_len"], x["g_len"]
                        t_idx = x["top_idx"].long().to(device)
                        lg_k = logits_all[bi, p_len - 1 : p_len + g_len - 1, :shared_vocab].gather(-1, t_idx).float()
                        lp_stu_k = F.log_softmax(lg_k, dim=-1)
                        p_tgt = x[tgt_key].to(device)
                        kl = (p_tgt * (torch.log(p_tgt.clamp_min(1e-8)) - lp_stu_k)).sum(dim=-1)
                        mb_loss = mb_loss + kl.sum()
                        tot_toks += g_len
                    mb_loss = (mb_loss / max(1, tot_toks)) * (len(sub) / len(batch_idxs))
                    mb_loss.backward()
                    batch_loss_val += float(mb_loss.item())

                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                step_idx += 1
                if first_loss is None:
                    first_loss = batch_loss_val
                last_loss = batch_loss_val

        fit_sec = round(time.time() - t_fit, 2)
        print(f"  [Compile {variant_label}] {step_idx} steps in {fit_sec}s | KL: {first_loss:.4f} -> {last_loss:.4f}", flush=True)
        return {"fit_sec": fit_sec, "steps": step_idx, "first_kl": round(first_loss, 5), "last_kl": round(last_loss, 5)}

    def eval_current_scale(label: str, scale: float) -> dict:
        ts = time.time()
        set_adapter_scale(adapters, scale)
        student.eval()
        student.config.use_cache = True
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        rm = eval_benchmark(student, tok, m500_prompts, m500_golds, m500_levels, 8, 768, args.eval_batch_size, device, measure_entropy=True)
        ra = eval_benchmark(student, tok, amc_prompts, amc_golds, None, 16, 768, args.eval_batch_size, device)
        rg = eval_benchmark(student, tok, gsm_prompts, gsm_golds, None, 4, 512, args.eval_batch_size, device)
        esec = round(time.time() - ts, 1)
        print(
            f"  -> {label} (scale={scale}): MATH500 avg@8={rm['avg_at_k']:.3f} Pass@8={rm['pass_at_k']:.3f} "
            f"(Hard L4-5: avg={rm['hard_L4_5_avg_at_k']:.3f}, Pass@8={rm['hard_L4_5_pass_at_k']:.3f}) | "
            f"AMC23 avg@16={ra['avg_at_k']:.3f} Pass@16={ra['pass_at_k']:.3f} | "
            f"GSM8K avg@4={rg['avg_at_k']:.3f} | H={rm.get('sample_mean_entropy', 0):.3f} ({esec}s)",
            flush=True,
        )
        return {"scale": scale, "math500": rm, "amc23": ra, "gsm8k": rg, "eval_sec": esec}

    print("[5/5] Compiling and evaluating all Rank-1 Spectral variants...", flush=True)
    report = {
        "meta": {
            "n_calib_prompts": len(sequences),
            "total_calib_tokens": total_gen_tokens,
            "gen_sec": gen_sec,
            "cache_sec": cache_sec,
            "fork_tau_80": round(tau_80, 4),
            "n_trainable_params": n_trainable,
            "n_total_params": n_total,
        },
        "variants": {},
    }

    def save_partial():
        report["meta"]["total_wall_sec"] = round(time.time() - t0, 1)
        report["meta"]["estimated_a100_cost_usd"] = round(((time.time() - t0) / 3600.0) * 2.50, 3)
        out_f = "/tmp/step2_wild_bets_gate.json"
        with open(out_f, "w") as f:
            json.dump(report, f, indent=2)
        dest_name = "evals/step2_gen_arrow_gate.json" if args.only_gen_arrow else "evals/step2_wild_bets_gate.json"
        HfApi().upload_file(path_or_fileobj=out_f, path_in_repo=dest_name, repo_id=args.hf_repo, repo_type="dataset")

    if not args.only_gen_arrow:
        # Variant 0: Morris et al. (2026) control — Naive All-Token Rank-1 KD
        fit0 = train_rank1_variant("tgt_naive", "r1_naive_alltok_kd")
        report["variants"]["r1_naive_alltok_kd_a1.0"] = {"compile": fit0, "eval": eval_current_scale("r1_naive_alltok_kd", 1.0)}
        save_partial()

        # Variant 1: Wild Bet #1 — 90s Zero-RL Dual-Filtered Fork Compiler (alpha=1.0 & 1.5)
        fit1 = train_rank1_variant("tgt_fork_compiler", "r1_fork_compiler")
        report["variants"]["r1_fork_compiler_a1.0"] = {"compile": fit1, "eval": eval_current_scale("r1_fork_compiler", 1.0)}
        save_partial()
        report["variants"]["r1_fork_compiler_a1.5"] = {"compile": fit1, "eval": eval_current_scale("r1_fork_compiler", 1.5)}
        save_partial()

    # Variant 2: Wild Bet #2 — Zero-RL, Zero-Verifier Generational Arrow (alpha=0.8 & 1.5)
    fit2 = train_rank1_variant("tgt_gen_arrow", "r1_gen_arrow")
    report["variants"]["r1_gen_arrow_a0.8"] = {"compile": fit2, "eval": eval_current_scale("r1_gen_arrow", 0.8)}
    save_partial()
    report["variants"]["r1_gen_arrow_a1.5"] = {"compile": fit2, "eval": eval_current_scale("r1_gen_arrow", 1.5)}
    save_partial()

    print("\n=== WILD_BETS_REPORT_JSON_BEGIN ===")
    print(json.dumps(report, indent=2))
    print("=== WILD_BETS_REPORT_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
