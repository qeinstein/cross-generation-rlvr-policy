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
Job 5A-1 — Phase 5A 4B Student Scale + AIME 25/26 Offline Rank-1 Suite:
  M1_base = Qwen/Qwen2.5-14B
  M1_RL   = hkust-nlp/Qwen-2.5-14B-SimpleRL-Zoo
  M2_base = Qwen/Qwen3-4B-Base
Loads ONE 14B model at a time in bfloat16 during static top-32 logit caching.
Compiles & evaluates Base + 4 offline variants:
  1. qwen3_4b_base
  2. r1_14b_to_4b_alltok_direct_opd_a1.0
  3. r1_14b_to_4b_fork_compiler_a1.0 & a1.5
  4. r1_14b_to_4b_fork_2round_moving_a1.0
Evaluated on MATH-500 (150 stratified, avg@8/Pass@8/Hard), AMC23 (avg@16/Pass@16),
and AIME 2025 + AIME 2026 (60 problems, max_new_tokens=2048, avg@8/Pass@8) + fixed masked entropy.
Saves adapters to adapters/r1_14b_to_4b_*_s42.pt and incremental JSON with resume to
evals/phase5a_4b_offline_suite.json.
"""

import argparse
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


def save_adapter(adapters: dict[str, Rank1Linear], repo_path: str, hf_repo: str):
    state = {k: {"lora_A": m.lora_A.detach().cpu(), "lora_B": m.lora_B.detach().cpu()} for k, m in adapters.items()}
    tmp = "/tmp/adapter_4b.pt"
    torch.save(state, tmp)
    HfApi().upload_file(path_or_fileobj=tmp, path_in_repo=repo_path, repo_id=hf_repo, repo_type="dataset")


def load_cal_prompts(n_prompts: int = 256, seed: int = 42) -> list[str]:
    test_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    test_probs = {re.sub(r"\s+", " ", r["problem"].strip()) for r in test_ds}
    train_ds = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")
    prompts = []
    for row in train_ds:
        if re.sub(r"\s+", " ", row["problem"].strip()) in test_probs:
            continue
        m = re.search(r"(\d+)", str(row.get("level", "Level 3")))
        if (int(m.group(1)) if m else 3) < 2:
            continue
        prompts.append(format_math_prompt(row["problem"]))
    rng = random.Random(seed)
    rng.shuffle(prompts)
    return prompts[:n_prompts]


@torch.inference_mode()
def generate_prefixes(model, tok, prompts: list[str], batch_size: int, device: str):
    tok.padding_side = "left"
    seqs, r_starts = [], []
    for st in range(0, len(prompts), batch_size):
        enc = tok(prompts[st : st + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc, max_new_tokens=384, do_sample=True, temperature=0.7, top_p=0.95,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        )
        for bi in range(out.shape[0]):
            p_ids = enc["input_ids"][bi][enc["attention_mask"][bi] == 1].tolist()
            g_ids = out[bi, in_len:].tolist()
            if tok.eos_token_id in g_ids:
                g_ids = g_ids[: g_ids.index(tok.eos_token_id) + 1]
            if len(g_ids) > 2:
                seqs.append(p_ids + g_ids)
                r_starts.append(len(p_ids))
    return seqs, r_starts


@torch.inference_mode()
def cache_topk_from_4b(model, seqs, r_starts, pad_id, shared_vocab, topk, batch_size, device):
    cached_idx, cached_lp, cached_ent = [], [], []
    for st in range(0, len(seqs), batch_size):
        mb_s, mb_rs = seqs[st : st + batch_size], r_starts[st : st + batch_size]
        max_len = max(len(s) for s in mb_s)
        input_ids = torch.full((len(mb_s), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(mb_s), max_len), dtype=torch.long, device=device)
        for bi, s in enumerate(mb_s):
            input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[bi, : len(s)] = 1
        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :shared_vocab]
        for bi, (s, rs) in enumerate(zip(mb_s, mb_rs)):
            sl = logits[bi, rs - 1 : len(s) - 1, :].float()
            lp = F.log_softmax(sl, dim=-1)
            vals, inds = torch.topk(lp, k=topk, dim=-1)
            cached_idx.append(inds.cpu())
            cached_lp.append(vals.to(torch.float16).cpu())
            cached_ent.append((-(lp.exp() * lp).sum(dim=-1)).to(torch.float16).cpu())
        del logits
    return cached_idx, cached_lp, cached_ent


@torch.inference_mode()
def gather_14b_on_indices(model_id, seqs, r_starts, topk_indices, pad_id, shared_vocab, batch_size, device):
    # Strictly load ONE 14B model at a time on GPU
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    model.eval()
    out_lp = []
    for st in range(0, len(seqs), batch_size):
        mb_s, mb_rs = seqs[st : st + batch_size], r_starts[st : st + batch_size]
        max_len = max(len(s) for s in mb_s)
        input_ids = torch.full((len(mb_s), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(mb_s), max_len), dtype=torch.long, device=device)
        for bi, s in enumerate(mb_s):
            input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[bi, : len(s)] = 1
        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :shared_vocab]
        for bi, (s, rs) in enumerate(zip(mb_s, mb_rs)):
            sl = logits[bi, rs - 1 : len(s) - 1, :].float()
            lp = F.log_softmax(sl, dim=-1)
            inds = topk_indices[st + bi].to(device)
            out_lp.append(lp.gather(-1, inds).to(torch.float16).cpu())
        del logits
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out_lp


def build_targets(lp_anchor_list, lp_m1b_list, lp_m1r_list, ent_list, mode: str):
    all_ent = torch.cat([e.float() for e in ent_list])
    thresh = float(torch.quantile(all_ent, 0.80).item())
    target_probs = []
    for lp_anc, lp_1b, lp_1r, ent in zip(lp_anchor_list, lp_m1b_list, lp_m1r_list, ent_list):
        a, b1, r1, e = lp_anc.float(), lp_1b.float(), lp_1r.float(), ent.float()
        d_rl = r1 - b1
        if mode == "alltok_direct_opd":
            shift = d_rl
        else:
            d_gen = a - b1
            sgn = torch.sign(d_rl)
            aligned = torch.clamp(sgn * d_gen, min=0.0)
            d_af = sgn * torch.clamp(d_rl.abs() - aligned, min=0.0)
            fork_mask = (e >= thresh).float().unsqueeze(-1)
            shift = fork_mask * d_af
        t_logp = F.log_softmax(a + shift.clamp(-8.0, 8.0), dim=-1)
        target_probs.append(t_logp.exp().to(torch.float16))
    return target_probs


def fit_rank1(model, adapters, seqs, r_starts, topk_indices, target_probs, pad_id, shared_vocab, steps, batch_size, lr, device, seed):
    for m in adapters.values():
        m.reset_adapter()
        m.scale = 1.0
    params = [p for m in adapters.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    n = len(seqs)
    ts = time.time()
    first_kl, last_kl = None, None
    model.train()

    for step in range(1, steps + 1):
        idxs = [rng.randrange(n) for _ in range(batch_size)]
        mb_s = [seqs[i] for i in idxs]
        mb_rs = [r_starts[i] for i in idxs]
        max_len = max(len(s) for s in mb_s)
        input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        for bi, s in enumerate(mb_s):
            input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[bi, : len(s)] = 1
        opt.zero_grad(set_to_none=True)
        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :shared_vocab]
        loss_sum = 0.0
        for bi, (i, s, rs) in enumerate(zip(idxs, mb_s, mb_rs)):
            sl = logits[bi, rs - 1 : len(s) - 1, :].float()
            inds = topk_indices[i].to(device)
            stu_lp = F.log_softmax(sl.gather(-1, inds), dim=-1)
            tgt_p = target_probs[i].to(device).float()
            tgt_lp = torch.log(tgt_p.clamp(min=1e-8))
            loss_sum = loss_sum + (tgt_p * (tgt_lp - stu_lp)).sum(dim=-1).mean()
        loss = loss_sum / batch_size
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        val = float(loss.item())
        if first_kl is None:
            first_kl = val
        last_kl = val

    model.eval()
    return {"n_seqs": n, "steps": steps, "fit_sec": round(time.time() - ts, 2), "first_kl": round(first_kl, 5), "last_kl": round(last_kl, 5)}


@torch.inference_mode()
def eval_bench(model, tok, prompts, golds, levels, n_samples, max_new_tokens, batch_size, device, measure_entropy=False):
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
    res = {
        "n_problems": len(prompts),
        "n_samples": n_samples,
        "avg_at_k": round(float(np.mean([c / n_samples for c in counts])), 4),
        "pass_at_1": round(float(np.mean([pass_at_k_unbiased(n_samples, c, 1) for c in counts])), 4),
        "pass_at_4": round(float(np.mean([pass_at_k_unbiased(n_samples, c, min(4, n_samples)) for c in counts])), 4),
        "pass_at_k": round(float(np.mean([pass_at_k_unbiased(n_samples, c, n_samples) for c in counts])), 4),
    }
    if levels is not None:
        hard = [c for c, l in zip(counts, levels) if l >= 4]
        if hard:
            res["hard_L4_5_avg_at_k"] = round(float(np.mean([c / n_samples for c in hard])), 4)
            res["hard_L4_5_pass_at_k"] = round(float(np.mean([pass_at_k_unbiased(n_samples, c, n_samples) for c in hard])), 4)
    if ent_toks > 0:
        res["sample_mean_entropy"] = round(ent_sum / ent_toks, 4)
        res["entropy_valid_tokens"] = ent_toks
    return res


def merge_adapters(adapters: dict[str, Rank1Linear], alpha: float):
    with torch.no_grad():
        for m in adapters.values():
            delta = (alpha * (m.lora_B @ m.lora_A)).to(m.base.weight.dtype)
            m.base.weight.data.add_(delta)
            m.scale = 0.0


def unmerge_adapters(adapters: dict[str, Rank1Linear], alpha: float):
    with torch.no_grad():
        for m in adapters.values():
            delta = (alpha * (m.lora_B @ m.lora_A)).to(m.base.weight.dtype)
            m.base.weight.data.sub_(delta)


def eval_4b_all(model, tok, m500_p, m500_g, m500_l, amc_p, amc_g, aime_p, aime_g, device, seed, adapters=None, alpha=0.0):
    ts = time.time()
    if adapters is not None and alpha != 0.0:
        merge_adapters(adapters, alpha)
    try:
        torch.manual_seed(seed); np.random.seed(seed)
        r_m = eval_bench(model, tok, m500_p, m500_g, m500_l, 8, 768, 160, device, measure_entropy=True)
        r_a = eval_bench(model, tok, amc_p, amc_g, None, 16, 768, 160, device, measure_entropy=False)
        r_aime = eval_bench(model, tok, aime_p, aime_g, None, 8, 2048, 80, device, measure_entropy=False)
    finally:
        if adapters is not None and alpha != 0.0:
            unmerge_adapters(adapters, alpha)
    return {"math500": r_m, "amc23": r_a, "aime_25_26": r_aime, "eval_sec": round(time.time() - ts, 1)}


def upload_report(variants: dict, t0: float, hf_repo: str):
    sec = time.time() - t0
    rep = {
        "eval_name": "phase5a_4b_offline_suite",
        "total_wall_sec": round(sec, 1),
        "estimated_a100_cost_usd": round((sec / 3600.0) * 2.50, 3),
        "variants": variants,
    }
    with open("/tmp/phase5a_4b_offline_suite.json", "w") as f:
        json.dump(rep, f, indent=2)
    HfApi().upload_file(
        path_or_fileobj="/tmp/phase5a_4b_offline_suite.json",
        path_in_repo="evals/phase5a_4b_offline_suite.json",
        repo_id=hf_repo,
        repo_type="dataset",
    )
    return rep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda"
    t0 = time.time()

    m1_base_id = "Qwen/Qwen2.5-14B"
    m1_rl_id = "hkust-nlp/Qwen-2.5-14B-SimpleRL-Zoo"
    m2_base_id = "Qwen/Qwen3-4B-Base"
    shared_vocab = 151665

    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_lvl = defaultdict(list)
    for row in m500:
        by_lvl[int(row["level"])].append(row)
    m500_sel = [r for lvl in sorted(by_lvl) for r in by_lvl[lvl][:30]]
    m500_p = [format_math_prompt(r["problem"]) for r in m500_sel]
    m500_g = [str(r["answer"]) for r in m500_sel]
    m500_l = [int(r["level"]) for r in m500_sel]

    amc = list(load_dataset("math-ai/amc23", split="test"))
    amc_p = [format_math_prompt(r["question"]) for r in amc]
    amc_g = [str(r["answer"]) for r in amc]

    aime = list(load_dataset("MathArena/aime_2025", split="train")) + list(load_dataset("MathArena/aime_2026", split="train"))
    aime_p = [format_math_prompt(r["problem"]) for r in aime]
    aime_g = [str(r["answer"]) for r in aime]

    cal_prompts = load_cal_prompts(256, args.seed)
    tok = AutoTokenizer.from_pretrained(m2_base_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = tok.pad_token_id

    variants = {}
    try:
        prev = hf_hub_download(args.hf_repo, "evals/phase5a_4b_offline_suite.json", repo_type="dataset")
        variants = json.load(open(prev)).get("variants", {})
        print(f"[Resume] Loaded {len(variants)} variants: {list(variants.keys())}", flush=True)
    except Exception:
        pass

    model = AutoModelForCausalLM.from_pretrained(
        m2_base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    adapters = attach_rank1_adapters(model)
    for m in adapters.values():
        m.scale = 0.0
    model.eval()

    # 0. Base 4B
    if "qwen3_4b_base" not in variants:
        print("[0/4] Evaluating Qwen3-4B-Base on MATH-500, AMC23, AIME 25/26 (2048 tok)...", flush=True)
        ev = eval_4b_all(model, tok, m500_p, m500_g, m500_l, amc_p, amc_g, aime_p, aime_g, device, args.seed)
        variants["qwen3_4b_base"] = {"eval": ev}
        print(f"  -> Base 4B: MATH={ev['math500']['avg_at_k']:.3f}/{ev['math500']['pass_at_k']:.3f} | AMC={ev['amc23']['avg_at_k']:.3f}/{ev['amc23']['pass_at_k']:.3f} | AIME={ev['aime_25_26']['avg_at_k']:.3f}/{ev['aime_25_26']['pass_at_k']:.3f} | H={ev['math500']['sample_mean_entropy']:.4f}", flush=True)
        upload_report(variants, t0, args.hf_repo)

    # Round 1 caching (skip 14B caching if alltok is already evaluated and fork_compiler adapter is already on HF Hub!)
    print("[Round 1] Generating 256 static prefixes from Qwen3-4B-Base...", flush=True)
    seqs1, rs1 = generate_prefixes(model, tok, cal_prompts, 64, device)
    need_r1_teachers = ("r1_14b_to_4b_alltok_direct_opd_a1.0" not in variants)
    if need_r1_teachers:
        idx1, lp_m2_1, ent1 = cache_topk_from_4b(model, seqs1, rs1, pad_id, shared_vocab, 32, 8, device)
        model.cpu()
        torch.cuda.empty_cache()
        lp_m1b_1 = gather_14b_on_indices(m1_base_id, seqs1, rs1, idx1, pad_id, shared_vocab, 4, device)
        lp_m1r_1 = gather_14b_on_indices(m1_rl_id, seqs1, rs1, idx1, pad_id, shared_vocab, 4, device)
        model.to(device)

    # 1. All-Token Direct-OPD
    if "r1_14b_to_4b_alltok_direct_opd_a1.0" not in variants:
        t_all = build_targets(lp_m2_1, lp_m1b_1, lp_m1r_1, ent1, "alltok_direct_opd")
        c_all = fit_rank1(model, adapters, seqs1, rs1, idx1, t_all, pad_id, shared_vocab, 96, 4, 5e-4, device, args.seed)
        save_adapter(adapters, "adapters/r1_14b_to_4b_alltok_direct_opd_s42.pt", args.hf_repo)
        ev = eval_4b_all(model, tok, m500_p, m500_g, m500_l, amc_p, amc_g, aime_p, aime_g, device, args.seed)
        variants["r1_14b_to_4b_alltok_direct_opd_a1.0"] = {"compile": c_all, "eval": ev}
        print(f"  -> alltok: MATH={ev['math500']['avg_at_k']:.3f}/{ev['math500']['pass_at_k']:.3f} | AMC={ev['amc23']['avg_at_k']:.3f}/{ev['amc23']['pass_at_k']:.3f} | AIME={ev['aime_25_26']['avg_at_k']:.3f}/{ev['aime_25_26']['pass_at_k']:.3f} | H={ev['math500']['sample_mean_entropy']:.4f}", flush=True)
        upload_report(variants, t0, args.hf_repo)

    # 2. Fork Compiler (alpha=1.0 and 1.5) — load already-uploaded adapter if available to skip recompile!
    c_fork = None
    try:
        pt = hf_hub_download(args.hf_repo, "adapters/r1_14b_to_4b_fork_compiler_s42.pt", repo_type="dataset")
        state = torch.load(pt, map_location=device)
        for name, mod in adapters.items():
            mod.lora_A.data.copy_(state[name]["lora_A"].to(device))
            mod.lora_B.data.copy_(state[name]["lora_B"].to(device))
            mod.scale = 1.0
        c_fork = {"n_seqs": 256, "steps": 96, "loaded_from_hub": True}
        print("[Resume] Loaded pre-compiled adapters/r1_14b_to_4b_fork_compiler_s42.pt!", flush=True)
    except Exception:
        t_fork = build_targets(lp_m2_1, lp_m1b_1, lp_m1r_1, ent1, "fork_af")
        c_fork = fit_rank1(model, adapters, seqs1, rs1, idx1, t_fork, pad_id, shared_vocab, 96, 4, 5e-4, device, args.seed)
        save_adapter(adapters, "adapters/r1_14b_to_4b_fork_compiler_s42.pt", args.hf_repo)
    for alpha in [1.0, 1.5]:
        lbl = f"r1_14b_to_4b_fork_compiler_a{alpha}"
        if lbl in variants:
            continue
        ev = eval_4b_all(model, tok, m500_p, m500_g, m500_l, amc_p, amc_g, aime_p, aime_g, device, args.seed, adapters=adapters, alpha=alpha)
        variants[lbl] = {"compile": c_fork, "eval": ev}
        print(f"  -> {lbl}: MATH={ev['math500']['avg_at_k']:.3f}/{ev['math500']['pass_at_k']:.3f} | AMC={ev['amc23']['avg_at_k']:.3f}/{ev['amc23']['pass_at_k']:.3f} | AIME={ev['aime_25_26']['avg_at_k']:.3f}/{ev['aime_25_26']['pass_at_k']:.3f} | H={ev['math500']['sample_mean_entropy']:.4f}", flush=True)
        upload_report(variants, t0, args.hf_repo)

    # 3. 2-Round Moving Anchor
    if "r1_14b_to_4b_fork_2round_moving_a1.0" not in variants:
        merge_adapters(adapters, 1.0)
        print("[Round 2] Generating 256 fresh prefixes from Round-1 r1_14b_to_4b_fork_compiler...", flush=True)
        seqs2, rs2 = generate_prefixes(model, tok, cal_prompts, 64, device)
        seqs_all, rs_all = seqs1 + seqs2, rs1 + rs2
        idx_all, lp_pi1_all, ent_pi1_all = cache_topk_from_4b(model, seqs_all, rs_all, pad_id, shared_vocab, 32, 8, device)
        unmerge_adapters(adapters, 1.0)
        model.cpu()
        torch.cuda.empty_cache()
        lp_m1b_all = gather_14b_on_indices(m1_base_id, seqs_all, rs_all, idx_all, pad_id, shared_vocab, 4, device)
        lp_m1r_all = gather_14b_on_indices(m1_rl_id, seqs_all, rs_all, idx_all, pad_id, shared_vocab, 4, device)
        model.to(device)
        t_mov = build_targets(lp_pi1_all, lp_m1b_all, lp_m1r_all, ent_pi1_all, "fork_af")
        c_mov = fit_rank1(model, adapters, seqs_all, rs_all, idx_all, t_mov, pad_id, shared_vocab, 128, 4, 5e-4, device, args.seed)
        save_adapter(adapters, "adapters/r1_14b_to_4b_fork_2round_moving_s42.pt", args.hf_repo)
        ev = eval_4b_all(model, tok, m500_p, m500_g, m500_l, amc_p, amc_g, aime_p, aime_g, device, args.seed, adapters=adapters, alpha=1.0)
        variants["r1_14b_to_4b_fork_2round_moving_a1.0"] = {"compile": c_mov, "eval": ev}
        print(f"  -> 2round_moving: MATH={ev['math500']['avg_at_k']:.3f}/{ev['math500']['pass_at_k']:.3f} | AMC={ev['amc23']['avg_at_k']:.3f}/{ev['amc23']['pass_at_k']:.3f} | AIME={ev['aime_25_26']['avg_at_k']:.3f}/{ev['aime_25_26']['pass_at_k']:.3f} | H={ev['math500']['sample_mean_entropy']:.4f}", flush=True)
        upload_report(variants, t0, args.hf_repo)

    rep = upload_report(variants, t0, args.hf_repo)
    print("\n=== PHASE5A_4B_OFFLINE_JSON_BEGIN ===")
    print(json.dumps(rep, indent=2))
    print("=== PHASE5A_4B_OFFLINE_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
