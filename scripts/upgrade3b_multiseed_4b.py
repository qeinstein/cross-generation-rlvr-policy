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
Job U3b — True 3-Seed Robustness for 14B -> Qwen3-4B-Base Math:
Re-seeds 256-prefix sampling, Rank-1 compilation, and evaluation for seed in {123, 456}
(merged bf16 weights, one 14B model at a time in VRAM, saving per_problem_correct)
and aggregates with seed=42 into 3-seed mean +/- std:
  - r1_14b_to_4b_alltok_direct_opd (alpha=1.0)
  - r1_14b_to_4b_fork_compiler (alpha=1.0)
  - r1_14b_to_4b_fork_2round_moving (alpha=1.0)
on MATH-500 (150 stratified), Hard L4-5, and AMC23 (40, k=16).

Incremental upload + auto-resume to Fluxx08/res-opd-artifacts/evals/upgrade3b_multiseed_4b.json.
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
    s = ans.strip().replace("\\left", "").replace("\\right", "")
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
        return out + (F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale).to(out.dtype)


def attach_rank1(model: nn.Module):
    adapters, base_cpu = {}, {}
    for name, module in list(model.named_modules()):
        for cname, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and cname in TARGET_SUFFIXES:
                fn = f"{name}.{cname}" if name else cname
                base_cpu[fn] = child.weight.detach().cpu().clone()
                w = Rank1Linear(child)
                setattr(module, cname, w)
                adapters[fn] = w
    return adapters, base_cpu


@torch.no_grad()
def merge_adapter(adapters, base_cpu, ad_state, alpha: float, device: str):
    for name, mod in adapters.items():
        w = base_cpu[name].to(device=device, dtype=torch.float32)
        if ad_state is not None and alpha != 0.0:
            w.add_(ad_state[name]["lora_B"].to(device, torch.float32) @ ad_state[name]["lora_A"].to(device, torch.float32), alpha=alpha)
        mod.base.weight.data.copy_(w.to(mod.base.weight.dtype))
        mod.scale = 0.0


@torch.no_grad()
def restore_base(adapters, base_cpu, device: str):
    for name, mod in adapters.items():
        mod.base.weight.data.copy_(base_cpu[name].to(device=device, dtype=mod.base.weight.dtype))
        mod.scale = 0.0


def extract_state(adapters):
    return {k: {"lora_A": m.lora_A.detach().cpu().clone(), "lora_B": m.lora_B.detach().cpu().clone()} for k, m in adapters.items()}


def save_adapter(state, repo_path, hf_repo):
    tmp = "/tmp/u3b_ad.pt"
    torch.save(state, tmp)
    HfApi().upload_file(path_or_fileobj=tmp, path_in_repo=repo_path, repo_id=hf_repo, repo_type="dataset")


@torch.inference_mode()
def generate_prefixes(model, tok, prompts, max_new, batch_size, device):
    tok.padding_side = "left"
    seqs, rs = [], []
    for st in range(0, len(prompts), batch_size):
        enc = tok(prompts[st : st + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.95, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        for bi in range(out.shape[0]):
            p_ids = enc["input_ids"][bi][enc["attention_mask"][bi] == 1].tolist()
            g_ids = out[bi, in_len:].tolist()
            if tok.eos_token_id in g_ids:
                g_ids = g_ids[: g_ids.index(tok.eos_token_id) + 1]
            g_ids = [t for t in g_ids if t < 151665]
            if len(g_ids) > 2:
                seqs.append(p_ids + g_ids)
                rs.append(len(p_ids))
    return seqs, rs


@torch.inference_mode()
def cache_topk(model, seqs, rs, pad_id, shared_vocab, topk, batch_size, device):
    idx_l, lp_l, ent_l = [], [], []
    for st in range(0, len(seqs), batch_size):
        mb_s, mb_r = seqs[st : st + batch_size], rs[st : st + batch_size]
        ml = max(len(x) for x in mb_s)
        inp = torch.full((len(mb_s), ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(mb_s), ml), dtype=torch.long, device=device)
        for bi, x in enumerate(mb_s):
            inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, : len(x)] = 1
        lg = model(input_ids=inp, attention_mask=msk).logits[:, :-1, :shared_vocab]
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
def gather_teacher(model_id, seqs, rs, topk_idx, pad_id, shared_vocab, batch_size, device):
    mod = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device).eval()
    out_lp = []
    for st in range(0, len(seqs), batch_size):
        mb_s, mb_r = seqs[st : st + batch_size], rs[st : st + batch_size]
        ml = max(len(x) for x in mb_s)
        inp = torch.full((len(mb_s), ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(mb_s), ml), dtype=torch.long, device=device)
        for bi, x in enumerate(mb_s):
            inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, : len(x)] = 1
        lg = mod(input_ids=inp, attention_mask=msk).logits[:, :-1, :shared_vocab]
        for bi, (x, r0) in enumerate(zip(mb_s, mb_r)):
            lp = F.log_softmax(lg[bi, r0 - 1 : len(x) - 1, :].float(), dim=-1)
            out_lp.append(lp.gather(-1, topk_idx[st + bi].to(device)).to(torch.float16).cpu())
        del lg
    del mod; gc.collect(); torch.cuda.empty_cache()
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


def fit_rank1(model, adapters, seqs, rs, topk_idx, target_probs, pad_id, shared_vocab, steps, batch_size, lr, device, seed, micro_bs: int = 2):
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
            lg = model(input_ids=inp, attention_mask=msk).logits[:, :-1, :shared_vocab]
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


@torch.inference_mode()
def eval_math(model, tok, prompts, golds, levels, n_samples, max_new, batch_size, device, measure_ent=False):
    tok.padding_side = "left"
    flat_p = [p for p in prompts for _ in range(n_samples)]
    flat_out = []
    ent_s, ent_t = 0.0, 0
    for st in range(0, len(flat_p), batch_size):
        enc = tok(flat_p[st : st + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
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
        "per_problem_correct": counts,
    }
    if levels is not None:
        hi = [i for i, l in enumerate(levels) if l >= 4]
        res["hard_L4_5_avg_at_k"] = round(float(np.mean([counts[i] / n_samples for i in hi])), 4)
        res["hard_L4_5_pass_at_k"] = round(float(np.mean([pass_at_k_unbiased(n_samples, counts[i], n_samples) for i in hi])), 4)
    if ent_t > 0:
        res["sample_mean_entropy"] = round(ent_s / ent_t, 4)
    return res


def summarize_3seed(seed_dict: dict, metric_paths: list[tuple[str, list[str]]]) -> dict:
    out = {}
    for name, path in metric_paths:
        vals = []
        for s_key in sorted(seed_dict.keys()):
            cur = seed_dict[s_key]
            for pk in path:
                cur = cur[pk]
            vals.append(float(cur))
        out[name] = {
            "seeds": {sk: round(vals[i], 4) for i, sk in enumerate(sorted(seed_dict.keys()))},
            "mean": round(float(np.mean(vals)), 4),
            "std_ddof1": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--seeds", type=int, nargs="+", default=[123, 456])
    parser.add_argument("--eval-batch-size", type=int, default=192)
    args = parser.parse_args()

    device = "cuda"
    t0 = time.time()
    shared_vocab = 151665
    m1_base_id = "Qwen/Qwen2.5-14B"
    m1_rl_id = "hkust-nlp/Qwen-2.5-14B-SimpleRL-Zoo"
    m2_base_id = "Qwen/Qwen3-4B-Base"

    s42_4b = json.load(open(hf_hub_download(args.hf_repo, "evals/phase5a_4b_offline_suite.json", repo_type="dataset")))["variants"]
    report = {
        "eval_name": "upgrade3b_multiseed_4b",
        "math_4b": {
            "r1_14b_to_4b_alltok_direct_opd_a1.0": {"s42": s42_4b["r1_14b_to_4b_alltok_direct_opd_a1.0"]["eval"]},
            "r1_14b_to_4b_fork_compiler_a1.0": {"s42": s42_4b["r1_14b_to_4b_fork_compiler_a1.0"]["eval"]},
            "r1_14b_to_4b_fork_2round_moving_a1.0": {"s42": s42_4b["r1_14b_to_4b_fork_2round_moving_a1.0"]["eval"]},
        },
        "summary_3seed": {},
    }
    try:
        prev = json.load(open(hf_hub_download(args.hf_repo, "evals/upgrade3b_multiseed_4b.json", repo_type="dataset")))
        for k in report["math_4b"]:
            report["math_4b"][k].update(prev.get("math_4b", {}).get(k, {}))
        print("[Resume] Loaded partial U3b progress.", flush=True)
    except Exception:
        pass

    def recompute_and_upload():
        m_paths = [
            ("math500_avg8", ["math500", "avg_at_k"]),
            ("math500_pass8", ["math500", "pass_at_k"]),
            ("hard_L4_5_avg8", ["math500", "hard_L4_5_avg_at_k"]),
            ("hard_L4_5_pass8", ["math500", "hard_L4_5_pass_at_k"]),
            ("amc23_avg16", ["amc23", "avg_at_k"]),
            ("amc23_pass16", ["amc23", "pass_at_k"]),
        ]
        report["summary_3seed"] = {k: summarize_3seed(v, m_paths) for k, v in report["math_4b"].items()}
        report["total_wall_sec"] = round(time.time() - t0, 1)
        report["estimated_a100_cost_usd"] = round((report["total_wall_sec"] / 3600.0) * 2.50, 3)
        p = "/tmp/upgrade3b_multiseed_4b.json"
        with open(p, "w") as f:
            json.dump(report, f, indent=2)
        HfApi().upload_file(path_or_fileobj=p, path_in_repo="evals/upgrade3b_multiseed_4b.json", repo_id=args.hf_repo, repo_type="dataset")

    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_lvl = defaultdict(list)
    for r in m500:
        by_lvl[int(r["level"])].append(r)
    m500_sel = [r for l in sorted(by_lvl) for r in by_lvl[l][:30]]
    m500_p = [format_math_prompt(r["problem"]) for r in m500_sel]
    m500_g = [r["answer"] for r in m500_sel]
    m500_l = [int(r["level"]) for r in m500_sel]

    amc = list(load_dataset("math-ai/amc23", split="test"))
    amc_p = [format_math_prompt(r["question"]) for r in amc]
    amc_g = [str(r["answer"]) for r in amc]

    test_probs = {re.sub(r"\s+", " ", r["problem"].strip()) for r in m500}
    train_ds = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")
    math_pool = []
    for row in train_ds:
        if re.sub(r"\s+", " ", row["problem"].strip()) in test_probs:
            continue
        m_lv = re.search(r"(\d+)", str(row.get("level", "Level 3")))
        if (int(m_lv.group(1)) if m_lv else 3) >= 2:
            math_pool.append(format_math_prompt(row["problem"]))

    tok = AutoTokenizer.from_pretrained(m2_base_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    mod4b = AutoModelForCausalLM.from_pretrained(m2_base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device).eval()
    ad4b, base4b = attach_rank1(mod4b)
    restore_base(ad4b, base4b, device)

    for sd in args.seeds:
        skey = f"s{sd}"
        if all(skey in report["math_4b"][k] for k in report["math_4b"]):
            print(f"[Skip] Seed {sd} already completed.", flush=True)
            continue

        print(f"\n[4B Math Seed {sd}] Sampling 512 calibration prompts & caching 14B teachers one-by-one...", flush=True)
        rng_s = random.Random(sd)
        pool_s = list(math_pool)
        rng_s.shuffle(pool_s)
        p_r1, p_r2 = pool_s[:256], pool_s[256:512]

        restore_base(ad4b, base4b, device)
        torch.manual_seed(sd); np.random.seed(sd)
        seqs1, rs1 = generate_prefixes(mod4b, tok, p_r1, 512, 96, device)
        idx1, lp_m2_1, ent1 = cache_topk(mod4b, seqs1, rs1, tok.pad_token_id, shared_vocab, 32, 8, device)
        mod4b.to("cpu"); torch.cuda.empty_cache()
        lp_m1b_1 = gather_teacher(m1_base_id, seqs1, rs1, idx1, tok.pad_token_id, shared_vocab, 4, device)
        lp_m1r_1 = gather_teacher(m1_rl_id, seqs1, rs1, idx1, tok.pad_token_id, shared_vocab, 4, device)
        mod4b.to(device)

        def run_eval_4b(state_dict):
            merge_adapter(ad4b, base4b, state_dict, 1.0, device)
            torch.manual_seed(sd); np.random.seed(sd)
            rm = eval_math(mod4b, tok, m500_p, m500_g, m500_l, 8, 768, args.eval_batch_size, device, measure_ent=True)
            ra = eval_math(mod4b, tok, amc_p, amc_g, None, 16, 768, args.eval_batch_size, device)
            restore_base(ad4b, base4b, device)
            return rm, ra

        # 1. AllTok
        if skey not in report["math_4b"]["r1_14b_to_4b_alltok_direct_opd_a1.0"]:
            t_all = build_targets(lp_m2_1, lp_m1b_1, lp_m1r_1, ent1, "alltok_direct_opd")
            c_all = fit_rank1(mod4b, ad4b, seqs1, rs1, idx1, t_all, tok.pad_token_id, shared_vocab, 96, 8, 5e-4, device, sd)
            st_all = extract_state(ad4b)
            save_adapter(st_all, f"adapters/r1_14b_to_4b_alltok_direct_opd_s{sd}.pt", args.hf_repo)
            rm, ra = run_eval_4b(st_all)
            report["math_4b"]["r1_14b_to_4b_alltok_direct_opd_a1.0"][skey] = {"compile": c_all, "math500": rm, "amc23": ra}
            print(f"  -> 4B AllTok {skey}: M500={rm['avg_at_k']} Hard={rm['hard_L4_5_avg_at_k']} AMC={ra['avg_at_k']}", flush=True)
            recompute_and_upload()

        # 2. Fork 1R (alpha=1.0)
        restore_base(ad4b, base4b, device)
        t_fk1 = build_targets(lp_m2_1, lp_m1b_1, lp_m1r_1, ent1, "fork_af")
        c_fk1 = fit_rank1(mod4b, ad4b, seqs1, rs1, idx1, t_fk1, tok.pad_token_id, shared_vocab, 96, 8, 5e-4, device, sd)
        st_fk1 = extract_state(ad4b)
        save_adapter(st_fk1, f"adapters/r1_14b_to_4b_fork_compiler_s{sd}.pt", args.hf_repo)
        if skey not in report["math_4b"]["r1_14b_to_4b_fork_compiler_a1.0"]:
            rm, ra = run_eval_4b(st_fk1)
            report["math_4b"]["r1_14b_to_4b_fork_compiler_a1.0"][skey] = {"compile": c_fk1, "math500": rm, "amc23": ra}
            print(f"  -> 4B Fork 1R {skey}: M500={rm['avg_at_k']} Hard={rm['hard_L4_5_avg_at_k']} AMC={ra['avg_at_k']}/{ra['pass_at_k']}", flush=True)
            recompute_and_upload()

        # 3. Fork 2R Moving (alpha=1.0)
        if skey not in report["math_4b"]["r1_14b_to_4b_fork_2round_moving_a1.0"]:
            merge_adapter(ad4b, base4b, st_fk1, 1.0, device)
            torch.manual_seed(sd + 1000); np.random.seed(sd + 1000)
            seqs2, rs2 = generate_prefixes(mod4b, tok, p_r2, 512, 96, device)
            s_all, r_all = seqs1 + seqs2, rs1 + rs2
            idx_all, lp_pi1_all, ent_pi1_all = cache_topk(mod4b, s_all, r_all, tok.pad_token_id, shared_vocab, 32, 8, device)
            restore_base(ad4b, base4b, device)
            mod4b.to("cpu"); torch.cuda.empty_cache()
            lp_m1b_all = gather_teacher(m1_base_id, s_all, r_all, idx_all, tok.pad_token_id, shared_vocab, 4, device)
            lp_m1r_all = gather_teacher(m1_rl_id, s_all, r_all, idx_all, tok.pad_token_id, shared_vocab, 4, device)
            mod4b.to(device)

            t_mov = build_targets(lp_pi1_all, lp_m1b_all, lp_m1r_all, ent_pi1_all, "fork_af")
            c_mov = fit_rank1(mod4b, ad4b, s_all, r_all, idx_all, t_mov, tok.pad_token_id, shared_vocab, 128, 8, 5e-4, device, sd)
            st_mov = extract_state(ad4b)
            save_adapter(st_mov, f"adapters/r1_14b_to_4b_fork_2round_moving_s{sd}.pt", args.hf_repo)
            rm, ra = run_eval_4b(st_mov)
            report["math_4b"]["r1_14b_to_4b_fork_2round_moving_a1.0"][skey] = {"compile": c_mov, "math500": rm, "amc23": ra}
            print(f"  -> 4B Fork 2R {skey}: M500={rm['avg_at_k']} Hard={rm['hard_L4_5_avg_at_k']} AMC={ra['avg_at_k']}", flush=True)
            recompute_and_upload()

    recompute_and_upload()
    print("=== UPGRADE3B_DONE ===", flush=True)


if __name__ == "__main__":
    main()
