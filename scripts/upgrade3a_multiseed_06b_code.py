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
Job U3a — True 3-Seed Robustness for 0.6B Math & 1.7B-Base Code:
Re-seeds calibration prompt sampling, prefix generation, Rank-1 compilation, and evaluation
for seed in {123, 456} (using merged bf16 weights + saving per_problem_correct) and aggregates
with seed=42 into 3-seed mean +/- std:
  1. 7B -> 0.6B Math: r1_7b_to_06b_alltok_direct_opd (alpha=1.0), r1_7b_to_06b_fork_2round_moving (alpha=1.0)
     on MATH-500 (150), Hard L4-5, AMC23 (40), GSM8K (100).
  2. AceCoder-7B -> 1.7B-Base Code: r1_code_alltok_direct_opd (alpha=1.0), r1_code_fork_2round_moving (alpha=1.0)
     on HumanEval+ (164) & MBPP+ (120).

Incremental upload + auto-resume to Fluxx08/res-opd-artifacts/evals/upgrade3a_multiseed_06b_code.json.
"""

import argparse
import concurrent.futures
import gc
import json
import math
import random
import re
import subprocess
import sys
import tempfile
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


# ---------------- Math & Code Helpers ----------------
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
    return ans.split("####")[-1].strip() if "####" in ans else ans.strip()


def normalize_answer(ans: str | None) -> str:
    if not ans:
        return ""
    s = ans.strip().replace("\\left", "").replace("\\right", "")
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
    return f"Solve the following math problem step by step. Put your final answer within \\boxed{{}}.\n\nProblem: {problem}\n\nSolution:"


def format_humaneval_prompt(prompt: str) -> str:
    return f"Complete the following Python function. Return only valid Python code.\n\n```python\n{prompt}"


def format_mbpp_prompt(text: str, first_test: str) -> str:
    return f"Write a Python function to solve the following task. Return only valid Python code.\nYour code must pass: {first_test}\n\nTask: {text}\n\n```python\n"


def extract_code(raw: str, prompt_prefix: str = "", entry_point: str | None = None) -> str:
    text = raw
    if "```" in text:
        m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
        text = m.group(1) if m else text.split("```")[0]
    if entry_point and prompt_prefix:
        if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", text):
            imports = "\n".join(line for line in prompt_prefix.splitlines() if line.startswith(("import ", "from ")))
            return (imports + "\n\n" + text) if imports else text
        return prompt_prefix + text
    return text


def _run_test(script: str) -> bool:
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as f:
            f.write(script)
            f.flush()
            return subprocess.run([sys.executable, f.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3.0).returncode == 0
    except Exception:
        return False


def verify_scripts(scripts: list[str]) -> list[bool]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        return list(ex.map(_run_test, scripts))


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


# ---------------- Rank-1 Adapter & Merged Eval ----------------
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
    tmp = "/tmp/u3a_ad.pt"
    torch.save(state, tmp)
    HfApi().upload_file(path_or_fileobj=tmp, path_in_repo=repo_path, repo_id=hf_repo, repo_type="dataset")


# ---------------- Shared Compilation Pipeline ----------------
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


def fit_rank1(model, adapters, seqs, rs, topk_idx, target_probs, pad_id, shared_vocab, steps, batch_size, lr, device, seed):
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
    n = len(seqs)
    order = list(range(n))
    f_kl, l_kl = None, None
    for step in range(steps):
        if (step * batch_size) % n < batch_size:
            rng.shuffle(order)
        idxs = [order[(step * batch_size + j) % n] for j in range(batch_size)]
        mb_s, mb_r = [seqs[i] for i in idxs], [rs[i] for i in idxs]
        ml = max(len(x) for x in mb_s)
        inp = torch.full((batch_size, ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((batch_size, ml), dtype=torch.long, device=device)
        for bi, x in enumerate(mb_s):
            inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, : len(x)] = 1
        opt.zero_grad(set_to_none=True)
        lg = model(input_ids=inp, attention_mask=msk).logits[:, :-1, :shared_vocab]
        loss_sum = torch.tensor(0.0, device=device)
        for bi, (i, x, r0) in enumerate(zip(idxs, mb_s, mb_r)):
            sl = lg[bi, r0 - 1 : len(x) - 1, :].float()
            stu_lp = F.log_softmax(sl.gather(-1, topk_idx[i].to(device)), dim=-1)
            tp = target_probs[i].to(device).float()
            loss_sum = loss_sum + (tp * (torch.log(tp.clamp(min=1e-8)) - stu_lp)).sum(dim=-1).mean()
        loss = loss_sum / batch_size
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        v = float(loss.item())
        if f_kl is None:
            f_kl = v
        l_kl = v
    model.eval()
    return {"n_seqs": n, "steps": steps, "fit_sec": round(time.time() - ts, 2), "first_kl": round(f_kl, 5), "last_kl": round(l_kl, 5)}


# ---------------- Benchmark Evaluators ----------------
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


@torch.inference_mode()
def eval_code(model, tok, he_items, mbpp_items, k, batch_size, device):
    tok.padding_side = "left"
    def run_set(prompts, mk_fn):
        fp = [p for p in prompts for _ in range(k)]
        fout = []
        for st in range(0, len(fp), batch_size):
            enc = tok(fp[st : st + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
            out = model.generate(**enc, max_new_tokens=512, do_sample=True, temperature=0.7, top_p=0.95, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            fout.extend(tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True))
        passed = verify_scripts([mk_fn(i // k, t) for i, t in enumerate(fout)])
        counts = [int(sum(passed[i * k : (i + 1) * k])) for i in range(len(prompts))]
        return {
            "n_problems": len(prompts), "n_samples": k,
            "avg_at_k": round(float(np.mean([c / k for c in counts])), 4),
            "pass_at_k": round(float(np.mean([pass_at_k_unbiased(k, c, k) for c in counts])), 4),
            "per_problem_correct": counts,
        }
    r_he = run_set([format_humaneval_prompt(r["prompt"]) for r in he_items], lambda idx, txt: f"{extract_code(txt, he_items[idx]['prompt'], he_items[idx]['entry_point'])}\n\n{he_items[idx]['test']}\n\ncheck({he_items[idx]['entry_point']})\n")
    r_mb = run_set([format_mbpp_prompt(r["prompt"], r["test_list"][0]) for r in mbpp_items], lambda idx, txt: "\n".join(mbpp_items[idx].get("test_imports") or []) + "\n" + extract_code(txt) + "\n\n" + mbpp_items[idx]["test"] + "\n")
    return {"humaneval_plus": r_he, "mbpp_plus": r_mb}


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
    args = parser.parse_args()

    device = "cuda"
    t0 = time.time()
    shared_vocab = 151665

    # Load seed=42 reference scalars from HF Hub for 3-seed aggregation
    s42_06b = json.load(open(hf_hub_download(args.hf_repo, "evals/job3b_06b_offline_suite.json", repo_type="dataset")))["variants"]
    s42_code = json.load(open(hf_hub_download(args.hf_repo, "evals/phase6_code_offline_suite.json", repo_type="dataset")))["variants"]

    report = {
        "eval_name": "upgrade3a_multiseed_06b_code",
        "math_06b": {
            "r1_7b_to_06b_alltok_direct_opd_a1.0": {"s42": s42_06b["r1_7b_to_06b_alltok_direct_opd_a1.0"]["eval"]},
            "r1_7b_to_06b_fork_2round_moving_a1.0": {"s42": s42_06b["r1_7b_to_06b_fork_2round_moving_a1.0"]["eval"]},
        },
        "code_17b": {
            "r1_code_alltok_direct_opd_a1.0": {"s42": s42_code["r1_code_alltok_direct_opd_a1.0"]["eval"]},
            "r1_code_fork_2round_moving_a1.0": {"s42": s42_code["r1_code_fork_2round_moving_a1.0"]["eval"]},
        },
        "summary_3seed": {},
    }
    try:
        prev = json.load(open(hf_hub_download(args.hf_repo, "evals/upgrade3a_multiseed_06b_code.json", repo_type="dataset")))
        for dom in ["math_06b", "code_17b"]:
            for k in report[dom]:
                report[dom][k].update(prev.get(dom, {}).get(k, {}))
        print("[Resume] Loaded partial U3a progress.", flush=True)
    except Exception:
        pass

    def recompute_summary_and_upload():
        m_paths = [
            ("math500_avg8", ["math500", "avg_at_k"]),
            ("math500_pass8", ["math500", "pass_at_k"]),
            ("hard_L4_5_avg8", ["math500", "hard_L4_5_avg_at_k"]),
            ("hard_L4_5_pass8", ["math500", "hard_L4_5_pass_at_k"]),
            ("amc23_avg16", ["amc23", "avg_at_k"]),
            ("amc23_pass16", ["amc23", "pass_at_k"]),
            ("gsm8k_avg4", ["gsm8k", "avg_at_k"]),
        ]
        c_paths = [
            ("humaneval_plus_avg8", ["humaneval_plus", "avg_at_k"]),
            ("humaneval_plus_pass8", ["humaneval_plus", "pass_at_k"]),
            ("mbpp_plus_avg8", ["mbpp_plus", "avg_at_k"]),
            ("mbpp_plus_pass8", ["mbpp_plus", "pass_at_k"]),
        ]
        report["summary_3seed"] = {
            "math_06b": {k: summarize_3seed(v, m_paths) for k, v in report["math_06b"].items()},
            "code_17b": {k: summarize_3seed(v, c_paths) for k, v in report["code_17b"].items()},
        }
        report["total_wall_sec"] = round(time.time() - t0, 1)
        report["estimated_a100_cost_usd"] = round((report["total_wall_sec"] / 3600.0) * 2.50, 3)
        p = "/tmp/upgrade3a_multiseed_06b_code.json"
        with open(p, "w") as f:
            json.dump(report, f, indent=2)
        HfApi().upload_file(path_or_fileobj=p, path_in_repo="evals/upgrade3a_multiseed_06b_code.json", repo_id=args.hf_repo, repo_type="dataset")

    # ---------------- PART 1: 7B -> 0.6B Math ----------------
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

    gsm = list(load_dataset("openai/gsm8k", "main", split="test"))[:100]
    gsm_p = [format_math_prompt(r["question"]) for r in gsm]
    gsm_g = [extract_gsm8k_gold(r["answer"]) for r in gsm]

    test_probs = {re.sub(r"\s+", " ", r["problem"].strip()) for r in m500}
    train_ds = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")
    math_pool = []
    for row in train_ds:
        if re.sub(r"\s+", " ", row["problem"].strip()) in test_probs:
            continue
        m_lv = re.search(r"(\d+)", str(row.get("level", "Level 3")))
        if (int(m_lv.group(1)) if m_lv else 3) >= 2:
            math_pool.append(format_math_prompt(row["problem"]))

    need_06b = [sd for sd in args.seeds if f"s{sd}" not in report["math_06b"]["r1_7b_to_06b_fork_2round_moving_a1.0"] or f"s{sd}" not in report["math_06b"]["r1_7b_to_06b_alltok_direct_opd_a1.0"]]
    if need_06b:
        tok06 = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", trust_remote_code=True)
        if tok06.pad_token_id is None:
            tok06.pad_token_id = tok06.eos_token_id
        mod06 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device).eval()
        ad06, base06 = attach_rank1(mod06)
        restore_base(ad06, base06, device)

        for sd in need_06b:
            skey = f"s{sd}"
            print(f"\n[0.6B Math Seed {sd}] Sampling 512 calibration prompts & compiling...", flush=True)
            rng_s = random.Random(sd)
            pool_s = list(math_pool)
            rng_s.shuffle(pool_s)
            p_r1, p_r2 = pool_s[:256], pool_s[256:512]

            restore_base(ad06, base06, device)
            torch.manual_seed(sd); np.random.seed(sd)
            seqs1, rs1 = generate_prefixes(mod06, tok06, p_r1, 512, 128, device)
            idx1, lp_m2_1, ent1 = cache_topk(mod06, seqs1, rs1, tok06.pad_token_id, shared_vocab, 32, 16, device)
            mod06.to("cpu"); torch.cuda.empty_cache()
            lp_m1b_1 = gather_teacher("Qwen/Qwen2.5-7B", seqs1, rs1, idx1, tok06.pad_token_id, shared_vocab, 8, device)
            lp_m1r_1 = gather_teacher("hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo", seqs1, rs1, idx1, tok06.pad_token_id, shared_vocab, 8, device)
            mod06.to(device)

            # AllTok
            if skey not in report["math_06b"]["r1_7b_to_06b_alltok_direct_opd_a1.0"]:
                t_all = build_targets(lp_m2_1, lp_m1b_1, lp_m1r_1, ent1, "alltok_direct_opd")
                c_all = fit_rank1(mod06, ad06, seqs1, rs1, idx1, t_all, tok06.pad_token_id, shared_vocab, 96, 16, 1e-3, device, sd)
                st_all = extract_state(ad06)
                save_adapter(st_all, f"adapters/r1_7b_to_06b_alltok_direct_opd_s{sd}.pt", args.hf_repo)
                merge_adapter(ad06, base06, st_all, 1.0, device)
                torch.manual_seed(sd); np.random.seed(sd)
                rm = eval_math(mod06, tok06, m500_p, m500_g, m500_l, 8, 768, 256, device, measure_ent=True)
                ra = eval_math(mod06, tok06, amc_p, amc_g, None, 16, 768, 256, device)
                rg = eval_math(mod06, tok06, gsm_p, gsm_g, None, 4, 512, 256, device)
                restore_base(ad06, base06, device)
                report["math_06b"]["r1_7b_to_06b_alltok_direct_opd_a1.0"][skey] = {"compile": c_all, "math500": rm, "amc23": ra, "gsm8k": rg}
                print(f"  -> 0.6B AllTok {skey}: M500={rm['avg_at_k']} GSM={rg['avg_at_k']}", flush=True)
                recompute_summary_and_upload()

            # Fork 1R -> Fork 2R Moving
            if skey not in report["math_06b"]["r1_7b_to_06b_fork_2round_moving_a1.0"]:
                restore_base(ad06, base06, device)
                t_fk1 = build_targets(lp_m2_1, lp_m1b_1, lp_m1r_1, ent1, "fork_af")
                fit_rank1(mod06, ad06, seqs1, rs1, idx1, t_fk1, tok06.pad_token_id, shared_vocab, 96, 16, 1e-3, device, sd)
                st_fk1 = extract_state(ad06)
                merge_adapter(ad06, base06, st_fk1, 1.0, device)
                torch.manual_seed(sd + 1000); np.random.seed(sd + 1000)
                seqs2, rs2 = generate_prefixes(mod06, tok06, p_r2, 512, 128, device)
                s_all, r_all = seqs1 + seqs2, rs1 + rs2
                idx_all, lp_pi1_all, ent_pi1_all = cache_topk(mod06, s_all, r_all, tok06.pad_token_id, shared_vocab, 32, 16, device)
                restore_base(ad06, base06, device)
                mod06.to("cpu"); torch.cuda.empty_cache()
                lp_m1b_all = gather_teacher("Qwen/Qwen2.5-7B", s_all, r_all, idx_all, tok06.pad_token_id, shared_vocab, 8, device)
                lp_m1r_all = gather_teacher("hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo", s_all, r_all, idx_all, tok06.pad_token_id, shared_vocab, 8, device)
                mod06.to(device)

                t_mov = build_targets(lp_pi1_all, lp_m1b_all, lp_m1r_all, ent_pi1_all, "fork_af")
                c_mov = fit_rank1(mod06, ad06, s_all, r_all, idx_all, t_mov, tok06.pad_token_id, shared_vocab, 128, 16, 1e-3, device, sd)
                st_mov = extract_state(ad06)
                save_adapter(st_mov, f"adapters/r1_7b_to_06b_fork_2round_moving_s{sd}.pt", args.hf_repo)
                merge_adapter(ad06, base06, st_mov, 1.0, device)
                torch.manual_seed(sd); np.random.seed(sd)
                rm = eval_math(mod06, tok06, m500_p, m500_g, m500_l, 8, 768, 256, device, measure_ent=True)
                ra = eval_math(mod06, tok06, amc_p, amc_g, None, 16, 768, 256, device)
                rg = eval_math(mod06, tok06, gsm_p, gsm_g, None, 4, 512, 256, device)
                restore_base(ad06, base06, device)
                report["math_06b"]["r1_7b_to_06b_fork_2round_moving_a1.0"][skey] = {"compile": c_mov, "math500": rm, "amc23": ra, "gsm8k": rg}
                print(f"  -> 0.6B Fork 2R {skey}: M500={rm['avg_at_k']} GSM={rg['avg_at_k']}", flush=True)
                recompute_summary_and_upload()

        del mod06, ad06, base06; gc.collect(); torch.cuda.empty_cache()

    # ---------------- PART 2: AceCoder-7B -> 1.7B-Base Code ----------------
    he_items = list(load_dataset("evalplus/humanevalplus", split="test"))
    mbpp_plus = list(load_dataset("evalplus/mbppplus", split="test"))
    mbpp_plus_ids = {int(r["task_id"]) for r in mbpp_plus}
    rng_eval_fixed = random.Random(42)
    mbpp_items = list(mbpp_plus)
    rng_eval_fixed.shuffle(mbpp_items)
    mbpp_items = mbpp_items[:120]

    code_pool = []
    for sp in ["train", "validation", "test", "prompt"]:
        try:
            ds = load_dataset("google-research-datasets/mbpp", "full", split=sp)
        except Exception:
            continue
        for r in ds:
            if int(r["task_id"]) not in mbpp_plus_ids and (r.get("test_list") or []):
                code_pool.append(format_mbpp_prompt(r["text"], r["test_list"][0]))

    need_code = [sd for sd in args.seeds if f"s{sd}" not in report["code_17b"]["r1_code_alltok_direct_opd_a1.0"] or f"s{sd}" not in report["code_17b"]["r1_code_fork_2round_moving_a1.0"]]
    if need_code:
        tok17 = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base", trust_remote_code=True)
        if tok17.pad_token_id is None:
            tok17.pad_token_id = tok17.eos_token_id
        mod17 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B-Base", torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device).eval()
        ad17, base17 = attach_rank1(mod17)
        restore_base(ad17, base17, device)

        for sd in need_code:
            skey = f"s{sd}"
            print(f"\n[1.7B Code Seed {sd}] Sampling calibration prompts & compiling...", flush=True)
            rng_s = random.Random(sd)
            cpool = list(code_pool)
            rng_s.shuffle(cpool)
            c_r1 = cpool[:256]
            c_r2 = cpool[256:512] if len(cpool) >= 512 else (cpool + cpool)[256:512]

            restore_base(ad17, base17, device)
            torch.manual_seed(sd); np.random.seed(sd)
            seqs1, rs1 = generate_prefixes(mod17, tok17, c_r1, 384, 64, device)
            idx1, lp_m2_1, ent1 = cache_topk(mod17, seqs1, rs1, tok17.pad_token_id, shared_vocab, 32, 8, device)
            mod17.to("cpu"); torch.cuda.empty_cache()
            lp_m1b_1 = gather_teacher("Qwen/Qwen2.5-Coder-7B-Instruct", seqs1, rs1, idx1, tok17.pad_token_id, shared_vocab, 8, device)
            lp_m1r_1 = gather_teacher("TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule", seqs1, rs1, idx1, tok17.pad_token_id, shared_vocab, 8, device)
            mod17.to(device)

            if skey not in report["code_17b"]["r1_code_alltok_direct_opd_a1.0"]:
                t_all = build_targets(lp_m2_1, lp_m1b_1, lp_m1r_1, ent1, "alltok_direct_opd")
                c_all = fit_rank1(mod17, ad17, seqs1, rs1, idx1, t_all, tok17.pad_token_id, shared_vocab, 96, 8, 5e-4, device, sd)
                st_all = extract_state(ad17)
                save_adapter(st_all, f"adapters/r1_code_alltok_direct_opd_s{sd}.pt", args.hf_repo)
                merge_adapter(ad17, base17, st_all, 1.0, device)
                torch.manual_seed(sd); np.random.seed(sd)
                ev = eval_code(mod17, tok17, he_items, mbpp_items, 8, 224, device)
                restore_base(ad17, base17, device)
                report["code_17b"]["r1_code_alltok_direct_opd_a1.0"][skey] = {"compile": c_all, **ev}
                print(f"  -> Code AllTok {skey}: HE+={ev['humaneval_plus']['avg_at_k']} MBPP+={ev['mbpp_plus']['avg_at_k']}", flush=True)
                recompute_summary_and_upload()

            if skey not in report["code_17b"]["r1_code_fork_2round_moving_a1.0"]:
                restore_base(ad17, base17, device)
                t_fk1 = build_targets(lp_m2_1, lp_m1b_1, lp_m1r_1, ent1, "fork_af")
                fit_rank1(mod17, ad17, seqs1, rs1, idx1, t_fk1, tok17.pad_token_id, shared_vocab, 96, 8, 5e-4, device, sd)
                st_fk1 = extract_state(ad17)
                merge_adapter(ad17, base17, st_fk1, 1.0, device)
                torch.manual_seed(sd + 1000); np.random.seed(sd + 1000)
                seqs2, rs2 = generate_prefixes(mod17, tok17, c_r2, 384, 64, device)
                s_all, r_all = seqs1 + seqs2, rs1 + rs2
                idx_all, lp_pi1_all, ent_pi1_all = cache_topk(mod17, s_all, r_all, tok17.pad_token_id, shared_vocab, 32, 8, device)
                restore_base(ad17, base17, device)
                mod17.to("cpu"); torch.cuda.empty_cache()
                lp_m1b_all = gather_teacher("Qwen/Qwen2.5-Coder-7B-Instruct", s_all, r_all, idx_all, tok17.pad_token_id, shared_vocab, 8, device)
                lp_m1r_all = gather_teacher("TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule", s_all, r_all, idx_all, tok17.pad_token_id, shared_vocab, 8, device)
                mod17.to(device)

                t_mov = build_targets(lp_pi1_all, lp_m1b_all, lp_m1r_all, ent_pi1_all, "fork_af")
                c_mov = fit_rank1(mod17, ad17, s_all, r_all, idx_all, t_mov, tok17.pad_token_id, shared_vocab, 128, 8, 5e-4, device, sd)
                st_mov = extract_state(ad17)
                save_adapter(st_mov, f"adapters/r1_code_fork_2round_moving_s{sd}.pt", args.hf_repo)
                merge_adapter(ad17, base17, st_mov, 1.0, device)
                torch.manual_seed(sd); np.random.seed(sd)
                ev = eval_code(mod17, tok17, he_items, mbpp_items, 8, 224, device)
                restore_base(ad17, base17, device)
                report["code_17b"]["r1_code_fork_2round_moving_a1.0"][skey] = {"compile": c_mov, **ev}
                print(f"  -> Code Fork 2R {skey}: HE+={ev['humaneval_plus']['avg_at_k']} MBPP+={ev['mbpp_plus']['avg_at_k']}", flush=True)
                recompute_summary_and_upload()

    recompute_summary_and_upload()
    print("=== UPGRADE3A_DONE ===", flush=True)


if __name__ == "__main__":
    main()
