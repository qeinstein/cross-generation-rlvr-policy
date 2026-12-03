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
Job 6B — Phase 6 Offline Rank-1 Code Compiler Suite (AceCoder-7B-Rule -> Qwen3-1.7B-Base):
Uses 256 static unlabeled coding prefixes from Qwen3-1.7B-Base (zero unit tests during compilation),
caching top-32 logits from Qwen/Qwen2.5-Coder-7B-Instruct and TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule
one 7B model at a time:
  1. r1_code_alltok_direct_opd (alpha=1.0)
  2. r1_code_fork_compiler (alpha=1.0 and alpha=1.5)
  3. r1_code_fork_2round_fixed (alpha=1.0, 512 seqs, M2_base anchor)
  4. r1_code_fork_2round_moving (alpha=1.0, 512 seqs, pi_1 anchor)
Evaluates all 5 variants on HumanEval+ (164) & MBPP+ (120) + fixed masked entropy.
Saves adapters to Fluxx08/res-opd-artifacts/adapters/r1_code_*_s42.pt and results incrementally
with resume to evals/phase6_code_offline_suite.json.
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def format_humaneval_prompt(prompt: str) -> str:
    return f"Complete the following Python function. Return only valid Python code.\n\n```python\n{prompt}"


def format_mbpp_prompt(text: str, first_test: str) -> str:
    return (
        "Write a Python function to solve the following task. Return only valid Python code.\n"
        f"Your code must pass: {first_test}\n\n"
        f"Task: {text}\n\n```python\n"
    )


def extract_code(raw: str, prompt_prefix: str = "", entry_point: str | None = None) -> str:
    text = raw
    if "```" in text:
        m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
        if m:
            text = m.group(1)
        else:
            text = text.split("```")[0]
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
            res = subprocess.run([sys.executable, f.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3.0)
            return res.returncode == 0
    except Exception:
        return False


def verify_scripts(scripts: list[str]) -> list[bool]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        return list(ex.map(_run_test, scripts))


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
    tmp = "/tmp/adapter_save.pt"
    torch.save(state, tmp)
    HfApi().upload_file(path_or_fileobj=tmp, path_in_repo=repo_path, repo_id=hf_repo, repo_type="dataset")


def load_code_datasets(seed: int = 42):
    he = list(load_dataset("evalplus/humanevalplus", split="test"))
    mbpp_plus = list(load_dataset("evalplus/mbppplus", split="test"))
    mbpp_plus_ids = {int(r["task_id"]) for r in mbpp_plus}
    rng = random.Random(seed)
    mbpp_eval = list(mbpp_plus)
    rng.shuffle(mbpp_eval)
    mbpp_eval = mbpp_eval[:120]

    unlabeled_prompts = []
    for sp in ["train", "validation", "test", "prompt"]:
        try:
            ds = load_dataset("google-research-datasets/mbpp", "full", split=sp)
        except Exception:
            continue
        for r in ds:
            if int(r["task_id"]) in mbpp_plus_ids:
                continue
            tlist = r.get("test_list") or []
            if tlist:
                unlabeled_prompts.append(format_mbpp_prompt(r["text"], tlist[0]))
    rng.shuffle(unlabeled_prompts)
    return unlabeled_prompts[:256], he, mbpp_eval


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
def cache_topk_from_model(model_or_id, seqs, r_starts, pad_id, shared_vocab, topk, batch_size, device, get_ent=False):
    own_model = isinstance(model_or_id, str)
    if own_model:
        model = AutoModelForCausalLM.from_pretrained(
            model_or_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to(device)
        model.eval()
    else:
        model = model_or_id

    cached_idx, cached_lp, cached_ent = [], [], []
    for st in range(0, len(seqs), batch_size):
        mb_s = seqs[st : st + batch_size]
        mb_rs = r_starts[st : st + batch_size]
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
            if topk is not None:
                vals, inds = torch.topk(lp, k=topk, dim=-1)
                cached_idx.append(inds.cpu())
                cached_lp.append(vals.to(torch.float16).cpu())
            else:
                cached_idx.append(None)
                cached_lp.append(lp.to(torch.float16).cpu())
            if get_ent:
                ent = -(lp.exp() * lp).sum(dim=-1)
                cached_ent.append(ent.to(torch.float16).cpu())
        del logits

    if own_model:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return cached_idx, cached_lp, cached_ent


@torch.inference_mode()
def gather_teacher_on_indices(model_id, seqs, r_starts, topk_indices, pad_id, shared_vocab, batch_size, device):
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    model.eval()
    out_lp = []
    for st in range(0, len(seqs), batch_size):
        mb_s = seqs[st : st + batch_size]
        mb_rs = r_starts[st : st + batch_size]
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
            shift = fork_mask * d_af  # routine 80% anchored strictly to anchor (shift=0)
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
            # Forward KL on top-32 support
            kl = (tgt_p * (tgt_lp - stu_lp)).sum(dim=-1).mean()
            loss_sum = loss_sum + kl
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
def eval_code_suite(model, tok, he_items, mbpp_items, k, batch_size, device):
    ts = time.time()
    tok.padding_side = "left"

    def run_set(prompts, make_script_fn, measure_entropy=False):
        flat_p = [p for p in prompts for _ in range(k)]
        flat_out = []
        ent_sum, ent_toks = 0.0, 0
        for st in range(0, len(flat_p), batch_size):
            enc = tok(flat_p[st : st + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
            in_len = enc["input_ids"].shape[1]
            out = model.generate(
                **enc, max_new_tokens=512, do_sample=True, temperature=0.7, top_p=0.95,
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

        scripts = [make_script_fn(i // k, text) for i, text in enumerate(flat_out)]
        passed = verify_scripts(scripts)
        counts = [sum(passed[i * k : (i + 1) * k]) for i in range(len(prompts))]
        res = {
            "n_problems": len(prompts),
            "n_samples": k,
            "avg_at_k": round(float(np.mean([c / k for c in counts])), 4),
            "pass_at_1": round(float(np.mean([pass_at_k_unbiased(k, c, 1) for c in counts])), 4),
            "pass_at_4": round(float(np.mean([pass_at_k_unbiased(k, c, min(4, k)) for c in counts])), 4),
            "pass_at_k": round(float(np.mean([pass_at_k_unbiased(k, c, k) for c in counts])), 4),
            "zero_solve_count": int(sum(1 for c in counts if c == 0)),
        }
        if ent_toks > 0:
            res["sample_mean_entropy"] = round(ent_sum / ent_toks, 4)
            res["entropy_valid_tokens"] = ent_toks
        return res

    he_prompts = [format_humaneval_prompt(r["prompt"]) for r in he_items]
    r_he = run_set(
        he_prompts,
        lambda idx, txt: f"{extract_code(txt, he_items[idx]['prompt'], he_items[idx]['entry_point'])}\n\n{he_items[idx]['test']}\n\ncheck({he_items[idx]['entry_point']})\n",
        measure_entropy=True,
    )
    mbpp_prompts = [format_mbpp_prompt(r["prompt"], r["test_list"][0]) for r in mbpp_items]
    r_mbpp = run_set(
        mbpp_prompts,
        lambda idx, txt: "\n".join(mbpp_items[idx].get("test_imports") or []) + "\n" + extract_code(txt) + "\n\n" + mbpp_items[idx]["test"] + "\n",
        measure_entropy=False,
    )
    return {"humaneval_plus": r_he, "mbpp_plus": r_mbpp, "eval_sec": round(time.time() - ts, 1)}


def upload_report(variants: dict, t0: float, hf_repo: str):
    sec = time.time() - t0
    rep = {
        "eval_name": "phase6_code_offline_suite",
        "total_wall_sec": round(sec, 1),
        "estimated_a100_cost_usd": round((sec / 3600.0) * 2.50, 3),
        "variants": variants,
    }
    with open("/tmp/phase6_code_offline_suite.json", "w") as f:
        json.dump(rep, f, indent=2)
    HfApi().upload_file(
        path_or_fileobj="/tmp/phase6_code_offline_suite.json",
        path_in_repo="evals/phase6_code_offline_suite.json",
        repo_id=hf_repo,
        repo_type="dataset",
    )
    return rep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--batch-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    t0 = time.time()

    m1_base_id = "Qwen/Qwen2.5-Coder-7B-Instruct"
    m1_rl_id = "TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule"
    m2_base_id = "Qwen/Qwen3-1.7B-Base"
    shared_vocab = 151665

    cal_prompts, he_items, mbpp_items = load_code_datasets(args.seed)
    tok = AutoTokenizer.from_pretrained(m2_base_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = tok.pad_token_id

    model = AutoModelForCausalLM.from_pretrained(
        m2_base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    adapters = attach_rank1_adapters(model)
    for m in adapters.values():
        m.scale = 0.0
    model.eval()

    variants = {}
    try:
        prev = hf_hub_download(args.hf_repo, "evals/phase6_code_offline_suite.json", repo_type="dataset")
        variants = json.load(open(prev)).get("variants", {})
        print(f"[Resume] Loaded {len(variants)} variants: {list(variants.keys())}", flush=True)
    except Exception:
        pass

    print("[Round 1] Generating 256 static unlabeled coding prefixes from Qwen3-1.7B-Base...", flush=True)
    seqs1, rs1 = generate_prefixes(model, tok, cal_prompts, 64, device)
    idx1, lp_m2_1, ent1 = cache_topk_from_model(model, seqs1, rs1, pad_id, shared_vocab, 32, 8, device, get_ent=True)
    lp_m1b_1 = gather_teacher_on_indices(m1_base_id, seqs1, rs1, idx1, pad_id, shared_vocab, 8, device)
    lp_m1r_1 = gather_teacher_on_indices(m1_rl_id, seqs1, rs1, idx1, pad_id, shared_vocab, 8, device)

    # 1. All-Token Direct-OPD
    if "r1_code_alltok_direct_opd_a1.0" not in variants:
        t_all = build_targets(lp_m2_1, lp_m1b_1, lp_m1r_1, ent1, "alltok_direct_opd")
        c_info = fit_rank1(model, adapters, seqs1, rs1, idx1, t_all, pad_id, shared_vocab, 96, 8, 5e-4, device, args.seed)
        save_adapter(adapters, "adapters/r1_code_alltok_direct_opd_s42.pt", args.hf_repo)
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        ev = eval_code_suite(model, tok, he_items, mbpp_items, 8, args.batch_size, device)
        variants["r1_code_alltok_direct_opd_a1.0"] = {"compile": c_info, "eval": ev}
        print(f"  -> r1_code_alltok_direct_opd_a1.0: HE+={ev['humaneval_plus']} | MBPP+={ev['mbpp_plus']}", flush=True)
        upload_report(variants, t0, args.hf_repo)

    # 2. Fork Compiler (alpha=1.0 and 1.5)
    t_fork = build_targets(lp_m2_1, lp_m1b_1, lp_m1r_1, ent1, "fork_af")
    c_fork = fit_rank1(model, adapters, seqs1, rs1, idx1, t_fork, pad_id, shared_vocab, 96, 8, 5e-4, device, args.seed)
    save_adapter(adapters, "adapters/r1_code_fork_compiler_s42.pt", args.hf_repo)
    for alpha in [1.0, 1.5]:
        lbl = f"r1_code_fork_compiler_a{alpha}"
        if lbl in variants:
            continue
        for m in adapters.values():
            m.scale = alpha
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        ev = eval_code_suite(model, tok, he_items, mbpp_items, 8, args.batch_size, device)
        variants[lbl] = {"compile": c_fork, "eval": ev}
        print(f"  -> {lbl}: HE+={ev['humaneval_plus']} | MBPP+={ev['mbpp_plus']}", flush=True)
        upload_report(variants, t0, args.hf_repo)

    # Round 2: Generate 256 fresh prefixes from Round-1 fork_compiler (alpha=1.0)
    for m in adapters.values():
        m.scale = 1.0
    print("[Round 2] Generating 256 fresh prefixes from Round-1 r1_code_fork_compiler...", flush=True)
    seqs2, rs2 = generate_prefixes(model, tok, cal_prompts, 64, device)
    seqs_all, rs_all = seqs1 + seqs2, rs1 + rs2

    # Cache pi_1 (moving anchor) and M2_base (fixed anchor) on B_2
    idx_all, lp_pi1_all, ent_pi1_all = cache_topk_from_model(model, seqs_all, rs_all, pad_id, shared_vocab, 32, 8, device, get_ent=True)
    for m in adapters.values():
        m.scale = 0.0
    # Gather M2_base on the exact same top-32 indices
    lp_m2_all = []
    ent_m2_all = []
    with torch.no_grad():
        for st in range(0, len(seqs_all), 8):
            mb_s, mb_rs = seqs_all[st : st + 8], rs_all[st : st + 8]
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
                inds = idx_all[st + bi].to(device)
                lp_m2_all.append(lp.gather(-1, inds).to(torch.float16).cpu())
                ent_m2_all.append((-(lp.exp() * lp).sum(dim=-1)).to(torch.float16).cpu())
            del logits

    lp_m1b_all = gather_teacher_on_indices(m1_base_id, seqs_all, rs_all, idx_all, pad_id, shared_vocab, 8, device)
    lp_m1r_all = gather_teacher_on_indices(m1_rl_id, seqs_all, rs_all, idx_all, pad_id, shared_vocab, 8, device)

    # 3. 2-Round Fixed-Base Anchor
    if "r1_code_fork_2round_fixed_a1.0" not in variants:
        t_fix = build_targets(lp_m2_all, lp_m1b_all, lp_m1r_all, ent_m2_all, "fork_af")
        c_fix = fit_rank1(model, adapters, seqs_all, rs_all, idx_all, t_fix, pad_id, shared_vocab, 128, 8, 5e-4, device, args.seed)
        save_adapter(adapters, "adapters/r1_code_fork_2round_fixed_s42.pt", args.hf_repo)
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        ev = eval_code_suite(model, tok, he_items, mbpp_items, 8, args.batch_size, device)
        variants["r1_code_fork_2round_fixed_a1.0"] = {"compile": c_fix, "eval": ev}
        print(f"  -> r1_code_fork_2round_fixed_a1.0: HE+={ev['humaneval_plus']} | MBPP+={ev['mbpp_plus']}", flush=True)
        upload_report(variants, t0, args.hf_repo)

    # 4. 2-Round Moving Anchor
    if "r1_code_fork_2round_moving_a1.0" not in variants:
        t_mov = build_targets(lp_pi1_all, lp_m1b_all, lp_m1r_all, ent_pi1_all, "fork_af")
        c_mov = fit_rank1(model, adapters, seqs_all, rs_all, idx_all, t_mov, pad_id, shared_vocab, 128, 8, 5e-4, device, args.seed)
        save_adapter(adapters, "adapters/r1_code_fork_2round_moving_s42.pt", args.hf_repo)
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        ev = eval_code_suite(model, tok, he_items, mbpp_items, 8, args.batch_size, device)
        variants["r1_code_fork_2round_moving_a1.0"] = {"compile": c_mov, "eval": ev}
        print(f"  -> r1_code_fork_2round_moving_a1.0: HE+={ev['humaneval_plus']} | MBPP+={ev['mbpp_plus']}", flush=True)
        upload_report(variants, t0, args.hf_repo)

    rep = upload_report(variants, t0, args.hf_repo)
    print("\n=== PHASE6_CODE_OFFLINE_JSON_BEGIN ===")
    print(json.dumps(rep, indent=2))
    print("=== PHASE6_CODE_OFFLINE_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
