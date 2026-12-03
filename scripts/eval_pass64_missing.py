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
Job B — Missing Large-k Pass@64 Support Checks + Adapter Save:
Runs exact eval_pass64_gate.py protocol (AMC23 Pass@{1,2,4,8,16,32,64} + MATH-500 Hard L4-5
Pass@{1,2,4,8,16,32} + FIXED stratified pad-masked eval entropy) on:
  1. ckpt:qwen3_res_opd_25_s42/final (5th checkpoint from task-610)
  2. r1_fork_compiler at alpha=1.0 (compiled in ~100s on exact same seed=42 static prefixes,
     and uploaded to Fluxx08/res-opd-artifacts/adapters/r1_fork_compiler_s42.pt)
  3. r1_fork_compiler at alpha=1.5 (verifying distinct masked entropy vs alpha=1.0)
"""

import argparse
import json
import math
import random
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer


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


@torch.inference_mode()
def eval_large_k(model, tok, prompts, golds, n_samples, ks, max_new_tokens, batch_size, device, measure_entropy=False):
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

    curve = {f"pass@{k}": round(float(np.mean([pass_at_k_unbiased(n_samples, c, k) for c in counts])), 4) for k in ks if k <= n_samples}
    res = {
        "n_problems": len(prompts),
        "n_samples": n_samples,
        "avg": round(float(np.mean([c / n_samples for c in counts])), 4),
        "curve": curve,
        "zero_solve_count": int(sum(1 for c in counts if c == 0)),
        "per_problem_correct": counts,
    }
    if ent_toks > 0:
        res["sample_mean_entropy"] = round(ent_sum / ent_toks, 4)
        res["entropy_valid_tokens"] = ent_toks
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--batch-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda"
    t0 = time.time()

    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_lvl = defaultdict(list)
    for row in m500:
        by_lvl[int(row["level"])].append(row)
    hard_sel = by_lvl[4][:30] + by_lvl[5][:30]
    hard_prompts = [format_math_prompt(r["problem"]) for r in hard_sel]
    hard_golds = [r["answer"] for r in hard_sel]

    amc = load_dataset("math-ai/amc23", split="test")
    amc_prompts = [format_math_prompt(r["question"]) for r in amc]
    amc_golds = [str(r["answer"]) for r in amc]

    results = {}

    def save_partial():
        report = {
            "eval_name": "pass64_missing_gate",
            "total_wall_sec": round(time.time() - t0, 1),
            "estimated_a100_cost_usd": round(((time.time() - t0) / 3600.0) * 2.50, 3),
            "results": results,
        }
        out_f = "/tmp/pass64_missing_gate.json"
        with open(out_f, "w") as f:
            json.dump(report, f, indent=2)
        HfApi().upload_file(path_or_fileobj=out_f, path_in_repo="evals/pass64_missing_gate.json", repo_id=args.hf_repo, repo_type="dataset")
        return report

    # 1. Evaluate ckpt:qwen3_res_opd_25_s42/final
    print("[Job B 1/3] Evaluating ckpt:qwen3_res_opd_25_s42/final...", flush=True)
    ts = time.time()
    rel = "qwen3_res_opd_25_s42/final"
    dl = snapshot_download(repo_id=args.hf_repo, repo_type="dataset", allow_patterns=[f"checkpoints/{rel}/*"], local_dir="/tmp/eval_p64_m")
    model_path = str(Path(dl) / "checkpoints" / rel)
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    model.eval()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    r_amc = eval_large_k(model, tok, amc_prompts, amc_golds, 64, [1, 2, 4, 8, 16, 32, 64], 768, args.batch_size, device)
    r_hard = eval_large_k(model, tok, hard_prompts, hard_golds, 32, [1, 2, 4, 8, 16, 32], 768, args.batch_size, device, measure_entropy=True)
    esec = round(time.time() - ts, 1)
    results["ckpt:qwen3_res_opd_25_s42/final"] = {"amc23_k64": r_amc, "math500_hard60_k32": r_hard, "eval_sec": esec}
    print(
        f"  -> ckpt:qwen3_res_opd_25_s42/final ({esec}s) | H={r_hard.get('sample_mean_entropy')}\n"
        f"     AMC23 (k=64):  {r_amc['curve']} | zero={r_amc['zero_solve_count']}/40\n"
        f"     Hard45 (k=32): {r_hard['curve']} | zero={r_hard['zero_solve_count']}/60",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()
    shutil.rmtree(model_path, ignore_errors=True)
    save_partial()

    # 2. Compile r1_fork_compiler (exact same seed=42 static prefixes), save adapter weights, eval a=1.0 & a=1.5
    print("[Job B 2/3] Compiling r1_fork_compiler (seed=42) & uploading adapter weights...", flush=True)
    m1_base_id = "Qwen/Qwen2.5-1.5B"
    m1_rl_id = "hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo"
    m2_base_id = "Qwen/Qwen3-1.7B-Base"
    shared_vocab = 151665

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    calib_prompts = load_unlabeled_calibration_prompts(256, args.seed)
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
    for s in sequences:
        lp_m2, lp_m1b, lp_m1r, ent = s["lp_m2"], s["lp_m1_base"], s["lp_m1_rl"], s["ent_m2"]
        is_fork = (ent >= tau_80).unsqueeze(-1)
        g_gate = torch.clamp(ent / max(tau_80, 1e-5), 0.0, 1.0).unsqueeze(-1)
        p_m2 = F.softmax(lp_m2, dim=-1)
        d_rl = lp_m1r - lp_m1b
        d_gen = lp_m2 - lp_m1b
        same_sign = (d_gen * d_rl) > 0
        d_same = torch.sign(d_rl) * torch.clamp(d_rl.abs() - d_gen.abs(), min=0.0)
        d_af = torch.clamp(torch.where(same_sign, d_same, g_gate * d_rl), -3.0, 3.0)
        s["tgt_fork_compiler"] = torch.where(is_fork, F.softmax(lp_m2 + d_af, dim=-1), p_m2)

    student = AutoModelForCausalLM.from_pretrained(
        m2_base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    student.config.use_cache = False
    for p in student.parameters():
        p.requires_grad = False
    torch.manual_seed(args.seed)
    adapters_dict = attach_rank1_adapters(student)
    adapters = list(adapters_dict.values())
    trainable = [p for a in adapters for p in (a.lora_A, a.lora_B)]

    opt = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=0.0)
    total_steps = 6 * math.ceil(len(sequences) / 16)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=1e-4)
    student.train()
    order = list(range(len(sequences)))
    rng = random.Random(args.seed)
    t_fit = time.time()
    for ep in range(6):
        rng.shuffle(order)
        for st in range(0, len(order), 16):
            batch_idxs = order[st : st + 16]
            opt.zero_grad(set_to_none=True)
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
                    p_tgt = x["tgt_fork_compiler"].to(device)
                    kl = (p_tgt * (torch.log(p_tgt.clamp_min(1e-8)) - lp_stu_k)).sum(dim=-1)
                    mb_loss = mb_loss + kl.sum()
                    tot_toks += g_len
                ((mb_loss / max(1, tot_toks)) * (len(sub) / len(batch_idxs))).backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
    print(f"  Compiled r1_fork_compiler in {time.time() - t_fit:.1f}s", flush=True)

    # Save compiled adapter weights to HF Hub
    adapter_state = {k: {"lora_A": v.lora_A.detach().cpu(), "lora_B": v.lora_B.detach().cpu()} for k, v in adapters_dict.items()}
    adapter_file = "/tmp/r1_fork_compiler_s42.pt"
    torch.save(adapter_state, adapter_file)
    HfApi().upload_file(path_or_fileobj=adapter_file, path_in_repo="adapters/r1_fork_compiler_s42.pt", repo_id=args.hf_repo, repo_type="dataset")
    print("  Uploaded adapters/r1_fork_compiler_s42.pt to HF Hub!", flush=True)

    # 3. Evaluate r1_fork_compiler at alpha=1.0 and alpha=1.5
    for sc in [1.0, 1.5]:
        print(f"[Job B 3/3] Evaluating r1_fork_compiler (scale={sc})...", flush=True)
        ts = time.time()
        for a in adapters:
            a.scale = sc
        student.eval()
        student.config.use_cache = True
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        r_amc = eval_large_k(student, tok, amc_prompts, amc_golds, 64, [1, 2, 4, 8, 16, 32, 64], 768, args.batch_size, device)
        r_hard = eval_large_k(student, tok, hard_prompts, hard_golds, 32, [1, 2, 4, 8, 16, 32], 768, args.batch_size, device, measure_entropy=True)
        esec = round(time.time() - ts, 1)
        kname = f"r1_fork_compiler_a{sc}"
        results[kname] = {"amc23_k64": r_amc, "math500_hard60_k32": r_hard, "eval_sec": esec}
        print(
            f"  -> {kname} ({esec}s) | H={r_hard.get('sample_mean_entropy')} (valid_toks={r_hard.get('entropy_valid_tokens')})\n"
            f"     AMC23 (k=64):  {r_amc['curve']} | zero={r_amc['zero_solve_count']}/40\n"
            f"     Hard45 (k=32): {r_hard['curve']} | zero={r_hard['zero_solve_count']}/60",
            flush=True,
        )
        report = save_partial()

    print("\n=== PASS64_MISSING_REPORT_JSON_BEGIN ===")
    print(json.dumps(report, indent=2))
    print("=== PASS64_MISSING_REPORT_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
