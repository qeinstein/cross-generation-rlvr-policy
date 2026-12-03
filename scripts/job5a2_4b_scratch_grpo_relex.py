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
Job 5A-2 — Phase 5A 4B Zero-Migration Baseline (25% Scratch GRPO + CPU RELEX):
  1. 20-step Dr. GRPO on Qwen/Qwen3-4B-Base with gradient checkpointing + micro_batch_size=2
     in bfloat16 (saving step_15 and step_20).
  2. CPU RELEX extrapolating step_15, step_20 -> target step 80 (qwen3_4b_relex_25_s42).
  3. Unified eval of 25% Scratch GRPO (step_20) and Standalone RELEX on MATH-500 (150),
     AMC23 (40), and AIME 2025+2026 (60, max_new_tokens=2048) + fixed masked entropy.
Uploads incrementally to Fluxx08/res-opd-artifacts/evals/phase5a_4b_baselines_eval.json.
"""

import argparse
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
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi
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


def load_math_train(seed: int = 42):
    test_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    test_probs = {re.sub(r"\s+", " ", r["problem"].strip()) for r in test_ds}
    train_ds = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")
    items = []
    for row in train_ds:
        if re.sub(r"\s+", " ", row["problem"].strip()) in test_probs:
            continue
        ans = extract_boxed(row.get("solution", "")) or str(row.get("answer", ""))
        if not ans:
            continue
        items.append({"prompt": format_math_prompt(row["problem"]), "gold": ans})
    rng = random.Random(seed)
    rng.shuffle(items)
    return items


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


def upload_ckpt(model, tok, rel_path: str, hf_repo: str):
    local = Path("/tmp/ckpt_4b") / rel_path
    local.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(local)
    tok.save_pretrained(local)
    HfApi().upload_folder(
        folder_path=str(local),
        path_in_repo=f"checkpoints/{rel_path}",
        repo_id=hf_repo,
        repo_type="dataset",
    )


def upload_report(results: dict, t0: float, hf_repo: str, meta: dict):
    sec = time.time() - t0
    rep = {
        "eval_name": "phase5a_4b_baselines_eval",
        "meta": meta,
        "total_wall_sec": round(sec, 1),
        "estimated_a100_cost_usd": round((sec / 3600.0) * 2.50, 3),
        "results": results,
    }
    with open("/tmp/phase5a_4b_baselines_eval.json", "w") as f:
        json.dump(rep, f, indent=2)
    HfApi().upload_file(
        path_or_fileobj="/tmp/phase5a_4b_baselines_eval.json",
        path_in_repo="evals/phase5a_4b_baselines_eval.json",
        repo_id=hf_repo,
        repo_type="dataset",
    )
    return rep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--grpo-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda"
    t0 = time.time()
    m2_id = "Qwen/Qwen3-4B-Base"

    train_items = load_math_train(args.seed)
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

    tok = AutoTokenizer.from_pretrained(m2_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = tok.pad_token_id

    model = AutoModelForCausalLM.from_pretrained(m2_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    ref_model = AutoModelForCausalLM.from_pretrained(m2_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    w0_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0.0)
    prompts_per_step, group_size, micro_bs = 16, 8, 2
    w15_cpu, w20_cpu = None, None
    idx = 0

    print(f"[1/3] Running {args.grpo_steps}-step Dr. GRPO on Qwen3-4B-Base (grad ckpt + mb=2)...", flush=True)
    for step in range(1, args.grpo_steps + 1):
        ts = time.time()
        batch = [train_items[(idx + i) % len(train_items)] for i in range(prompts_per_step)]
        idx += prompts_per_step
        flat_p = [x["prompt"] for x in batch for _ in range(group_size)]
        golds = [x["gold"] for x in batch for _ in range(group_size)]

        model.eval()
        model.config.use_cache = True
        tok.padding_side = "left"
        p_ids_list, r_ids_list, r_texts = [], [], []
        with torch.no_grad():
            for st in range(0, len(flat_p), 64):
                enc = tok(flat_p[st : st + 64], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
                in_len = enc["input_ids"].shape[1]
                out = model.generate(
                    **enc, max_new_tokens=768, do_sample=True, temperature=0.8, top_p=0.95,
                    pad_token_id=pad_id, eos_token_id=tok.eos_token_id,
                )
                for bi in range(out.shape[0]):
                    p_ids = enc["input_ids"][bi][enc["attention_mask"][bi] == 1].tolist()
                    r_ids = out[bi, in_len:].tolist()
                    if tok.eos_token_id in r_ids:
                        r_ids = r_ids[: r_ids.index(tok.eos_token_id) + 1]
                    if not r_ids:
                        r_ids = [tok.eos_token_id]
                    p_ids_list.append(p_ids)
                    r_ids_list.append(r_ids)
                    r_texts.append(tok.decode(r_ids, skip_special_tokens=True))

        rewards = np.array([1.0 if answers_match(extract_boxed(t), g) else 0.0 for t, g in zip(r_texts, golds)], dtype=np.float32)
        adv = np.zeros_like(rewards)
        nz = 0
        for pi in range(prompts_per_step):
            sl = slice(pi * group_size, (pi + 1) * group_size)
            grp = rewards[sl]
            adv[sl] = grp - grp.mean()
            if grp.std() > 0:
                nz += 1

        if nz > 0:
            optimizer.zero_grad(set_to_none=True)
            model.train()
            model.config.use_cache = False
            n_seq = len(p_ids_list)
            num_micros = math.ceil(n_seq / micro_bs)
            for mb_st in range(0, n_seq, micro_bs):
                mb_p = p_ids_list[mb_st : mb_st + micro_bs]
                mb_r = r_ids_list[mb_st : mb_st + micro_bs]
                mb_adv = torch.tensor(adv[mb_st : mb_st + micro_bs], dtype=torch.float32, device=device)
                seqs = [p + r for p, r in zip(mb_p, mb_r)]
                r_starts = [len(p) for p in mb_p]
                max_len = max(len(s) for s in seqs)
                input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
                resp_mask = torch.zeros((len(seqs), max_len - 1), dtype=torch.bool, device=device)
                adv_map = torch.zeros((len(seqs), max_len - 1), dtype=torch.float32, device=device)
                for bi, (s, rs) in enumerate(zip(seqs, r_starts)):
                    input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    attn_mask[bi, : len(s)] = 1
                    resp_mask[bi, rs - 1 : len(s) - 1] = True
                    adv_map[bi, rs - 1 : len(s) - 1] = mb_adv[bi]
                logits_flat = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :][resp_mask].float()
                if logits_flat.shape[0] == 0:
                    continue
                target_ids = input_ids[:, 1:][resp_mask]
                tok_lp = F.log_softmax(logits_flat, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                with torch.no_grad():
                    ref_lp = F.log_softmax(ref_model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :][resp_mask].float(), dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                lr_ref = (ref_lp - tok_lp).clamp(-10.0, 10.0)
                kl_loss = (torch.exp(lr_ref) - lr_ref - 1.0).mean()
                pg_loss = -(adv_map[resp_mask] * tok_lp).mean()
                ((pg_loss + 0.01 * kl_loss) / num_micros).backward()
                del logits_flat, tok_lp
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if step % 5 == 0 or step == 1:
            print(f"  [4B GRPO {step}/{args.grpo_steps}] rew={rewards.mean():.3f} nz={nz}/16 dt={time.time()-ts:.1f}s", flush=True)
        if step == 15:
            w15_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            upload_ckpt(model, tok, "qwen3_4b_scratch_grpo_s42/step_15", args.hf_repo)
        if step == 20:
            w20_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            upload_ckpt(model, tok, "qwen3_4b_scratch_grpo_s42/step_20", args.hf_repo)

    del ref_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    results = {}
    meta = {"base_model": m2_id, "grpo_steps": args.grpo_steps}

    # 2. Eval 25% Scratch GRPO
    print("[2/3] Evaluating 25% Scratch GRPO (step_20) on MATH-500, AMC23, AIME 25/26...", flush=True)
    ts = time.time()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    results["qwen3_4b_scratch_grpo_25_s42"] = {
        "math500": eval_bench(model, tok, m500_p, m500_g, m500_l, 8, 768, 128, device, True),
        "amc23": eval_bench(model, tok, amc_p, amc_g, None, 16, 768, 128, device, False),
        "aime_25_26": eval_bench(model, tok, aime_p, aime_g, None, 8, 2048, 64, device, False),
        "eval_sec": round(time.time() - ts, 1),
    }
    ev = results["qwen3_4b_scratch_grpo_25_s42"]
    print(f"  -> 4B GRPO 25%: MATH={ev['math500']['avg_at_k']:.3f}/{ev['math500']['pass_at_k']:.3f} | AMC={ev['amc23']['avg_at_k']:.3f}/{ev['amc23']['pass_at_k']:.3f} | AIME={ev['aime_25_26']['avg_at_k']:.3f}/{ev['aime_25_26']['pass_at_k']:.3f}", flush=True)
    upload_report(results, t0, args.hf_repo, meta)

    # 3. CPU RELEX (steps 15,20 -> 80) + Eval
    print("[3/3] Applying CPU RELEX (15,20 -> 80) and evaluating qwen3_4b_relex_25_s42...", flush=True)
    ts_vec = torch.tensor([15.0, 20.0], dtype=torch.float32)
    denom_t = float((ts_vec * ts_vec).sum().item())
    new_sd, exp_vars = {}, []
    for k, bw in w0_cpu.items():
        if not bw.is_floating_point():
            new_sd[k] = bw
            continue
        bw_f = bw.float()
        d1 = (w15_cpu[k].float() - bw_f).reshape(-1)
        d2 = (w20_cpu[k].float() - bw_f).reshape(-1)
        M = torch.stack([d1, d2], dim=0)
        evals, evecs = torch.linalg.eigh(M @ M.T)
        v1 = (evecs[:, -1].unsqueeze(0) @ M).squeeze(0)
        v1_norm = v1.norm()
        if v1_norm > 1e-12:
            v1_u = v1 / v1_norm
            slope = float((ts_vec * (M @ v1_u)).sum().item()) / denom_t
            new_sd[k] = (bw_f + (slope * 80.0) * v1_u.reshape(bw.shape)).to(bw.dtype)
            exp_vars.append(float(evals[-1].item()) / (float(evals.sum().item()) + 1e-12))
        else:
            new_sd[k] = bw

    meta["relex_rank1_explained_variance"] = round(float(np.mean(exp_vars)), 5)
    print(f"  4B RELEX rank-1 explained variance = {meta['relex_rank1_explained_variance']}", flush=True)
    model.load_state_dict(new_sd)
    upload_ckpt(model, tok, "qwen3_4b_relex_25_s42/final", args.hf_repo)

    ts = time.time()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    results["qwen3_4b_relex_25_s42"] = {
        "math500": eval_bench(model, tok, m500_p, m500_g, m500_l, 8, 768, 128, device, True),
        "amc23": eval_bench(model, tok, amc_p, amc_g, None, 16, 768, 128, device, False),
        "aime_25_26": eval_bench(model, tok, aime_p, aime_g, None, 8, 2048, 64, device, False),
        "eval_sec": round(time.time() - ts, 1),
    }
    ev = results["qwen3_4b_relex_25_s42"]
    print(f"  -> 4B RELEX 25%: MATH={ev['math500']['avg_at_k']:.3f}/{ev['math500']['pass_at_k']:.3f} | AMC={ev['amc23']['avg_at_k']:.3f}/{ev['amc23']['pass_at_k']:.3f} | AIME={ev['aime_25_26']['avg_at_k']:.3f}/{ev['aime_25_26']['pass_at_k']:.3f}", flush=True)
    rep = upload_report(results, t0, args.hf_repo, meta)

    print("\n=== PHASE5A_4B_BASELINES_JSON_BEGIN ===")
    print(json.dumps(rep, indent=2))
    print("=== PHASE5A_4B_BASELINES_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
