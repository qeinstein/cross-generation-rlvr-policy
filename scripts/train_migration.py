# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.4.0",
#   "transformers>=4.51.0",
#   "datasets>=3.0.0",
#   "accelerate>=1.0.0",
#   "huggingface_hub>=0.30.0",
#   "sympy>=1.13.0",
#   "numpy>=1.26.0",
# ]
# ///
"""
Unified RLVR Policy Migration Trainer (Stage 1: $50 Study on 1x A100 80GB).

Supports all 8 compute-matched methods in PROPOSAL.md:
  1. scratch_grpo                 : 100% From-Scratch Dr. GRPO (saves checkpoints for RELEX)
  2. rollout_sft_grpo             : Off-Policy Rollout-SFT -> GRPO polish
  3. endpoint_opd_grpo            : Sequential Endpoint OPD (M1_RL) -> GRPO polish
  4. direct_opd_grpo              : Direct-OPD / OPD^2 (M2_base + Delta_RL) -> GRPO polish
  5. mag_matched_direct_opd_grpo  : Confound Control 1 (alpha * Delta_RL matching E[|Delta_res|]) -> GRPO
  6. rand_gate_direct_opd_grpo    : Confound Control 2 (random token zeroing matching Res-OPD) -> GRPO
  7. res_opd_grpo                 : Proposed Res-OPD (M2_base + Delta_res) -> GRPO polish

All teacher & student forward passes, wall-clock seconds, entropy H(pi), KL-to-base,
and residual diagnostics are logged per step and pushed to Fluxx08/res-opd-artifacts.
"""

import argparse
import json
import math
import os
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# Math extraction & verifiable reward grading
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


def load_math_train_prompts(min_level: int = 2, seed: int = 42) -> list[dict]:
    """Load MATH-lighteval train prompts, strictly deduplicated against MATH-500 test."""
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
        if lvl < min_level:
            continue
        gold = extract_boxed(row["solution"])
        if not gold:
            continue
        items.append({"problem": row["problem"], "prompt": format_math_prompt(row["problem"]), "gold": gold, "level": lvl})

    rng = random.Random(seed)
    rng.shuffle(items)
    return items


# ---------------------------------------------------------------------------
# Shared vocabulary intersection mask (verified 151,665 exact IDs Qwen2.5<->Qwen3)
# ---------------------------------------------------------------------------

def get_shared_vocab_size(tok_a, tok_b) -> int:
    va = tok_a.get_vocab()
    vb = tok_b.get_vocab()
    inv_a = {i: t for t, i in va.items()}
    inv_b = {i: t for t, i in vb.items()}
    max_id = min(max(inv_a.keys()), max(inv_b.keys())) + 1
    # Verify contiguous exact prefix match
    for i in range(max_id):
        if inv_a.get(i) != inv_b.get(i):
            return i
    return max_id


# ---------------------------------------------------------------------------
# On-policy rollout generation (fast batched BF16 SDPA)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def sample_rollouts(
    model,
    tokenizer,
    prompts: list[str],
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    gen_batch_size: int,
    device: str,
) -> tuple[list[list[int]], list[list[int]], list[str]]:
    """Returns (prompt_ids_list, response_ids_list, response_texts)."""
    model.eval()
    model.config.use_cache = True
    prev_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    flat_prompts = [p for p in prompts for _ in range(group_size)]
    all_prompt_ids = []
    all_resp_ids = []
    all_resp_texts = []

    for start in range(0, len(flat_prompts), gen_batch_size):
        batch_p = flat_prompts[start : start + gen_batch_size]
        enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        for bi in range(len(batch_p)):
            # Strip left padding from prompt
            mask = enc["attention_mask"][bi].bool()
            p_ids = enc["input_ids"][bi][mask].tolist()
            raw_r = out[bi, in_len:].tolist()
            # Truncate at first eos_token_id (inclusive)
            if tokenizer.eos_token_id in raw_r:
                eos_idx = raw_r.index(tokenizer.eos_token_id)
                r_ids = raw_r[: eos_idx + 1]
            else:
                r_ids = raw_r
            if len(r_ids) == 0:
                r_ids = [tokenizer.eos_token_id]
            all_prompt_ids.append(p_ids)
            all_resp_ids.append(r_ids)
            all_resp_texts.append(tokenizer.decode(r_ids, skip_special_tokens=True))

    tokenizer.padding_side = prev_padding_side
    model.config.use_cache = False
    model.train()
    return all_prompt_ids, all_resp_ids, all_resp_texts


# ---------------------------------------------------------------------------
# Stage 1A: Off-Policy Rollout-SFT (on verified M1_RL trajectories)
# ---------------------------------------------------------------------------

def run_rollout_sft(
    model,
    tokenizer,
    optimizer,
    rollouts_path: str,
    sft_steps: int,
    batch_size: int,
    micro_batch_size: int,
    device: str,
    seed: int,
) -> list[dict]:
    records = []
    with open(rollouts_path) as f:
        for line in f:
            records.append(json.loads(line))
    rng = random.Random(seed)
    rng.shuffle(records)

    pad_id = tokenizer.pad_token_id
    model.train()
    logs = []
    idx = 0
    for step in range(1, sft_steps + 1):
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        batch_recs = []
        for _ in range(batch_size):
            batch_recs.append(records[idx % len(records)])
            idx += 1

        total_loss = 0.0
        total_toks = 0
        num_micros = math.ceil(len(batch_recs) / micro_batch_size)
        for mb_start in range(0, len(batch_recs), micro_batch_size):
            mb = batch_recs[mb_start : mb_start + micro_batch_size]
            seqs = []
            r_starts = []
            for r in mb:
                p_ids = tokenizer.encode(r["prompt"], add_special_tokens=False)[:768]
                r_ids = tokenizer.encode(r["response"], add_special_tokens=False)[:1024]
                if not r_ids or r_ids[-1] != tokenizer.eos_token_id:
                    r_ids.append(tokenizer.eos_token_id)
                seqs.append(p_ids + r_ids)
                r_starts.append(len(p_ids))

            max_len = max(len(s) for s in seqs)
            input_ids = torch.full((len(mb), max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(mb), max_len), dtype=torch.long, device=device)
            labels = torch.full((len(mb), max_len), -100, dtype=torch.long, device=device)
            for bi, (s, rs) in enumerate(zip(seqs, r_starts)):
                input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn_mask[bi, : len(s)] = 1
                labels[bi, rs : len(s)] = torch.tensor(s[rs:], dtype=torch.long, device=device)

            out = model(input_ids=input_ids, attention_mask=attn_mask)
            shift_logits = out.logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
            (loss / num_micros).backward()
            total_loss += float(loss.item()) / num_micros
            total_toks += int((shift_labels != -100).sum().item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        dt = time.time() - t0
        log = {"stage": "sft", "step": step, "loss": round(total_loss, 4), "tokens": total_toks, "step_sec": round(dt, 2)}
        logs.append(log)
        if step % 5 == 0 or step == 1 or step == sft_steps:
            print(f"[SFT step {step}/{sft_steps}] loss={total_loss:.4f} toks={total_toks} dt={dt:.1f}s", flush=True)
    return logs


# ---------------------------------------------------------------------------
# Stage 1B: On-Policy Distillation (Endpoint / Direct / Mag-Matched / Rand-Gate / Res-OPD)
# ---------------------------------------------------------------------------

def run_opd_stage(
    method: str,
    model,
    m2_base,
    m1_base,
    m1_rl,
    tokenizer,
    optimizer,
    train_items: list[dict],
    opd_steps: int,
    prompts_per_step: int,
    group_size: int,
    max_new_tokens: int,
    gen_batch_size: int,
    micro_batch_size: int,
    shared_vocab_size: int,
    device: str,
    seed: int,
) -> list[dict]:
    """
    Exact full-vocabulary Reverse-KL on-policy distillation over V_cap on M2's rollouts.
    Methods:
      - endpoint_opd_grpo            : target = log pi_{M1_RL}
      - direct_opd_grpo              : target = softmax(log pi_{M2_base} + Delta_RL)
      - mag_matched_direct_opd_grpo  : target = softmax(log pi_{M2_base} + alpha * Delta_RL)
      - rand_gate_direct_opd_grpo    : target = softmax(log pi_{M2_base} + M_rand * Delta_RL)
      - res_opd_grpo                 : target = softmax(log pi_{M2_base} + Delta_res)
    """
    pad_id = tokenizer.pad_token_id
    rng = torch.Generator(device=device)
    rng.manual_seed(seed + 1000)

    logs = []
    item_idx = 0
    for step in range(1, opd_steps + 1):
        t0 = time.time()
        batch_items = [train_items[(item_idx + i) % len(train_items)] for i in range(prompts_per_step)]
        item_idx += prompts_per_step
        prompts = [x["prompt"] for x in batch_items]
        golds = [x["gold"] for x in batch_items for _ in range(group_size)]

        p_ids_list, r_ids_list, r_texts = sample_rollouts(
            model, tokenizer, prompts, group_size, max_new_tokens, 0.8, gen_batch_size, device
        )
        rewards = [1.0 if answers_match(extract_boxed(t), g) else 0.0 for t, g in zip(r_texts, golds)]
        t_gen = time.time() - t0

        # Prepare padded sequences for scoring & exact Reverse-KL update
        n_seq = len(p_ids_list)
        optimizer.zero_grad(set_to_none=True)
        num_micros = math.ceil(n_seq / micro_batch_size)

        sum_kl = 0.0
        sum_ent = 0.0
        sum_kl_base = 0.0
        sum_abs_rl = 0.0
        sum_abs_res = 0.0
        sum_zeroed = 0.0
        total_toks = 0

        model.train()
        for mb_start in range(0, n_seq, micro_batch_size):
            mb_p = p_ids_list[mb_start : mb_start + micro_batch_size]
            mb_r = r_ids_list[mb_start : mb_start + micro_batch_size]
            seqs = [p + r for p, r in zip(mb_p, mb_r)]
            r_starts = [len(p) for p in mb_p]
            max_len = max(len(s) for s in seqs)

            input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
            resp_mask = torch.zeros((len(seqs), max_len - 1), dtype=torch.bool, device=device)
            for bi, (s, rs) in enumerate(zip(seqs, r_starts)):
                input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn_mask[bi, : len(s)] = 1
                # Position t-1 predicts response token at t in [rs, len(s)-1]
                resp_mask[bi, rs - 1 : len(s) - 1] = True

            # Student forward pass (with grad)
            stu_logits = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :shared_vocab_size]
            stu_logits_flat = stu_logits[resp_mask].float()  # [T, V]
            if stu_logits_flat.shape[0] == 0:
                continue

            stu_logp = F.log_softmax(stu_logits_flat, dim=-1)
            stu_prob = stu_logp.exp()

            # Teacher / reference forward passes (no grad)
            with torch.no_grad():
                m1_rl_logits = m1_rl(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :shared_vocab_size][resp_mask].float()
                lp_m1_rl = F.log_softmax(m1_rl_logits, dim=-1)
                del m1_rl_logits

                m2_base_logits = m2_base(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :shared_vocab_size][resp_mask].float()
                lp_m2_base = F.log_softmax(m2_base_logits, dim=-1)
                del m2_base_logits

                if method == "endpoint_opd_grpo":
                    target_logp = lp_m1_rl
                    abs_rl_val = 0.0
                    abs_res_val = 0.0
                    zeroed_val = 0.0
                else:
                    m1_base_logits = m1_base(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :shared_vocab_size][resp_mask].float()
                    lp_m1_base = F.log_softmax(m1_base_logits, dim=-1)
                    del m1_base_logits

                    delta_rl = lp_m1_rl - lp_m1_base  # [T, V]
                    delta_gen = lp_m2_base - lp_m1_base  # [T, V]

                    # Compute Res-OPD residual (also needed to compute exact alpha / zero_frac for controls)
                    sign_rl = torch.sign(delta_rl)
                    aligned_gen = torch.clamp(sign_rl * delta_gen, min=0.0)
                    delta_res = sign_rl * torch.clamp(torch.abs(delta_rl) - aligned_gen, min=0.0)

                    # Diagnostics evaluated on the sampled rollout tokens for clean comparison with Step 0
                    target_toks = input_ids[:, 1:][resp_mask].clamp(max=shared_vocab_size - 1)
                    d_rl_tok = delta_rl.gather(-1, target_toks.unsqueeze(-1)).squeeze(-1)
                    d_res_tok = delta_res.gather(-1, target_toks.unsqueeze(-1)).squeeze(-1)
                    abs_rl_val = float(d_rl_tok.abs().mean().item())
                    abs_res_val = float(d_res_tok.abs().mean().item())
                    zeroed_val = float((d_res_tok == 0.0).float().mean().item())

                    if method == "direct_opd_grpo":
                        shift = delta_rl
                    elif method == "res_opd_grpo":
                        shift = delta_res
                    elif method == "mag_matched_direct_opd_grpo":
                        # Exact magnitude-matched scalar alpha over the micro-batch
                        alpha = (delta_res.abs().mean() / (delta_rl.abs().mean() + 1e-8)).clamp(0.0, 1.0)
                        shift = alpha * delta_rl
                    elif method == "rand_gate_direct_opd_grpo":
                        # Random token-level zeroing matching Res-OPD's exact token zeroing fraction
                        keep_prob = max(0.0, min(1.0, 1.0 - zeroed_val))
                        tok_gate = (torch.rand((delta_rl.shape[0], 1), generator=rng, device=device) < keep_prob).float()
                        shift = tok_gate * delta_rl
                    else:
                        raise ValueError(f"Unknown OPD method: {method}")

                    # Clamp shift slightly for numerical safety in softmax
                    target_logp = F.log_softmax(lp_m2_base + shift.clamp(-10.0, 10.0), dim=-1)
                    del lp_m1_base, delta_rl, delta_gen, delta_res, shift

                del lp_m1_rl

            # Exact full-vocab Reverse KL: sum_v pi_theta(v) * (log pi_theta(v) - log pi_target(v))
            rev_kl = (stu_prob * (stu_logp - target_logp)).sum(dim=-1).mean()
            (rev_kl / num_micros).backward()

            with torch.no_grad():
                ent = -(stu_prob * stu_logp).sum(dim=-1).mean().item()
                kl_base = (stu_prob * (stu_logp - lp_m2_base)).sum(dim=-1).mean().item()
                n_t = stu_logits_flat.shape[0]
                sum_kl += float(rev_kl.item()) * n_t
                sum_ent += float(ent) * n_t
                sum_kl_base += float(kl_base) * n_t
                sum_abs_rl += abs_rl_val * n_t
                sum_abs_res += abs_res_val * n_t
                sum_zeroed += zeroed_val * n_t
                total_toks += n_t

            del stu_logits, stu_logits_flat, stu_logp, stu_prob, target_logp, lp_m2_base

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        dt = time.time() - t0
        denom = max(1, total_toks)
        log = {
            "stage": "opd",
            "step": step,
            "mean_reward": round(float(np.mean(rewards)), 4),
            "rev_kl_loss": round(sum_kl / denom, 4),
            "entropy": round(sum_ent / denom, 4),
            "kl_to_base": round(sum_kl_base / denom, 4),
            "mean_abs_rl": round(sum_abs_rl / denom, 4),
            "mean_abs_res": round(sum_abs_res / denom, 4),
            "zeroed_frac": round(sum_zeroed / denom, 4),
            "tokens": total_toks,
            "gen_sec": round(t_gen, 2),
            "step_sec": round(dt, 2),
        }
        logs.append(log)
        if step % 5 == 0 or step == 1 or step == opd_steps:
            print(
                f"[OPD:{method} {step}/{opd_steps}] rew={log['mean_reward']:.3f} "
                f"kl={log['rev_kl_loss']:.4f} H={log['entropy']:.3f} kl_base={log['kl_to_base']:.4f} "
                f"zeroed={log['zeroed_frac']:.2f} dt={dt:.1f}s",
                flush=True,
            )
    return logs


# ---------------------------------------------------------------------------
# Stage 2 (or Scratch): Unbiased Dr. GRPO with KL penalty & checkpoint saving
# ---------------------------------------------------------------------------

def run_grpo_stage(
    model,
    m2_base,
    tokenizer,
    optimizer,
    train_items: list[dict],
    grpo_steps: int,
    prompts_per_step: int,
    group_size: int,
    max_new_tokens: int,
    gen_batch_size: int,
    micro_batch_size: int,
    kl_beta: float,
    device: str,
    start_item_idx: int = 0,
    save_steps: list[int] | None = None,
    save_dir: Path | None = None,
    hf_api: HfApi | None = None,
    hf_repo: str | None = None,
    run_name: str = "",
) -> list[dict]:
    pad_id = tokenizer.pad_token_id
    save_steps_set = set(save_steps or [])
    logs = []
    item_idx = start_item_idx

    for step in range(1, grpo_steps + 1):
        t0 = time.time()
        batch_items = [train_items[(item_idx + i) % len(train_items)] for i in range(prompts_per_step)]
        item_idx += prompts_per_step
        prompts = [x["prompt"] for x in batch_items]
        golds = [x["gold"] for x in batch_items for _ in range(group_size)]

        p_ids_list, r_ids_list, r_texts = sample_rollouts(
            model, tokenizer, prompts, group_size, max_new_tokens, 0.8, gen_batch_size, device
        )
        rewards = np.array([1.0 if answers_match(extract_boxed(t), g) else 0.0 for t, g in zip(r_texts, golds)], dtype=np.float32)

        # Unbiased Dr. GRPO group-relative advantages: A_{i,g} = r_{i,g} - mean(r_i)
        adv = np.zeros_like(rewards)
        nonzero_groups = 0
        for pi in range(prompts_per_step):
            sl = slice(pi * group_size, (pi + 1) * group_size)
            grp = rewards[sl]
            mean_r = grp.mean()
            adv[sl] = grp - mean_r
            if grp.std() > 0:
                nonzero_groups += 1

        t_gen = time.time() - t0
        n_seq = len(p_ids_list)

        # Skip backward if every single group had zero advantage variance
        if nonzero_groups == 0:
            dt = time.time() - t0
            log = {
                "stage": "grpo",
                "step": step,
                "mean_reward": round(float(rewards.mean()), 4),
                "nonzero_groups": 0,
                "loss": 0.0,
                "entropy": 0.0,
                "kl_to_base": 0.0,
                "tokens": sum(len(r) for r in r_ids_list),
                "gen_sec": round(t_gen, 2),
                "step_sec": round(dt, 2),
            }
            logs.append(log)
            print(f"[GRPO {step}/{grpo_steps}] rew={log['mean_reward']:.3f} (all-zero adv groups, skipped) dt={dt:.1f}s", flush=True)
            continue

        # Single on-policy PPO/GRPO update step (old_logp == current_logp.detach() for 1-epoch on-policy GRPO)
        optimizer.zero_grad(set_to_none=True)
        num_micros = math.ceil(n_seq / micro_batch_size)
        sum_loss = 0.0
        sum_ent = 0.0
        sum_kl = 0.0
        total_toks = 0

        model.train()
        for mb_start in range(0, n_seq, micro_batch_size):
            mb_p = p_ids_list[mb_start : mb_start + micro_batch_size]
            mb_r = r_ids_list[mb_start : mb_start + micro_batch_size]
            mb_adv = torch.tensor(adv[mb_start : mb_start + micro_batch_size], dtype=torch.float32, device=device)

            seqs = [p + r for p, r in zip(mb_p, mb_r)]
            r_starts = [len(p) for p in mb_p]
            max_len = max(len(s) for s in seqs)

            input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
            resp_mask = torch.zeros((len(seqs), max_len - 1), dtype=torch.bool, device=device)
            seq_adv_map = torch.zeros((len(seqs), max_len - 1), dtype=torch.float32, device=device)
            for bi, (s, rs) in enumerate(zip(seqs, r_starts)):
                input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn_mask[bi, : len(s)] = 1
                resp_mask[bi, rs - 1 : len(s) - 1] = True
                seq_adv_map[bi, rs - 1 : len(s) - 1] = mb_adv[bi]

            logits = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :]
            logits_flat = logits[resp_mask].float()
            if logits_flat.shape[0] == 0:
                continue

            target_ids = input_ids[:, 1:][resp_mask]
            adv_flat = seq_adv_map[resp_mask]

            log_probs = F.log_softmax(logits_flat, dim=-1)
            tok_logp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

            with torch.no_grad():
                ref_logits = m2_base(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :][resp_mask].float()
                ref_logp_all = F.log_softmax(ref_logits, dim=-1)
                ref_tok_logp = ref_logp_all.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                del ref_logits, ref_logp_all

                probs = log_probs.exp()
                ent = -(probs * log_probs).sum(dim=-1).mean().item()
                del probs

            # Schulman k3 unbiased KL estimator per token: exp(ref - pi) - (ref - pi) - 1
            log_ratio_ref = (ref_tok_logp - tok_logp).clamp(-10.0, 10.0)
            kl_per_tok = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0

            # Dr. GRPO token-mean objective (unbiased with respect to sequence length)
            pg_loss = -(adv_flat * tok_logp).mean()
            kl_loss = kl_per_tok.mean()
            loss = pg_loss + kl_beta * kl_loss
            (loss / num_micros).backward()

            n_t = logits_flat.shape[0]
            sum_loss += float(loss.item()) * n_t
            sum_ent += float(ent) * n_t
            sum_kl += float(kl_loss.item()) * n_t
            total_toks += n_t

            del logits, logits_flat, log_probs, tok_logp

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        dt = time.time() - t0
        denom = max(1, total_toks)
        log = {
            "stage": "grpo",
            "step": step,
            "mean_reward": round(float(rewards.mean()), 4),
            "nonzero_groups": nonzero_groups,
            "loss": round(sum_loss / denom, 4),
            "entropy": round(sum_ent / denom, 4),
            "kl_to_base": round(sum_kl / denom, 4),
            "tokens": total_toks,
            "gen_sec": round(t_gen, 2),
            "step_sec": round(dt, 2),
        }
        logs.append(log)
        if step % 5 == 0 or step == 1 or step == grpo_steps:
            print(
                f"[GRPO {step}/{grpo_steps}] rew={log['mean_reward']:.3f} nz={nonzero_groups}/{prompts_per_step} "
                f"H={log['entropy']:.3f} kl={log['kl_to_base']:.4f} dt={dt:.1f}s",
                flush=True,
            )

        if step in save_steps_set and save_dir is not None and hf_api is not None and hf_repo is not None:
            ckpt_path = save_dir / f"step_{step}"
            model.save_pretrained(ckpt_path)
            tokenizer.save_pretrained(ckpt_path)
            hf_api.upload_folder(
                folder_path=str(ckpt_path),
                path_in_repo=f"checkpoints/{run_name}/step_{step}",
                repo_id=hf_repo,
                repo_type="dataset",
            )
            shutil.rmtree(ckpt_path, ignore_errors=True)
            print(f"[Checkpoint] Uploaded {run_name}/step_{step} to {hf_repo}", flush=True)

    return logs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        required=True,
        choices=[
            "scratch_grpo",
            "rollout_sft_grpo",
            "endpoint_opd_grpo",
            "direct_opd_grpo",
            "mag_matched_direct_opd_grpo",
            "rand_gate_direct_opd_grpo",
            "res_opd_grpo",
        ],
    )
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--m1-base", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--m1-rl", default="hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo")
    parser.add_argument("--m2-base", default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--rollouts-repo-file", default="rollouts/m1_rl_verified.jsonl")
    parser.add_argument("--sft-steps", type=int, default=20)
    parser.add_argument("--opd-steps", type=int, default=15)
    parser.add_argument("--grpo-steps", type=int, default=15)
    parser.add_argument("--save-steps", type=str, default="")
    parser.add_argument("--prompts-per-step", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--gen-batch-size", type=int, default=64)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--sft-lr", type=float, default=5e-6)
    parser.add_argument("--kl-beta", type=float, default=0.01)
    parser.add_argument("--min-level", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda"
    print(f"[Init] run={args.run_name} method={args.method} m2={args.m2_base} seed={args.seed} gpu={torch.cuda.get_device_name(0)}", flush=True)

    tok_m2 = AutoTokenizer.from_pretrained(args.m2_base, trust_remote_code=True)
    if tok_m2.pad_token_id is None:
        tok_m2.pad_token_id = tok_m2.eos_token_id
    tok_m1 = AutoTokenizer.from_pretrained(args.m1_base, trust_remote_code=True)
    shared_vocab_size = get_shared_vocab_size(tok_m1, tok_m2)
    print(f"[Init] Shared contiguous vocab size: {shared_vocab_size}", flush=True)

    train_items = load_math_train_prompts(min_level=args.min_level, seed=args.seed)
    print(f"[Init] Loaded {len(train_items)} deduplicated MATH train prompts (level>={args.min_level})", flush=True)

    # Load trainable M2 student + frozen M2_base reference
    model = AutoModelForCausalLM.from_pretrained(
        args.m2_base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    m2_base = AutoModelForCausalLM.from_pretrained(
        args.m2_base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    m2_base.eval()
    for p in m2_base.parameters():
        p.requires_grad_(False)

    all_logs = []
    hf_api = HfApi() if not args.skip_upload else None
    save_dir = Path("/tmp/ckpts") / args.run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Warm-start migration (SFT or OPD)
    if args.method == "rollout_sft_grpo":
        rollouts_local = hf_hub_download(
            repo_id=args.hf_repo, filename=args.rollouts_repo_file, repo_type="dataset"
        )
        sft_opt = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, weight_decay=0.01, fused=True)
        all_logs.extend(
            run_rollout_sft(
                model, tok_m2, sft_opt, rollouts_local, args.sft_steps, 16, args.micro_batch_size, device, args.seed
            )
        )
        del sft_opt
        torch.cuda.empty_cache()

    elif args.method in {
        "endpoint_opd_grpo",
        "direct_opd_grpo",
        "mag_matched_direct_opd_grpo",
        "rand_gate_direct_opd_grpo",
        "res_opd_grpo",
    }:
        m1_rl = AutoModelForCausalLM.from_pretrained(
            args.m1_rl, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to(device)
        m1_rl.eval()
        for p in m1_rl.parameters():
            p.requires_grad_(False)

        m1_base = None
        if args.method != "endpoint_opd_grpo":
            m1_base = AutoModelForCausalLM.from_pretrained(
                args.m1_base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
            ).to(device)
            m1_base.eval()
            for p in m1_base.parameters():
                p.requires_grad_(False)

        opd_opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
        all_logs.extend(
            run_opd_stage(
                args.method,
                model,
                m2_base,
                m1_base,
                m1_rl,
                tok_m2,
                opd_opt,
                train_items,
                args.opd_steps,
                args.prompts_per_step,
                args.group_size,
                args.max_new_tokens,
                args.gen_batch_size,
                args.micro_batch_size,
                shared_vocab_size,
                device,
                args.seed,
            )
        )
        del m1_rl, m1_base, opd_opt
        torch.cuda.empty_cache()

    # Stage 2: GRPO polish (or full From-Scratch GRPO)
    if args.grpo_steps > 0:
        save_steps = [int(x) for x in args.save_steps.split(",") if x.strip()]
        grpo_opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
        start_idx = args.opd_steps * args.prompts_per_step if "opd" in args.method else 0
        all_logs.extend(
            run_grpo_stage(
                model,
                m2_base,
                tok_m2,
                grpo_opt,
                train_items,
                args.grpo_steps,
                args.prompts_per_step,
                args.group_size,
                args.max_new_tokens,
                args.gen_batch_size,
                args.micro_batch_size,
                args.kl_beta,
                device,
                start_item_idx=start_idx,
                save_steps=save_steps,
                save_dir=save_dir,
                hf_api=hf_api,
                hf_repo=args.hf_repo,
                run_name=args.run_name,
            )
        )

    total_sec = time.time() - t_start
    summary = {
        "run_name": args.run_name,
        "method": args.method,
        "m1_base": args.m1_base,
        "m1_rl": args.m1_rl,
        "m2_base": args.m2_base,
        "seed": args.seed,
        "sft_steps": args.sft_steps if args.method == "rollout_sft_grpo" else 0,
        "opd_steps": args.opd_steps if "opd" in args.method else 0,
        "grpo_steps": args.grpo_steps,
        "prompts_per_step": args.prompts_per_step,
        "group_size": args.group_size,
        "total_wall_sec": round(total_sec, 1),
        "estimated_a100_cost_usd": round((total_sec / 3600.0) * 2.50, 3),
        "logs": all_logs,
    }

    final_dir = save_dir / "final"
    model.save_pretrained(final_dir)
    tok_m2.save_pretrained(final_dir)
    with open(final_dir / "train_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if hf_api is not None:
        hf_api.upload_folder(
            folder_path=str(final_dir),
            path_in_repo=f"checkpoints/{args.run_name}/final",
            repo_id=args.hf_repo,
            repo_type="dataset",
        )
        hf_api.upload_file(
            path_or_fileobj=str(final_dir / "train_summary.json"),
            path_in_repo=f"logs/{args.run_name}.json",
            repo_id=args.hf_repo,
            repo_type="dataset",
        )
        print(f"[Done] Uploaded final checkpoint & logs for {args.run_name} ({total_sec:.1f}s, ~${summary['estimated_a100_cost_usd']})", flush=True)
    else:
        print(f"[Done/Smoke] {args.run_name} finished in {total_sec:.1f}s (~${summary['estimated_a100_cost_usd']})", flush=True)


if __name__ == "__main__":
    main()
