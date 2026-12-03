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
Job 6C — Phase 6 Online Direct-OPD + GRPO Baseline on Code (AceCoder-7B-Rule -> Qwen3-1.7B-Base):
  1. 9 steps exact full-vocab Reverse-KL Direct-OPD (target = log pi_{M2_base} + Delta_RL)
     from Qwen2.5-Coder-7B-Instruct / AceCoder-Qwen2.5-Coder-7B-Ins-Rule on Qwen3-1.7B-Base.
  2. 10 steps unit-test Dr. GRPO on disjoint MBPP train split.
  3. Upload checkpoints/online_code_direct_opd_25_s42/final and evaluate on
     HumanEval+ (164) & MBPP+ (120) + fixed masked entropy -> evals/phase6_code_online_opd.json.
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
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer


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


def load_code_datasets(seed: int = 42):
    he = list(load_dataset("evalplus/humanevalplus", split="test"))
    mbpp_plus = list(load_dataset("evalplus/mbppplus", split="test"))
    mbpp_plus_ids = {int(r["task_id"]) for r in mbpp_plus}
    rng = random.Random(seed)
    mbpp_eval = list(mbpp_plus)
    rng.shuffle(mbpp_eval)
    mbpp_eval = mbpp_eval[:120]

    train_items = []
    for sp in ["train", "validation", "test", "prompt"]:
        try:
            ds = load_dataset("google-research-datasets/mbpp", "full", split=sp)
        except Exception:
            continue
        for r in ds:
            if int(r["task_id"]) in mbpp_plus_ids:
                continue
            tlist = r.get("test_list") or []
            if not tlist:
                continue
            setup = r.get("test_setup_code") or ""
            test_code = (setup + "\n" if setup else "") + "\n".join(tlist)
            train_items.append({"prompt": format_mbpp_prompt(r["text"], tlist[0]), "test_code": test_code})
    rng.shuffle(train_items)
    return train_items, he, mbpp_eval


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--opd-steps", type=int, default=9)
    parser.add_argument("--grpo-steps", type=int, default=10)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    t0 = time.time()

    m1_base_id = "Qwen/Qwen2.5-Coder-7B-Instruct"
    m1_rl_id = "TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule"
    m2_id = "Qwen/Qwen3-1.7B-Base"
    shared_vocab = 151665

    train_items, he_items, mbpp_items = load_code_datasets(args.seed)
    tok = AutoTokenizer.from_pretrained(m2_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = tok.pad_token_id

    model = AutoModelForCausalLM.from_pretrained(m2_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
    m2_base = AutoModelForCausalLM.from_pretrained(m2_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
    m1_base = AutoModelForCausalLM.from_pretrained(m1_base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
    m1_rl = AutoModelForCausalLM.from_pretrained(m1_rl_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
    for ref in (m2_base, m1_base, m1_rl):
        ref.eval()
        for p in ref.parameters():
            p.requires_grad = False

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0.0)
    prompts_per_step, group_size = 16, 8
    idx = 0

    # Stage 1: 9 steps online Direct-OPD
    print(f"[Stage 1] Running {args.opd_steps} steps of online Direct-OPD (Code)...", flush=True)
    for step in range(1, args.opd_steps + 1):
        ts = time.time()
        batch = [train_items[(idx + i) % len(train_items)] for i in range(prompts_per_step)]
        idx += prompts_per_step
        flat_p = [x["prompt"] for x in batch for _ in range(group_size)]

        model.eval()
        tok.padding_side = "left"
        p_ids_list, r_ids_list = [], []
        with torch.no_grad():
            for st in range(0, len(flat_p), 64):
                enc = tok(flat_p[st : st + 64], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
                in_len = enc["input_ids"].shape[1]
                out = model.generate(
                    **enc, max_new_tokens=512, do_sample=True, temperature=0.8, top_p=0.95,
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

        optimizer.zero_grad(set_to_none=True)
        model.train()
        n_seq = len(p_ids_list)
        num_micros = math.ceil(n_seq / args.micro_batch_size)
        kl_sum, n_toks = 0.0, 0
        for mb_st in range(0, n_seq, args.micro_batch_size):
            mb_p = p_ids_list[mb_st : mb_st + args.micro_batch_size]
            mb_r = r_ids_list[mb_st : mb_st + args.micro_batch_size]
            seqs = [p + r for p, r in zip(mb_p, mb_r)]
            r_starts = [len(p) for p in mb_p]
            max_len = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
            resp_mask = torch.zeros((len(seqs), max_len - 1), dtype=torch.bool, device=device)
            for bi, (s, rs) in enumerate(zip(seqs, r_starts)):
                input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn_mask[bi, : len(s)] = 1
                resp_mask[bi, rs - 1 : len(s) - 1] = True

            stu_flat = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :shared_vocab][resp_mask].float()
            if stu_flat.shape[0] == 0:
                continue
            stu_lp = F.log_softmax(stu_flat, dim=-1)
            stu_p = stu_lp.exp()
            with torch.no_grad():
                lp_1r = F.log_softmax(m1_rl(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :shared_vocab][resp_mask].float(), dim=-1)
                lp_1b = F.log_softmax(m1_base(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :shared_vocab][resp_mask].float(), dim=-1)
                lp_2b = F.log_softmax(m2_base(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :shared_vocab][resp_mask].float(), dim=-1)
                tgt_lp = F.log_softmax(lp_2b + (lp_1r - lp_1b).clamp(-10.0, 10.0), dim=-1)
                del lp_1r, lp_1b, lp_2b
            rev_kl = (stu_p * (stu_lp - tgt_lp)).sum(dim=-1).mean()
            (rev_kl / num_micros).backward()
            kl_sum += float(rev_kl.item()) * stu_flat.shape[0]
            n_toks += stu_flat.shape[0]
            del stu_flat, stu_lp, stu_p, tgt_lp

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 3 == 0 or step == 1 or step == args.opd_steps:
            print(f"  [Code OPD {step}/{args.opd_steps}] kl={kl_sum/max(1,n_toks):.4f} dt={time.time()-ts:.1f}s", flush=True)

    del m1_base, m1_rl
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 2: 10 steps unit-test Dr. GRPO
    print(f"[Stage 2] Running {args.grpo_steps} steps of unit-test Dr. GRPO...", flush=True)
    for step in range(1, args.grpo_steps + 1):
        ts = time.time()
        batch = [train_items[(idx + i) % len(train_items)] for i in range(prompts_per_step)]
        idx += prompts_per_step
        flat_p = [x["prompt"] for x in batch for _ in range(group_size)]

        model.eval()
        tok.padding_side = "left"
        p_ids_list, r_ids_list, r_texts = [], [], []
        with torch.no_grad():
            for st in range(0, len(flat_p), 64):
                enc = tok(flat_p[st : st + 64], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
                in_len = enc["input_ids"].shape[1]
                out = model.generate(
                    **enc, max_new_tokens=512, do_sample=True, temperature=0.8, top_p=0.95,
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

        scripts = [f"{extract_code(txt)}\n\n{batch[i // group_size]['test_code']}\n" for i, txt in enumerate(r_texts)]
        rewards = np.array([1.0 if ok else 0.0 for ok in verify_scripts(scripts)], dtype=np.float32)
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
            n_seq = len(p_ids_list)
            num_micros = math.ceil(n_seq / 4)
            for mb_st in range(0, n_seq, 4):
                mb_p = p_ids_list[mb_st : mb_st + 4]
                mb_r = r_ids_list[mb_st : mb_st + 4]
                mb_adv = torch.tensor(adv[mb_st : mb_st + 4], dtype=torch.float32, device=device)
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
                    ref_lp = F.log_softmax(m2_base(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :][resp_mask].float(), dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                lr_ref = (ref_lp - tok_lp).clamp(-10.0, 10.0)
                kl_loss = (torch.exp(lr_ref) - lr_ref - 1.0).mean()
                pg_loss = -(adv_map[resp_mask] * tok_lp).mean()
                ((pg_loss + 0.01 * kl_loss) / num_micros).backward()
                del logits_flat, tok_lp
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if step % 5 == 0 or step == 1 or step == args.grpo_steps:
            print(f"  [Code GRPO {step}/{args.grpo_steps}] rew={rewards.mean():.3f} nz={nz}/16 dt={time.time()-ts:.1f}s", flush=True)

    del m2_base, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    # Upload checkpoint
    save_dir = Path("/tmp/online_code_direct_opd_25_s42/final")
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tok.save_pretrained(save_dir)
    HfApi().upload_folder(
        folder_path=str(save_dir),
        path_in_repo="checkpoints/online_code_direct_opd_25_s42/final",
        repo_id=args.hf_repo,
        repo_type="dataset",
    )

    # Evaluate
    print("[Eval] Evaluating online_code_direct_opd_25_s42 on HumanEval+ (164) & MBPP+ (120)...", flush=True)
    model.eval()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    ev = eval_code_suite(model, tok, he_items, mbpp_items, 8, args.batch_size, device)
    sec = time.time() - t0
    rep = {
        "eval_name": "phase6_code_online_opd",
        "total_wall_sec": round(sec, 1),
        "estimated_a100_cost_usd": round((sec / 3600.0) * 2.50, 3),
        "results": {"online_code_direct_opd_25_s42": ev},
    }
    with open("/tmp/phase6_code_online_opd.json", "w") as f:
        json.dump(rep, f, indent=2)
    HfApi().upload_file(
        path_or_fileobj="/tmp/phase6_code_online_opd.json",
        path_in_repo="evals/phase6_code_online_opd.json",
        repo_id=args.hf_repo,
        repo_type="dataset",
    )
    print("\n=== PHASE6_CODE_ONLINE_JSON_BEGIN ===")
    print(json.dumps(rep, indent=2))
    print("=== PHASE6_CODE_ONLINE_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
