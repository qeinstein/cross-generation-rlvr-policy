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
Job 6A — Phase 6 Zero-Migration Code Baselines (Qwen3-1.7B-Base):
  1. 20-step unit-test Dr. GRPO on disjoint MBPP train split (saving step_15, step_20).
  2. CPU RELEX extrapolating step_15, step_20 -> target step 80 (qwen3_17b_code_relex_25_s42).
  3. Unified evaluation of Base, 25% Scratch GRPO (step_20), and Standalone RELEX on:
       - evalplus/humanevalplus (all 164 problems, avg@8, Pass@8, fixed masked entropy)
       - evalplus/mbppplus (120 stratified problems, avg@8, Pass@8)
Incremental upload to Fluxx08/res-opd-artifacts/evals/phase6_code_baselines.json.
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
            res = subprocess.run(
                [sys.executable, f.name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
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

    # Disjoint training set from google-research-datasets/mbpp (all splits minus evalplus/mbppplus IDs)
    train_items = []
    for sp in ["train", "validation", "test", "prompt"]:
        try:
            ds = load_dataset("google-research-datasets/mbpp", "full", split=sp)
        except Exception:
            continue
        for r in ds:
            tid = int(r["task_id"])
            if tid in mbpp_plus_ids:
                continue
            tlist = r.get("test_list") or []
            if not tlist:
                continue
            setup = r.get("test_setup_code") or ""
            test_code = (setup + "\n" if setup else "") + "\n".join(tlist)
            train_items.append({
                "task_id": tid,
                "prompt": format_mbpp_prompt(r["text"], tlist[0]),
                "test_code": test_code,
            })
    rng.shuffle(train_items)
    return train_items, he, mbpp_eval


@torch.inference_mode()
def eval_code_suite(model, tok, he_items: list[dict], mbpp_items: list[dict], k: int, batch_size: int, device: str):
    ts = time.time()
    tok.padding_side = "left"

    def run_set(prompts, make_script_fn, measure_entropy=False):
        flat_p = [p for p in prompts for _ in range(k)]
        flat_out = []
        ent_sum, ent_toks = 0.0, 0
        for start in range(0, len(flat_p), batch_size):
            bp = flat_p[start : start + batch_size]
            enc = tok(bp, return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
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
        lambda idx, txt: (
            "\n".join(mbpp_items[idx].get("test_imports") or []) + "\n"
            + extract_code(txt) + "\n\n"
            + mbpp_items[idx]["test"] + "\n"
        ),
        measure_entropy=False,
    )
    return {"humaneval_plus": r_he, "mbpp_plus": r_mbpp, "eval_sec": round(time.time() - ts, 1)}


def upload_ckpt(model, tok, rel_path: str, hf_repo: str):
    local = Path("/tmp/ckpt_upload") / rel_path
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
        "eval_name": "phase6_code_baselines",
        "meta": meta,
        "total_wall_sec": round(sec, 1),
        "estimated_a100_cost_usd": round((sec / 3600.0) * 2.50, 3),
        "results": results,
    }
    with open("/tmp/phase6_code_baselines.json", "w") as f:
        json.dump(rep, f, indent=2)
    HfApi().upload_file(
        path_or_fileobj="/tmp/phase6_code_baselines.json",
        path_in_repo="evals/phase6_code_baselines.json",
        repo_id=hf_repo,
        repo_type="dataset",
    )
    return rep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--grpo-steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    t0 = time.time()
    m2_id = "Qwen/Qwen3-1.7B-Base"

    train_items, he_items, mbpp_items = load_code_datasets(args.seed)
    print(f"[Init] Disjoint MBPP train={len(train_items)}, HumanEval+={len(he_items)}, MBPP+={len(mbpp_items)}", flush=True)

    tok = AutoTokenizer.from_pretrained(m2_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        m2_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    ref_model = AutoModelForCausalLM.from_pretrained(
        m2_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    w0_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    results = {}
    meta = {"base_model": m2_id, "train_size": len(train_items), "grpo_steps": args.grpo_steps}

    # 1. Eval Base
    print("[1/4] Evaluating Qwen3-1.7B-Base on HumanEval+ (164) & MBPP+ (120)...", flush=True)
    model.eval()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    results["qwen3_17b_base"] = eval_code_suite(model, tok, he_items, mbpp_items, 8, args.batch_size, device)
    print(f"  -> Base: HE+={results['qwen3_17b_base']['humaneval_plus']} | MBPP+={results['qwen3_17b_base']['mbpp_plus']}", flush=True)
    upload_report(results, t0, args.hf_repo, meta)

    # 2. 20-step Unit-Test Dr. GRPO
    print(f"[2/4] Running {args.grpo_steps}-step unit-test Dr. GRPO on disjoint MBPP...", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0.0)
    prompts_per_step = 16
    group_size = 8
    micro_bs = 4
    kl_beta = 0.01
    pad_id = tok.pad_token_id
    w15_cpu, w20_cpu = None, None
    idx = 0

    for step in range(1, args.grpo_steps + 1):
        ts = time.time()
        batch = [train_items[(idx + i) % len(train_items)] for i in range(prompts_per_step)]
        idx += prompts_per_step
        prompts = [x["prompt"] for x in batch]

        model.eval()
        tok.padding_side = "left"
        flat_p = [p for p in prompts for _ in range(group_size)]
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
                log_probs = F.log_softmax(logits_flat, dim=-1)
                tok_lp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                with torch.no_grad():
                    ref_logits = ref_model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :][resp_mask].float()
                    ref_lp = F.log_softmax(ref_logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                    del ref_logits
                lr_ref = (ref_lp - tok_lp).clamp(-10.0, 10.0)
                kl_loss = (torch.exp(lr_ref) - lr_ref - 1.0).mean()
                pg_loss = -(adv_map[resp_mask] * tok_lp).mean()
                ((pg_loss + kl_beta * kl_loss) / num_micros).backward()
                del logits_flat, log_probs, tok_lp

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if step % 5 == 0 or step == 1:
            print(f"  [Code GRPO {step}/{args.grpo_steps}] rew={rewards.mean():.3f} nz={nz}/16 dt={time.time()-ts:.1f}s", flush=True)
        if step == 15:
            w15_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            upload_ckpt(model, tok, "qwen3_17b_code_scratch_grpo_s42/step_15", args.hf_repo)
        if step == 20:
            w20_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            upload_ckpt(model, tok, "qwen3_17b_code_scratch_grpo_s42/step_20", args.hf_repo)

    del ref_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Eval 25% Scratch GRPO (step_20)
    print("[3/4] Evaluating 25% Scratch GRPO (step_20)...", flush=True)
    model.eval()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    results["code_scratch_grpo_25_s42"] = eval_code_suite(model, tok, he_items, mbpp_items, 8, args.batch_size, device)
    print(f"  -> Scratch GRPO 25%: HE+={results['code_scratch_grpo_25_s42']['humaneval_plus']} | MBPP+={results['code_scratch_grpo_25_s42']['mbpp_plus']}", flush=True)
    upload_report(results, t0, args.hf_repo, meta)

    # 4. CPU RELEX extrapolating step_15, step_20 -> step 80
    print("[4/4] Applying CPU RELEX (steps 15,20 -> 80) and evaluating...", flush=True)
    ts_vec = torch.tensor([15.0, 20.0], dtype=torch.float32)
    denom_t = float((ts_vec * ts_vec).sum().item())
    new_sd = {}
    exp_vars = []
    for k, bw in w0_cpu.items():
        if not bw.is_floating_point():
            new_sd[k] = bw
            continue
        bw_f = bw.float()
        d1 = (w15_cpu[k].float() - bw_f).reshape(-1)
        d2 = (w20_cpu[k].float() - bw_f).reshape(-1)
        M = torch.stack([d1, d2], dim=0)
        G = M @ M.T
        evals, evecs = torch.linalg.eigh(G)
        top_v = evecs[:, -1]
        v1 = (top_v.unsqueeze(0) @ M).squeeze(0)
        v1_norm = v1.norm()
        if v1_norm > 1e-12:
            v1_u = v1 / v1_norm
            coeffs = M @ v1_u
            slope = float((ts_vec * coeffs).sum().item()) / denom_t
            new_w = bw_f + (slope * 80.0) * v1_u.reshape(bw.shape)
            new_sd[k] = new_w.to(bw.dtype)
            exp_vars.append(float(evals[-1].item()) / (float(evals.sum().item()) + 1e-12))
        else:
            new_sd[k] = bw

    meta["relex_rank1_explained_variance"] = round(float(np.mean(exp_vars)), 5)
    print(f"  RELEX rank-1 explained variance = {meta['relex_rank1_explained_variance']}", flush=True)
    model.load_state_dict(new_sd)
    upload_ckpt(model, tok, "qwen3_17b_code_relex_25_s42/final", args.hf_repo)

    model.eval()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    results["code_relex_25_s42"] = eval_code_suite(model, tok, he_items, mbpp_items, 8, args.batch_size, device)
    print(f"  -> Standalone RELEX: HE+={results['code_relex_25_s42']['humaneval_plus']} | MBPP+={results['code_relex_25_s42']['mbpp_plus']}", flush=True)
    rep = upload_report(results, t0, args.hf_repo, meta)

    print("\n=== PHASE6_CODE_BASELINES_JSON_BEGIN ===")
    print(json.dumps(rep, indent=2))
    print("=== PHASE6_CODE_BASELINES_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
