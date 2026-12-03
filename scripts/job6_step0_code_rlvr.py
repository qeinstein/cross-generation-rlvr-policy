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
Job 6-0 — Verifiable Code RLVR Step 0 Falsification Gate:
  M1_base = Qwen/Qwen2.5-Coder-7B-Instruct
  M1_RL   = TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule (pure unit-test RLVR)
  M2_base = Qwen/Qwen3-1.7B-Base
Evaluates 120 HumanEval+ problems (evalplus/humanevalplus, k=8 rollouts) via
sandboxed subprocess unit-test execution, loading ONE model at a time in bfloat16.
Reports vocab intersection, avg@8 / Pass@8 / gamma_CSH, and generational absorption
vs. entropy-matched sharpening null (Delta_temp).
Uploads to Fluxx08/res-opd-artifacts/evals/phase6_step0_code_rlvr.json.
"""

import argparse
import concurrent.futures
import gc
import json
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer


def format_code_prompt(prompt: str) -> str:
    return (
        "Complete the following Python function. Return only valid Python code.\n\n"
        f"```python\n{prompt}"
    )


def extract_python_completion(raw: str, prompt: str, entry_point: str) -> str:
    # Strip markdown code fences if present
    text = raw
    if "```" in text:
        m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
        if m:
            text = m.group(1)
        else:
            text = text.split("```")[0]
    # If model re-emitted `def entry_point`, use its full code directly; else append to prompt
    if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", text):
        # Prepend imports from prompt if missing
        imports = "\n".join(line for line in prompt.splitlines() if line.startswith(("import ", "from ")))
        return (imports + "\n\n" + text) if imports else text
    return prompt + text


def _run_unit_test(args_tuple: tuple[str, str, str]) -> bool:
    code, test_code, entry_point = args_tuple
    script = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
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


def verify_code_batch(grouped_texts: list[list[str]], raw_prompts: list[str], tests: list[str], entry_points: list[str]) -> list[int]:
    tasks = []
    for resps, p, t, ep in zip(grouped_texts, raw_prompts, tests, entry_points):
        for r in resps:
            code = extract_python_completion(r, p, ep)
            tasks.append((code, t, ep))

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(_run_unit_test, tasks))

    k = len(grouped_texts[0])
    counts = []
    for i in range(len(grouped_texts)):
        counts.append(sum(results[i * k : (i + 1) * k]))
    return counts


def check_vocab_intersection(m1_base_id: str, m1_rl_id: str, m2_base_id: str) -> dict:
    toks = [AutoTokenizer.from_pretrained(m, trust_remote_code=True) for m in [m1_base_id, m1_rl_id, m2_base_id]]
    n = min(len(t) for t in toks)
    id2tok = [{v: k for k, v in t.get_vocab().items()} for t in toks]
    shared = sum(1 for i in range(n) if id2tok[0].get(i) == id2tok[1].get(i) == id2tok[2].get(i))
    return {
        "lens": [len(t) for t in toks],
        "checked_range": n,
        "shared_exact_id_count": shared,
        "shared_fraction": round(shared / n, 6),
    }


@torch.inference_mode()
def generate_k_code(model_id: str, prompts: list[str], k: int, max_new_tokens: int, batch_size: int, device: str):
    ts = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    model.eval()

    flat_prompts = [p for p in prompts for _ in range(k)]
    flat_texts = []
    score_seqs = []
    score_rstarts = []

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
        flat_texts.extend(tok.batch_decode(gen_ids, skip_special_tokens=True))
        for bi in range(out.shape[0]):
            g_idx = start + bi
            if (g_idx % k) < 2:
                p_ids = enc["input_ids"][bi][enc["attention_mask"][bi] == 1].tolist()
                g_list = gen_ids[bi].tolist()
                if tok.eos_token_id in g_list:
                    g_list = g_list[: g_list.index(tok.eos_token_id) + 1]
                if len(g_list) > 2:
                    score_seqs.append(p_ids + g_list)
                    score_rstarts.append(len(p_ids))

    grouped = [flat_texts[i * k : (i + 1) * k] for i in range(len(prompts))]
    pad_id = tok.pad_token_id
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return grouped, score_seqs, score_rstarts, pad_id, round(time.time() - ts, 1)


@torch.inference_mode()
def score_model(
    model_id: str,
    seqs: list[list[int]],
    r_starts: list[int],
    pad_id: int,
    shared_vocab: int,
    batch_size: int,
    device: str,
    temp_grid: list[float] | None = None,
):
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    model.eval()

    all_lp, all_ent = [], []
    grid_lp = {T: [] for T in (temp_grid or [])}
    grid_ent = {T: [] for T in (temp_grid or [])}

    for start in range(0, len(seqs), batch_size):
        mb_s = seqs[start : start + batch_size]
        mb_rs = r_starts[start : start + batch_size]
        max_len = max(len(s) for s in mb_s)
        input_ids = torch.full((len(mb_s), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(mb_s), max_len), dtype=torch.long, device=device)
        resp_mask = torch.zeros((len(mb_s), max_len - 1), dtype=torch.bool, device=device)
        for bi, (s, rs) in enumerate(zip(mb_s, mb_rs)):
            input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[bi, : len(s)] = 1
            resp_mask[bi, rs - 1 : len(s) - 1] = True

        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :shared_vocab][resp_mask].float()
        targets = input_ids[:, 1:][resp_mask].clamp(max=shared_vocab - 1)

        lp_full = F.log_softmax(logits, dim=-1)
        tok_lp = lp_full.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        ent = -(lp_full.exp() * lp_full).sum(dim=-1)
        all_lp.append(tok_lp.cpu().numpy())
        all_ent.append(ent.cpu().numpy())

        if temp_grid:
            for T in temp_grid:
                lp_t = F.log_softmax(logits / T, dim=-1)
                grid_lp[T].append(lp_t.gather(-1, targets.unsqueeze(-1)).squeeze(-1).cpu().numpy())
                grid_ent[T].append((-(lp_t.exp() * lp_t).sum(dim=-1)).cpu().numpy())

        del logits, lp_full

    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {"lp": np.concatenate(all_lp), "ent": np.concatenate(all_ent)}
    if temp_grid:
        res["grid_lp"] = {T: np.concatenate(grid_lp[T]) for T in temp_grid}
        res["grid_ent"] = {T: float(np.mean(np.concatenate(grid_ent[T]))) for T in temp_grid}
    return res


def summarize_absorption(sc_m1_base: dict, sc_m1_rl: dict, sc_m2_base: dict, temp_grid: list[float]) -> dict:
    h_m1 = float(np.mean(sc_m1_base["ent"]))
    h_m2 = float(np.mean(sc_m2_base["ent"]))
    if h_m2 >= h_m1:
        best_T = 1.0
    else:
        best_T = min(temp_grid, key=lambda T: abs(sc_m1_base["grid_ent"][T] - h_m2))

    delta_rl = sc_m1_rl["lp"] - sc_m1_base["lp"]
    delta_gen = sc_m2_base["lp"] - sc_m1_base["lp"]
    delta_null = sc_m1_base["grid_lp"][best_T] - sc_m1_base["lp"]
    fork_ent = sc_m2_base["ent"]
    thresh = float(np.percentile(fork_ent, 80.0))

    masks = {
        "all_tokens": np.ones_like(fork_ent, dtype=bool),
        "routine_80pct": fork_ent < thresh,
        "forks_top20pct": fork_ent >= thresh,
    }
    out = {
        "m1_base_mean_entropy": round(h_m1, 4),
        "m2_base_mean_entropy": round(h_m2, 4),
        "matched_null_T": best_T,
        "matched_null_mean_entropy": round(sc_m1_base["grid_ent"][best_T], 4),
        "fork_entropy_80pct_threshold": round(thresh, 4),
    }
    for name, m in masks.items():
        drl, dgen, dnull = delta_rl[m], delta_gen[m], delta_null[m]

        def absorb(shift):
            s = np.sign(drl)
            aligned = np.maximum(s * shift, 0.0)
            res = s * np.maximum(np.abs(drl) - aligned, 0.0)
            abs_frac = 1.0 - float(np.mean(np.abs(res))) / (float(np.mean(np.abs(drl))) + 1e-12)
            zeroed = float(np.mean(res == 0.0))
            agree = float(np.mean((s * shift) > 0))
            return abs_frac, zeroed, agree

        abs_g, zero_g, agree_g = absorb(dgen)
        abs_n, _, _ = absorb(dnull)
        corr = float(np.corrcoef(drl, dgen)[0, 1]) if len(drl) > 2 and np.std(drl) > 0 and np.std(dgen) > 0 else 0.0
        out[name] = {
            "n_tokens": int(m.sum()),
            "mean_abs_delta_rl": round(float(np.mean(np.abs(drl))), 5),
            "mean_abs_delta_gen": round(float(np.mean(np.abs(dgen))), 5),
            "absorbed_frac_gen": round(abs_g, 4),
            "absorbed_frac_temp_null": round(abs_n, 4),
            "excess_absorption_over_null": round(abs_g - abs_n, 4),
            "sign_agreement_frac": round(agree_g, 4),
            "res_zeroed_frac": round(zero_g, 4),
            "corr_rl_gen": round(corr, 4),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    t0 = time.time()

    m1_base_id = "Qwen/Qwen2.5-Coder-7B-Instruct"
    m1_rl_id = "TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule"
    m2_base_id = "Qwen/Qwen3-1.7B-Base"
    temp_grid = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]

    print("[Step 0] Checking vocabulary intersection...", flush=True)
    vocab_info = check_vocab_intersection(m1_base_id, m1_rl_id, m2_base_id)
    shared_vocab = vocab_info["shared_exact_id_count"]
    print(f"  Vocab: {vocab_info}", flush=True)

    ds = list(load_dataset("evalplus/humanevalplus", split="test"))[:120]
    raw_prompts = [r["prompt"] for r in ds]
    formatted_prompts = [format_code_prompt(r["prompt"]) for r in ds]
    tests = [r["test"] for r in ds]
    entry_points = [r["entry_point"] for r in ds]

    print(f"[1/5] Generating k=8 rollouts from M2_base ({m2_base_id})...", flush=True)
    m2_grouped, m2_seqs, m2_rs, pad_id, dt_m2 = generate_k_code(m2_base_id, formatted_prompts, 8, 512, 128, device)
    c_m2 = verify_code_batch(m2_grouped, raw_prompts, tests, entry_points)
    print(f"  M2_base done ({dt_m2}s): avg@8={np.mean([c/8 for c in c_m2]):.3f}, Pass@8={np.mean([c>0 for c in c_m2]):.3f}", flush=True)

    print(f"[2/5] Generating k=8 rollouts from M1_RL ({m1_rl_id})...", flush=True)
    m1_grouped, m1_seqs, m1_rs, _, dt_m1 = generate_k_code(m1_rl_id, formatted_prompts, 8, 512, 64, device)
    c_m1 = verify_code_batch(m1_grouped, raw_prompts, tests, entry_points)
    print(f"  M1_RL done ({dt_m1}s): avg@8={np.mean([c/8 for c in c_m1]):.3f}, Pass@8={np.mean([c>0 for c in c_m1]):.3f}", flush=True)

    csh = sum(1 for a, b in zip(c_m1, c_m2) if b == 0 and a > 0)
    cold_start = {
        "n_problems": len(ds),
        "m1_avg_at_k": round(float(np.mean([c / 8 for c in c_m1])), 4),
        "m2_avg_at_k": round(float(np.mean([c / 8 for c in c_m2])), 4),
        "m1_pass_at_k": round(float(np.mean([1.0 if c > 0 else 0.0 for c in c_m1])), 4),
        "m2_pass_at_k": round(float(np.mean([1.0 if c > 0 else 0.0 for c in c_m2])), 4),
        "cold_start_hard_count": csh,
        "cold_start_hard_frac": round(csh / len(ds), 4),
        "m2_beats_m1_zero_count": sum(1 for a, b in zip(c_m1, c_m2) if a == 0 and b > 0),
        "both_zero_count": sum(1 for a, b in zip(c_m1, c_m2) if a == 0 and b == 0),
    }
    print("[Cold-Start Audit]", json.dumps(cold_start, indent=2), flush=True)

    print("[3/5] Scoring M1_base (7B) with temp grid on M2 & M1 rollouts...", flush=True)
    sc_m1b_on_m2 = score_model(m1_base_id, m2_seqs, m2_rs, pad_id, shared_vocab, 8, device, temp_grid=temp_grid)
    sc_m1b_on_m1 = score_model(m1_base_id, m1_seqs, m1_rs, pad_id, shared_vocab, 8, device, temp_grid=temp_grid)

    print("[4/5] Scoring M1_RL (7B) on M2 & M1 rollouts...", flush=True)
    sc_m1r_on_m2 = score_model(m1_rl_id, m2_seqs, m2_rs, pad_id, shared_vocab, 8, device)
    sc_m1r_on_m1 = score_model(m1_rl_id, m1_seqs, m1_rs, pad_id, shared_vocab, 8, device)

    print("[5/5] Scoring M2_base (1.7B) on M2 & M1 rollouts...", flush=True)
    sc_m2b_on_m2 = score_model(m2_base_id, m2_seqs, m2_rs, pad_id, shared_vocab, 16, device)
    sc_m2b_on_m1 = score_model(m2_base_id, m1_seqs, m1_rs, pad_id, shared_vocab, 16, device)

    overlap = {
        "m2_on_m2_rollouts": summarize_absorption(sc_m1b_on_m2, sc_m1r_on_m2, sc_m2b_on_m2, temp_grid),
        "m2_on_m1_rollouts": summarize_absorption(sc_m1b_on_m1, sc_m1r_on_m1, sc_m2b_on_m1, temp_grid),
    }

    total_sec = time.time() - t0
    report = {
        "eval_name": "phase6_step0_code_rlvr",
        "models": {"m1_base": m1_base_id, "m1_rl": m1_rl_id, "m2_base": m2_base_id},
        "dataset": "evalplus/humanevalplus (first 120)",
        "total_wall_sec": round(total_sec, 1),
        "estimated_a100_cost_usd": round((total_sec / 3600.0) * 2.50, 3),
        "gen_seconds": {"m2_base": dt_m2, "m1_rl": dt_m1},
        "vocab_intersection": vocab_info,
        "cold_start_audit": cold_start,
        "overlap_vs_sharpening_null": overlap,
    }
    out_file = "/tmp/phase6_step0_code_rlvr.json"
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)
    HfApi().upload_file(
        path_or_fileobj=out_file,
        path_in_repo="evals/phase6_step0_code_rlvr.json",
        repo_id=args.hf_repo,
        repo_type="dataset",
    )
    print("\n=== PHASE6_STEP0_JSON_BEGIN ===")
    print(json.dumps(report, indent=2))
    print("=== PHASE6_STEP0_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
