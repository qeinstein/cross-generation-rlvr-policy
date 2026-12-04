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
Capstone Probe A — Cross-Generation Math + Code Policy Algebra (Zero Training):
Using already-saved Qwen3-1.7B-Base Rank-1 adapters compiled from TWO DIFFERENT
previous-generation teachers (Qwen2.5-1.5B/7B-SimpleRL for Math, AceCoder-7B-Rule
for Code — where standard same-base Task Arithmetic is mathematically undefined):

1. Geometric Interference Diagnostics (layer-wise & mean |<u_m,u_c>*<v_m,v_c>|,
   principal-angle overlaps |<u_m,u_c>| and |<v_m,v_c>|, Frobenius norm ratios)
   for alltok+alltok vs. fork+fork vs. random Rank-1 Gaussian null.
2. Behavioral Composition Test (W_base + alpha_m * dW_math + alpha_c * dW_code,
   merged in-place into bf16 weights with pristine CPU restore for zero drift)
   on MATH-500 (150 stratified avg@8/Pass@8 + H), AMC23 (avg@16/Pass@16),
   HumanEval+ (164 avg@8/Pass@8 + H), and MBPP+ (120 avg@8/Pass@8):
   - sum_alltok_15b_1.0_code_1.0: r1_alltok_direct_opd (1.0) + r1_code_alltok_direct_opd (1.0)
   - sum_fork_15b_1.0_code_1.0:   r1_fork_compiler (1.0) + r1_code_fork_2round_moving (1.0)
   - sum_fork_7b_1.0_code_1.0:    r1_7b_fork_2round_moving (1.0) + r1_code_fork_2round_moving (1.0)
   - sum_hybrid_fork15b_1.5_code_alltok_1.0: r1_fork_compiler (1.5) + r1_code_alltok_direct_opd (1.0)

Uploads incrementally with resume to Fluxx08/res-opd-artifacts/evals/capstone_probe_a_policy_algebra.json.
"""

import argparse
import concurrent.futures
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


# ---------------- Math Harness (exact match to job2b2) ----------------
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


# ---------------- Code Harness (exact match to job6b) ----------------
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


# ---------------- Geometric Interference Diagnostics ----------------
def compute_pair_geometry(ad_m: dict, ad_c: dict) -> dict:
    keys = sorted(set(ad_m.keys()) & set(ad_c.keys()))
    mat_cos_abs = []
    u_overlap_abs = []
    v_overlap_abs = []
    frob_m_list = []
    frob_c_list = []
    norm_ratios = []
    by_suffix = defaultdict(list)
    by_layer_idx = defaultdict(list)

    for k in keys:
        Am = ad_m[k]["lora_A"].float().reshape(-1)  # (in,)
        Bm = ad_m[k]["lora_B"].float().reshape(-1)  # (out,)
        Ac = ad_c[k]["lora_A"].float().reshape(-1)
        Bc = ad_c[k]["lora_B"].float().reshape(-1)

        nm_a, nm_b = float(Am.norm().item()), float(Bm.norm().item())
        nc_a, nc_b = float(Ac.norm().item()), float(Bc.norm().item())
        fm = nm_a * nm_b
        fc = nc_a * nc_b
        frob_m_list.append(fm)
        frob_c_list.append(fc)
        if fc > 1e-12:
            norm_ratios.append(fm / fc)

        if fm > 1e-12 and fc > 1e-12:
            u_cos = abs(float(torch.dot(Bm, Bc).item()) / (nm_b * nc_b))
            v_cos = abs(float(torch.dot(Am, Ac).item()) / (nm_a * nc_a))
            m_cos = u_cos * v_cos
        else:
            u_cos, v_cos, m_cos = 0.0, 0.0, 0.0

        u_overlap_abs.append(u_cos)
        v_overlap_abs.append(v_cos)
        mat_cos_abs.append(m_cos)

        suf = k.split(".")[-1]
        by_suffix[suf].append(m_cos)
        m_idx = re.search(r"layers\.(\d+)\.", k)
        if m_idx:
            by_layer_idx[int(m_idx.group(1))].append(m_cos)

    arr_m = np.array(mat_cos_abs, dtype=np.float64)
    arr_u = np.array(u_overlap_abs, dtype=np.float64)
    arr_v = np.array(v_overlap_abs, dtype=np.float64)
    tot_fm = math.sqrt(sum(x * x for x in frob_m_list))
    tot_fc = math.sqrt(sum(x * x for x in frob_c_list))

    # Layer-block breakdown (early/mid/late thirds)
    layer_ids = sorted(by_layer_idx.keys())
    n_l = len(layer_ids)
    blocks = {}
    if n_l >= 3:
        t1, t2 = n_l // 3, (2 * n_l) // 3
        blocks["early_layers"] = round(float(np.mean([v for lid in layer_ids[:t1] for v in by_layer_idx[lid]])), 6)
        blocks["mid_layers"] = round(float(np.mean([v for lid in layer_ids[t1:t2] for v in by_layer_idx[lid]])), 6)
        blocks["late_layers"] = round(float(np.mean([v for lid in layer_ids[t2:] for v in by_layer_idx[lid]])), 6)

    return {
        "n_modules": len(keys),
        "matrix_abs_cos_mean": round(float(np.mean(arr_m)), 6),
        "matrix_abs_cos_median": round(float(np.median(arr_m)), 6),
        "matrix_abs_cos_p95": round(float(np.percentile(arr_m, 95)), 6),
        "matrix_abs_cos_max": round(float(np.max(arr_m)), 6),
        "principal_u_abs_cos_mean": round(float(np.mean(arr_u)), 6),
        "principal_v_abs_cos_mean": round(float(np.mean(arr_v)), 6),
        "total_frob_math": round(tot_fm, 5),
        "total_frob_code": round(tot_fc, 5),
        "total_frob_ratio_math_over_code": round(tot_fm / max(tot_fc, 1e-12), 4),
        "per_module_frob_ratio_median": round(float(np.median(norm_ratios)), 4) if norm_ratios else 0.0,
        "by_module_type_matrix_cos": {s: round(float(np.mean(vals)), 6) for s, vals in sorted(by_suffix.items())},
        "by_depth_matrix_cos": blocks,
    }


def compute_random_gaussian_null(template_ad: dict, n_trials: int = 10, seed: int = 42) -> dict:
    gen = torch.Generator().manual_seed(seed)
    mat_means, u_means, v_means, mat_maxes = [], [], [], []
    for _ in range(n_trials):
        r1, r2 = {}, {}
        for k, v in template_ad.items():
            r1[k] = {
                "lora_A": torch.randn(v["lora_A"].shape, generator=gen),
                "lora_B": torch.randn(v["lora_B"].shape, generator=gen),
            }
            r2[k] = {
                "lora_A": torch.randn(v["lora_A"].shape, generator=gen),
                "lora_B": torch.randn(v["lora_B"].shape, generator=gen),
            }
        g = compute_pair_geometry(r1, r2)
        mat_means.append(g["matrix_abs_cos_mean"])
        u_means.append(g["principal_u_abs_cos_mean"])
        v_means.append(g["principal_v_abs_cos_mean"])
        mat_maxes.append(g["matrix_abs_cos_max"])
    return {
        "n_trials": n_trials,
        "n_modules": len(template_ad),
        "matrix_abs_cos_mean": round(float(np.mean(mat_means)), 6),
        "matrix_abs_cos_max_mean": round(float(np.mean(mat_maxes)), 6),
        "principal_u_abs_cos_mean": round(float(np.mean(u_means)), 6),
        "principal_v_abs_cos_mean": round(float(np.mean(v_means)), 6),
    }


# ---------------- In-Place Pristine Weight Composition ----------------
def collect_target_linears(model: nn.Module) -> tuple[dict[str, nn.Linear], dict[str, torch.Tensor]]:
    linears = {}
    base_weights_cpu = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name.split(".")[-1] in TARGET_SUFFIXES:
            linears[name] = module
            base_weights_cpu[name] = module.weight.detach().cpu().clone()
    return linears, base_weights_cpu


@torch.no_grad()
def apply_composed_adapters(
    linears: dict[str, nn.Linear],
    base_weights_cpu: dict[str, torch.Tensor],
    components: list[tuple[dict, float]],
    device: str,
):
    for name, lin in linears.items():
        w = base_weights_cpu[name].to(device=device, dtype=torch.float32)
        for ad_state, alpha in components:
            if name in ad_state and alpha != 0.0:
                A = ad_state[name]["lora_A"].to(device=device, dtype=torch.float32)
                B = ad_state[name]["lora_B"].to(device=device, dtype=torch.float32)
                w.add_(B @ A, alpha=alpha)
        lin.weight.data.copy_(w.to(lin.weight.dtype))


# ---------------- Evaluation Functions ----------------
@torch.inference_mode()
def eval_math_benchmark(model, tok, prompts, golds, levels, n_samples, max_new_tokens, batch_size, device, measure_entropy=False):
    tok.padding_side = "left"
    flat_prompts = [p for p in prompts for _ in range(n_samples)]
    flat_outputs = []
    ent_sum, ent_toks = 0.0, 0

    for st in range(0, len(flat_prompts), batch_size):
        enc = tok(flat_prompts[st : st + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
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

    res = {
        "n_problems": len(prompts),
        "n_samples": n_samples,
        "avg_at_k": round(float(np.mean([c / n_samples for c in counts])), 4),
        "pass_at_1": round(float(np.mean([pass_at_k_unbiased(n_samples, c, 1) for c in counts])), 4),
        "pass_at_4": round(float(np.mean([pass_at_k_unbiased(n_samples, c, min(4, n_samples)) for c in counts])), 4),
        "pass_at_k": round(float(np.mean([pass_at_k_unbiased(n_samples, c, n_samples) for c in counts])), 4),
    }
    if levels is not None:
        hard_idx = [i for i, l in enumerate(levels) if l >= 4]
        res["hard_L4_5_avg_at_k"] = round(float(np.mean([counts[i] / n_samples for i in hard_idx])), 4)
        res["hard_L4_5_pass_at_k"] = round(float(np.mean([pass_at_k_unbiased(n_samples, counts[i], n_samples) for i in hard_idx])), 4)
    if ent_toks > 0:
        res["sample_mean_entropy"] = round(ent_sum / ent_toks, 4)
        res["entropy_valid_tokens"] = ent_toks
    return res


@torch.inference_mode()
def eval_code_suite(model, tok, he_items, mbpp_items, k, batch_size, device):
    tok.padding_side = "left"

    def run_set(prompts, make_script_fn, measure_entropy=False):
        flat_p = [p for p in prompts for _ in range(k)]
        flat_out = []
        ent_sum, ent_toks = 0.0, 0
        for st in range(0, len(flat_p), batch_size):
            enc = tok(flat_p[st : st + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
            in_len = enc["input_ids"].shape[1]
            out = model.generate(
                **enc,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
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
    return {"humaneval_plus": r_he, "mbpp_plus": r_mbpp}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda"
    t0 = time.time()
    m2_base_id = "Qwen/Qwen3-1.7B-Base"

    # 1. Load saved adapters from HF Hub
    adapter_files = {
        "math_15b_alltok": "adapters/r1_alltok_direct_opd_s42.pt",
        "math_15b_fork": "adapters/r1_fork_compiler_s42.pt",
        "math_7b_alltok": "adapters/r1_7b_alltok_direct_opd_s42.pt",
        "math_7b_fork_2r": "adapters/r1_7b_fork_2round_moving_s42.pt",
        "code_7b_alltok": "adapters/r1_code_alltok_direct_opd_s42.pt",
        "code_7b_fork_2r": "adapters/r1_code_fork_2round_moving_s42.pt",
    }
    adapters = {}
    for name, repo_path in adapter_files.items():
        local_p = hf_hub_download(args.hf_repo, repo_path, repo_type="dataset")
        adapters[name] = torch.load(local_p, map_location="cpu", weights_only=True)
        print(f"[Loaded adapter] {name} ({len(adapters[name])} modules) from {repo_path}", flush=True)

    # 2. Geometric Interference Diagnostics
    print("\n[Geometry] Computing Math vs. Code interference diagnostics + Gaussian null...", flush=True)
    geometry = {
        "alltok_15b_vs_code_alltok": compute_pair_geometry(adapters["math_15b_alltok"], adapters["code_7b_alltok"]),
        "alltok_7b_vs_code_alltok": compute_pair_geometry(adapters["math_7b_alltok"], adapters["code_7b_alltok"]),
        "fork_15b_vs_code_fork_2r": compute_pair_geometry(adapters["math_15b_fork"], adapters["code_7b_fork_2r"]),
        "fork_7b_2r_vs_code_fork_2r": compute_pair_geometry(adapters["math_7b_fork_2r"], adapters["code_7b_fork_2r"]),
        "hybrid_fork_15b_vs_code_alltok": compute_pair_geometry(adapters["math_15b_fork"], adapters["code_7b_alltok"]),
        "random_gaussian_rank1_null": compute_random_gaussian_null(adapters["math_15b_fork"], n_trials=10, seed=args.seed),
    }
    for k, v in geometry.items():
        print(
            f"  [Geo {k}] mat_cos={v['matrix_abs_cos_mean']:.6f} | "
            f"u_cos={v['principal_u_abs_cos_mean']:.5f} | v_cos={v['principal_v_abs_cos_mean']:.5f} | "
            f"frob_m={v.get('total_frob_math', '-')} frob_c={v.get('total_frob_code', '-')}",
            flush=True,
        )

    # Load previous results if resuming
    behavioral = {}
    try:
        prev = hf_hub_download(args.hf_repo, "evals/capstone_probe_a_policy_algebra.json", repo_type="dataset")
        behavioral = json.load(open(prev)).get("behavioral_composition", {})
        print(f"[Resume] Loaded {len(behavioral)} completed variants: {list(behavioral.keys())}", flush=True)
    except Exception:
        pass

    def upload_report():
        sec = time.time() - t0
        rep = {
            "eval_name": "capstone_probe_a_policy_algebra",
            "base_model": m2_base_id,
            "adapter_sources": adapter_files,
            "total_wall_sec": round(sec, 1),
            "estimated_a100_cost_usd": round((sec / 3600.0) * 2.50, 3),
            "geometry_diagnostics": geometry,
            "behavioral_composition": behavioral,
        }
        out_f = "/tmp/capstone_probe_a_policy_algebra.json"
        with open(out_f, "w") as f:
            json.dump(rep, f, indent=2)
        HfApi().upload_file(
            path_or_fileobj=out_f,
            path_in_repo="evals/capstone_probe_a_policy_algebra.json",
            repo_id=args.hf_repo,
            repo_type="dataset",
        )
        return rep

    upload_report()

    # 3. Load Benchmarks (exact same splits as Phase 2B & Phase 6)
    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_lvl = defaultdict(list)
    for row in m500:
        by_lvl[int(row["level"])].append(row)
    m500_sel = [r for lvl in sorted(by_lvl) for r in by_lvl[lvl][:30]]
    m500_prompts = [format_math_prompt(r["problem"]) for r in m500_sel]
    m500_golds = [r["answer"] for r in m500_sel]
    m500_levels = [int(r["level"]) for r in m500_sel]

    amc = load_dataset("math-ai/amc23", split="test")
    amc_prompts = [format_math_prompt(r["question"]) for r in amc]
    amc_golds = [str(r["answer"]) for r in amc]

    he_items = list(load_dataset("evalplus/humanevalplus", split="test"))
    mbpp_plus = list(load_dataset("evalplus/mbppplus", split="test"))
    rng = random.Random(args.seed)
    mbpp_eval = list(mbpp_plus)
    rng.shuffle(mbpp_eval)
    mbpp_items = mbpp_eval[:120]

    # 4. Load base model & keep pristine CPU weights
    tok = AutoTokenizer.from_pretrained(m2_base_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        m2_base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    model.eval()
    model.config.use_cache = True
    linears, base_weights_cpu = collect_target_linears(model)
    print(f"[Model] Loaded {m2_base_id}, tracked {len(linears)} target linear layers for pristine in-place composition.", flush=True)

    # 5. Composed Variants
    specs = [
        (
            "sum_alltok_15b_1.0_code_1.0",
            "Control (All-Token Sum): r1_alltok_direct_opd (1.0) + r1_code_alltok_direct_opd (1.0)",
            [(adapters["math_15b_alltok"], 1.0), (adapters["code_7b_alltok"], 1.0)],
        ),
        (
            "sum_fork_15b_1.0_code_1.0",
            "Fork-Compiled Sum A: r1_fork_compiler (1.0) + r1_code_fork_2round_moving (1.0)",
            [(adapters["math_15b_fork"], 1.0), (adapters["code_7b_fork_2r"], 1.0)],
        ),
        (
            "sum_fork_7b_1.0_code_1.0",
            "Fork-Compiled Sum B (7B+7B): r1_7b_fork_2round_moving (1.0) + r1_code_fork_2round_moving (1.0)",
            [(adapters["math_7b_fork_2r"], 1.0), (adapters["code_7b_fork_2r"], 1.0)],
        ),
        (
            "sum_hybrid_fork15b_1.5_code_alltok_1.0",
            "Hybrid Best-of-Each: r1_fork_compiler (1.5) + r1_code_alltok_direct_opd (1.0)",
            [(adapters["math_15b_fork"], 1.5), (adapters["code_7b_alltok"], 1.0)],
        ),
    ]

    for key, desc, comps in specs:
        if key in behavioral:
            print(f"[Skip] {key} already completed.", flush=True)
            continue
        ts = time.time()
        print(f"\n[Eval {key}] {desc}", flush=True)
        apply_composed_adapters(linears, base_weights_cpu, comps, device)

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        r_m500 = eval_math_benchmark(model, tok, m500_prompts, m500_golds, m500_levels, 8, 768, args.batch_size, device, measure_entropy=True)
        r_amc = eval_math_benchmark(model, tok, amc_prompts, amc_golds, None, 16, 768, args.batch_size, device, measure_entropy=False)

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        r_code = eval_code_suite(model, tok, he_items, mbpp_items, 8, args.batch_size, device)

        esec = round(time.time() - ts, 1)
        behavioral[key] = {
            "description": desc,
            "math500": r_m500,
            "amc23": r_amc,
            "humaneval_plus": r_code["humaneval_plus"],
            "mbpp_plus": r_code["mbpp_plus"],
            "eval_sec": esec,
        }
        print(
            f"  -> {key} ({esec}s): "
            f"MATH500={r_m500['avg_at_k']:.3f}/{r_m500['pass_at_k']:.3f} (Hard {r_m500['hard_L4_5_avg_at_k']:.3f}, H={r_m500.get('sample_mean_entropy', 0):.3f}) | "
            f"AMC23={r_amc['avg_at_k']:.3f}/{r_amc['pass_at_k']:.3f} | "
            f"HE+={r_code['humaneval_plus']['avg_at_k']:.3f}/{r_code['humaneval_plus']['pass_at_k']:.3f} (H={r_code['humaneval_plus'].get('sample_mean_entropy', 0):.3f}) | "
            f"MBPP+={r_code['mbpp_plus']['avg_at_k']:.3f}/{r_code['mbpp_plus']['pass_at_k']:.3f}",
            flush=True,
        )
        upload_report()

    rep = upload_report()
    print("\n=== CAPSTONE_PROBE_A_JSON_BEGIN ===")
    print(json.dumps(rep, indent=2))
    print("=== CAPSTONE_PROBE_A_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
