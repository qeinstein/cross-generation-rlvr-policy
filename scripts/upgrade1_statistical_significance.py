#!/usr/bin/env python3
"""
Stage U1 — Exact Statistical Significance & 95% CIs (Local CPU, Zero Fabrication):
Inspects results/evals/*.json across 1.7B, 0.6B, 4B, Code (Base & Instruct), and OLMo 3 7B.
- Where per-problem arrays ('per_problem_correct') exist for BOTH models in a comparison:
  computes 10,000-resample paired bootstrap 95% CIs, two-sided paired permutation p-values (10,000 flips),
  and McNemar's exact two-sided binomial p-value on discordant binary Pass@k outcomes.
- Where either model in a legacy JSON lacks per-problem arrays:
  reports exact Wilson 95% CIs, Newcombe-Wilson difference 95% CIs, and two-proportion z-test p-values,
  explicitly tagging 'test_type': 'wilson_95ci_and_two_proportion_z_no_per_problem_array' (ZERO fabrication).

Automatically picks up Stage U2, U3a, U3b, and U4a/b/c JSONs when re-run in Stage U5.
Saves to results/evals/upgrade1_statistical_significance.json.
"""

import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "results/evals/upgrade1_statistical_significance.json"


def load_opt(rel: str) -> dict | None:
    p = ROOT / rel
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return None


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def two_sided_z_pval(p1: float, n1: int, p2: float, n2: int) -> float:
    x1, x2 = p1 * n1, p2 * n2
    p_pool = (x1 + x2) / max(1, n1 + n2)
    se = math.sqrt(max(1e-15, p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)))
    if p_pool <= 0.0 or p_pool >= 1.0:
        return 1.0
    z = abs(p1 - p2) / se
    return max(0.0, min(1.0, 2.0 * (1.0 - norm_cdf(z))))


def wilson_ci(p: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = max(0.0, min(1.0, p))
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 5), round(min(1.0, center + half), 5))


def newcombe_diff_ci(p1: float, n1: int, p2: float, n2: int) -> tuple[float, float]:
    l1, u1 = wilson_ci(p1, n1)
    l2, u2 = wilson_ci(p2, n2)
    diff = p1 - p2
    low = diff - math.sqrt(max(0.0, (p1 - l1) ** 2 + (u2 - p2) ** 2))
    high = diff + math.sqrt(max(0.0, (u1 - p1) ** 2 + (p2 - l2) ** 2))
    return (round(low, 5), round(high, 5))


def mcnemar_exact_pval(b10: int, b01: int) -> float:
    """Exact two-sided binomial test p-value on discordant pairs n = b10 + b01 under p=0.5."""
    n = b10 + b01
    if n == 0:
        return 1.0
    k = min(b10, b01)
    # Sum_{i=0}^{k} C(n, i) * 0.5^n * 2
    log2_n = n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_pmf = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2_n
        tail += math.exp(log_pmf)
    return round(min(1.0, 2.0 * tail), 6)


def pass_at_k_vec(counts: np.ndarray, n_samples: int, k: int) -> np.ndarray:
    out = np.zeros(len(counts), dtype=np.float64)
    for idx, c in enumerate(counts):
        c_int = int(c)
        if n_samples - c_int < k:
            out[idx] = 1.0
        else:
            out[idx] = 1.0 - float(np.prod(1.0 - k / np.arange(n_samples - c_int + 1, n_samples + 1)))
    return out


def paired_test(vec_a: np.ndarray, vec_b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict:
    assert len(vec_a) == len(vec_b), f"Length mismatch: {len(vec_a)} vs {len(vec_b)}"
    rng = np.random.default_rng(seed)
    n = len(vec_a)
    diff = vec_a - vec_b
    obs = float(np.mean(diff))

    # 10,000-resample paired bootstrap
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[boot_idx].mean(axis=1)
    ci_low, ci_high = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    # 10,000-resample two-sided paired sign-flip permutation test
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, n))
    perm_means = (diff[None, :] * signs).mean(axis=1)
    p_perm = float((np.sum(np.abs(perm_means) >= abs(obs) - 1e-12) + 1) / (n_boot + 1))

    out = {
        "test_type": "paired_bootstrap_10k_and_sign_permutation",
        "n_problems": n,
        "mean_a": round(float(np.mean(vec_a)), 5),
        "mean_b": round(float(np.mean(vec_b)), 5),
        "diff_a_minus_b": round(obs, 5),
        "bootstrap_95ci": [round(ci_low, 5), round(ci_high, 5)],
        "paired_permutation_p_two_sided": round(p_perm, 6),
    }
    # If binary {0, 1} outcomes, also add exact McNemar test
    if np.all(np.isin(vec_a, [0.0, 1.0])) and np.all(np.isin(vec_b, [0.0, 1.0])):
        b10 = int(np.sum((vec_a == 1.0) & (vec_b == 0.0)))
        b01 = int(np.sum((vec_a == 0.0) & (vec_b == 1.0)))
        out["discordant_a1_b0"] = b10
        out["discordant_a0_b1"] = b01
        out["mcnemar_exact_p_two_sided"] = mcnemar_exact_pval(b10, b01)
    return out


def unpaired_scalar_test(p_a: float, p_b: float, n_problems: int, n_samples: int, is_binary_passk: bool) -> dict:
    # Strictly problem-level N (never correlated rollout-level N*k!)
    ci_a_prob = wilson_ci(p_a, n_problems)
    ci_b_prob = wilson_ci(p_b, n_problems)
    diff_ci_prob = newcombe_diff_ci(p_a, n_problems, p_b, n_problems)
    p_z_prob = two_sided_z_pval(p_a, n_problems, p_b, n_problems)

    return {
        "test_type": "wilson_95ci_and_two_proportion_z_problem_level_only_no_per_problem_array",
        "n_problems": n_problems,
        "n_samples_per_problem": n_samples,
        "val_a": round(p_a, 5),
        "val_b": round(p_b, 5),
        "diff_a_minus_b": round(p_a - p_b, 5),
        "wilson_95ci_a_problem_n": list(ci_a_prob),
        "wilson_95ci_b_problem_n": list(ci_b_prob),
        "newcombe_diff_95ci_problem_n": list(diff_ci_prob),
        "two_prop_z_p_problem_n": round(p_z_prob, 6),
    }


def compare_entry(entry_a: dict, entry_b: dict, metric: str = "avg", k_eval: int | None = None, seed: int = 42) -> dict:
    n_prob = int(entry_a.get("n_problems", entry_b.get("n_problems", 150)))
    n_samp = int(entry_a.get("n_samples", entry_b.get("n_samples", 8)))
    pp_a = entry_a.get("per_problem_correct")
    pp_b = entry_b.get("per_problem_correct")

    if pp_a is not None and pp_b is not None and len(pp_a) == len(pp_b):
        arr_a = np.array(pp_a, dtype=np.float64)
        arr_b = np.array(pp_b, dtype=np.float64)
        if metric == "avg":
            return paired_test(arr_a / n_samp, arr_b / n_samp, seed=seed)
        elif metric == "pass_at_k":
            kk = k_eval or n_samp
            va = pass_at_k_vec(arr_a, n_samp, kk)
            vb = pass_at_k_vec(arr_b, n_samp, kk)
            return paired_test(va, vb, seed=seed)

    # Scalar fallback (zero fabrication)
    if metric == "avg":
        pa = float(entry_a.get("avg_at_k", entry_a.get("avg")))
        pb = float(entry_b.get("avg_at_k", entry_b.get("avg")))
        return unpaired_scalar_test(pa, pb, n_prob, n_samp, is_binary_passk=False)
    else:
        kk = k_eval or n_samp
        pa = float(entry_a["curve"][f"pass@{kk}"]) if "curve" in entry_a else float(entry_a["pass_at_k"])
        pb = float(entry_b["curve"][f"pass@{kk}"]) if "curve" in entry_b else float(entry_b["pass_at_k"])
        return unpaired_scalar_test(pa, pb, n_prob, n_samp, is_binary_passk=True)


def main():
    out = {
        "eval_name": "upgrade1_statistical_significance",
        "methodology": {
            "paired_when_per_problem_present": "10,000-resample paired bootstrap 95% CI + 10,000-flip two-sided paired sign-permutation p-value + McNemar exact two-sided binomial p-value on binary Pass@k",
            "unpaired_when_scalar_only": "Exact Wilson 95% CI + Newcombe-Wilson difference 95% CI + two-proportion two-sided z-test (zero synthetic per-problem arrays)",
        },
        "paired_comparisons": {},
        "scalar_comparisons": {},
    }

    # --- 1. Exact PAIRED comparisons on 1.7B Pass@64 & Hard32 ---
    p64_sup = load_opt("results/evals/pass64_support_gate.json")["results"]
    p64_mis = load_opt("results/evals/pass64_missing_gate.json")["results"]
    p64_ctl = load_opt("results/evals/job1a_pass64_controls.json")["results"]
    p64_2b = load_opt("results/evals/job2b_pass64_compare.json")["results"]

    m_17b_fork15 = p64_ctl["r1_fork_compiler_a1.5"]["amc23_k64"]
    m_17b_fork10 = p64_mis["r1_fork_compiler_a1.0"]["amc23_k64"]
    m_17b_alltok = p64_ctl["r1_alltok_direct_opd_a1.0"]["amc23_k64"]
    m_17b_base = p64_sup["hub:Qwen/Qwen3-1.7B-Base"]["amc23_k64"]
    m_17b_relex = p64_sup["ckpt:qwen3_relex_25_s42/final"]["amc23_k64"]
    m_17b_on_dir = p64_sup["ckpt:qwen3_direct_opd_25_s42/final"]["amc23_k64"]
    m_17b_on_res = p64_mis["ckpt:qwen3_res_opd_25_s42/final"]["amc23_k64"]

    out["paired_comparisons"]["1.7B_amc23_k64"] = {
        "r1_fork_a1.5_vs_base_avg64": compare_entry(m_17b_fork15, m_17b_base, "avg"),
        "r1_fork_a1.5_vs_base_pass64": compare_entry(m_17b_fork15, m_17b_base, "pass_at_k", 64),
        "r1_fork_a1.5_vs_online_res_opd_pass64": compare_entry(m_17b_fork15, m_17b_on_res, "pass_at_k", 64),
        "r1_fork_a1.5_vs_online_direct_opd_avg64": compare_entry(m_17b_fork15, m_17b_on_dir, "avg"),
        "r1_fork_a1.5_vs_relex_avg64": compare_entry(m_17b_fork15, m_17b_relex, "avg"),
        "r1_7b_fork_2r_vs_r1_7b_alltok_hard_L4_5_pass32": compare_entry(
            p64_2b["r1_7b_fork_2round_moving_a1.0"]["math500_hard_L4_5"],
            p64_2b["r1_7b_alltok_direct_opd_a1.0"]["math500_hard_L4_5"],
            "pass_at_k", 32,
        ),
    }

    # --- 2. Exact PAIRED comparisons on 0.6B Pass@64 & Hard32 ---
    p64_06b = load_opt("results/evals/job3_06b_pass64_compare.json")["results"]
    out["paired_comparisons"]["0.6B_amc23_k64_and_hard32"] = {
        "r1_fork_2r_vs_base_amc23_avg64": compare_entry(p64_06b["r1_7b_to_06b_fork_2round_moving_a1.0"]["amc23"], p64_06b["qwen3_06b_base"]["amc23"], "avg"),
        "r1_fork_2r_vs_base_amc23_pass64": compare_entry(p64_06b["r1_7b_to_06b_fork_2round_moving_a1.0"]["amc23"], p64_06b["qwen3_06b_base"]["amc23"], "pass_at_k", 64),
        "r1_fork_2r_vs_online_direct_opd_amc23_avg64": compare_entry(p64_06b["r1_7b_to_06b_fork_2round_moving_a1.0"]["amc23"], p64_06b["online_7b_to_06b_direct_opd_25_s42"]["amc23"], "avg"),
        "r1_fork_2r_vs_online_direct_opd_amc23_pass64": compare_entry(p64_06b["r1_7b_to_06b_fork_2round_moving_a1.0"]["amc23"], p64_06b["online_7b_to_06b_direct_opd_25_s42"]["amc23"], "pass_at_k", 64),
        "r1_fork_2r_vs_relex_amc23_pass64": compare_entry(p64_06b["r1_7b_to_06b_fork_2round_moving_a1.0"]["amc23"], p64_06b["qwen3_06b_relex_25_s42"]["amc23"], "pass_at_k", 64),
        "r1_alltok_vs_online_direct_opd_amc23_pass64": compare_entry(p64_06b["r1_7b_to_06b_alltok_direct_opd_a1.0"]["amc23"], p64_06b["online_7b_to_06b_direct_opd_25_s42"]["amc23"], "pass_at_k", 64),
        "r1_fork_2r_vs_base_hard32_avg": compare_entry(p64_06b["r1_7b_to_06b_fork_2round_moving_a1.0"]["math500_hard_L4_5"], p64_06b["qwen3_06b_base"]["math500_hard_L4_5"], "avg"),
        "r1_fork_2r_vs_online_direct_opd_hard32_avg": compare_entry(p64_06b["r1_7b_to_06b_fork_2round_moving_a1.0"]["math500_hard_L4_5"], p64_06b["online_7b_to_06b_direct_opd_25_s42"]["math500_hard_L4_5"], "avg"),
    }

    # Exact PAIRED 0.6B baselines (RELEX vs Online Direct-OPD vs Base on MATH-500 & GSM8K)
    j3_base = load_opt("results/evals/job3_06b_baselines_eval.json")["results"]
    j3b = load_opt("results/evals/job3b_06b_offline_suite.json")["variants"]
    out["paired_comparisons"]["0.6B_baselines_math500_gsm8k"] = {
        "relex_vs_base_math500_avg8": compare_entry(j3_base["ckpt:qwen3_06b_relex_25_s42/final"]["math500"], j3_base["hub:Qwen/Qwen3-0.6B-Base"]["math500"], "avg"),
        "relex_vs_online_direct_opd_math500_avg8": compare_entry(j3_base["ckpt:qwen3_06b_relex_25_s42/final"]["math500"], j3_base["ckpt:online_7b_to_06b_direct_opd_25_s42/final"]["math500"], "avg"),
        "relex_vs_online_direct_opd_gsm8k_avg4": compare_entry(j3_base["ckpt:qwen3_06b_relex_25_s42/final"]["gsm8k"], j3_base["ckpt:online_7b_to_06b_direct_opd_25_s42/final"]["gsm8k"], "avg"),
    }

    # --- 3. Legacy Scalar Comparisons (Zero Fabrication: Wilson + Two-Prop z) ---
    # 0.6B Offline Suite vs Baselines
    r06_f2r = j3b["r1_7b_to_06b_fork_2round_moving_a1.0"]["eval"]
    out["scalar_comparisons"]["0.6B_offline_math500_gsm8k"] = {
        "r1_fork_2r_vs_base_math500_avg8": compare_entry(r06_f2r["math500"], j3_base["hub:Qwen/Qwen3-0.6B-Base"]["math500"], "avg"),
        "r1_fork_2r_vs_online_direct_opd_math500_avg8": compare_entry(r06_f2r["math500"], j3_base["ckpt:online_7b_to_06b_direct_opd_25_s42/final"]["math500"], "avg"),
        "r1_fork_2r_vs_relex_math500_avg8": compare_entry(r06_f2r["math500"], j3_base["ckpt:qwen3_06b_relex_25_s42/final"]["math500"], "avg"),
        "r1_fork_2r_vs_relex_gsm8k_avg4": compare_entry(r06_f2r["gsm8k"], j3_base["ckpt:qwen3_06b_relex_25_s42/final"]["gsm8k"], "avg"),
        "r1_fork_2r_vs_online_direct_opd_gsm8k_avg4": compare_entry(r06_f2r["gsm8k"], j3_base["ckpt:online_7b_to_06b_direct_opd_25_s42/final"]["gsm8k"], "avg"),
    }

    # 4B Offline Suite vs Baselines
    p5a_base = load_opt("results/evals/phase5a_4b_baselines_eval.json")["results"]
    p5a_off = load_opt("results/evals/phase5a_4b_offline_suite.json")["variants"]
    p5a_p64 = load_opt("results/evals/phase5a_4b_pass64.json")["results"]
    out["scalar_comparisons"]["4B_math500_aime_pass64"] = {
        "r1_fork_2r_vs_base_math500_avg8": compare_entry(p5a_off["r1_14b_to_4b_fork_2round_moving_a1.0"]["eval"]["math500"], p5a_off["qwen3_4b_base"]["eval"]["math500"], "avg"),
        "r1_fork_2r_vs_relex_math500_avg8": compare_entry(p5a_off["r1_14b_to_4b_fork_2round_moving_a1.0"]["eval"]["math500"], p5a_base["qwen3_4b_relex_25_s42"]["math500"], "avg"),
        "r1_fork_2r_vs_relex_hard_L4_5_avg8": unpaired_scalar_test(
            p5a_off["r1_14b_to_4b_fork_2round_moving_a1.0"]["eval"]["math500"]["hard_L4_5_avg_at_k"],
            p5a_base["qwen3_4b_relex_25_s42"]["math500"]["hard_L4_5_avg_at_k"],
            60, 8, False,
        ),
        "r1_fork_a1.0_vs_relex_aime25_26_avg8": compare_entry(p5a_off["r1_14b_to_4b_fork_compiler_a1.0"]["eval"]["aime_25_26"], p5a_base["qwen3_4b_relex_25_s42"]["aime_25_26"], "avg"),
        "r1_fork_a1.0_vs_alltok_amc23_pass64": compare_entry(p5a_p64["r1_14b_to_4b_fork_compiler_a1.0"]["amc23"], p5a_p64["r1_14b_to_4b_alltok_direct_opd_a1.0"]["amc23"], "pass_at_k", 64),
    }

    # Code (Phase 6)
    p6 = load_opt("results/evals/phase6_code_migration.json")
    p6_p64 = load_opt("results/evals/phase6_code_pass64.json")["results"]
    out["scalar_comparisons"]["Code_1.7B_Base_humaneval_mbpp"] = {
        "r1_alltok_vs_base_he_avg8": compare_entry(p6["offline"]["r1_code_alltok_direct_opd_a1.0"]["eval"]["humaneval_plus"], p6["baselines"]["qwen3_17b_base"]["humaneval_plus"], "avg"),
        "r1_alltok_vs_online_direct_opd_he_avg8": compare_entry(p6["offline"]["r1_code_alltok_direct_opd_a1.0"]["eval"]["humaneval_plus"], p6["online"]["online_code_direct_opd_25_s42"]["humaneval_plus"], "avg"),
        "r1_alltok_vs_relex_he_avg8": compare_entry(p6["offline"]["r1_code_alltok_direct_opd_a1.0"]["eval"]["humaneval_plus"], p6["baselines"]["code_relex_25_s42"]["humaneval_plus"], "avg"),
        "r1_alltok_vs_online_direct_opd_mbpp_avg8": compare_entry(p6["offline"]["r1_code_alltok_direct_opd_a1.0"]["eval"]["mbpp_plus"], p6["online"]["online_code_direct_opd_25_s42"]["mbpp_plus"], "avg"),
        "r1_fork_2r_vs_online_direct_opd_mbpp_avg8": compare_entry(p6["offline"]["r1_code_fork_2round_moving_a1.0"]["eval"]["mbpp_plus"], p6["online"]["online_code_direct_opd_25_s42"]["mbpp_plus"], "avg"),
        "r1_alltok_vs_online_direct_opd_he_pass64": compare_entry(p6_p64["r1_code_alltok_direct_opd_a1.0"], p6_p64["online_code_direct_opd_25_s42"], "pass_at_k", 64),
    }

    # --- 4. Auto-include U2 (Code Instruct) & U4 (OLMo 3 7B) if available (Stage U5 re-run) ---
    u2 = load_opt("results/evals/upgrade2_code_instruct_ablation.json")
    if u2 and "variants" in u2:
        vs = u2["variants"]
        if "qwen3_17b_instruct_base" in vs and "r1_code_inst_alltok_direct_opd_a1.0" in vs:
            b_ev = vs["qwen3_17b_instruct_base"].get("eval", vs["qwen3_17b_instruct_base"])
            a_ev = vs["r1_code_inst_alltok_direct_opd_a1.0"].get("eval", vs["r1_code_inst_alltok_direct_opd_a1.0"])
            u2_comp = {
                "r1_alltok_vs_base_he_avg8": compare_entry(a_ev["humaneval_plus"], b_ev["humaneval_plus"], "avg"),
                "r1_alltok_vs_base_mbpp_avg8": compare_entry(a_ev["mbpp_plus"], b_ev["mbpp_plus"], "avg"),
            }
            for fk in ["r1_code_inst_fork_2round_moving_a1.0", "r1_code_inst_fork_compiler_a1.5", "r1_code_inst_fork_compiler_a1.0"]:
                if fk in vs:
                    f_ev = vs[fk].get("eval", vs[fk])
                    u2_comp[f"{fk}_vs_alltok_he_avg8"] = compare_entry(f_ev["humaneval_plus"], a_ev["humaneval_plus"], "avg")
                    u2_comp[f"{fk}_vs_alltok_mbpp_avg8"] = compare_entry(f_ev["mbpp_plus"], a_ev["mbpp_plus"], "avg")
                    if "pass64" in u2 and fk in u2["pass64"] and "r1_code_inst_alltok_direct_opd_a1.0" in u2["pass64"]:
                        u2_comp[f"{fk}_vs_alltok_he_pass64"] = compare_entry(u2["pass64"][fk], u2["pass64"]["r1_code_inst_alltok_direct_opd_a1.0"], "pass_at_k", 64)
            out["paired_comparisons"]["U2_Code_Instruct_1.7B"] = u2_comp

    # --- 4b. Auto-include U3a & U3b exact problem-level paired tests (pooled s123+s456 & per-seed) ---
    u3a = load_opt("results/evals/upgrade3a_multiseed_06b_code.json")
    if u3a:
        u3_comp = {}
        m06_f = u3a["math_06b"]["r1_7b_to_06b_fork_2round_moving_a1.0"]
        m06_a = u3a["math_06b"]["r1_7b_to_06b_alltok_direct_opd_a1.0"]

        # Per-seed s123 and s456 on 0.6B Math
        for sk in ["s123", "s456"]:
            if sk in m06_f and sk in m06_a:
                u3_comp[f"0.6B_{sk}_fork2r_vs_alltok_math500_avg8"] = compare_entry(m06_f[sk]["math500"], m06_a[sk]["math500"], "avg")
                u3_comp[f"0.6B_{sk}_fork2r_vs_alltok_gsm8k_avg4"] = compare_entry(m06_f[sk]["gsm8k"], m06_a[sk]["gsm8k"], "avg")
                u3_comp[f"0.6B_{sk}_fork2r_vs_base_math500_avg8"] = compare_entry(m06_f[sk]["math500"], j3_base["hub:Qwen/Qwen3-0.6B-Base"]["math500"], "avg")
                u3_comp[f"0.6B_{sk}_fork2r_vs_online_direct_opd_math500_avg8"] = compare_entry(m06_f[sk]["math500"], j3_base["ckpt:online_7b_to_06b_direct_opd_25_s42/final"]["math500"], "avg")
                u3_comp[f"0.6B_{sk}_fork2r_vs_relex_gsm8k_avg4"] = compare_entry(m06_f[sk]["gsm8k"], j3_base["ckpt:qwen3_06b_relex_25_s42/final"]["gsm8k"], "avg")

        # Pooled s123 + s456 (averaging per-problem pass rates across seeds 123 & 456 for each problem i, exact 1-to-1 alignment!)
        if "s123" in m06_f and "s456" in m06_f and "s123" in m06_a and "s456" in m06_a:
            def pool_avg_vec(e1: dict, e2: dict) -> np.ndarray:
                assert e1["n_problems"] == e2["n_problems"] and len(e1["per_problem_correct"]) == len(e2["per_problem_correct"])
                v1 = np.array(e1["per_problem_correct"], dtype=np.float64) / float(e1["n_samples"])
                v2 = np.array(e2["per_problem_correct"], dtype=np.float64) / float(e2["n_samples"])
                return 0.5 * (v1 + v2)

            f_m500 = pool_avg_vec(m06_f["s123"]["math500"], m06_f["s456"]["math500"])
            a_m500 = pool_avg_vec(m06_a["s123"]["math500"], m06_a["s456"]["math500"])
            b_m500 = np.array(j3_base["hub:Qwen/Qwen3-0.6B-Base"]["math500"]["per_problem_correct"], dtype=np.float64) / 8.0
            o_m500 = np.array(j3_base["ckpt:online_7b_to_06b_direct_opd_25_s42/final"]["math500"]["per_problem_correct"], dtype=np.float64) / 8.0
            r_m500 = np.array(j3_base["ckpt:qwen3_06b_relex_25_s42/final"]["math500"]["per_problem_correct"], dtype=np.float64) / 8.0

            f_gsm = pool_avg_vec(m06_f["s123"]["gsm8k"], m06_f["s456"]["gsm8k"])
            a_gsm = pool_avg_vec(m06_a["s123"]["gsm8k"], m06_a["s456"]["gsm8k"])
            b_gsm = np.array(j3_base["hub:Qwen/Qwen3-0.6B-Base"]["gsm8k"]["per_problem_correct"], dtype=np.float64) / 4.0
            o_gsm = np.array(j3_base["ckpt:online_7b_to_06b_direct_opd_25_s42/final"]["gsm8k"]["per_problem_correct"], dtype=np.float64) / 4.0
            r_gsm = np.array(j3_base["ckpt:qwen3_06b_relex_25_s42/final"]["gsm8k"]["per_problem_correct"], dtype=np.float64) / 4.0

            u3_comp["0.6B_pooled_s123_s456_fork2r_vs_base_math500_avg8"] = paired_test(f_m500, b_m500)
            u3_comp["0.6B_pooled_s123_s456_fork2r_vs_online_direct_opd_math500_avg8"] = paired_test(f_m500, o_m500)
            u3_comp["0.6B_pooled_s123_s456_fork2r_vs_relex_math500_avg8"] = paired_test(f_m500, r_m500)
            u3_comp["0.6B_pooled_s123_s456_fork2r_vs_alltok_math500_avg8"] = paired_test(f_m500, a_m500)
            u3_comp["0.6B_pooled_s123_s456_fork2r_vs_base_gsm8k_avg4"] = paired_test(f_gsm, b_gsm)
            u3_comp["0.6B_pooled_s123_s456_fork2r_vs_online_direct_opd_gsm8k_avg4"] = paired_test(f_gsm, o_gsm)
            u3_comp["0.6B_pooled_s123_s456_fork2r_vs_relex_gsm8k_avg4"] = paired_test(f_gsm, r_gsm)
            u3_comp["0.6B_pooled_s123_s456_fork2r_vs_alltok_gsm8k_avg4"] = paired_test(f_gsm, a_gsm)

        c17_f = u3a["code_17b"]["r1_code_fork_2round_moving_a1.0"]
        c17_a = u3a["code_17b"]["r1_code_alltok_direct_opd_a1.0"]
        if "s123" in c17_f and "s123" in c17_a:
            u3_comp["Code_s123_alltok_vs_fork2r_he_avg8"] = compare_entry(c17_a["s123"]["humaneval_plus"], c17_f["s123"]["humaneval_plus"], "avg")
            u3_comp["Code_s123_fork2r_vs_alltok_mbpp_avg8"] = compare_entry(c17_f["s123"]["mbpp_plus"], c17_a["s123"]["mbpp_plus"], "avg")
        if u3_comp:
            out["paired_comparisons"]["U3a_Multiseed_Paired"] = u3_comp

    u3b = load_opt("results/evals/upgrade3b_multiseed_4b.json")
    if u3b:
        m4_f2 = u3b["math_4b"]["r1_14b_to_4b_fork_2round_moving_a1.0"]
        m4_al = u3b["math_4b"]["r1_14b_to_4b_alltok_direct_opd_a1.0"]
        if "s123" in m4_f2 and "s123" in m4_al:
            out["paired_comparisons"]["U3b_4B_Paired_s123"] = {
                "4B_s123_fork2r_vs_alltok_math500_avg8": compare_entry(m4_f2["s123"]["math500"], m4_al["s123"]["math500"], "avg"),
                "4B_s123_fork2r_vs_alltok_amc23_avg16": compare_entry(m4_f2["s123"]["amc23"], m4_al["s123"]["amc23"], "avg"),
            }

    u4a = load_opt("results/evals/upgrade4a_olmo3_offline.json")
    u4b = load_opt("results/evals/upgrade4b_olmo3_relex.json")
    u4c = load_opt("results/evals/upgrade4c_olmo3_online_and_pass64.json")
    if u4a and "variants" in u4a:
        va = u4a["variants"]
        u4_comp = {}
        base_s2 = va.get("olmo3_stage2_base", {}).get("eval", va.get("olmo3_stage2_base", {}))
        best_fk_key = "r1_olmo3_fork_2round_moving_a1.0" if "r1_olmo3_fork_2round_moving_a1.0" in va else "r1_olmo3_fork_compiler_a1.0"
        if best_fk_key in va and base_s2:
            fk_ev = va[best_fk_key].get("eval", va[best_fk_key])
            u4_comp[f"{best_fk_key}_vs_stage2_base_math500_avg8"] = compare_entry(fk_ev["math500"], base_s2["math500"], "avg")
            if u4b and "results" in u4b and "olmo3_s2_relex_25_s42" in u4b["results"]:
                rx_ev = u4b["results"]["olmo3_s2_relex_25_s42"]
                u4_comp[f"{best_fk_key}_vs_relex_math500_avg8"] = compare_entry(fk_ev["math500"], rx_ev["math500"], "avg")
            if u4c and "online_eval" in u4c:
                on_ev = u4c["online_eval"]
                u4_comp[f"{best_fk_key}_vs_online_direct_opd_math500_avg8"] = compare_entry(fk_ev["math500"], on_ev["math500"], "avg")
        if u4c and "pass64" in u4c:
            p64_o = u4c["pass64"]
            for k1 in ["r1_olmo3_fork_compiler_a1.0", "r1_olmo3_fork_compiler_a1.5", "r1_olmo3_fork_2round_moving_a1.0"]:
                if k1 in p64_o and "r1_olmo3_alltok_direct_opd_a1.0" in p64_o:
                    u4_comp[f"{k1}_vs_alltok_amc23_pass64"] = compare_entry(p64_o[k1]["amc23"], p64_o["r1_olmo3_alltok_direct_opd_a1.0"]["amc23"], "pass_at_k", 64)
        if u4_comp:
            out["paired_comparisons"]["U4_OLMo3_7B"] = u4_comp

    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {OUT_PATH} ({len(out['paired_comparisons'])} paired groups, {len(out['scalar_comparisons'])} scalar groups)")


if __name__ == "__main__":
    main()
