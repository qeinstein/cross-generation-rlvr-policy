#!/usr/bin/env python3
"""
Programmatic verification of every numeric table and key inline claim in PAPER.md
against raw JSON artifacts in results/evals/*.json, results/step0_report.json, and results/all_results.json.

Also enforces Paper 1 scientific guardrails:
  - Zero mentions of Swing 1 / Probe A (policy algebra) in PAPER.md
  - Zero mentions of tautological Cumul. RL (r=0.90-0.93) in PAPER.md
  - Every checked percentage within <= 0.1 pp (0.001) of raw JSON ground truth
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# --arxiv: non-anonymous preprint build. Skips only the double-blind author-name
# checks (author tokens + anonymized pdfinfo); every numeric and scientific
# guardrail check still runs.
ARXIV = "--arxiv" in sys.argv[1:]
AUTHOR_TOKENS = {"Toheeb", "Ogunade", "NoxQuantum"}
PAPER = (ROOT / "PAPER.md").read_text()


def J(rel: str) -> dict:
    with open(ROOT / rel) as f:
        return json.load(f)


errors = []
checked = 0


def check_in_paper(label: str, expected_val: float, fmt: str = "pct", tol: float = 0.11, context_pattern: str | None = None):
    """Verify that expected_val appears in PAPER.md (optionally on a line matching context_pattern) within tol."""
    global checked
    checked += 1
    lines = PAPER.splitlines()
    if context_pattern:
        cand_lines = [ln for ln in lines if re.search(context_pattern, ln)]
        if not cand_lines:
            errors.append(f"[MISSING CONTEXT] {label}: pattern '{context_pattern}' not found in PAPER.md")
            return
        text_scope = "\n".join(cand_lines)
    else:
        text_scope = PAPER

    if fmt == "pct":
        target = expected_val * 100.0
        nums = [float(m) for m in re.findall(r"([+-]?\d+\.\d+)\s*(?:%|pp)", text_scope)]
    elif fmt == "pp":
        target = expected_val * 100.0
        nums = [float(m) for m in re.findall(r"([+-]?\d+\.\d+)\s*pp", text_scope)]
    elif fmt == "float":
        target = expected_val
        nums = [float(m) for m in re.findall(r"(?<![A-Za-z0-9.])([+-]?\d+\.\d+)(?![A-Za-z0-9%])", text_scope)]
    elif fmt == "int":
        target = float(expected_val)
        nums = [float(m.replace(",", "")) for m in re.findall(r"\b(\d[\d,]*)\b", text_scope)]
    else:
        raise ValueError(fmt)

    if any(abs(n - target) <= tol for n in nums):
        return
    errors.append(f"[MISMATCH] {label}: expected {target:.3f} ({fmt}, tol={tol}) not matched in scope. Found: {nums[:12]}")


def main():
    global checked
    # 0. Guardrail & Red-Team Polish checks (No Probe A, No Cumul. RL, No roll p, No broken Theorem 1 bound, No Theorem 2)
    for forbidden in [
        "capstone_probe_a",
        "policy_algebra",
        "Policy Algebra",
        "Cumul. RL",
        "0.902",
        "0.933",
        "82.1%",
        "84.3%",
        "roll p",
        "rollout-level",
        "Theorem 2",
        r"-\rho\,\mathrm{Var}_{p_{\mathrm{res}}}",
        r"-\rho \operatorname{Var}_{p_{\text{res}}}",
    ]:
        if forbidden in PAPER:
            errors.append(f"[GUARDRAIL VIOLATION] Forbidden string '{forbidden}' found in PAPER.md!")

    # 1. Table 1: Five Step-0 Audits
    s0_15b = J("results/step0_report.json")
    check_in_paper("Step0 1.5B->1.7B gamma_CSH", s0_15b["cold_start_audit"]["m2_cross"]["cold_start_hard_frac"], "pct", context_pattern=r"Qwen2\.5-1\.5B-SimpleRL")
    check_in_paper("Step0 1.5B->1.7B fork_exc", s0_15b["overlap_vs_sharpening_null"]["m2_cross_on_m2_rollouts"]["forks_top20pct"]["excess_absorption_over_null"], "pp", context_pattern=r"Qwen2\.5-1\.5B-SimpleRL")

    s0_7b = J("results/evals/step0_highgap_7b_to_qwen3.json")
    check_in_paper("Step0 7B->1.7B gamma_CSH", s0_7b["cold_start_audit"]["m2_cross"]["cold_start_hard_frac"], "pct", context_pattern=r"Qwen2\.5-7B-SimpleRL.*Qwen3-1\.7B")
    check_in_paper("Step0 7B->1.7B fork_exc", s0_7b["overlap_vs_sharpening_null"]["m2_cross_on_m2_rollouts"]["forks_top20pct"]["excess_absorption_over_null"], "pp", context_pattern=r"Qwen2\.5-7B-SimpleRL.*Qwen3-1\.7B")

    s0_06b = J("results/evals/step0_highgap_7b_to_qwen3_06b.json")
    check_in_paper("Step0 7B->0.6B gamma_CSH", s0_06b["cold_start_audit"]["m2_cross"]["cold_start_hard_frac"], "pct", context_pattern=r"Qwen2\.5-7B-SimpleRL.*Qwen3-0\.6B")
    check_in_paper("Step0 7B->0.6B fork_exc", s0_06b["overlap_vs_sharpening_null"]["m2_cross_on_m2_rollouts"]["forks_top20pct"]["excess_absorption_over_null"], "pp", context_pattern=r"Qwen2\.5-7B-SimpleRL.*Qwen3-0\.6B")

    s0_4b = J("results/evals/phase5a_step0_14b_to_qwen3_4b.json")
    check_in_paper("Step0 14B->4B gamma_CSH", s0_4b["cold_start_audit"]["math500_120"]["cold_start_hard_frac"], "pct", context_pattern=r"Qwen2\.5-14B-SimpleRL.*Qwen3-4B.*Hard")
    check_in_paper("Step0 14B->4B fork_exc", s0_4b["overlap_vs_sharpening_null"]["m2_on_m2_rollouts"]["forks_top20pct"]["excess_absorption_over_null"], "pp", context_pattern=r"Qwen2\.5-14B-SimpleRL.*Qwen3-4B.*Hard")
    check_in_paper("Step0 14B->4B m1_rollouts fork_exc", s0_4b["overlap_vs_sharpening_null"]["m2_on_m1_rollouts"]["forks_top20pct"]["excess_absorption_over_null"], "pp", context_pattern=r"on \$M_1\$ rollouts")

    s0_code = J("results/evals/phase6_step0_code_rlvr.json")
    check_in_paper("Step0 Code gamma_CSH", s0_code["cold_start_audit"]["cold_start_hard_frac"], "pct", context_pattern=r"AceCoder-7B-Rule.*Code \(HumanEval\)")
    check_in_paper("Step0 Code fork_exc", s0_code["overlap_vs_sharpening_null"]["m2_on_m2_rollouts"]["forks_top20pct"]["excess_absorption_over_null"], "pp", context_pattern=r"AceCoder-7B-Rule.*Code \(HumanEval\)")

    # 2. Table 2 & Fork Anatomy: Probe B (Pure RL ONLY)
    pb = J("results/evals/capstone_probe_b_olmo3_trajectory_and_anatomy.json")["results"]
    ckpt_rows = [
        ("stage1_750k", r"stage1-step750000"),
        ("stage1_end", r"stage1-step1413814"),
        ("stage2_mid", r"stage2-step24000"),
        ("stage2_end", r"stage2-step47684"),
        ("main_stage3", r"`main` \(`stage3-step11921`\)"),
    ]
    for ck, pat in ckpt_rows:
        m_v = pb["olmo3_math"]["trajectory_from_s1_300k"][ck]
        c_v = pb["olmo3_code"]["trajectory_from_s1_300k"][ck]
        check_in_paper(f"OLMo3 Math {ck} H", m_v["mean_entropy"], "float", tol=0.002, context_pattern=pat)
        check_in_paper(f"OLMo3 Math {ck} pure_rl fork_exc", m_v["vs_pure_rl"]["forks_top20pct"]["excess_absorption_over_null"], "pp", context_pattern=pat)
        check_in_paper(f"OLMo3 Code {ck} H", c_v["mean_entropy"], "float", tol=0.002, context_pattern=pat)
        check_in_paper(f"OLMo3 Code {ck} pure_rl fork_exc", c_v["vs_pure_rl"]["forks_top20pct"]["excess_absorption_over_null"], "pp", context_pattern=pat)

    anat_specs = [
        ("OLMo3 Math Absorbed", pb["olmo3_math"]["fork_anatomy_s1_to_s2_pure_rl"]["absorbed_forks"], r"\*\*OLMo 3 Math\*\*.*\| Absorbed"),
        ("OLMo3 Math Irreducible", pb["olmo3_math"]["fork_anatomy_s1_to_s2_pure_rl"]["irreducible_orthogonal_forks"], r"\*\*OLMo 3 Math\*\*.*\| \*\*Irreducible\*\*"),
        ("OLMo3 Code Absorbed", pb["olmo3_code"]["fork_anatomy_s1_to_s2_pure_rl"]["absorbed_forks"], r"\*\*OLMo 3 Code\*\*.*\| Absorbed"),
        ("OLMo3 Code Irreducible", pb["olmo3_code"]["fork_anatomy_s1_to_s2_pure_rl"]["irreducible_orthogonal_forks"], r"\*\*OLMo 3 Code\*\*.*\| \*\*Irreducible\*\*"),
        ("Qwen Math Absorbed", pb["qwen25_7b_to_qwen3_17b_math"]["fork_anatomy"]["absorbed_forks"], r"\*\*Qwen2\.5-7B → Qwen3-1\.7B\*\*.*\| Absorbed"),
        ("Qwen Math Irreducible", pb["qwen25_7b_to_qwen3_17b_math"]["fork_anatomy"]["irreducible_orthogonal_forks"], r"\*\*Qwen2\.5-7B → Qwen3-1\.7B\*\*.*\| \*\*Irreducible\*\*"),
    ]
    for lbl, d, pat in anat_specs:
        check_in_paper(f"{lbl} count", d["count"], "int", tol=0.1, context_pattern=pat)
        check_in_paper(f"{lbl} mean_H", d["mean_entropy"], "float", tol=0.002, context_pattern=pat)
        check_in_paper(f"{lbl} |dRL|", d["mean_abs_delta_rl"], "float", tol=0.002, context_pattern=pat)
        check_in_paper(f"{lbl} discourse", d["category_breakdown"]["discourse_planning_backtracking"]["frac"], "pct", context_pattern=pat)

    # 3. SVD, Forgetting, Diversity
    svd = J("results/evals/phase4_effective_rank_svd.json")["summary"]
    check_in_paper("SVD Endpoint KD eff_rank", svd["raw_endpoint_kd"]["mean_effective_rank"], "float", tol=0.02)
    check_in_paper("SVD AllTok Direct eff_rank", svd["alltok_direct_opd"]["mean_effective_rank"], "float", tol=0.02)
    check_in_paper("SVD Fork AF eff_rank", svd["fork_af_resopd_anchor"]["mean_effective_rank"], "float", tol=0.02)

    fg = J("results/evals/phase4_forgetting_audit.json")["results"]
    check_in_paper("Forgetting Base MMLU", fg["qwen3_base"]["mmlu_nonmath_500"], "pct")
    check_in_paper("Forgetting Fork a1.5 MMLU", fg["r1_fork_compiler_a1.5"]["mmlu_nonmath_500"], "pct")
    check_in_paper("Forgetting Base ARC", fg["qwen3_base"]["arc_challenge_500"], "pct")

    dv = J("results/evals/phase4_diversity_audit.json")["results"]
    check_in_paper("Diversity Fork 1-selfBLEU", dv["r1_fork_compiler_a1.0"]["amc23"]["mean_1_minus_selfbleu_correct"], "float", tol=0.002)
    check_in_paper("Diversity AllTok 1-selfBLEU", dv["r1_alltok_direct_opd_a1.0"]["amc23"]["mean_1_minus_selfbleu_correct"], "float", tol=0.002)

    # 4. Table 3: 1.7B
    ar = J("results/all_results.json")["evals"]
    wb = J("results/evals/step2_wild_bets_gate.json")["variants"]
    wb_ab = J("results/evals/step2_wild_bet1_ablations.json")["variants"]
    j2b2 = J("results/evals/job2b2_7b_offline_suite.json")["variants"]
    j2b3a = J("results/evals/job2b3a_online_7b_direct_opd_eval.json")["results"]
    j2b3b = J("results/evals/job2b3b_hybrid_grpo_relex.json")["variants"]
    p64_a = J("results/evals/pass64_support_gate.json")["results"]
    p64_b = J("results/evals/pass64_missing_gate.json")["results"]
    p64_c = J("results/evals/job1a_pass64_controls.json")["results"]

    check_in_paper("1.7B Base M500", ar["hub:Qwen/Qwen3-1.7B-Base"]["math500_avg8"], "pct", context_pattern=r"\| `Qwen3-1\.7B-Base` \| —")
    check_in_paper("1.7B RELEX M500", ar["ckpt:qwen3_relex_25_s42/final"]["math500_avg8"], "pct", context_pattern=r"\*\*Standalone RELEX\*\*.*62\.3%")
    check_in_paper("1.7B Online Res-OPD Pass@64", p64_b["ckpt:qwen3_res_opd_25_s42/final"]["amc23_k64"]["curve"]["pass@64"], "pct", context_pattern=r"Online Res-OPD")
    check_in_paper("1.7B R1 Fork a1.5 Pass@64", p64_c["r1_fork_compiler_a1.5"]["amc23_k64"]["curve"]["pass@64"], "pct", context_pattern=r"\*\*Offline R1 Fork\*\* \(`α=1\.0 / 1\.5`\)")
    check_in_paper("1.7B R1 7B Fork 2R Moving M500", j2b2["r1_7b_fork_2round_moving_a1.0"]["eval"]["math500"]["avg_at_k"], "pct", context_pattern=r"Offline R1 Fork 2R Moving.*7B-RL")
    check_in_paper("1.7B Online 7B Direct-OPD M500", j2b3a["ckpt:online_7b_direct_opd_25_s42/final"]["math500"]["avg_at_k"], "pct", context_pattern=r"Online Direct-OPD \(25% budget\) \| `7B-RL`")
    h_17b = j2b3b["r1_7b_fork_plus_grpo_relex"]
    h_17b = h_17b.get("eval", h_17b)
    check_in_paper("1.7B Hybrid 7B Fork+GRPO+RELEX M500", h_17b["math500"]["avg_at_k"], "pct", context_pattern=r"Hybrid `R1 7B Fork")

    # 5. Table 4: 0.6B
    j3_base = J("results/evals/job3_06b_baselines_eval.json")["results"]
    j3b = J("results/evals/job3b_06b_offline_suite.json")["variants"]
    j3c = J("results/evals/job3c_06b_hybrid_grpo_relex.json")["variants"]
    j3_p64 = J("results/evals/job3_06b_pass64_compare.json")["results"]

    for lbl, ev, p64_k, pat in [
        ("0.6B Base", j3_base["hub:Qwen/Qwen3-0.6B-Base"], "qwen3_06b_base", r"\| `Qwen3-0\.6B-Base` \|"),
        ("0.6B RELEX", j3_base["ckpt:qwen3_06b_relex_25_s42/final"], "qwen3_06b_relex_25_s42", r"Standalone RELEX.*39\.9%"),
        ("0.6B Online Direct-OPD", j3_base["ckpt:online_7b_to_06b_direct_opd_25_s42/final"], "online_7b_to_06b_direct_opd_25_s42", r"Online Direct-OPD.*35\.3%"),
        ("0.6B R1 AllTok", j3b["r1_7b_to_06b_alltok_direct_opd_a1.0"]["eval"], "r1_7b_to_06b_alltok_direct_opd_a1.0", r"Offline R1 AllTok.*88\.8 s"),
        ("0.6B R1 Fork 2R Moving", j3b["r1_7b_to_06b_fork_2round_moving_a1.0"]["eval"], "r1_7b_to_06b_fork_2round_moving_a1.0", r"Offline R1 Fork 2R Moving.*105\.8 s"),
    ]:
        check_in_paper(f"{lbl} M500", ev["math500"]["avg_at_k"], "pct", context_pattern=pat)
        check_in_paper(f"{lbl} GSM8K", ev["gsm8k"]["avg_at_k"], "pct", context_pattern=pat)
        check_in_paper(f"{lbl} Pass@64", j3_p64[p64_k]["amc23"]["curve"]["pass@64"], "pct", context_pattern=pat)
    h_06b = j3c["r1_7b_to_06b_fork_plus_grpo_relex"]
    h_06b = h_06b.get("eval", h_06b)
    check_in_paper("0.6B Hybrid AMC23", h_06b["amc23"]["avg_at_k"], "pct", context_pattern=r"Hybrid `R1 Fork \+ 25% GRPO \+ RELEX`")

    # 6. Table 5: 4B + AIME 25/26
    p5a_base = J("results/evals/phase5a_4b_baselines_eval.json")["results"]
    p5a_off = J("results/evals/phase5a_4b_offline_suite.json")["variants"]
    p5a_p64 = J("results/evals/phase5a_4b_pass64.json")["results"]

    for lbl, ev, p64_k, pat in [
        ("4B Base", p5a_off["qwen3_4b_base"]["eval"], "qwen3_4b_base", r"\| `Qwen3-4B-Base` \|"),
        ("4B RELEX", p5a_base["qwen3_4b_relex_25_s42"], "qwen3_4b_relex_25_s42", r"Standalone RELEX.*53\.3%"),
        ("4B R1 AllTok", p5a_off["r1_14b_to_4b_alltok_direct_opd_a1.0"]["eval"], "r1_14b_to_4b_alltok_direct_opd_a1.0", r"Offline R1 AllTok.*45\.3 s"),
        ("4B R1 Fork a1.0", p5a_off["r1_14b_to_4b_fork_compiler_a1.0"]["eval"], "r1_14b_to_4b_fork_compiler_a1.0", r"Offline R1 Fork\*\* \(`α=1\.0`\)"),
        ("4B R1 Fork 2R Moving", p5a_off["r1_14b_to_4b_fork_2round_moving_a1.0"]["eval"], None, r"Offline R1 Fork 2R Moving.*59\.1 s"),
    ]:
        check_in_paper(f"{lbl} M500", ev["math500"]["avg_at_k"], "pct", context_pattern=pat)
        check_in_paper(f"{lbl} Hard", ev["math500"]["hard_L4_5_avg_at_k"], "pct", context_pattern=pat)
        check_in_paper(f"{lbl} AIME Pass@8", ev["aime_25_26"]["pass_at_k"], "pct", context_pattern=pat)
        if p64_k:
            check_in_paper(f"{lbl} AMC Pass@64", p5a_p64[p64_k]["amc23"]["curve"]["pass@64"], "pct", context_pattern=pat)
            check_in_paper(f"{lbl} Hard Pass@32", p5a_p64[p64_k]["math500_hard_L4_5"]["curve"]["pass@32"], "pct", context_pattern=pat)

    # 7. Table 6: Verifiable Code
    p6 = J("results/evals/phase6_code_migration.json")
    p6_p64 = J("results/evals/phase6_code_pass64.json")["results"]

    for lbl, ev, p64_k, pat in [
        ("Code Base", p6["baselines"]["qwen3_17b_base"], "qwen3_17b_base", r"\| `Qwen3-1\.7B-Base` \| No \| `0 s`"),
        ("Code RELEX", p6["baselines"]["code_relex_25_s42"], "code_relex_25_s42", r"Standalone Code RELEX"),
        ("Code Online Direct-OPD", p6["online"]["online_code_direct_opd_25_s42"], "online_code_direct_opd_25_s42", r"Online Code Direct-OPD"),
        ("Code R1 AllTok", p6["offline"]["r1_code_alltok_direct_opd_a1.0"]["eval"], "r1_code_alltok_direct_opd_a1.0", r"Offline R1 Code AllTok"),
        ("Code R1 Fork 2R Moving", p6["offline"]["r1_code_fork_2round_moving_a1.0"]["eval"], "r1_code_fork_2round_moving_a1.0", r"Offline R1 Code Fork 2R Moving"),
    ]:
        check_in_paper(f"{lbl} HE+ avg@8", ev["humaneval_plus"]["avg_at_k"], "pct", context_pattern=pat)
        check_in_paper(f"{lbl} HE+ Pass@8", ev["humaneval_plus"]["pass_at_k"], "pct", context_pattern=pat)
        check_in_paper(f"{lbl} MBPP+ avg@8", ev["mbpp_plus"]["avg_at_k"], "pct", context_pattern=pat)
        check_in_paper(f"{lbl} HE+ Pass@64", p6_p64[p64_k]["curve"]["pass@64"], "pct", context_pattern=pat)

    # 8. Stage U2: Causal Code Instruct -> Instruct Format Ablation (Table 7)
    u2 = J("results/evals/upgrade2_code_instruct_ablation.json")
    check_in_paper("U2 gamma_CSH", u2["step0"]["cold_start_audit"]["cold_start_hard_frac"], "pct", context_pattern=r"γ_CSH = 23\.3%")
    for lbl, vk, pat in [
        ("U2 Base", "qwen3_17b_instruct_base", r"`Qwen3-1\.7B` Instruct \(Base\)"),
        ("U2 AllTok", "r1_code_inst_alltok_direct_opd_a1.0", r"Offline R1 Code AllTok.*52\.6%"),
        ("U2 Fork a1.0", "r1_code_inst_fork_compiler_a1.0", r"Offline R1 Code Fork.*63\.4%"),
        ("U2 Fork a1.5", "r1_code_inst_fork_compiler_a1.5", r"Offline R1 Code Fork.*50\.4%"),
        ("U2 Fork 2R", "r1_code_inst_fork_2round_moving_a1.0", r"Offline R1 Code Fork 2R Moving.*49\.4%"),
    ]:
        ev = u2["variants"][vk]["eval"]
        check_in_paper(f"{lbl} HE+ avg@8", ev["humaneval_plus"]["avg_at_k"], "pct", context_pattern=pat)
        check_in_paper(f"{lbl} HE+ Pass@8", ev["humaneval_plus"]["pass_at_k"], "pct", context_pattern=pat)
        check_in_paper(f"{lbl} MBPP+ avg@8", ev["mbpp_plus"]["avg_at_k"], "pct", context_pattern=pat)
        check_in_paper(f"{lbl} MBPP+ Pass@8", ev["mbpp_plus"]["pass_at_k"], "pct", context_pattern=pat)

    # 9. Stage U3: Multi-Seed Robustness (Table 8)
    u3a = J("results/evals/upgrade3a_multiseed_06b_code.json")["summary_3seed"]
    u3b = J("results/evals/upgrade3b_multiseed_4b.json")["summary_3seed"]
    check_in_paper("U3 0.6B AllTok M500 mean", u3a["math_06b"]["r1_7b_to_06b_alltok_direct_opd_a1.0"]["math500_avg8"]["mean"], "pct", context_pattern=r"0\.6B` Math:.*alltok")
    check_in_paper("U3 0.6B Fork2R M500 mean", u3a["math_06b"]["r1_7b_to_06b_fork_2round_moving_a1.0"]["math500_avg8"]["mean"], "pct", context_pattern=r"0\.6B` Math:.*fork_2round")
    check_in_paper("U3 0.6B Fork2R GSM mean", u3a["math_06b"]["r1_7b_to_06b_fork_2round_moving_a1.0"]["gsm8k_avg4"]["mean"], "pct", context_pattern=r"0\.6B` Math:.*fork_2round")
    check_in_paper("U3 4B AllTok M500 mean", u3b["r1_14b_to_4b_alltok_direct_opd_a1.0"]["math500_avg8"]["mean"], "pct", context_pattern=r"4B` Math:.*alltok")
    check_in_paper("U3 4B Fork2R M500 mean", u3b["r1_14b_to_4b_fork_2round_moving_a1.0"]["math500_avg8"]["mean"], "pct", context_pattern=r"4B` Math:.*fork_2round")
    check_in_paper("U3 4B Fork2R Hard mean", u3b["r1_14b_to_4b_fork_2round_moving_a1.0"]["hard_L4_5_avg8"]["mean"], "pct", context_pattern=r"4B` Math:.*fork_2round")
    check_in_paper("U3 Code AllTok HE+ mean", u3a["code_17b"]["r1_code_alltok_direct_opd_a1.0"]["humaneval_plus_avg8"]["mean"], "pct", context_pattern=r"1\.7B` Code:.*alltok")
    check_in_paper("U3 Code Fork2R MBPP+ mean", u3a["code_17b"]["r1_code_fork_2round_moving_a1.0"]["mbpp_plus_avg8"]["mean"], "pct", context_pattern=r"1\.7B` Code:.*fork_2round")

    # 10. Stage U1: Statistical Significance CIs & p-values (including pooled s123+s456)
    u1 = J("results/evals/upgrade1_statistical_significance.json")
    check_in_paper("U1 1.7B Fork vs Base diff", u1["paired_comparisons"]["1.7B_amc23_k64"]["r1_fork_a1.5_vs_base_avg64"]["diff_a_minus_b"], "pp", context_pattern=r"1\.7B` AMC23")
    check_in_paper("U1 1.7B Fork vs Base p_perm", u1["paired_comparisons"]["1.7B_amc23_k64"]["r1_fork_a1.5_vs_base_avg64"]["paired_permutation_p_two_sided"], "float", tol=0.0005, context_pattern=r"1\.7B` AMC23")
    check_in_paper("U1 0.6B Fork vs Base AMC diff", u1["paired_comparisons"]["0.6B_amc23_k64_and_hard32"]["r1_fork_2r_vs_base_amc23_avg64"]["diff_a_minus_b"], "pp", context_pattern=r"0\.6B` AMC23")
    check_in_paper("U1 0.6B Fork vs Online Hard diff", u1["paired_comparisons"]["0.6B_amc23_k64_and_hard32"]["r1_fork_2r_vs_online_direct_opd_hard32_avg"]["diff_a_minus_b"], "pp", context_pattern=r"0\.6B` AMC23")
    check_in_paper("U1 U2 Fork2R vs AllTok MBPP diff", u1["paired_comparisons"]["U2_Code_Instruct_1.7B"]["r1_code_inst_fork_2round_moving_a1.0_vs_alltok_mbpp_avg8"]["diff_a_minus_b"], "pp", context_pattern=r"Offline R1 Code Fork 2R Moving.*49\.4%")
    pooled = u1["paired_comparisons"]["U3a_Multiseed_Paired"]
    check_in_paper("U1 Pooled 0.6B Fork vs Base M500 diff", pooled["0.6B_pooled_s123_s456_fork2r_vs_base_math500_avg8"]["diff_a_minus_b"], "pp", context_pattern=r"Pooled Multi-Seed Paired")
    check_in_paper("U1 Pooled 0.6B Fork vs Online M500 diff", pooled["0.6B_pooled_s123_s456_fork2r_vs_online_direct_opd_math500_avg8"]["diff_a_minus_b"], "pp", context_pattern=r"Pooled Multi-Seed Paired")
    check_in_paper("U1 Pooled 0.6B Fork vs Base GSM diff", pooled["0.6B_pooled_s123_s456_fork2r_vs_base_gsm8k_avg4"]["diff_a_minus_b"], "pp", context_pattern=r"Pooled Multi-Seed Paired")
    check_in_paper("U1 Pooled 0.6B Fork vs Online GSM diff", pooled["0.6B_pooled_s123_s456_fork2r_vs_online_direct_opd_gsm8k_avg4"]["diff_a_minus_b"], "pp", context_pattern=r"Pooled Multi-Seed Paired")
    check_in_paper("U1 Pooled 0.6B Fork vs RELEX GSM diff", pooled["0.6B_pooled_s123_s456_fork2r_vs_relex_gsm8k_avg4"]["diff_a_minus_b"], "pp", context_pattern=r"Pooled Multi-Seed Paired")
    check_in_paper("U1 U3a s123 Code AllTok vs Fork HE diff", pooled["Code_s123_alltok_vs_fork2r_he_avg8"]["diff_a_minus_b"], "pp", context_pattern=r"Pooled Multi-Seed Paired")

    # 11. Verify paper/main.tex numbers + strict double-blind leak scanner on paper/main.tex & paper/main.pdf
    tex_path = ROOT / "paper" / "main.tex"
    pdf_path = ROOT / "paper" / "main.pdf"
    if tex_path.exists():
        import subprocess
        tex = tex_path.read_text()
        pdf_txt = subprocess.check_output(["pdftotext", str(pdf_path), "-"]).decode() if pdf_path.exists() else ""

        def check_in_tex(label: str, expected_val: float, fmt: str = "pct", tol: float = 0.11, context_pattern: str | None = None):
            global checked
            checked += 1
            lines = tex.splitlines()
            if context_pattern:
                cand = [ln for ln in lines if re.search(context_pattern, ln)]
                if not cand:
                    errors.append(f"[TEX MISSING CONTEXT] {label}: pattern '{context_pattern}' not found in paper/main.tex")
                    return
                scope = "\n".join(cand)
            else:
                scope = tex
            # Normalize LaTeX numeric markup like \,pp, \%, \mathbf{...}
            clean = scope.replace(r"\%", "%").replace(r"\,pp", " pp").replace(r"\mathbf{", "").replace("}", "")
            if fmt == "pct":
                target = expected_val * 100.0
                nums = [float(m) for m in re.findall(r"([+-]?\d+\.\d+)\s*(?:%|pp|/|\$)", clean)]
            elif fmt == "pp":
                target = expected_val * 100.0
                nums = [float(m) for m in re.findall(r"([+-]?\d+\.\d+)", clean)]
            elif fmt == "float":
                target = expected_val
                nums = [float(m) for m in re.findall(r"(?<![A-Za-z0-9.])([+-]?\d+\.\d+)(?![A-Za-z0-9%])", clean)]
            else:
                raise ValueError(fmt)
            if any(abs(n - target) <= tol for n in nums):
                return
            errors.append(f"[TEX MISMATCH] {label}: expected {target:.3f} ({fmt}, tol={tol}) not found. Found: {nums[:12]}")

        # Key headline numbers in paper/main.tex across all tables & pooled U1
        check_in_tex("TEX Step0 1.5B->1.7B fork_exc", s0_15b["overlap_vs_sharpening_null"]["m2_cross_on_m2_rollouts"]["forks_top20pct"]["excess_absorption_over_null"], "pp", context_pattern=r"Qwen2\.5-1\.5B.*Qwen3-1\.7B")
        check_in_tex("TEX Step0 14B->4B fork_exc", s0_4b["overlap_vs_sharpening_null"]["m2_on_m2_rollouts"]["forks_top20pct"]["excess_absorption_over_null"], "pp", context_pattern=r"Qwen2\.5-14B.*Qwen3-4B")
        check_in_tex("TEX OLMo3 S2-47.7k Math H", pb["olmo3_math"]["trajectory_from_s1_300k"]["stage2_end"]["mean_entropy"], "float", tol=0.002, context_pattern=r"S2-step47\.7k")
        check_in_tex("TEX OLMo3 S2-47.7k Math exc", pb["olmo3_math"]["trajectory_from_s1_300k"]["stage2_end"]["vs_pure_rl"]["forks_top20pct"]["excess_absorption_over_null"], "pp", context_pattern=r"S2-step47\.7k")
        check_in_tex("TEX 1.7B Fork a1.5 MATH500", wb["r1_fork_compiler_a1.5"]["eval"]["math500"]["avg_at_k"], "pct", context_pattern=r"Offline R1 Fork.*\\alpha=1\.5.*102\.4")
        check_in_tex("TEX 0.6B Fork 2R Mov MATH500", j3b["r1_7b_to_06b_fork_2round_moving_a1.0"]["eval"]["math500"]["avg_at_k"], "pct", context_pattern=r"Offline R1 Fork 2R Moving.*105\.8")
        check_in_tex("TEX 0.6B Fork 2R Mov GSM8K", j3b["r1_7b_to_06b_fork_2round_moving_a1.0"]["eval"]["gsm8k"]["avg_at_k"], "pct", context_pattern=r"Offline R1 Fork 2R Moving.*105\.8")
        check_in_tex("TEX 4B Fork 2R Mov MATH500", p5a_off["r1_14b_to_4b_fork_2round_moving_a1.0"]["eval"]["math500"]["avg_at_k"], "pct", context_pattern=r"Offline R1 Fork 2R Moving.*59\.1")
        check_in_tex("TEX 4B Fork 2R Mov Hard", p5a_off["r1_14b_to_4b_fork_2round_moving_a1.0"]["eval"]["math500"]["hard_L4_5_avg_at_k"], "pct", context_pattern=r"Offline R1 Fork 2R Moving.*59\.1")
        check_in_tex("TEX 4B Fork a1.0 AIME Pass@8", p5a_off["r1_14b_to_4b_fork_compiler_a1.0"]["eval"]["aime_25_26"]["pass_at_k"], "pct", context_pattern=r"Offline R1 Fork.*\\alpha=1\.0.*87\.5")
        check_in_tex("TEX Code AllTok HE+ avg@8", p6["offline"]["r1_code_alltok_direct_opd_a1.0"]["eval"]["humaneval_plus"]["avg_at_k"], "pct", context_pattern=r"Offline R1 AllTok.*36\.8")
        check_in_tex("TEX Code Fork 2R Mov HE+ avg@8", p6["offline"]["r1_code_fork_2round_moving_a1.0"]["eval"]["humaneval_plus"]["avg_at_k"], "pct", context_pattern=r"Offline R1 Fork 2R Mov.*36\.7")
        check_in_tex("TEX U2 Fork a1.0 HE+ Pass@8", u2["variants"]["r1_code_inst_fork_compiler_a1.0"]["eval"]["humaneval_plus"]["pass_at_k"], "pct", context_pattern=r"Offline R1 Code Fork.*63\.4")
        check_in_tex("TEX U2 Fork 2R MBPP+ avg@8", u2["variants"]["r1_code_inst_fork_2round_moving_a1.0"]["eval"]["mbpp_plus"]["avg_at_k"], "pct", context_pattern=r"Offline R1 Code Fork 2R Moving.*49\.4")
        check_in_tex("TEX U3 0.6B Fork 2R M500 mean", u3a["math_06b"]["r1_7b_to_06b_fork_2round_moving_a1.0"]["math500_avg8"]["mean"], "pct", context_pattern=r"0\.6\\mathrm\{B\}\$ Math: Fork 2R Moving")
        check_in_tex("TEX U1 Pooled 0.6B M500 vs Base", pooled["0.6B_pooled_s123_s456_fork2r_vs_base_math500_avg8"]["diff_a_minus_b"], "pp", context_pattern=r"Pooled.*MATH-500: Fork 2R vs")
        check_in_tex("TEX U1 Pooled 0.6B GSM vs RELEX", pooled["0.6B_pooled_s123_s456_fork2r_vs_relex_gsm8k_avg4"]["diff_a_minus_b"], "pp", context_pattern=r"Pooled.*GSM8K: Fork 2R vs.*RELEX")

        # Strict Double-Blind & Scientific Guardrail Leak Scanner on BOTH paper/main.tex AND pdftotext(paper/main.pdf)
        leak_tokens = [
            "qeinstein", "Fluxx", "Toheeb", "Ogunade", "NoxQuantum",
            "LITERATURE_REVIEW", "results/evals", "scripts/",
            "roll p", "rollout-level", "Theorem 2",
            "capstone_probe_a", "Policy Algebra", "Cumul. RL", "0.902", "0.933",
        ]
        for tok in leak_tokens:
            if ARXIV and tok in AUTHOR_TOKENS:
                continue
            checked += 1
            if tok.lower() in tex.lower():
                errors.append(f"[LEAK IN TEX] Forbidden string '{tok}' found in paper/main.tex!")
            if pdf_txt and tok.lower() in pdf_txt.lower():
                errors.append(f"[LEAK IN PDF] Forbidden string '{tok}' found in pdftotext(paper/main.pdf)!")

        # Check pdfinfo Author metadata is anonymized
        if pdf_path.exists():
            checked += 1
            info = subprocess.check_output(["pdfinfo", str(pdf_path)]).decode()
            if ARXIV:
                if "Author:          Toheeb Ogunade" not in info:
                    errors.append(f"[PDFINFO] Expected arXiv Author 'Toheeb Ogunade' in pdfinfo, got:\n{info}")
            elif "Author:          Anonymous Authors" not in info:
                errors.append(f"[PDFINFO LEAK] Expected anonymized Author in pdfinfo, got:\n{info}")

    if errors:
        print(f"FAIL: {len(errors)} mismatch(es) out of {checked} checks:")
        for e in errors:
            print(" ", e)
        sys.exit(1)
    else:
        print(f"PASS: All {checked} numeric, guardrail & double-blind leak checks across PAPER.md, paper/main.tex, and paper/main.pdf passed with ZERO mismatches.")


if __name__ == "__main__":
    main()
