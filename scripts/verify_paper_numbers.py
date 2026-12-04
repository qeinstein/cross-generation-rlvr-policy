#!/usr/bin/env python3
"""
Programmatic verification of every numeric table and key inline claim in PAPER.md
and paper/main.tex against the raw JSON artifacts in results/ (the only ground truth).

Rules:
  - A reported number matches only if it equals the exact half-up rounding of the
    JSON value at the number of decimals it is printed with (no tolerance window).
  - Every data row of every table in paper/main.tex is compared cell by cell with
    the row computed by scripts/paper_tables.py from the JSONs.
  - Key prose values in paper/main.tex are checked as exact display strings.
  - Guardrails: no Probe A / policy algebra, no Cumul. RL, no roll p, no Theorem 2,
    no repository paths, backticks, raw Unicode, or the word "preprint" in the paper
    text, and (default, double-blind build) no author-identifying strings.

Usage:
  python3 scripts/verify_paper_numbers.py              # anonymous ICML build
  python3 scripts/verify_paper_numbers.py --preprint   # non-anonymous [preprint] build
"""

import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import paper_tables as PT  # noqa: E402

# --preprint: non-anonymous build. Skips only the double-blind author-name checks
# (author tokens + anonymized pdfinfo); every numeric and guardrail check still runs.
ARXIV = bool({"--preprint", "--arxiv"} & set(sys.argv[1:]))
AUTHOR_TOKENS = {"Toheeb", "Ogunade", "NoxQuantum"}
PAPER = (ROOT / "PAPER.md").read_text()


def J(rel: str) -> dict:
    with open(ROOT / rel) as f:
        return json.load(f)


errors = []
checked = 0


def display_match(num: str, target) -> bool:
    """True iff `num` (as printed) equals the half-up rounding of `target` at num's precision."""
    nd = len(num.split(".")[1]) if "." in num else 0
    t = Decimal(repr(target)) if isinstance(target, float) else Decimal(target)
    q = t.quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    return Decimal(num) == q or (q == 0 and Decimal(num) == 0)


def check_in_paper(label: str, expected_val: float, fmt: str = "pct", tol: float = 0.11, context_pattern: str | None = None):
    """Verify expected_val appears in PAPER.md (optionally on a line matching context_pattern),
    printed with exact half-up rounding at its displayed precision (`tol` is kept only for
    call-site compatibility; integers must match exactly)."""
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

    text_scope = text_scope.replace("−", "-")
    if fmt == "pct":
        target = Decimal(repr(expected_val)) * 100
        nums = re.findall(r"([+-]?\d+\.\d+)\s*(?:%|pp)", text_scope)
    elif fmt == "pp":
        target = Decimal(repr(expected_val)) * 100
        nums = re.findall(r"([+-]?\d+\.\d+)\s*pp", text_scope)
    elif fmt == "float":
        target = Decimal(repr(expected_val))
        nums = re.findall(r"(?<![A-Za-z0-9.])([+-]?\d+\.\d+)(?![A-Za-z0-9%])", text_scope)
    elif fmt == "int":
        target = Decimal(int(expected_val))
        nums = [m.replace(",", "") for m in re.findall(r"\b(\d[\d,]*)\b", text_scope)]
    else:
        raise ValueError(fmt)

    if any(display_match(n.lstrip("+"), target) or display_match(n, target) for n in nums):
        return
    errors.append(f"[MISMATCH] {label}: expected {target:.4f} ({fmt}) at displayed precision, not found in scope. Found: {nums[:12]}")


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

    def seed_mean(d):  # mean of the raw per-seed values (the JSON "mean" field is pre-rounded)
        v = [x for x in d["seeds"].values() if x is not None]
        return sum(v) / len(v)
    check_in_paper("U3 0.6B AllTok M500 mean", seed_mean(u3a["math_06b"]["r1_7b_to_06b_alltok_direct_opd_a1.0"]["math500_avg8"]), "pct", context_pattern=r"0\.6B` Math:.*alltok")
    check_in_paper("U3 0.6B Fork2R M500 mean", seed_mean(u3a["math_06b"]["r1_7b_to_06b_fork_2round_moving_a1.0"]["math500_avg8"]), "pct", context_pattern=r"0\.6B` Math:.*fork_2round")
    check_in_paper("U3 0.6B Fork2R GSM mean", seed_mean(u3a["math_06b"]["r1_7b_to_06b_fork_2round_moving_a1.0"]["gsm8k_avg4"]), "pct", context_pattern=r"0\.6B` Math:.*fork_2round")
    check_in_paper("U3 4B AllTok M500 mean", seed_mean(u3b["r1_14b_to_4b_alltok_direct_opd_a1.0"]["math500_avg8"]), "pct", context_pattern=r"4B` Math:.*alltok")
    check_in_paper("U3 4B Fork2R M500 mean", seed_mean(u3b["r1_14b_to_4b_fork_2round_moving_a1.0"]["math500_avg8"]), "pct", context_pattern=r"4B` Math:.*fork_2round")
    check_in_paper("U3 4B Fork2R Hard mean", seed_mean(u3b["r1_14b_to_4b_fork_2round_moving_a1.0"]["hard_L4_5_avg8"]), "pct", context_pattern=r"4B` Math:.*fork_2round")
    check_in_paper("U3 Code AllTok HE+ mean", seed_mean(u3a["code_17b"]["r1_code_alltok_direct_opd_a1.0"]["humaneval_plus_avg8"]), "pct", context_pattern=r"1\.7B` Code:.*alltok")
    check_in_paper("U3 Code Fork2R MBPP+ mean", seed_mean(u3a["code_17b"]["r1_code_fork_2round_moving_a1.0"]["mbpp_plus_avg8"]), "pct", context_pattern=r"1\.7B` Code:.*fork_2round")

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

    # 11. paper/main.tex: every table row cell-by-cell, key prose values, guardrails, leaks
    tex_path = ROOT / "paper" / "main.tex"
    pdf_path = ROOT / "paper" / "main.pdf"
    if tex_path.exists():
        import subprocess
        raw_tex = tex_path.read_text()
        # comments never reach the PDF; strip them for content checks
        tex = "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in raw_tex.splitlines())
        pdf_txt = subprocess.check_output(["pdftotext", str(pdf_path), "-"]).decode() if pdf_path.exists() else ""

        TOK = re.compile(r"---|[+-]?\d+(?:\.\d+)?")

        def row_tokens(row: str) -> list[str]:
            cells = row.split("&")[1:]  # drop the method-name column
            body = "&".join(cells)
            body = re.sub(r"\\(?:mathbf|textbf|emph|mathrm)\{", "{", body).replace("{,}", "").replace("\\,", " ")
            return [t.replace(",", "") for t in TOK.findall(body.replace(",", ""))]

        def data_rows(block: str) -> list[str]:
            rows = []
            for r in block.split("\\\\"):
                r = r.strip()
                r = re.sub(r"^\\(?:midrule|toprule|bottomrule)\s*", "", r)
                if not r or "&" not in r or "\\multicolumn" in r or r.startswith("&"):
                    continue
                r = re.sub(r"^\\(?:midrule|toprule|bottomrule)\s*", "", r)
                rows.append(r)
            return rows

        def tex_table_rows(label: str) -> list[str]:
            i = tex.index(r"\label{%s}" % label)
            b = tex.index(r"\midrule", i)
            e = tex.index(r"\bottomrule", i)
            return data_rows(tex[b + len(r"\midrule"):e])

        table_map = {"tab:step0": "tabstep0", "tab:olmo3": "tabolmo", "tab:17b": "tab17b", "tab:06b": "tab06b",
                     "tab:4b": "tab4b", "tab:code": "tabcode", "tab:anatomy": "tabanat", "tab:u2": "tabu2",
                     "tab:u3": "tabu3", "tab:u1": "tabu1"}
        for label, key in table_map.items():
            exp_rows = data_rows(PT.out[key])
            try:
                got_rows = tex_table_rows(label)
            except ValueError:
                errors.append(f"[TEX MISSING TABLE] {label} not found in paper/main.tex")
                continue
            checked += 1
            if len(exp_rows) != len(got_rows):
                errors.append(f"[TEX TABLE SHAPE] {label}: expected {len(exp_rows)} data rows, found {len(got_rows)}")
                continue
            for n, (er, gr) in enumerate(zip(exp_rows, got_rows), 1):
                checked += 1
                et, gt = row_tokens(er), row_tokens(gr)
                if et != gt:
                    errors.append(f"[TEX CELL MISMATCH] {label} row {n}: expected {et}, found {gt}\n      tex: {gr[:110]}")

        # In-context row check: Table 3, 25% Scratch GRPO (step_20) MATH-500 avg@8 / Pass@8
        checked += 1
        e17 = PT.E["ckpt:qwen3_scratch_grpo_s42/step_20"]
        want = f"${PT.P(e17['math500_avg8'])} / {PT.P(e17['math500_pass8'])}$"
        row = [r for r in tex_table_rows("tab:17b") if r.startswith(r"25\% Scratch GRPO")]
        if len(row) != 1 or want not in row[0]:
            errors.append(f"[TEX MISMATCH] Table 3 25% GRPO step_20 row must contain {want}; found {row}")

        # Key prose values (exact display strings computed from the JSONs)
        F = PT.FACTS
        prose = [
            ("end-to-end", f"${F['e2e_total']}$\\,s"), ("e2e gen", f"${F['e2e_gen']}$\\,s"), ("e2e cache", f"${F['e2e_cache']}$\\,s"),
            ("e2e fit", f"${F['e2e_fit']}$\\,s fit"), ("e2e minutes", f"${F['e2e_min']}$\\,min"),
            ("speedup e2e", f"${F['speedup_e2e']}\\times$ faster end-to-end"), ("speedup fit", f"${F['speedup_fit']}\\times$ faster by fit"),
            ("fit range", f"${F['fit_range']}$\\,s"), ("eff rank KD", f"${F['erank_kd']}$ ("), ("eff rank range", f"${F['erank_range']}$"),
            ("top1 KD", f"${F['top1_kd']}\\%$ top-1"), ("top1 range", f"${F['top1_range']}\\%$ top-1"), ("top4 range", f"${F['top4_range']}\\%$ top-4"),
            ("fork norm share", f"${F['fork_norm_share']}\\%$ of the"), ("fork norm ratio", f"${F['fork_norm_ratio']}$"),
            ("rand20 share", f"${F['rand20_share']}\\%$ (${F['rand20_ratio']}$, effective rank ${F['rand20_erank']}$)"),
            ("diversity", f"$1-$self-BLEU ${F['div_fork']}$, ${F['div_fork_fail']}$ distinct failed answers) than AllTok (${F['div_alltok']}$, ${F['div_alltok_fail']}$) and Online Direct-OPD (${F['div_opd']}$, ${F['div_opd_fail']}$)"),
            ("forgetting MMLU", f"MMLU non-math (${F['mmlu_range']}\\%$ vs.\\ ${F['mmlu_base']}\\%$ Base)"),
            ("forgetting ARC", f"ARC-Challenge (${F['arc_range']}\\%$ vs.\\ ${F['arc_base']}\\%$)"),
            ("teacher |dRL|", f"(${F['drl_7b']}$ vs.\\ ${F['drl_15b']}$)"),
            ("gamma 1.5B", f"$\\gamma_{{\\mathrm{{CSH}}}}={F['gamma_15b']}\\%$"), ("gamma 7B", f"$\\gamma_{{\\mathrm{{CSH}}}}={F['gamma_7b']}\\%$"),
            ("gamma 0.6B", f"$\\gamma_{{\\mathrm{{CSH}}}}={F['gamma_06b']}\\%$"), ("gamma 4B", f"$\\gamma_{{\\mathrm{{CSH}}}} = {F['gamma_4b']}\\%$"),
            ("gamma 4B Hard", f"Hard L4--5 ${F['gamma_4b_hard']}\\%$"), ("gamma code", f"$\\gamma_{{\\mathrm{{CSH}}}}={F['gamma_code']}\\%$"),
            ("4B Pass@32", f"$\\mathrm{{Pass@32}}$ (${F['p32_fork_4b']}\\%$ vs.\\ ${F['p32_relex_4b']}\\%$)"),
            ("U3 std range", f"${F['u3_std_range']}$\\,pp"), ("U2 p range", f"$p_{{\\mathrm{{perm}}}}={F['u2_p_range']}$"),
            ("vocab", f"${F['vocab']}$ shared"),
        ]
        for lbl, needle in prose:
            checked += 1
            if needle not in tex:
                errors.append(f"[TEX PROSE MISMATCH] {lbl}: expected exact string {needle!r} in paper/main.tex")

        # Guardrails + double-blind leak scanner on main.tex (comments stripped) and pdftotext(main.pdf)
        # BibTeX renders arXiv venues as "arXiv preprint arXiv:..."; that is citation metadata, not paper text
        paper_pdf = re.sub(r"arXiv\s+preprint", "arXiv", pdf_txt)
        leak_tokens = [
            "qeinstein", "Fluxx", "Toheeb", "Ogunade", "NoxQuantum",
            "LITERATURE_REVIEW", "PAPER.md", "README", "results/", "scripts/", ".json", ".py", "github",
            "roll p", "rollout-level", "Theorem 2", "Probe A",
            "capstone_probe_a", "Policy Algebra", "Cumul. RL", "0.902", "0.933",
        ]
        for tok in leak_tokens:
            if ARXIV and tok in AUTHOR_TOKENS:
                continue
            checked += 1
            # ICML: author macros belong in the source; the style file hides them in the blind PDF
            if tok not in AUTHOR_TOKENS and tok.lower() in tex.lower():
                errors.append(f"[LEAK IN TEX] Forbidden string '{tok}' found in paper/main.tex!")
            if pdf_txt and tok.lower() in paper_pdf.lower():
                errors.append(f"[LEAK IN PDF] Forbidden string '{tok}' found in pdftotext(paper/main.pdf)!")
        # "preprint" may only appear in BibTeX "arXiv preprint" venue strings
        checked += 1
        tex_body = re.sub(r"\\usepackage\[[^\]]*\]\{icml2027\}", "", tex)  # the package option is not paper text
        if "preprint" in tex_body.lower() or (not ARXIV and "preprint" in paper_pdf.lower()):
            errors.append("[GUARDRAIL] The word 'preprint' appears in the paper text (outside the bibliography)")
        checked += 1
        if "`" in tex:
            errors.append("[GUARDRAIL] Backtick found in paper/main.tex")
        checked += 1
        bad = sorted({c for c in raw_tex if ord(c) > 127})
        if bad:
            errors.append(f"[GUARDRAIL] Raw non-ASCII characters in paper/main.tex: {bad}")
        checked += 1
        if "??" in pdf_txt:
            errors.append("[GUARDRAIL] Unresolved reference '??' in paper/main.pdf")

        if pdf_path.exists():
            checked += 1
            if pdf_path.stat().st_size > 10 * 1024 * 1024:
                errors.append(f"[PDF SIZE] paper/main.pdf is {pdf_path.stat().st_size} bytes (> 10 MB)")
            checked += 1
            info = subprocess.check_output(["pdfinfo", str(pdf_path)]).decode()
            if ARXIV:
                if "Toheeb Ogunade" not in info:
                    errors.append(f"[PDFINFO] Expected Author 'Toheeb Ogunade' in pdfinfo for the [preprint] build, got:\n{info}")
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
