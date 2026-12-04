#!/usr/bin/env python3
"""Expected LaTeX table rows and key prose values for paper/main.tex, computed
directly from the raw JSON artifacts in results/ (the only ground truth).

Every value is rounded once, at display, by exact half-up rounding of the JSON
decimal literal (no binary-float ties). Multi-seed cells are the mean and the
sample standard deviation (ddof=1) of the raw, unrounded per-seed values.

Used by scripts/verify_paper_numbers.py; run directly to print every row:
    python3 scripts/paper_tables.py
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


from decimal import Decimal, ROUND_HALF_UP


def J(rel):
    return json.load(open(ROOT / rel), parse_float=Decimal)


def F(x, spec):
    """Exact half-up rounding of the JSON decimal literal (no binary-float ties)."""
    x = Decimal(x) if not isinstance(x, Decimal) else x
    sign = spec.startswith("+")
    nd = int(spec.lstrip("+").lstrip(".").rstrip("f"))
    q = x.quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    if q == 0:
        q = abs(q)
    s = f"{q:.{nd}f}"
    return ("+" + s if sign and q >= 0 else s)


def P(v, nd=1):  # fraction -> percent string
    return "---" if v is None else F(v * 100, f".{nd}f")


def S(v, nd=1):  # seconds etc.
    return "---" if v is None else F(v, f".{nd}f")


def ev_get(v):
    return v.get("eval", v)


ar = J("results/all_results.json")
E, TR = ar["evals"], ar["training"]
wb = J("results/evals/step2_wild_bets_gate.json")["variants"]
wbab = J("results/evals/step2_wild_bet1_ablations.json")["variants"]
j2b2 = J("results/evals/job2b2_7b_offline_suite.json")["variants"]
j2b3a = J("results/evals/job2b3a_online_7b_direct_opd_eval.json")["results"]
p64a = J("results/evals/pass64_support_gate.json")["results"]
p64b = J("results/evals/pass64_missing_gate.json")["results"]
p64c = J("results/evals/job1a_pass64_controls.json")["results"]
p64_7b = J("results/evals/job2b_pass64_compare.json")["results"]
j3 = J("results/evals/job3_06b_baselines_eval.json")["results"]
j3b = J("results/evals/job3b_06b_offline_suite.json")["variants"]
j3c = J("results/evals/job3c_06b_hybrid_grpo_relex.json")["variants"]
j3p = J("results/evals/job3_06b_pass64_compare.json")["results"]
p5b = J("results/evals/phase5a_4b_baselines_eval.json")["results"]
p5o = J("results/evals/phase5a_4b_offline_suite.json")["variants"]
p5p = J("results/evals/phase5a_4b_pass64.json")["results"]
p6 = J("results/evals/phase6_code_migration.json")
p6p = J("results/evals/phase6_code_pass64.json")["results"]
u1 = J("results/evals/upgrade1_statistical_significance.json")
u2 = J("results/evals/upgrade2_code_instruct_ablation.json")
u3a = J("results/evals/upgrade3a_multiseed_06b_code.json")
u3b = J("results/evals/upgrade3b_multiseed_4b.json")
j1b = J("results/evals/job1b_r1_multiseed.json")["variants"]
pb = J("results/evals/capstone_probe_b_olmo3_trajectory_and_anatomy.json")["results"]


def fit(v):
    c = v.get("fit") or v.get("compile") or {}
    return c.get("fit_sec")


def ar_row(key):
    e = E[key]
    return dict(m=e["math500_avg8"], mp=e["math500_pass8"], h=e["math500_hard_avg8"], a=e["amc23_avg16"], ap=e["amc23_pass16"], g=e["gsm8k_avg4"])


def nest_row(e):
    e = ev_get(e)
    return dict(m=e["math500"]["avg_at_k"], mp=e["math500"]["pass_at_k"], h=e["math500"]["hard_L4_5_avg_at_k"], hp=e["math500"]["hard_L4_5_pass_at_k"],
                a=e["amc23"]["avg_at_k"], ap=e["amc23"]["pass_at_k"], g=e.get("gsm8k", {}).get("avg_at_k"),
                ai=e.get("aime_25_26", {}).get("avg_at_k"), aip=e.get("aime_25_26", {}).get("pass_at_k"))


def c64(d, k, sub="amc23_k64"):
    return d[k][sub]["curve"]["pass@64"]


out = {}
B = lambda s: r"\textbf{" + s + "}"
bm = lambda s: r"$\mathbf{" + s + "}$"
m_ = lambda s: f"${s}$"

# ---------------------------------------------------------------- Table 3 (1.7B)
gw = TR["qwen3_scratch_grpo_s42"]["wall_sec"]
rows17 = [
    (r"\texttt{Qwen3-1.7B-Base}", "---", "No", "$0$", ar_row("hub:Qwen/Qwen3-1.7B-Base"), c64(p64a, "hub:Qwen/Qwen3-1.7B-Base")),
    (r"25\% Scratch GRPO (\texttt{step\_20})", "---", "Yes", f"${F(gw / 4 / 60,'.1f')}$\\,m$^\\dagger$", ar_row("ckpt:qwen3_scratch_grpo_s42/step_20"), c64(p64a, "ckpt:qwen3_scratch_grpo_s42/step_20")),
    (r"100\% Scratch GRPO (\texttt{step\_80})", "---", "Yes", f"${F(gw / 60,'.1f')}$\\,m", ar_row("ckpt:qwen3_scratch_grpo_s42/final"), None),
    (r"\textbf{Standalone RELEX} (25\%+CPU)", "---", "Yes", f"${F((gw / 4 + TR['qwen3_relex_25_s42']['wall_sec']) / 60,'.1f')}$\\,m", ar_row("ckpt:qwen3_relex_25_s42/final"), c64(p64a, "ckpt:qwen3_relex_25_s42/final")),
    "MID",
    (r"Online Direct-OPD (25\%)", "1.5B", "Yes", f"${F(TR['qwen3_direct_opd_25_s42']['wall_sec'] / 60,'.1f')}$\\,m", ar_row("ckpt:qwen3_direct_opd_25_s42/final"), c64(p64a, "ckpt:qwen3_direct_opd_25_s42/final")),
    (r"Online Res-OPD (25\%)", "1.5B", "Yes", f"${F(TR['qwen3_res_opd_25_s42']['wall_sec'] / 60,'.1f')}$\\,m", ar_row("ckpt:qwen3_res_opd_25_s42/final"), c64(p64b, "ckpt:qwen3_res_opd_25_s42/final")),
    (r"\textbf{Offline R1 AllTok} ($\alpha=1.0$)", "1.5B", r"\textbf{No}", f"${F(fit(wbab['r1_alltok_direct_opd_a1.0']),'.1f')}$\\,s", nest_row(wbab["r1_alltok_direct_opd_a1.0"]), c64(p64c, "r1_alltok_direct_opd_a1.0")),
    (r"\textbf{Offline R1 Fork} ($\alpha=1.0$)", "1.5B", r"\textbf{No}", f"${F(fit(wb['r1_fork_compiler_a1.0']),'.1f')}$\\,s", nest_row(wb["r1_fork_compiler_a1.0"]), c64(p64b, "r1_fork_compiler_a1.0")),
    (r"\textbf{Offline R1 Fork} ($\alpha=1.5$)", "1.5B", r"\textbf{No}", f"${F(fit(wb['r1_fork_compiler_a1.5']),'.1f')}$\\,s", nest_row(wb["r1_fork_compiler_a1.5"]), c64(p64c, "r1_fork_compiler_a1.5")),
    "MID",
    (r"Online Direct-OPD (25\%)", "7B", "Yes", "---", nest_row(j2b3a["ckpt:online_7b_direct_opd_25_s42/final"]), p64_7b["online_7b_direct_opd_25_s42"]["amc23"]["curve"]["pass@64"]),
    (r"\textbf{Offline R1 AllTok} ($\alpha=1.0$)", "7B", r"\textbf{No}", f"${F(fit(j2b2['r1_7b_alltok_direct_opd_a1.0']),'.1f')}$\\,s", nest_row(j2b2["r1_7b_alltok_direct_opd_a1.0"]), p64_7b["r1_7b_alltok_direct_opd_a1.0"]["amc23"]["curve"]["pass@64"]),
    (r"\textbf{Offline R1 Fork 2R Fixed} ($\alpha=1.0$)", "7B", r"\textbf{No}", f"${F(fit(j2b2['r1_7b_fork_2round_fixed_a1.0']),'.1f')}$\\,s", nest_row(j2b2["r1_7b_fork_2round_fixed_a1.0"]), None),
    (r"\textbf{Offline R1 Fork 2R Moving} ($\alpha=1.0$)", "7B", r"\textbf{No}", f"${F(fit(j2b2['r1_7b_fork_2round_moving_a1.0']),'.1f')}$\\,s", nest_row(j2b2["r1_7b_fork_2round_moving_a1.0"]), p64_7b["r1_7b_fork_2round_moving_a1.0"]["amc23"]["curve"]["pass@64"]),
]
lines = []
for r in rows17:
    if r == "MID":
        lines.append(r"\midrule")
        continue
    name, teach, ver, t, d, p = r
    lines.append(f"{name} & {teach} & {ver} & {t} & ${P(d['m'])} / {P(d['mp'])}$ & ${P(d['h'])}$ & ${P(d['a'])} / {P(d['ap'])}$ & ${P(d['g'])}$ & " + ("---" if p is None else f"${P(p)}$") + r" \\")
out["tab17b"] = "\n".join(lines)

# ---------------------------------------------------------------- Table 4 (0.6B)
rows06 = [
    (r"\texttt{Qwen3-0.6B-Base}", "No", "$0$", nest_row(j3["hub:Qwen/Qwen3-0.6B-Base"]), j3p["qwen3_06b_base"]),
    (r"25\% Scratch GRPO (\texttt{step\_20})", "Yes", "---", nest_row(j3["ckpt:qwen3_06b_scratch_grpo_s42/step_20"]), None),
    (r"\textbf{Standalone RELEX} (25\%+CPU)", "Yes", "---", nest_row(j3["ckpt:qwen3_06b_relex_25_s42/final"]), j3p["qwen3_06b_relex_25_s42"]),
    (r"Online Direct-OPD (25\%)", "Yes", "---", nest_row(j3["ckpt:online_7b_to_06b_direct_opd_25_s42/final"]), j3p["online_7b_to_06b_direct_opd_25_s42"]),
    (r"\textbf{Offline R1 AllTok} ($\alpha=1.0$)", r"\textbf{No}", f"${F(fit(j3b['r1_7b_to_06b_alltok_direct_opd_a1.0']),'.1f')}$\\,s", nest_row(j3b["r1_7b_to_06b_alltok_direct_opd_a1.0"]), j3p["r1_7b_to_06b_alltok_direct_opd_a1.0"]),
    (r"\textbf{Offline R1 Fork} ($\alpha=1.5$)", r"\textbf{No}", f"${F(fit(j3b['r1_7b_to_06b_fork_compiler_a1.5']),'.1f')}$\\,s", nest_row(j3b["r1_7b_to_06b_fork_compiler_a1.5"]), j3p["r1_7b_to_06b_fork_compiler_a1.5"]),
    (r"\textbf{Offline R1 Fork 2R Fixed}", r"\textbf{No}", f"${F(fit(j3b['r1_7b_to_06b_fork_2round_fixed_a1.0']),'.1f')}$\\,s", nest_row(j3b["r1_7b_to_06b_fork_2round_fixed_a1.0"]), None),
    (r"\textbf{Offline R1 Fork 2R Moving}", r"\textbf{No}", f"${F(fit(j3b['r1_7b_to_06b_fork_2round_moving_a1.0']),'.1f')}$\\,s", nest_row(j3b["r1_7b_to_06b_fork_2round_moving_a1.0"]), j3p["r1_7b_to_06b_fork_2round_moving_a1.0"]),
    (r"Hybrid R1 Fork + 25\% GRPO + RELEX", "Yes", "---", nest_row(j3c["r1_7b_to_06b_fork_plus_grpo_relex"]), None),
]
lines = []
for name, ver, t, d, p in rows06:
    p64 = None if p is None else p["amc23"]["curve"]["pass@64"]
    lines.append(f"{name} & {ver} & {t} & ${P(d['m'])} / {P(d['mp'])}$ & ${P(d['h'])} / {P(d['hp'])}$ & ${P(d['a'])} / {P(d['ap'])}$ & ${P(d['g'])}$ & " + ("---" if p64 is None else f"${P(p64)}$") + r" \\")
out["tab06b"] = "\n".join(lines)

# ---------------------------------------------------------------- Table 5 (4B)
rows4 = [
    (r"\texttt{Qwen3-4B-Base}", "$0$", nest_row(p5o["qwen3_4b_base"]), "qwen3_4b_base"),
    (r"25\% Scratch GRPO (\texttt{step\_20})", "---", nest_row(p5b["qwen3_4b_scratch_grpo_25_s42"]), None),
    (r"\textbf{Standalone RELEX} (25\%+CPU)", "---", nest_row(p5b["qwen3_4b_relex_25_s42"]), "qwen3_4b_relex_25_s42"),
    (r"\textbf{Offline R1 AllTok} ($\alpha=1.0$)", f"${F(fit(p5o['r1_14b_to_4b_alltok_direct_opd_a1.0']),'.1f')}$\\,s", nest_row(p5o["r1_14b_to_4b_alltok_direct_opd_a1.0"]), "r1_14b_to_4b_alltok_direct_opd_a1.0"),
    (r"\textbf{Offline R1 Fork} ($\alpha=1.0$)", "---", nest_row(p5o["r1_14b_to_4b_fork_compiler_a1.0"]), "r1_14b_to_4b_fork_compiler_a1.0"),
    (r"\textbf{Offline R1 Fork} ($\alpha=1.5$)", "---", nest_row(p5o["r1_14b_to_4b_fork_compiler_a1.5"]), None),
    (r"\textbf{Offline R1 Fork 2R Moving}", f"${F(fit(p5o['r1_14b_to_4b_fork_2round_moving_a1.0']),'.1f')}$\\,s", nest_row(p5o["r1_14b_to_4b_fork_2round_moving_a1.0"]), None),
]
lines = []
for name, t, d, pk in rows4:
    if pk:
        a64 = P(p5p[pk]["amc23"]["curve"]["pass@64"])
        h32 = P(p5p[pk]["math500_hard_L4_5"]["curve"]["pass@32"])
        tail = f"${a64}$ & ${h32}$"
    else:
        tail = "--- & ---"
    lines.append(f"{name} & {t} & ${P(d['m'])} / {P(d['mp'])}$ & ${P(d['h'])} / {P(d['hp'])}$ & ${P(d['a'])} / {P(d['ap'])}$ & ${P(d['ai'])} / {P(d['aip'])}$ & {tail}" + r" \\")
out["tab4b"] = "\n".join(lines)

# ---------------------------------------------------------------- Table 6 (Code)
def code_row(e):
    e = ev_get(e)
    return e["humaneval_plus"]["avg_at_k"], e["humaneval_plus"]["pass_at_k"], e["mbpp_plus"]["avg_at_k"], e["mbpp_plus"]["pass_at_k"]

rowsc = [
    (r"\texttt{Qwen3-1.7B-Base}", "$0$", p6["baselines"]["qwen3_17b_base"], "qwen3_17b_base"),
    (r"25\% Scratch GRPO", "---", p6["baselines"]["code_scratch_grpo_25_s42"], None),
    (r"\textbf{Standalone RELEX}", "---", p6["baselines"]["code_relex_25_s42"], "code_relex_25_s42"),
    (r"Online Direct-OPD (25\%)", "---", p6["online"]["online_code_direct_opd_25_s42"], "online_code_direct_opd_25_s42"),
    (r"\textbf{Offline R1 AllTok}", None, p6["offline"]["r1_code_alltok_direct_opd_a1.0"], "r1_code_alltok_direct_opd_a1.0"),
    (r"\textbf{Offline R1 Fork} ($\alpha=1.0$)", None, p6["offline"]["r1_code_fork_compiler_a1.0"], None),
    (r"\textbf{Offline R1 Fork 2R Fix}", None, p6["offline"]["r1_code_fork_2round_fixed_a1.0"], None),
    (r"\textbf{Offline R1 Fork 2R Mov}", None, p6["offline"]["r1_code_fork_2round_moving_a1.0"], "r1_code_fork_2round_moving_a1.0"),
]
lines = []
for name, t, e, pk in rowsc:
    if t is None:
        t = f"${F(fit(e),'.1f')}$\\,s"
    ha, hp, ma, mp = code_row(e)
    lines.append(f"{name} & {t} & ${P(ha)} / {P(hp)}$ & ${P(ma)} / {P(mp)}$ & " + ("---" if pk is None else f"${P(p6p[pk]['curve']['pass@64'])}$") + r" \\")
out["tabcode"] = "\n".join(lines)

# ---------------------------------------------------------------- Table 1 (step 0)
def s0(rel, path):
    d = J(rel)["overlap_vs_sharpening_null"]
    f = d[path]["forks_top20pct"]
    return d.get("matched_null_T", J(rel)["overlap_vs_sharpening_null"].get("matched_null_T")), f["absorbed_frac_gen"], f["absorbed_frac_temp_null"], f["excess_absorption_over_null"]

def s0T(rel, path):
    return J(rel)["overlap_vs_sharpening_null"][path]["matched_null_T"]

lines = []
for name, rel, path in [
    (r"Qwen2.5-1.5B $\to$ Qwen3-1.7B", "results/step0_report.json", "m2_cross_on_m2_rollouts"),
    (r"Qwen2.5-7B $\to$ Qwen3-1.7B", "results/evals/step0_highgap_7b_to_qwen3.json", "m2_cross_on_m2_rollouts"),
    (r"Qwen2.5-7B $\to$ Qwen3-0.6B", "results/evals/step0_highgap_7b_to_qwen3_06b.json", "m2_cross_on_m2_rollouts"),
    (r"Qwen2.5-14B $\to$ Qwen3-4B", "results/evals/phase5a_step0_14b_to_qwen3_4b.json", "m2_on_m2_rollouts"),
    (r"AceCoder-7B $\to$ Qwen3-1.7B (Code)", "results/evals/phase6_step0_code_rlvr.json", "m2_on_m2_rollouts"),
]:
    _, raw, null, exc = s0(rel, path)
    lines.append(f"{name} & ${F(s0T(rel, path),'.2f')}$ & ${P(raw)}$ & ${P(null)}$ & " + r"\textbf{" + f"{F(exc * 100,'+.1f')}" + r"\,pp} \\")
oc = pb["olmo3_code"]["trajectory_from_s1_300k"]["main_stage3"]
f = oc["vs_pure_rl"]["forks_top20pct"]
raw = f["absorbed_frac_raw"]
exc = f["excess_absorption_over_null"]
lines.append(r"OLMo~3 7B Code (S1$\to$S3, pure RL) & " + f"${F(oc['matched_null_T'],'.2f')}$ & ${P(raw)}$ & ${F((raw - exc) * 100,'.1f')}$ & " + r"\textbf{" + f"{F(exc * 100,'+.1f')}" + r"\,pp} \\")
out["tabstep0"] = "\n".join(lines)

# ---------------------------------------------------------------- Table 2 (OLMo 3)
lab = {"stage1_750k": r"\texttt{S1-step750k} (53\% S1)", "stage1_end": r"\texttt{S1-step1.41M} (100\% S1)", "stage2_mid": r"\texttt{S2-step24k} (50\% Dolm.)",
       "stage2_end": r"\texttt{S2-step47.7k} (100\% Dolm.)", "main_stage3": r"\texttt{main} (\texttt{S3-step11.9k})"}
lines = []
for ck, nm in lab.items():
    m = pb["olmo3_math"]["trajectory_from_s1_300k"][ck]
    c = pb["olmo3_code"]["trajectory_from_s1_300k"][ck]
    me = m["vs_pure_rl"]["forks_top20pct"]["excess_absorption_over_null"] * 100
    ce = c["vs_pure_rl"]["forks_top20pct"]["excess_absorption_over_null"] * 100
    lines.append(f"{nm} & ${F(m['mean_entropy'],'.3f')}$ & ${F(me,'+.1f')}$\\,pp & ${F(c['mean_entropy'],'.3f')}$ & ${F(ce,'+.1f')}$\\,pp \\\\")
out["tabolmo"] = "\n".join(lines)

# ---------------------------------------------------------------- Anatomy
cats = ["discourse_planning_backtracking", "math_algebra_digits", "code_control_api", "punctuation_formatting_newlines", "other_content_words"]
lines = []
for hdr, an, ntop in [
    (r"OLMo~3 Math (S1$\to$S2, pure RL)", pb["olmo3_math"]["fork_anatomy_s1_to_s2_pure_rl"], pb["olmo3_math"]["fork_anatomy_s1_to_s2_pure_rl"]["n_top20_forks"]),
    (r"OLMo~3 Code (S1$\to$S2, pure RL)", pb["olmo3_code"]["fork_anatomy_s1_to_s2_pure_rl"], pb["olmo3_code"]["fork_anatomy_s1_to_s2_pure_rl"]["n_top20_forks"]),
    (r"Qwen2.5-7B $\to$ Qwen3-1.7B (Math)", pb["qwen25_7b_to_qwen3_17b_math"]["fork_anatomy"], pb["qwen25_7b_to_qwen3_17b_math"]["fork_anatomy"]["n_top20_forks"]),
]:
    lines.append(r"\multicolumn{9}{@{}l}{\emph{" + hdr + r"}} \\")
    a, i = an["absorbed_forks"], an["irreducible_orthogonal_forks"]
    for nm, d in [("Absorbed", a), (r"\textbf{Irreducible}", i)]:
        cells = " & ".join(f"${P(d['category_breakdown'][c]['frac'])}$" for c in cats)
        if d is i and "OLMo~3 Math" in hdr:
            dr = d["category_breakdown"][cats[0]]["frac"] / a["category_breakdown"][cats[0]]["frac"]
            cells = cells.replace("$ & ", f"$ (${F(dr,'.1f')}\\times$) & ", 1)
        ratio = f" (${F(d['mean_abs_delta_rl'] / a['mean_abs_delta_rl'],'.1f')}\\times$)" if d is i else ""
        lines.append(f"{nm} & ${d['count']:,}$ (${F(d['count'] / ntop * 100,'.1f')}$) & ${F(d['mean_entropy'],'.3f')}$ & ${F(d['mean_abs_delta_rl'],'.3f')}${ratio} & {cells} \\\\".replace(",", "{,}", 1) if False else
                     f"{nm} & ${d['count']:,}$ (${F(d['count'] / ntop * 100,'.1f')}$) & ${F(d['mean_entropy'],'.3f')}$ & ${F(d['mean_abs_delta_rl'],'.3f')}${ratio} & {cells} \\\\")
    lines.append(r"\midrule")
out["tabanat"] = "\n".join(lines[:-1]).replace(",", "{,}").replace("{,}$ (", "$ (") if False else "\n".join(lines[:-1])

# ---------------------------------------------------------------- U2
uv = u2["variants"]
pc = u1["paired_comparisons"]["U2_Code_Instruct_1.7B"]
lines = []
for nm, k, cmp_key in [
    (r"\texttt{Qwen3-1.7B} Instruct (Base)", "qwen3_17b_instruct_base", None),
    (r"\textbf{Offline R1 Code AllTok} ($\alpha=1.0$)", "r1_code_inst_alltok_direct_opd_a1.0", "ref"),
    (r"\textbf{Offline R1 Code Fork} ($\alpha=1.0$)", "r1_code_inst_fork_compiler_a1.0", "r1_code_inst_fork_compiler_a1.0_vs_alltok_mbpp_avg8"),
    (r"\textbf{Offline R1 Code Fork} ($\alpha=1.5$)", "r1_code_inst_fork_compiler_a1.5", "r1_code_inst_fork_compiler_a1.5_vs_alltok_mbpp_avg8"),
    (r"\textbf{Offline R1 Code Fork 2R Moving}", "r1_code_inst_fork_2round_moving_a1.0", "r1_code_inst_fork_2round_moving_a1.0_vs_alltok_mbpp_avg8"),
]:
    e = uv[k]["eval"]
    H = e["humaneval_plus"]["sample_mean_entropy"]
    if cmp_key is None:
        tail = "--- & ---"
    elif cmp_key == "ref":
        tail = r"\emph{(reference)} & ---"
    else:
        c = pc[cmp_key]
        lo, hi = c["bootstrap_95ci"]
        tail = f"${F(c['diff_a_minus_b'] * 100,'+.2f')}$ $[{F(lo * 100,'+.2f')}, {F(hi * 100,'+.2f')}]$ & ${F(c['paired_permutation_p_two_sided'],'.3f')}$"
    lines.append(f"{nm} & ${P(e['humaneval_plus']['avg_at_k'])} / {P(e['humaneval_plus']['pass_at_k'])}$ & ${P(e['mbpp_plus']['avg_at_k'])} / {P(e['mbpp_plus']['pass_at_k'])}$ & ${F(H,'.4f')}$ & {tail} \\\\")
out["tabu2"] = "\n".join(lines)

# ---------------------------------------------------------------- U3 (ddof=1 from raw seeds)
def seeds_stat(vals):
    vals = [Decimal(v) for v in vals]
    return st.mean(vals) * 100, Decimal(st.stdev([float(v) for v in vals]) * 100)

def u3cell(d):
    vals = [v for v in d["seeds"].values() if v is not None]
    m, s = seeds_stat(vals)
    return f"{F(m,'.1f')}\\% \\pm {F(s,'.1f')}\\%", m, s

ms = u3a["summary_3seed"]
mb = u3b["summary_3seed"]
s17 = {}
for met, (b, kk) in {"m": ("math500", "avg_at_k"), "h": ("math500", "hard_L4_5_avg_at_k"), "a": ("amc23", "avg_at_k")}.items():
    vals = [wb["r1_fork_compiler_a1.5"]["eval"][b][kk]] + [ev_get(j1b[k])[b][kk] for k in ("r1_fork_compiler_s101_a1.5", "r1_fork_compiler_s202_a1.5")]
    m, s = seeds_stat(vals)
    s17[met] = (f"{F(m,'.1f')}\\% \\pm {F(s,'.1f')}\\%", m, s, vals)
U3 = {
    "06_all": [u3cell(ms["math_06b"]["r1_7b_to_06b_alltok_direct_opd_a1.0"][k]) for k in ("math500_avg8", "gsm8k_avg4", "amc23_avg16")],
    "06_fk": [u3cell(ms["math_06b"]["r1_7b_to_06b_fork_2round_moving_a1.0"][k]) for k in ("math500_avg8", "gsm8k_avg4", "amc23_avg16")],
    "17_fk": [s17["m"][:3], s17["h"][:3], s17["a"][:3]],
    "4_all": [u3cell(mb["r1_14b_to_4b_alltok_direct_opd_a1.0"][k]) for k in ("math500_avg8", "hard_L4_5_avg8", "amc23_avg16")],
    "4_fk": [u3cell(mb["r1_14b_to_4b_fork_2round_moving_a1.0"][k]) for k in ("math500_avg8", "hard_L4_5_avg8", "amc23_avg16")],
    "c_all": [u3cell(ms["code_17b"]["r1_code_alltok_direct_opd_a1.0"][k]) for k in ("humaneval_plus_avg8", "mbpp_plus_avg8", "humaneval_plus_pass8")],
    "c_fk": [u3cell(ms["code_17b"]["r1_code_fork_2round_moving_a1.0"][k]) for k in ("humaneval_plus_avg8", "mbpp_plus_avg8", "mbpp_plus_pass8")],
}
U3_SEEDS = {"06_all": "42, 123, 456", "06_fk": "42, 123, 456", "17_fk": "42, 101, 202", "4_all": "42, 123", "4_fk": "42, 123", "c_all": "42, 123", "c_fk": "42, 123"}
out["tabu3"] = "\n".join(
    f"{k} & {U3_SEEDS[k]} & " + " & ".join("$" + c[0].replace("\\%", "") + "$" for c in v) + " \\\\" for k, v in U3.items())
U3_STD = [c[2] for v in U3.values() for c in v]

# ---------------------------------------------------------------- U1
P1 = u1["paired_comparisons"]
SC = u1["scalar_comparisons"]

def u1row(name, test, c, use_mcnemar=False):
    lo, hi = c["bootstrap_95ci"]
    p = c["mcnemar_exact_p_two_sided"] if use_mcnemar else c["paired_permutation_p_two_sided"]
    return f"{name} & {test} & ${F(c['diff_a_minus_b'] * 100,'+.2f')}$ & $[{F(lo * 100,'+.2f')}, {F(hi * 100,'+.2f')}]$ & ${F(p,'.4f')}$ \\\\"

g17 = P1["1.7B_amc23_k64"]
g06 = P1["0.6B_amc23_k64_and_hard32"]
gp = P1["U3a_Multiseed_Paired"]
lines = [
    r"\multicolumn{5}{@{}l}{\emph{$1.7\mathrm{B}$ AMC23 ($k=64$)}} \\",
    u1row(r"Fork ($\alpha=1.5$) vs.\ Base", "Perm., avg@64", g17["r1_fork_a1.5_vs_base_avg64"]),
    u1row(r"Fork ($\alpha=1.5$) vs.\ Base", "McNemar, P@64", g17["r1_fork_a1.5_vs_base_pass64"], True),
    u1row(r"Fork ($\alpha=1.5$) vs.\ Online Res-OPD", "McNemar, P@64", g17["r1_fork_a1.5_vs_online_res_opd_pass64"], True),
    u1row(r"Fork ($\alpha=1.5$) vs.\ Standalone RELEX", "Perm., avg@64", g17["r1_fork_a1.5_vs_relex_avg64"]),
    r"\midrule",
    r"\multicolumn{5}{@{}l}{\emph{$0.6\mathrm{B}$ AMC23 ($k=64$) and Hard L4--5 ($k=32$)}} \\",
    u1row(r"AMC23: Fork 2R vs.\ Base", "Perm., avg@64", g06["r1_fork_2r_vs_base_amc23_avg64"]),
    u1row(r"AMC23: Fork 2R vs.\ Online Direct-OPD", "Perm., avg@64", g06["r1_fork_2r_vs_online_direct_opd_amc23_avg64"]),
    u1row(r"Hard L4--5: Fork 2R vs.\ Base", "Perm., avg@32", g06["r1_fork_2r_vs_base_hard32_avg"]),
    u1row(r"Hard L4--5: Fork 2R vs.\ Online Direct-OPD", "Perm., avg@32", g06["r1_fork_2r_vs_online_direct_opd_hard32_avg"]),
    r"\midrule",
    r"\multicolumn{5}{@{}l}{\emph{$0.6\mathrm{B}$ Math, pooled multi-seed (\texttt{s123+s456})}} \\",
    u1row(r"Pooled MATH-500: Fork 2R vs.\ Base", "Perm., avg@8", gp["0.6B_pooled_s123_s456_fork2r_vs_base_math500_avg8"]),
    u1row(r"Pooled MATH-500: Fork 2R vs.\ Online Direct-OPD", "Perm., avg@8", gp["0.6B_pooled_s123_s456_fork2r_vs_online_direct_opd_math500_avg8"]),
    u1row(r"Pooled GSM8K: Fork 2R vs.\ Base", "Perm., avg@4", gp["0.6B_pooled_s123_s456_fork2r_vs_base_gsm8k_avg4"]),
    u1row(r"Pooled GSM8K: Fork 2R vs.\ Online Direct-OPD", "Perm., avg@4", gp["0.6B_pooled_s123_s456_fork2r_vs_online_direct_opd_gsm8k_avg4"]),
    u1row(r"Pooled GSM8K: Fork 2R vs.\ Standalone RELEX", "Perm., avg@4", gp["0.6B_pooled_s123_s456_fork2r_vs_relex_gsm8k_avg4"]),
    r"\midrule",
    r"\multicolumn{5}{@{}l}{\emph{$1.7\mathrm{B}$ Code (\texttt{s123}) and legacy $0.6\mathrm{B}$ scalar summaries (\texttt{s42})}} \\",
    u1row(r"HE+: AllTok vs.\ Fork 2R", "Perm., avg@8", gp["Code_s123_alltok_vs_fork2r_he_avg8"]),
]
sc6 = SC["0.6B_offline_math500_gsm8k"]
for nm, k in [(r"$0.6\mathrm{B}$ MATH-500: Fork 2R vs.\ Base", "r1_fork_2r_vs_base_math500_avg8"), (r"$0.6\mathrm{B}$ GSM8K: Fork 2R vs.\ Online Direct-OPD", "r1_fork_2r_vs_online_direct_opd_gsm8k_avg4")]:
    c = sc6[k]
    lines.append(f"{nm} & $z$-test, $N={c['n_problems']}$ & ${F(c['diff_a_minus_b'] * 100,'+.2f')}$ & --- & ${F(c['two_prop_z_p_problem_n'],'.4f')}$ \\\\")
out["tabu1"] = "\n".join(lines)


# ---------------------------------------------------------------- key prose values (exact display strings)
def pct(x, nd=1):
    return F(Decimal(x) * 100, f".{nd}f")


svd = J("results/evals/phase4_effective_rank_svd.json")["summary"]
fg = J("results/evals/phase4_forgetting_audit.json")["results"]
dv = J("results/evals/phase4_diversity_audit.json")["results"]
wbm = J("results/evals/step2_wild_bets_gate.json")["meta"]
s0_7b = J("results/evals/step0_highgap_7b_to_qwen3.json")
s0_15 = J("results/step0_report.json")
ar_fork = [svd[k] for k in ("alltok_direct_opd", "alltok_af_resopd", "fork_af_resopd_anchor")]
fork_fit = wb["r1_fork_compiler_a1.5"]["compile"]["fit_sec"]
e2e = Decimal(wbm["gen_sec"]) + Decimal(wbm["cache_sec"]) + Decimal(fork_fit)
online = [TR["qwen3_direct_opd_25_s42"]["wall_sec"], TR["qwen3_scratch_grpo_s42"]["wall_sec"]]
fits = sorted(Decimal(m.group(1)) for k in ("tab17b", "tab06b", "tab4b", "tabcode") for m in __import__("re").finditer(r"\$(\d+\.\d)\$\\,s", out[k]))
fg_keys = ("r1_alltok_direct_opd_a1.0", "r1_fork_compiler_a1.0", "r1_fork_compiler_a1.5")
pv = [u1["paired_comparisons"]["U2_Code_Instruct_1.7B"][f"{k}_vs_alltok_mbpp_avg8"]["paired_permutation_p_two_sided"]
      for k in ("r1_code_inst_fork_compiler_a1.0", "r1_code_inst_fork_2round_moving_a1.0")]
FACTS = {
    "e2e_total": F(e2e, ".1f"), "e2e_gen": F(wbm["gen_sec"], ".1f"), "e2e_cache": F(wbm["cache_sec"], ".1f"), "e2e_fit": F(fork_fit, ".1f"),
    "e2e_min": F(e2e / 60, ".1f"),
    "speedup_e2e": f"{F(Decimal(online[0]) / e2e, '.0f')}$--${F(Decimal(online[1]) / e2e, '.0f')}",
    "speedup_fit": f"{F(Decimal(online[0]) / Decimal(fork_fit), '.0f')}$--${F(Decimal(online[1]) / Decimal(fork_fit), '.0f')}",
    "fit_range": f"{int(fits[0])}$--${F(fits[-1], '.0f')}",
    "erank_kd": F(svd["raw_endpoint_kd"]["mean_effective_rank"], ".2f"),
    "erank_range": f"{F(min(v['mean_effective_rank'] for v in ar_fork), '.2f')}$--${F(max(v['mean_effective_rank'] for v in ar_fork), '.2f')}",
    "top1_kd": pct(svd["raw_endpoint_kd"]["mean_top1_energy"]),
    "top1_range": f"{pct(min(v['mean_top1_energy'] for v in ar_fork))}$--${pct(max(v['mean_top1_energy'] for v in ar_fork))}",
    "top4_range": f"{pct(min(v['mean_top4_energy'] for v in ar_fork))}$--${pct(max(v['mean_top4_energy'] for v in ar_fork))}",
    "fork_norm_share": pct(svd["fork_af_resopd_anchor"]["mean_fro_norm"] / svd["alltok_af_resopd"]["mean_fro_norm"]),
    "fork_norm_ratio": f"{F(svd['fork_af_resopd_anchor']['mean_fro_norm'], '.4f')} / {F(svd['alltok_af_resopd']['mean_fro_norm'], '.4f')}",
    "rand20_share": pct(svd["rand20_direct_opd"]["mean_fro_norm"] / svd["alltok_direct_opd"]["mean_fro_norm"]),
    "rand20_ratio": f"{F(svd['rand20_direct_opd']['mean_fro_norm'], '.4f')} / {F(svd['alltok_direct_opd']['mean_fro_norm'], '.4f')}",
    "rand20_erank": F(svd["rand20_direct_opd"]["mean_effective_rank"], ".2f"),
    "mmlu_range": f"{pct(min(fg[k]['mmlu_nonmath_500'] for k in fg_keys))}$--${pct(max(fg[k]['mmlu_nonmath_500'] for k in fg_keys))}",
    "arc_range": f"{pct(min(fg[k]['arc_challenge_500'] for k in fg_keys))}$--${pct(max(fg[k]['arc_challenge_500'] for k in fg_keys))}",
    "mmlu_base": pct(fg["qwen3_base"]["mmlu_nonmath_500"]), "arc_base": pct(fg["qwen3_base"]["arc_challenge_500"]),
    "div_fork": F(dv["r1_fork_compiler_a1.0"]["amc23"]["mean_1_minus_selfbleu_correct"], ".3f"),
    "div_fork_fail": F(dv["r1_fork_compiler_a1.0"]["amc23"]["mean_distinct_failed_answers"], ".1f"),
    "div_alltok": F(dv["r1_alltok_direct_opd_a1.0"]["amc23"]["mean_1_minus_selfbleu_correct"], ".3f"),
    "div_alltok_fail": F(dv["r1_alltok_direct_opd_a1.0"]["amc23"]["mean_distinct_failed_answers"], ".1f"),
    "div_opd": F(dv["online_direct_opd_25_s42"]["amc23"]["mean_1_minus_selfbleu_correct"], ".3f"),
    "div_opd_fail": F(dv["online_direct_opd_25_s42"]["amc23"]["mean_distinct_failed_answers"], ".1f"),
    "drl_7b": F(s0_7b["overlap_vs_sharpening_null"]["m2_cross_on_m2_rollouts"]["forks_top20pct"]["mean_abs_delta_rl"], ".3f"),
    "drl_15b": F(s0_15["overlap_vs_sharpening_null"]["m2_cross_on_m2_rollouts"]["forks_top20pct"]["mean_abs_delta_rl"], ".3f"),
    "gamma_15b": pct(s0_15["cold_start_audit"]["m2_cross"]["cold_start_hard_frac"]),
    "gamma_7b": pct(s0_7b["cold_start_audit"]["m2_cross"]["cold_start_hard_frac"]),
    "gamma_06b": pct(J("results/evals/step0_highgap_7b_to_qwen3_06b.json")["cold_start_audit"]["m2_cross"]["cold_start_hard_frac"]),
    "gamma_4b": pct(J("results/evals/phase5a_step0_14b_to_qwen3_4b.json")["cold_start_audit"]["math500_120"]["cold_start_hard_frac"]),
    "gamma_4b_hard": pct(J("results/evals/phase5a_step0_14b_to_qwen3_4b.json")["cold_start_audit"]["math500_hard_L4_5"]["cold_start_hard_frac"]),
    "gamma_code": pct(J("results/evals/phase6_step0_code_rlvr.json")["cold_start_audit"]["cold_start_hard_frac"]),
    "p32_fork_4b": pct(p5p["r1_14b_to_4b_fork_compiler_a1.0"]["amc23"]["curve"]["pass@32"]),
    "p32_relex_4b": pct(p5p["qwen3_4b_relex_25_s42"]["amc23"]["curve"]["pass@32"]),
    "u3_std_range": f"{F(min(U3_STD), '.1f')}$--${F(max(U3_STD), '.1f')}",
    "u2_p_range": f"{F(min(pv), '.3f')}$--${F(max(pv), '.3f')}",
    "vocab": f"{s0_15['vocab_intersection']['shared_exact_id_count']:,}".replace(",", "{,}"),
    "grpo25_math500": pct(E["ckpt:qwen3_scratch_grpo_s42/step_20"]["math500_avg8"]),
}


if __name__ == "__main__":
    for k, v in out.items():
        print(f"%%%%% {k}\n{v}\n")
    for k, v in FACTS.items():
        print(f"{k:>16s}: {v}")
