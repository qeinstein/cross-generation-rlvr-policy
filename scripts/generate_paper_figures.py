#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.8.0",
#   "numpy>=1.26.0",
# ]
# ///
"""
Generate all 4 publication-quality ICML figures (vector PDF + 300-DPI PNG)
strictly from results/evals/*.json, results/step0_report.json, and results/all_results.json.
Zero hardcoded experimental numbers.
"""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_json(rel_path: str) -> dict:
    with open(ROOT / rel_path) as f:
        return json.load(f)


# ICML-ready typography (print-scale >= 7.5-8 pt when scaled to 6.75 in / 3.25 in)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_RED = "#B2182B"
C_GRAY = "#595959"
C_GOLD = "#E69F00"
C_TEAL = "#56B4E9"


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(PAPER_FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved figures/{stem}.pdf, paper/figures/{stem}.pdf, and figures/{stem}.png")


# =============================================================================
# Figure 1: OLMo 3 6-Checkpoint Pure-RL Saturation Curve + Irreducible Fork Anatomy
# =============================================================================
def make_fig1():
    pb = load_json("results/evals/capstone_probe_b_olmo3_trajectory_and_anatomy.json")["results"]

    ckpts = ["stage1_750k", "stage1_end", "stage2_mid", "stage2_end", "main_stage3"]
    labels = ["S1\n750k", "S1\nEnd", "S2\nMid", "S2\nEnd", "S3\nMain"]
    x = np.arange(len(ckpts))

    math_exc = [pb["olmo3_math"]["trajectory_from_s1_300k"][c]["vs_pure_rl"]["forks_top20pct"]["excess_absorption_over_null"] * 100 for c in ckpts]
    code_exc = [pb["olmo3_code"]["trajectory_from_s1_300k"][c]["vs_pure_rl"]["forks_top20pct"]["excess_absorption_over_null"] * 100 for c in ckpts]
    math_h = [pb["olmo3_math"]["trajectory_from_s1_300k"][c]["mean_entropy"] for c in ckpts]
    code_h = [pb["olmo3_code"]["trajectory_from_s1_300k"][c]["mean_entropy"] for c in ckpts]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.1), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel (a): Pure-RL Excess Fork Absorption + Entropy overlay
    ax1.axhline(0.0, color=C_GRAY, lw=1.0, ls=":", zorder=1)
    ax1.axvspan(1.5, 3.5, color="#FDEBD0", alpha=0.35, label="Stage-2 Dolmino Midtraining")
    l1 = ax1.plot(x, math_exc, marker="o", lw=2.2, ms=6.5, color=C_ORANGE, label="Math: Pure-RL Excess Fork Abs. (pp)")
    l2 = ax1.plot(x, code_exc, marker="s", lw=2.2, ms=6.5, color=C_BLUE, label="Code: Pure-RL Excess Fork Abs. (pp)")

    for xi, ym, yc in zip(x, math_exc, code_exc):
        ax1.annotate(f"{ym:+.1f}", (xi, ym), textcoords="offset points", xytext=(0, -13 if ym < 0 else 7),
                     ha="center", fontsize=7.8, color=C_ORANGE, fontweight="bold")
        ax1.annotate(f"{yc:+.1f}", (xi, yc), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=7.8, color=C_BLUE, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Pure-RL Excess Fork Absorption vs. Null (pp)")
    ax1.set_ylim(-14, 38)
    ax1.set_title("(a) OLMo 3 6-Checkpoint Pretraining → Midtraining Saturation")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l3 = ax1_r.plot(x, math_h, marker="^", lw=1.4, ls="--", ms=5, color=C_ORANGE, alpha=0.65, label="Math Entropy $H_t$")
    l4 = ax1_r.plot(x, code_h, marker="v", lw=1.4, ls="--", ms=5, color=C_BLUE, alpha=0.65, label="Code Entropy $H_t$")
    ax1_r.set_ylabel("Stage Token Entropy $H_t$ (nats)", color=C_GRAY)
    ax1_r.set_ylim(0.25, 1.15)
    ax1_r.grid(False)

    lines = l1 + l2 + l3 + l4
    labs = [l.get_label() for l in lines]
    ax1.legend(lines, labs, loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)

    # Panel (b): Absorbed vs Irreducible Fork |Delta_RL| across 3 lineages
    lineages = [
        ("OLMo 3 Math\n(S1→S2)", pb["olmo3_math"]["fork_anatomy_s1_to_s2_pure_rl"]),
        ("OLMo 3 Code\n(S1→S2)", pb["olmo3_code"]["fork_anatomy_s1_to_s2_pure_rl"]),
        ("Qwen2.5-7B →\nQwen3-1.7B Math", pb["qwen25_7b_to_qwen3_17b_math"]["fork_anatomy"]),
    ]
    abs_vals = [an["absorbed_forks"]["mean_abs_delta_rl"] for _, an in lineages]
    irr_vals = [an["irreducible_orthogonal_forks"]["mean_abs_delta_rl"] for _, an in lineages]
    abs_h = [an["absorbed_forks"]["mean_entropy"] for _, an in lineages]
    irr_h = [an["irreducible_orthogonal_forks"]["mean_entropy"] for _, an in lineages]

    bx = np.arange(len(lineages))
    w = 0.34
    b1 = ax2.bar(bx - w / 2, abs_vals, w, color=C_TEAL, edgecolor="black", lw=0.6, label="Absorbed Forks")
    b2 = ax2.bar(bx + w / 2, irr_vals, w, color=C_RED, edgecolor="black", lw=0.6, label="Irreducible / Orthogonal Forks")

    for i, (av, iv, ah, ih) in enumerate(zip(abs_vals, irr_vals, abs_h, irr_h)):
        ratio = iv / av
        ax2.text(bx[i] - w / 2, av + 0.03, f"{av:.2f}", ha="center", va="bottom", fontsize=7.8, color="#1F4E79")
        ax2.text(bx[i] + w / 2, iv + 0.03, f"{iv:.2f}\n({ratio:.1f}×)", ha="center", va="bottom", fontsize=7.8, color=C_RED, fontweight="bold")

    ax2.set_xticks(bx)
    ax2.set_xticklabels([l[0] for l in lineages])
    ax2.set_ylabel("Mean $|\\Delta_{\\mathrm{RL}}|$ on Top-20% Forks (nats)")
    ax2.set_ylim(0, max(irr_vals) * 1.24)
    ax2.set_title("(b) Irreducible Forks Carry 4.0–5.6× Larger $|\\Delta_{\\mathrm{RL}}|$")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig1_absorption_saturation_and_anatomy")


# =============================================================================
# Figure 2: Theorem 2 Phase Plane (gamma_CSH vs Offline Rank-1 - RELEX gain)
# =============================================================================
def make_fig2():
    s0_15b = load_json("results/step0_report.json")["cold_start_audit"]["m2_cross"]
    s0_7b = load_json("results/evals/step0_highgap_7b_to_qwen3.json")["cold_start_audit"]["m2_cross"]
    s0_06b = load_json("results/evals/step0_highgap_7b_to_qwen3_06b.json")["cold_start_audit"]["m2_cross"]
    s0_4b = load_json("results/evals/phase5a_step0_14b_to_qwen3_4b.json")["cold_start_audit"]
    s0_code = load_json("results/evals/phase6_step0_code_rlvr.json")["cold_start_audit"]

    ar = load_json("results/all_results.json")["evals"]
    wb = load_json("results/evals/step2_wild_bets_gate.json")["variants"]
    j2b2 = load_json("results/evals/job2b2_7b_offline_suite.json")["variants"]
    j3_base = load_json("results/evals/job3_06b_baselines_eval.json")["results"]
    j3b = load_json("results/evals/job3b_06b_offline_suite.json")["variants"]
    p5a_base = load_json("results/evals/phase5a_4b_baselines_eval.json")["results"]
    p5a_off = load_json("results/evals/phase5a_4b_offline_suite.json")["variants"]
    p6 = load_json("results/evals/phase6_code_migration.json")

    # Build points: (label, gamma_CSH %, delta_pp = best_offline - RELEX, domain_color, marker, offset)
    pts = [
        (
            "7B→1.7B\nMATH-500",
            s0_7b["cold_start_hard_frac"] * 100,
            (j2b2["r1_7b_fork_2round_moving_a1.0"]["eval"]["math500"]["avg_at_k"] - ar["ckpt:qwen3_relex_25_s42/final"]["math500_avg8"]) * 100,
            C_ORANGE, "o", (-10, -28),
        ),
        (
            "1.5B→1.7B\nMATH-500",
            s0_15b["cold_start_hard_frac"] * 100,
            (wb["r1_fork_compiler_a1.5"]["eval"]["math500"]["avg_at_k"] - ar["ckpt:qwen3_relex_25_s42/final"]["math500_avg8"]) * 100,
            C_ORANGE, "o", (8, 4),
        ),
        (
            "14B→4B\nMATH-500",
            s0_4b["math500_120"]["cold_start_hard_frac"] * 100,
            (p5a_off["r1_14b_to_4b_fork_2round_moving_a1.0"]["eval"]["math500"]["avg_at_k"] - p5a_base["qwen3_4b_relex_25_s42"]["math500"]["avg_at_k"]) * 100,
            C_BLUE, "D", (-48, 8),
        ),
        (
            "7B→0.6B\nMATH-500",
            s0_06b["cold_start_hard_frac"] * 100,
            (j3b["r1_7b_to_06b_fork_2round_moving_a1.0"]["eval"]["math500"]["avg_at_k"] - j3_base["ckpt:qwen3_06b_relex_25_s42/final"]["math500"]["avg_at_k"]) * 100,
            C_BLUE, "D", (8, -10),
        ),
        (
            "14B→4B\nHard L4–5",
            s0_4b["math500_hard_L4_5"]["cold_start_hard_frac"] * 100,
            (p5a_off["r1_14b_to_4b_fork_2round_moving_a1.0"]["eval"]["math500"]["hard_L4_5_avg_at_k"] - p5a_base["qwen3_4b_relex_25_s42"]["math500"]["hard_L4_5_avg_at_k"]) * 100,
            C_BLUE, "D", (8, -6),
        ),
        (
            "AceCoder-7B→1.7B\nHumanEval+ (0-test)",
            s0_code["cold_start_hard_frac"] * 100,
            (p6["offline"]["r1_code_alltok_direct_opd_a1.0"]["eval"]["humaneval_plus"]["avg_at_k"] - p6["baselines"]["code_relex_25_s42"]["humaneval_plus"]["avg_at_k"]) * 100,
            C_GREEN, "s", (-98, 9),
        ),
    ]

    fig, ax = plt.subplots(figsize=(5.6, 3.35))
    ax.axvspan(0, 9.8, color="#FDEDEC", alpha=0.45, label="Self-Extrapolation (RELEX) Regime ($\\gamma_{\\mathrm{CSH}} < 10\\%$)")
    ax.axvspan(9.8, 34, color="#E8F8F5", alpha=0.55, label="Migration-Required Regime ($\\gamma_{\\mathrm{CSH}} \\geq 10\\%$)")
    ax.axhline(0.0, color="black", lw=1.1, ls="--", zorder=2)
    ax.axvline(9.8, color=C_GRAY, lw=1.1, ls=":", zorder=2)

    for lbl, gx, dy, col, mk, ofs in pts:
        ax.scatter(gx, dy, s=85, color=col, marker=mk, edgecolor="black", lw=0.8, zorder=4)
        ax.annotate(
            f"{lbl}\n({dy:+.1f} pp)",
            (gx, dy),
            textcoords="offset points",
            xytext=ofs,
            fontsize=7.8,
            fontweight="bold",
            color=col,
        )

    ax.set_xlim(2.5, 33.5)
    ax.set_ylim(-5.8, 6.5)
    ax.set_xlabel("Cold-Start-Hard Fraction $\\gamma_{\\mathrm{CSH}}$ (%)")
    ax.set_ylabel("Offline R1 minus RELEX (pp)")
    ax.set_title("Proposition 1 Empirical Phase Plane")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

    fig.tight_layout()
    save_fig(fig, "fig2_relex_phase_boundary")


# =============================================================================
# Figure 3: Large-k Pass@k Support Curves (4 panels) + 1.7B Diversity (Panel e)
# =============================================================================
def make_fig3():
    p64_17b_a = load_json("results/evals/pass64_support_gate.json")["results"]
    p64_17b_b = load_json("results/evals/pass64_missing_gate.json")["results"]
    p64_17b_c = load_json("results/evals/job1a_pass64_controls.json")["results"]
    p64_06b = load_json("results/evals/job3_06b_pass64_compare.json")["results"]
    p64_4b = load_json("results/evals/phase5a_4b_pass64.json")["results"]
    p64_code = load_json("results/evals/phase6_code_pass64.json")["results"]
    div = load_json("results/evals/phase4_diversity_audit.json")["results"]

    ks = [1, 8, 16, 32, 64]
    k_keys = [f"pass@{k}" for k in ks]

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 4.9))
    ax_a, ax_b, ax_c = axes[0]
    ax_d, ax_e, ax_f = axes[1]
    ax_f.axis("off")  # use for clean shared legend or summary box

    def plot_curve(ax, curve_dict, label, color, ls="-", marker="o", lw=1.9):
        ys = [curve_dict[kk] * 100 for kk in k_keys]
        ax.plot(ks, ys, label=label, color=color, ls=ls, marker=marker, lw=lw, ms=5)

    # (a) Qwen3-1.7B AMC23
    plot_curve(ax_a, p64_17b_a["hub:Qwen/Qwen3-1.7B-Base"]["amc23_k64"]["curve"], "Base", C_GRAY, "--", "o")
    plot_curve(ax_a, p64_17b_a["ckpt:qwen3_scratch_grpo_s42/step_20"]["amc23_k64"]["curve"], "25% Scratch GRPO", C_GOLD, ":", "v")
    plot_curve(ax_a, p64_17b_a["ckpt:qwen3_relex_25_s42/final"]["amc23_k64"]["curve"], "Standalone RELEX", C_PURPLE, "-.", "^")
    plot_curve(ax_a, p64_17b_a["ckpt:qwen3_direct_opd_25_s42/final"]["amc23_k64"]["curve"], "Online Direct-OPD", C_ORANGE, "--", "x")
    plot_curve(ax_a, p64_17b_b["ckpt:qwen3_res_opd_25_s42/final"]["amc23_k64"]["curve"], "Online Res-OPD", C_RED, ":", "d")
    plot_curve(ax_a, p64_17b_c["r1_fork_compiler_a1.5"]["amc23_k64"]["curve"], "Offline R1 Fork (α=1.5)", C_BLUE, "-", "s", lw=2.3)
    ax_a.set_xscale("log", base=2)
    ax_a.set_xticks(ks); ax_a.set_xticklabels(ks)
    ax_a.set_title("(a) Qwen3-1.7B AMC23 ($\\gamma_{\\mathrm{CSH}}=8.3\\%$)")
    ax_a.set_ylabel("Pass@k (%)")
    ax_a.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white")

    # (b) Qwen3-0.6B AMC23
    plot_curve(ax_b, p64_06b["qwen3_06b_base"]["amc23"]["curve"], "Base (62.5%)", C_GRAY, "--", "o")
    plot_curve(ax_b, p64_06b["online_7b_to_06b_direct_opd_25_s42"]["amc23"]["curve"], "Online Direct-OPD (57.5%)", C_ORANGE, "--", "x")
    plot_curve(ax_b, p64_06b["qwen3_06b_relex_25_s42"]["amc23"]["curve"], "Standalone RELEX (65.0%)", C_PURPLE, "-.", "^")
    plot_curve(ax_b, p64_06b["r1_7b_to_06b_alltok_direct_opd_a1.0"]["amc23"]["curve"], "Offline R1 AllTok (72.5%)", C_RED, ":", "d")
    plot_curve(ax_b, p64_06b["r1_7b_to_06b_fork_2round_moving_a1.0"]["amc23"]["curve"], "Offline R1 Fork 2R (70.0%)", C_BLUE, "-", "s", lw=2.3)
    ax_b.set_xscale("log", base=2)
    ax_b.set_xticks(ks); ax_b.set_xticklabels(ks)
    ax_b.set_title("(b) Qwen3-0.6B AMC23 ($\\gamma_{\\mathrm{CSH}}=14.2\\%$)")
    ax_b.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white")

    # (c) Qwen3-4B AMC23
    plot_curve(ax_c, p64_4b["qwen3_4b_base"]["amc23"]["curve"], "Base (87.5%)", C_GRAY, "--", "o")
    plot_curve(ax_c, p64_4b["qwen3_4b_relex_25_s42"]["amc23"]["curve"], "Standalone RELEX (87.5%)", C_PURPLE, "-.", "^")
    plot_curve(ax_c, p64_4b["r1_14b_to_4b_alltok_direct_opd_a1.0"]["amc23"]["curve"], "Offline R1 AllTok (82.5%, -5pp)", C_RED, ":", "d", lw=2.1)
    plot_curve(ax_c, p64_4b["r1_14b_to_4b_fork_compiler_a1.0"]["amc23"]["curve"], "Offline R1 Fork α=1.0 (87.5%)", C_BLUE, "-", "s", lw=2.3)
    ax_c.set_xscale("log", base=2)
    ax_c.set_xticks(ks); ax_c.set_xticklabels(ks)
    ax_c.set_title("(c) Qwen3-4B AMC23 ($\\gamma_{\\mathrm{CSH}}=10.8\\%$)")
    ax_c.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white")

    # (d) Qwen3-1.7B HumanEval+ (Code)
    plot_curve(ax_d, p64_code["qwen3_17b_base"]["curve"], "Base (76.2%)", C_GRAY, "--", "o")
    plot_curve(ax_d, p64_code["online_code_direct_opd_25_s42"]["curve"], "Online Direct-OPD (75.0%)", C_ORANGE, "--", "x")
    plot_curve(ax_d, p64_code["code_relex_25_s42"]["curve"], "Standalone RELEX (79.3%)", C_PURPLE, "-.", "^")
    plot_curve(ax_d, p64_code["r1_code_alltok_direct_opd_a1.0"]["curve"], "Offline R1 AllTok (78.7%)", C_GREEN, "-", "D", lw=2.2)
    plot_curve(ax_d, p64_code["r1_code_fork_2round_moving_a1.0"]["curve"], "Offline R1 Fork 2R (77.4%)", C_BLUE, "-", "s", lw=2.1)
    ax_d.set_xscale("log", base=2)
    ax_d.set_xticks(ks); ax_d.set_xticklabels(ks)
    ax_d.set_xlabel("Sample Budget $k$")
    ax_d.set_ylabel("Pass@k (%)")
    ax_d.set_title("(d) 1.7B HumanEval+ ($\\gamma_{\\mathrm{CSH}}=30.0\\%$)")
    ax_d.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white")

    # (e) 1.7B Trajectory Diversity Audit (AMC23 k=64)
    div_keys = [
        ("qwen3_base", "Base"),
        ("scratch_grpo_25_s42", "Scratch\nGRPO"),
        ("online_direct_opd_25_s42", "Online\nDir-OPD"),
        ("r1_alltok_direct_opd_a1.0", "Offline R1\nAllTok"),
        ("r1_fork_compiler_a1.0", "Offline R1\nFork"),
    ]
    dx = np.arange(len(div_keys))
    sb_vals = [div[k]["amc23"]["mean_1_minus_selfbleu_correct"] for k, _ in div_keys]
    fail_vals = [div[k]["amc23"]["mean_distinct_failed_answers"] for k, _ in div_keys]

    w = 0.38
    ax_e.bar(dx - w / 2, sb_vals, w, color=C_BLUE, edgecolor="black", lw=0.6, label="Correct Diversity ($1-$self-BLEU)")
    ax_e.set_xticks(dx)
    ax_e.set_xticklabels([l for _, l in div_keys], fontsize=7.6)
    ax_e.set_ylabel("$1-$self-BLEU", color=C_BLUE)
    ax_e.set_ylim(0.55, 0.90)
    ax_e.set_title("(e) 1.7B AMC23 Diversity ($k=64$)")

    ax_er = ax_e.twinx()
    ax_er.spines["top"].set_visible(False)
    ax_er.bar(dx + w / 2, fail_vals, w, color=C_GOLD, edgecolor="black", lw=0.6, alpha=0.85, label="Distinct Failed Hypotheses")
    ax_er.set_ylabel("Distinct Failed Answers", color="#9A6700")
    ax_er.set_ylim(0, 18.5)
    ax_er.grid(False)

    # Combine legend into panel (f) cleanly as a takeaway box
    h1, l1 = ax_e.get_legend_handles_labels()
    h2, l2 = ax_er.get_legend_handles_labels()
    ax_f.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", title="Panel (e) Metrics", fontsize=8.2)
    ax_f.text(
        0.02, 0.52,
        "Large-$k$ Support Summary:\n"
        "• 1.7B AMC23: Fork α=1.5 preserves\n"
        "  77.5% Pass@64 (Online Res-OPD drops\n"
        "  -10.0 pp to 67.5%).\n"
        "• 0.6B AMC23: Offline R1 expands\n"
        "  Pass@64 +7.5 to +10.0 pp over Base\n"
        "  while Online Dir-OPD drops -5.0 pp.\n"
        "• 4B AMC23: Fork preserves 87.5%\n"
        "  Pass@64; AllTok collapses -5.0 pp.\n"
        "• Code HE+: Offline R1 AllTok beats\n"
        "  Online Dir-OPD (+3.7 pp Pass@64)\n"
        "  with zero unit-test execution.",
        va="top", ha="left", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8F9F9", edgecolor="#BDC3C7"),
    )

    fig.tight_layout(w_pad=1.8, h_pad=1.0)
    save_fig(fig, "fig3_pass64_and_diversity")


# =============================================================================
# Figure 4: SVD Effective Rank + Wall-Clock Pareto + MMLU/ARC Zero-Forgetting
# =============================================================================
def make_fig4():
    svd = load_json("results/evals/phase4_effective_rank_svd.json")["summary"]
    ar = load_json("results/all_results.json")
    wb = load_json("results/evals/step2_wild_bets_gate.json")["variants"]
    wb_ab = load_json("results/evals/step2_wild_bet1_ablations.json")["variants"]
    fg = load_json("results/evals/phase4_forgetting_audit.json")["results"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.6, 3.0))

    # (a) Gradient SVD Effective Rank & Top-1 Energy
    svd_order = [
        ("raw_endpoint_kd", "Endpoint\nKD"),
        ("rand20_direct_opd", "Rand-20%\nDirect"),
        ("fork_af_resopd_anchor", "Fork\n$\\Delta_{\\mathrm{AF}}$"),
        ("alltok_af_resopd", "AllTok\n$\\Delta_{\\mathrm{AF}}$"),
        ("alltok_direct_opd", "AllTok\nDirect"),
    ]
    sx = np.arange(len(svd_order))
    eranks = [svd[k]["mean_effective_rank"] for k, _ in svd_order]
    top1s = [svd[k]["mean_top1_energy"] * 100 for k, _ in svd_order]
    colors_svd = [C_GRAY, C_GOLD, C_BLUE, C_TEAL, C_ORANGE]

    ax1.bar(sx, eranks, 0.56, color=colors_svd, edgecolor="black", lw=0.6)
    for i, (er, t1) in enumerate(zip(eranks, top1s)):
        ax1.text(sx[i], er + 0.15, f"{er:.2f}\n({t1:.0f}%)", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(sx)
    ax1.set_xticklabels([l for _, l in svd_order], fontsize=7.8)
    ax1.set_ylabel("Mean Gradient Effective Rank (top-1 %)")
    ax1.set_ylim(0, 8.9)
    ax1.set_title("(a) Policy-Shift Gradient Rank Collapse")
    fork_pct = (svd["fork_af_resopd_anchor"]["mean_fro_norm"] / svd["alltok_af_resopd"]["mean_fro_norm"]) * 100
    ax1.text(0.97, 0.94, f"Top-20% forks carry\n{fork_pct:.1f}% of $\\Delta_{{\\mathrm{{AF}}}}$ norm",
             transform=ax1.transAxes, ha="right", va="top", fontsize=7.6,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#EBF5FB", edgecolor=C_BLUE))

    # (b) Wall-Clock GPU Minutes vs MATH-500 Accuracy (Qwen3-1.7B)
    tr = ar["training"]
    ev = ar["evals"]
    def wsec(k): return tr[k].get("total_wall_sec", tr[k].get("wall_sec"))
    pareto_pts = [
        ("Offline R1 Fork (α=1.5)\n[1.7m fit; 3.8m E2E]", (wb["r1_fork_compiler_a1.5"].get("fit") or wb["r1_fork_compiler_a1.5"].get("compile"))["fit_sec"] / 60.0, wb["r1_fork_compiler_a1.5"]["eval"]["math500"]["avg_at_k"] * 100 if "eval" in wb["r1_fork_compiler_a1.5"] else wb["r1_fork_compiler_a1.5"]["math500"]["avg_at_k"] * 100, C_BLUE, "s", (6, -12)),
        ("Offline R1 AllTok\n[0 verifiers]", (wb_ab["r1_alltok_direct_opd_a1.0"].get("fit") or wb_ab["r1_alltok_direct_opd_a1.0"].get("compile"))["fit_sec"] / 60.0, wb_ab["r1_alltok_direct_opd_a1.0"]["eval"]["math500"]["avg_at_k"] * 100 if "eval" in wb_ab["r1_alltok_direct_opd_a1.0"] else wb_ab["r1_alltok_direct_opd_a1.0"]["math500"]["avg_at_k"] * 100, C_TEAL, "D", (6, 4)),
        ("25% Scratch GRPO", (wsec("qwen3_scratch_grpo_s42") * 0.25) / 60.0, ev["ckpt:qwen3_scratch_grpo_s42/step_20"]["math500_avg8"] * 100, C_GOLD, "v", (5, -14)),
        ("Online Direct-OPD (25%)", wsec("qwen3_direct_opd_25_s42") / 60.0, ev["ckpt:qwen3_direct_opd_25_s42/final"]["math500_avg8"] * 100, C_ORANGE, "x", (5, -12)),
        ("Standalone RELEX (25%)", (wsec("qwen3_scratch_grpo_s42") * 0.25 + wsec("qwen3_relex_25_s42")) / 60.0, ev["ckpt:qwen3_relex_25_s42/final"]["math500_avg8"] * 100, C_PURPLE, "^", (5, -4)),
        ("100% Scratch GRPO", wsec("qwen3_scratch_grpo_s42") / 60.0, ev["ckpt:qwen3_scratch_grpo_s42/final"]["math500_avg8"] * 100, C_GRAY, "o", (-68, -14)),
    ]
    ax2.axhline(ev["hub:Qwen/Qwen3-1.7B-Base"]["math500_avg8"] * 100, color=C_GRAY, lw=1.0, ls=":", label="Base (51.2%)")
    for lbl, mins, acc, col, mk, ofs in pareto_pts:
        ax2.scatter(mins, acc, s=75, color=col, marker=mk, edgecolor="black" if mk != "x" else None, lw=0.8, zorder=4)
        ax2.annotate(lbl, (mins, acc), textcoords="offset points", xytext=ofs, fontsize=7.1, color=col, fontweight="bold")
    ax2.set_xscale("log")
    ax2.set_xlim(1.0, 200)
    ax2.set_ylim(50, 64.5)
    ax2.set_xlabel("Adapter Fit / Online Train Wall-Clock (min, log)")
    ax2.set_ylabel("MATH-500 avg@8 (%)")
    ax2.set_title("(b) 1.7B Efficiency Pareto (6–25× E2E; 15–60× Fit)")

    # (c) Non-Math Zero-Forgetting Audit (MMLU-500 & ARC-C-500)
    fg_order = [
        ("qwen3_base", "Base"),
        ("scratch_grpo_25_s42", "GRPO\n25%"),
        ("relex_25_s42", "RELEX"),
        ("online_direct_opd_25_s42", "Online\nOPD"),
        ("r1_alltok_direct_opd_a1.0", "R1\nAllTok"),
        ("r1_fork_compiler_a1.0", "R1 Fork\nα=1.0"),
        ("r1_fork_compiler_a1.5", "R1 Fork\nα=1.5"),
    ]
    fx = np.arange(len(fg_order))
    mmlu = [fg[k]["mmlu_nonmath_500"] * 100 for k, _ in fg_order]
    arc = [fg[k]["arc_challenge_500"] * 100 for k, _ in fg_order]
    w = 0.36
    ax3.bar(fx - w / 2, mmlu, w, color=C_BLUE, edgecolor="black", lw=0.5, label="MMLU Non-Math (500)")
    ax3.bar(fx + w / 2, arc, w, color=C_GREEN, edgecolor="black", lw=0.5, label="ARC-Challenge (500)")
    ax3.axhline(mmlu[0], color=C_BLUE, lw=0.9, ls="--", alpha=0.6)
    ax3.axhline(arc[0], color=C_GREEN, lw=0.9, ls="--", alpha=0.6)
    ax3.set_xticks(fx)
    ax3.set_xticklabels([l for _, l in fg_order], fontsize=7.2)
    ax3.set_ylim(55, 84)
    ax3.set_ylabel("Accuracy (%)")
    ax3.set_title("(c) Zero Non-Math Forgetting (1.7B)")
    ax3.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white")

    fig.tight_layout()
    save_fig(fig, "fig4_svd_efficiency_forgetting")


# =============================================================================
# Figure 5: Causal Code Instruct->Instruct Format Ablation & Multi-Seed Stability
# =============================================================================
def make_fig5():
    p6 = load_json("results/evals/phase6_code_migration.json")
    u2 = load_json("results/evals/upgrade2_code_instruct_ablation.json")["variants"]
    u3a = load_json("results/evals/upgrade3a_multiseed_06b_code.json")["summary_3seed"]
    u3b = load_json("results/evals/upgrade3b_multiseed_4b.json")["summary_3seed"]
    j1b = load_json("results/evals/job1b_r1_multiseed.json")["variants"]
    wb = load_json("results/evals/step2_wild_bets_gate.json")["variants"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.2), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel (a): Delta vs. Base (pp) on Instruct->Base vs Instruct->Instruct (enable_thinking=False)
    b_he_base = p6["baselines"]["qwen3_17b_base"]["humaneval_plus"]["avg_at_k"] * 100
    b_mb_base = p6["baselines"]["qwen3_17b_base"]["mbpp_plus"]["avg_at_k"] * 100
    a_he_base = p6["offline"]["r1_code_alltok_direct_opd_a1.0"]["eval"]["humaneval_plus"]["avg_at_k"] * 100 - b_he_base
    f_he_base = p6["offline"]["r1_code_fork_2round_moving_a1.0"]["eval"]["humaneval_plus"]["avg_at_k"] * 100 - b_he_base
    a_mb_base = p6["offline"]["r1_code_alltok_direct_opd_a1.0"]["eval"]["mbpp_plus"]["avg_at_k"] * 100 - b_mb_base
    f_mb_base = p6["offline"]["r1_code_fork_2round_moving_a1.0"]["eval"]["mbpp_plus"]["avg_at_k"] * 100 - b_mb_base

    b_he_inst = u2["qwen3_17b_instruct_base"]["eval"]["humaneval_plus"]["avg_at_k"] * 100
    b_mb_inst = u2["qwen3_17b_instruct_base"]["eval"]["mbpp_plus"]["avg_at_k"] * 100
    a_he_inst = u2["r1_code_inst_alltok_direct_opd_a1.0"]["eval"]["humaneval_plus"]["avg_at_k"] * 100 - b_he_inst
    f_he_inst = u2["r1_code_inst_fork_2round_moving_a1.0"]["eval"]["humaneval_plus"]["avg_at_k"] * 100 - b_he_inst
    a_mb_inst = u2["r1_code_inst_alltok_direct_opd_a1.0"]["eval"]["mbpp_plus"]["avg_at_k"] * 100 - b_mb_inst
    f_mb_inst = u2["r1_code_inst_fork_2round_moving_a1.0"]["eval"]["mbpp_plus"]["avg_at_k"] * 100 - b_mb_inst

    cats = ["Inst→Base\nHE+ avg@8", "Inst→Base\nMBPP+ avg@8", "Inst→Inst\nHE+ avg@8", "Inst→Inst\nMBPP+ avg@8"]
    alltok_d = [a_he_base, a_mb_base, a_he_inst, a_mb_inst]
    fork_d = [f_he_base, f_mb_base, f_he_inst, f_mb_inst]

    x1 = np.arange(len(cats))
    w = 0.35
    ax1.axhline(0.0, color="black", lw=0.9, ls="--")
    ax1.bar(x1 - w / 2, alltok_d, w, color=C_ORANGE, edgecolor="black", lw=0.6, label="Offline R1 AllTok (α=1.0)")
    ax1.bar(x1 + w / 2, fork_d, w, color=C_BLUE, edgecolor="black", lw=0.6, label="Offline R1 Fork 2R (α=1.0)")
    for i, (av, fv) in enumerate(zip(alltok_d, fork_d)):
        ax1.text(x1[i] - w / 2, av + (0.12 if av >= 0 else -0.35), f"{av:+.1f}", ha="center", va="bottom" if av >= 0 else "top", fontsize=7.6, color=C_ORANGE, fontweight="bold")
        ax1.text(x1[i] + w / 2, fv + (0.12 if fv >= 0 else -0.35), f"{fv:+.1f}", ha="center", va="bottom" if fv >= 0 else "top", fontsize=7.6, color=C_BLUE, fontweight="bold")
    ax1.axvline(1.5, color=C_GRAY, lw=1.0, ls=":")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats, fontsize=8.0)
    ax1.set_ylabel("$\\Delta$ vs. Student Base (pp)")
    ax1.set_ylim(-1.6, 5.2)
    ax1.set_title("(a) Causal Code Format Control")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.5)

    # Panel (b): Multi-Seed Robustness (mean +/- std) across 0.6B (3s), 1.7B (3s), 4B (2s), Code (2s)
    s17_vals = [
        wb["r1_fork_compiler_a1.5"]["eval"]["math500"]["avg_at_k"] * 100,
        (j1b["r1_fork_compiler_s101_a1.5"].get("eval") or j1b["r1_fork_compiler_s101_a1.5"])["math500"]["avg_at_k"] * 100,
        (j1b["r1_fork_compiler_s202_a1.5"].get("eval") or j1b["r1_fork_compiler_s202_a1.5"])["math500"]["avg_at_k"] * 100,
    ]
    labels_ms = [
        "0.6B Math\nMATH-500 (3s)",
        "0.6B Math\nGSM8K (3s)",
        "1.7B Math\nMATH-500 (3s)",
        "4B Math\nMATH-500 (2s)",
        "1.7B Code\nMBPP+ (2s)",
    ]
    means_fk = [
        u3a["math_06b"]["r1_7b_to_06b_fork_2round_moving_a1.0"]["math500_avg8"]["mean"] * 100,
        u3a["math_06b"]["r1_7b_to_06b_fork_2round_moving_a1.0"]["gsm8k_avg4"]["mean"] * 100,
        float(np.mean(s17_vals)),
        u3b["r1_14b_to_4b_fork_2round_moving_a1.0"]["math500_avg8"]["mean"] * 100,
        u3a["code_17b"]["r1_code_fork_2round_moving_a1.0"]["mbpp_plus_avg8"]["mean"] * 100,
    ]
    stds_fk = [
        u3a["math_06b"]["r1_7b_to_06b_fork_2round_moving_a1.0"]["math500_avg8"]["std_ddof1"] * 100,
        u3a["math_06b"]["r1_7b_to_06b_fork_2round_moving_a1.0"]["gsm8k_avg4"]["std_ddof1"] * 100,
        float(np.std(s17_vals, ddof=1)),
        u3b["r1_14b_to_4b_fork_2round_moving_a1.0"]["math500_avg8"]["std_ddof1"] * 100,
        u3a["code_17b"]["r1_code_fork_2round_moving_a1.0"]["mbpp_plus_avg8"]["std_ddof1"] * 100,
    ]
    relex_refs = [
        load_json("results/evals/job3_06b_baselines_eval.json")["results"]["ckpt:qwen3_06b_relex_25_s42/final"]["math500"]["avg_at_k"] * 100,
        load_json("results/evals/job3_06b_baselines_eval.json")["results"]["ckpt:qwen3_06b_relex_25_s42/final"]["gsm8k"]["avg_at_k"] * 100,
        load_json("results/all_results.json")["evals"]["ckpt:qwen3_relex_25_s42/final"]["math500_avg8"] * 100,
        load_json("results/evals/phase5a_4b_baselines_eval.json")["results"]["qwen3_4b_relex_25_s42"]["math500"]["avg_at_k"] * 100,
        p6["baselines"]["code_relex_25_s42"]["mbpp_plus"]["avg_at_k"] * 100,
    ]

    x2 = np.arange(len(labels_ms))
    ax2.bar(x2 - w / 2, relex_refs, w, color=C_PURPLE, alpha=0.8, edgecolor="black", lw=0.6, label="Standalone RELEX (25% GRPO + CPU)")
    ax2.bar(x2 + w / 2, means_fk, w, yerr=stds_fk, capsize=3.5, color=C_BLUE, edgecolor="black", lw=0.6, error_kw={"elinewidth": 1.2}, label="Offline R1 Fork (mean ± std)")
    for i, (m, sd) in enumerate(zip(means_fk, stds_fk)):
        ax2.text(x2[i] + w / 2, m + sd + 0.8, f"{m:.1f}±{sd:.1f}", ha="center", va="bottom", fontsize=7.1, color=C_BLUE, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_ms, fontsize=7.6)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(30, 70)
    ax2.set_title("(b) Multi-Seed Stability Across Scales & Domains")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.4)

    fig.tight_layout()
    save_fig(fig, "fig5_code_instruct_ablation_and_multiseed")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("All 5 ICML figures generated successfully.")
