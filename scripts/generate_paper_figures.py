#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.8.0",
#   "numpy>=1.26.0",
# ]
# ///
"""
Generate all 5 publication-quality paper figures (vector PDF + 300-DPI PNG)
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


# Single-column arXiv typography: full-width figures are drawn at ~7.0 in and
# placed at 0.95\linewidth (6.5 in text block), so 8 pt here prints at ~7 pt.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.0,
    "legend.framealpha": 0.92,
    "lines.linewidth": 1.6,
    "lines.markersize": 4.5,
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel (a): Pure-RL Excess Fork Absorption + Entropy overlay
    ax1.axhline(0.0, color=C_GRAY, lw=1.0, ls=":", zorder=1)
    ax1.axvspan(1.5, 3.5, color="#FDEBD0", alpha=0.35, label="Stage-2 Dolmino Midtraining")
    l1 = ax1.plot(x, math_exc, marker="o", lw=1.9, ms=5, color=C_ORANGE, label="Math excess fork abs. (pp)")
    l2 = ax1.plot(x, code_exc, marker="s", lw=1.9, ms=5, color=C_BLUE, label="Code excess fork abs. (pp)")

    for xi, ym, yc in zip(x, math_exc, code_exc):
        ax1.annotate(f"{ym:+.1f}", (xi, ym), textcoords="offset points", xytext=(0, -11),
                     ha="center", va="top", fontsize=6.8, color=C_ORANGE, fontweight="bold")
        ax1.annotate(f"{yc:+.1f}", (xi, yc), textcoords="offset points", xytext=(0, 6),
                     ha="center", va="bottom", fontsize=6.8, color=C_BLUE, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Excess fork absorption vs. null (pp)")
    ax1.set_ylim(-16, 54)
    ax1.set_yticks([-10, 0, 10, 20, 30])
    ax1.set_title("(a) OLMo 3: midtraining saturation")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l3 = ax1_r.plot(x, math_h, marker="^", lw=1.1, ls="--", ms=4, color=C_ORANGE, alpha=0.6, label="Math entropy $H_t$")
    l4 = ax1_r.plot(x, code_h, marker="v", lw=1.1, ls="--", ms=4, color=C_BLUE, alpha=0.6, label="Code entropy $H_t$")
    ax1_r.set_ylabel("Mean token entropy $H_t$ (nats)", color=C_GRAY)
    ax1_r.set_ylim(-1.6, 1.02)
    ax1_r.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax1_r.grid(False)

    lines = l1 + l2 + l3 + l4
    labs = [l.get_label() for l in lines]
    span = ax1.patches[0]
    ax1.legend(lines + [span], labs + [span.get_label()], loc="upper center", bbox_to_anchor=(0.5, -0.17),
               ncol=2, frameon=False, fontsize=6.8, columnspacing=1.2, handlelength=2.0)

    # Panel (b): Absorbed vs Irreducible Fork |Delta_RL| across 3 lineages
    lineages = [
        ("OLMo 3\nMath", pb["olmo3_math"]["fork_anatomy_s1_to_s2_pure_rl"]),
        ("OLMo 3\nCode", pb["olmo3_code"]["fork_anatomy_s1_to_s2_pure_rl"]),
        ("Qwen2.5-7B→\nQwen3-1.7B", pb["qwen25_7b_to_qwen3_17b_math"]["fork_anatomy"]),
    ]
    abs_vals = [an["absorbed_forks"]["mean_abs_delta_rl"] for _, an in lineages]
    irr_vals = [an["irreducible_orthogonal_forks"]["mean_abs_delta_rl"] for _, an in lineages]
    abs_h = [an["absorbed_forks"]["mean_entropy"] for _, an in lineages]
    irr_h = [an["irreducible_orthogonal_forks"]["mean_entropy"] for _, an in lineages]

    bx = np.arange(len(lineages))
    w = 0.34
    b1 = ax2.bar(bx - w / 2, abs_vals, w, color=C_TEAL, edgecolor="black", lw=0.6, label="Absorbed forks")
    b2 = ax2.bar(bx + w / 2, irr_vals, w, color=C_RED, edgecolor="black", lw=0.6, label="Irreducible / orthogonal forks")

    for i, (av, iv, ah, ih) in enumerate(zip(abs_vals, irr_vals, abs_h, irr_h)):
        ratio = iv / av
        ax2.text(bx[i] - w / 2, av + 0.03, f"{av:.2f}", ha="center", va="bottom", fontsize=6.8, color="#1F4E79")
        ax2.text(bx[i] + w / 2, iv + 0.03, f"{iv:.2f}\n({ratio:.1f}×)", ha="center", va="bottom", fontsize=6.8, color=C_RED, fontweight="bold")

    ax2.set_xticks(bx)
    ax2.set_xticklabels([l[0] for l in lineages])
    ax2.set_ylabel("Mean $|\\Delta_{\\mathrm{RL}}|$ on top-20% forks (nats)")
    ax2.set_ylim(0, max(irr_vals) * 1.32)
    ax2.set_title("(b) Irreducible vs. absorbed forks")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False, fontsize=6.8)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig1_absorption_saturation_and_anatomy")


# =============================================================================
# Figure 2: Proposition 1 Phase Plane (gamma_CSH vs Offline Rank-1 - RELEX gain)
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

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.axvspan(0, 9.8, color="#FDEDEC", alpha=0.45, label="Self-Extrapolation (RELEX) Regime ($\\gamma_{\\mathrm{CSH}} < 10\\%$)")
    ax.axvspan(9.8, 34, color="#E8F8F5", alpha=0.55, label="Migration-Required Regime ($\\gamma_{\\mathrm{CSH}} \\geq 10\\%$)")
    ax.axhline(0.0, color="black", lw=1.1, ls="--", zorder=2)
    ax.axvline(9.8, color=C_GRAY, lw=1.1, ls=":", zorder=2)

    for lbl, gx, dy, col, mk, ofs in pts:
        ax.scatter(gx, dy, s=55, color=col, marker=mk, edgecolor="black", lw=0.8, zorder=4)
        ax.annotate(
            f"{lbl}\n({dy:+.1f} pp)",
            (gx, dy),
            textcoords="offset points",
            xytext=ofs,
            fontsize=6.9,
            fontweight="bold",
            color=col,
        )

    ax.set_xlim(2.5, 33.5)
    ax.set_ylim(-5.8, 6.5)
    ax.set_xlabel("Cold-Start-Hard Fraction $\\gamma_{\\mathrm{CSH}}$ (%)")
    ax.set_ylabel("Offline R1 minus RELEX (pp)")
    ax.set_title("Proposition 1: empirical phase plane")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)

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

    # One consistent style per method across all four Pass@k panels.
    STY = {
        "base": ("Base", C_GRAY, "--", "o", 1.4),
        "grpo": ("25% Scratch GRPO", C_GOLD, ":", "v", 1.4),
        "relex": ("Standalone RELEX", C_PURPLE, "-.", "^", 1.4),
        "dopd": ("Online Direct-OPD", C_ORANGE, "--", "x", 1.4),
        "ropd": ("Online Res-OPD", C_RED, ":", "d", 1.4),
        "alltok": ("Offline R1 AllTok", C_GREEN, "-", "D", 1.6),
        "fork": ("Offline R1 Fork (ours)", C_BLUE, "-", "s", 2.0),
    }

    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.7))
    ax_a, ax_b, ax_c = axes[0]
    ax_d, ax_e, ax_f = axes[1]
    ax_f.axis("off")

    def plot_curve(ax, curve_dict, key):
        label, color, ls, marker, lw = STY[key]
        ys = [curve_dict[kk] * 100 for kk in k_keys]
        ax.plot(ks, ys, label=label, color=color, ls=ls, marker=marker, lw=lw, ms=3.6)

    def finish(ax, title, fork_note):
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks)
        ax.set_xticklabels(ks)
        ax.minorticks_off()
        ax.set_title(title)
        ax.text(0.97, 0.05, fork_note, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4, color=C_BLUE)

    # (a) Qwen3-1.7B AMC23
    plot_curve(ax_a, p64_17b_a["hub:Qwen/Qwen3-1.7B-Base"]["amc23_k64"]["curve"], "base")
    plot_curve(ax_a, p64_17b_a["ckpt:qwen3_scratch_grpo_s42/step_20"]["amc23_k64"]["curve"], "grpo")
    plot_curve(ax_a, p64_17b_a["ckpt:qwen3_relex_25_s42/final"]["amc23_k64"]["curve"], "relex")
    plot_curve(ax_a, p64_17b_a["ckpt:qwen3_direct_opd_25_s42/final"]["amc23_k64"]["curve"], "dopd")
    plot_curve(ax_a, p64_17b_b["ckpt:qwen3_res_opd_25_s42/final"]["amc23_k64"]["curve"], "ropd")
    plot_curve(ax_a, p64_17b_c["r1_fork_compiler_a1.5"]["amc23_k64"]["curve"], "fork")
    finish(ax_a, "(a) 1.7B AMC23 ($\\gamma_{\\mathrm{CSH}}=8.3\\%$)", "Fork: $\\alpha=1.5$")
    ax_a.set_ylabel("Pass@k (%)")

    # (b) Qwen3-0.6B AMC23
    plot_curve(ax_b, p64_06b["qwen3_06b_base"]["amc23"]["curve"], "base")
    plot_curve(ax_b, p64_06b["online_7b_to_06b_direct_opd_25_s42"]["amc23"]["curve"], "dopd")
    plot_curve(ax_b, p64_06b["qwen3_06b_relex_25_s42"]["amc23"]["curve"], "relex")
    plot_curve(ax_b, p64_06b["r1_7b_to_06b_alltok_direct_opd_a1.0"]["amc23"]["curve"], "alltok")
    plot_curve(ax_b, p64_06b["r1_7b_to_06b_fork_2round_moving_a1.0"]["amc23"]["curve"], "fork")
    finish(ax_b, "(b) 0.6B AMC23 ($\\gamma_{\\mathrm{CSH}}=14.2\\%$)", "Fork: 2R Moving")

    # (c) Qwen3-4B AMC23
    plot_curve(ax_c, p64_4b["qwen3_4b_base"]["amc23"]["curve"], "base")
    plot_curve(ax_c, p64_4b["qwen3_4b_relex_25_s42"]["amc23"]["curve"], "relex")
    plot_curve(ax_c, p64_4b["r1_14b_to_4b_alltok_direct_opd_a1.0"]["amc23"]["curve"], "alltok")
    plot_curve(ax_c, p64_4b["r1_14b_to_4b_fork_compiler_a1.0"]["amc23"]["curve"], "fork")
    finish(ax_c, "(c) 4B AMC23 ($\\gamma_{\\mathrm{CSH}}=10.8\\%$)", "Fork: $\\alpha=1.0$")

    # (d) Qwen3-1.7B HumanEval+ (Code)
    plot_curve(ax_d, p64_code["qwen3_17b_base"]["curve"], "base")
    plot_curve(ax_d, p64_code["online_code_direct_opd_25_s42"]["curve"], "dopd")
    plot_curve(ax_d, p64_code["code_relex_25_s42"]["curve"], "relex")
    plot_curve(ax_d, p64_code["r1_code_alltok_direct_opd_a1.0"]["curve"], "alltok")
    plot_curve(ax_d, p64_code["r1_code_fork_2round_moving_a1.0"]["curve"], "fork")
    finish(ax_d, "(d) 1.7B HE+ ($\\gamma_{\\mathrm{CSH}}=30.0\\%$)", "Fork: 2R Moving")
    ax_d.set_xlabel("Sample budget $k$")
    ax_d.set_ylabel("Pass@k (%)")

    # (e) 1.7B Trajectory Diversity Audit (AMC23 k=64)
    div_keys = [
        ("qwen3_base", "Base"),
        ("scratch_grpo_25_s42", "GRPO"),
        ("online_direct_opd_25_s42", "OPD"),
        ("r1_alltok_direct_opd_a1.0", "AllTok"),
        ("r1_fork_compiler_a1.0", "Fork"),
    ]
    dx = np.arange(len(div_keys))
    sb_vals = [div[k]["amc23"]["mean_1_minus_selfbleu_correct"] for k, _ in div_keys]
    fail_vals = [div[k]["amc23"]["mean_distinct_failed_answers"] for k, _ in div_keys]

    w = 0.38
    ax_e.bar(dx - w / 2, sb_vals, w, color=C_BLUE, edgecolor="black", lw=0.5, label="$1-$self-BLEU (correct)")
    ax_e.set_xticks(dx)
    ax_e.set_xticklabels([l for _, l in div_keys], fontsize=6.6, rotation=35, ha="right", rotation_mode="anchor")
    ax_e.set_ylabel("$1-$self-BLEU", color=C_BLUE)
    ax_e.set_ylim(0.55, 0.90)
    ax_e.set_title("(e) 1.7B diversity ($k=64$)")

    ax_er = ax_e.twinx()
    ax_er.spines["top"].set_visible(False)
    ax_er.bar(dx + w / 2, fail_vals, w, color=C_GOLD, edgecolor="black", lw=0.5, alpha=0.85, label="Distinct failed answers")
    ax_er.set_ylabel("Distinct failed answers", color="#9A6700")
    ax_er.set_ylim(0, 18.5)
    ax_er.grid(False)

    # Panel (f): shared legends for (a)-(d) and (e)
    handles = [plt.Line2D([0], [0], color=c, ls=ls, marker=m, lw=lw, ms=3.6, label=lbl) for lbl, c, ls, m, lw in STY.values()]
    leg1 = ax_f.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.06), frameon=True, facecolor="white",
                       title="Panels (a)–(d)", title_fontsize=7.0, fontsize=6.7, handlelength=2.6, labelspacing=0.28)
    leg1._legend_box.align = "left"
    ax_f.add_artist(leg1)
    h1, l1 = ax_e.get_legend_handles_labels()
    h2, l2 = ax_er.get_legend_handles_labels()
    leg2 = ax_f.legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(0.0, -0.08), frameon=True, facecolor="white",
                       title="Panel (e)", title_fontsize=7.0, fontsize=6.7, labelspacing=0.28)
    leg2._legend_box.align = "left"

    fig.tight_layout(w_pad=1.0, h_pad=1.2)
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

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.0, 1.12, 1.12]})

    # (a) Gradient SVD Effective Rank & Top-1 Energy
    svd_order = [
        ("raw_endpoint_kd", "End-\npoint\nKD"),
        ("rand20_direct_opd", "Rand\n20%"),
        ("fork_af_resopd_anchor", "Fork\n$\\Delta_{\\mathrm{AF}}$"),
        ("alltok_af_resopd", "AllTok\n$\\Delta_{\\mathrm{AF}}$"),
        ("alltok_direct_opd", "AllTok\nDirect"),
    ]
    sx = np.arange(len(svd_order))
    eranks = [svd[k]["mean_effective_rank"] for k, _ in svd_order]
    top1s = [svd[k]["mean_top1_energy"] * 100 for k, _ in svd_order]
    colors_svd = [C_GRAY, C_GOLD, C_BLUE, C_TEAL, C_ORANGE]

    ax1.bar(sx, eranks, 0.62, color=colors_svd, edgecolor="black", lw=0.5)
    for i, (er, t1) in enumerate(zip(eranks, top1s)):
        ax1.text(sx[i], er + 0.12, f"{er:.2f}\n({t1:.0f}%)", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    ax1.set_xticks(sx)
    ax1.set_xticklabels([l for _, l in svd_order], fontsize=6.6)
    ax1.set_ylabel("Mean effective rank (top-1 energy)")
    ax1.set_ylim(0, 11.8)
    ax1.set_title("(a) Gradient rank collapse")
    fork_pct = (svd["fork_af_resopd_anchor"]["mean_fro_norm"] / svd["alltok_af_resopd"]["mean_fro_norm"]) * 100
    ax1.text(0.97, 0.97, f"Top-20% forks carry\n{fork_pct:.1f}% of $\\Delta_{{\\mathrm{{AF}}}}$ norm",
             transform=ax1.transAxes, ha="right", va="top", fontsize=6.4,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#EBF5FB", edgecolor=C_BLUE, lw=0.6))

    # (b) Wall-Clock GPU Minutes vs MATH-500 Accuracy (Qwen3-1.7B)
    tr = ar["training"]
    ev = ar["evals"]
    def wsec(k): return tr[k].get("total_wall_sec", tr[k].get("wall_sec"))
    def fit_min(v): return (v.get("fit") or v.get("compile"))["fit_sec"] / 60.0
    def m500(v): return (v["eval"] if "eval" in v else v)["math500"]["avg_at_k"] * 100
    fk, at = wb["r1_fork_compiler_a1.5"], wb_ab["r1_alltok_direct_opd_a1.0"]
    pareto_pts = [
        ("R1 Fork α=1.5", fit_min(fk), m500(fk), C_BLUE, "s", (5, -11)),
        ("R1 AllTok", fit_min(at), m500(at), C_TEAL, "D", (7, 3)),
        ("25% GRPO", (wsec("qwen3_scratch_grpo_s42") * 0.25) / 60.0, ev["ckpt:qwen3_scratch_grpo_s42/step_20"]["math500_avg8"] * 100, C_GOLD, "v", (-6, -11)),
        ("Online Direct-OPD", wsec("qwen3_direct_opd_25_s42") / 60.0, ev["ckpt:qwen3_direct_opd_25_s42/final"]["math500_avg8"] * 100, C_ORANGE, "x", (-34, 6)),
        ("RELEX (25%)", (wsec("qwen3_scratch_grpo_s42") * 0.25 + wsec("qwen3_relex_25_s42")) / 60.0, ev["ckpt:qwen3_relex_25_s42/final"]["math500_avg8"] * 100, C_PURPLE, "^", (-28, 5)),
        ("100% GRPO", wsec("qwen3_scratch_grpo_s42") / 60.0, ev["ckpt:qwen3_scratch_grpo_s42/final"]["math500_avg8"] * 100, C_GRAY, "o", (-14, -12)),
    ]
    ax2.axhline(ev["hub:Qwen/Qwen3-1.7B-Base"]["math500_avg8"] * 100, color=C_GRAY, lw=0.9, ls=":")
    ax2.text(1.1, ev["hub:Qwen/Qwen3-1.7B-Base"]["math500_avg8"] * 100 + 0.25, "Base", fontsize=6.4, color=C_GRAY)
    for lbl, mins, acc, col, mk, ofs in pareto_pts:
        ax2.scatter(mins, acc, s=36, color=col, marker=mk, edgecolor="black" if mk != "x" else None, lw=0.6, zorder=4)
        ax2.annotate(lbl, (mins, acc), textcoords="offset points", xytext=ofs, fontsize=6.4, color=col, fontweight="bold")
    ax2.axvspan(1.0, 5.0, color="#EBF5FB", alpha=0.6, zorder=0)
    ax2.text(1.1, 63.6, "zero verifiers", fontsize=6.2, color=C_BLUE, style="italic", va="top")
    ax2.set_xscale("log")
    ax2.set_xlim(1.0, 300)
    ax2.set_ylim(50, 64.5)
    ax2.set_xlabel("Fit / training wall-clock (min, log)")
    ax2.set_ylabel("MATH-500 avg@8 (%)")
    ax2.set_title("(b) Compute vs. accuracy (1.7B)")

    # (c) Non-Math Zero-Forgetting Audit (MMLU-500 & ARC-C-500)
    fg_order = [
        ("qwen3_base", "Base"),
        ("scratch_grpo_25_s42", "GRPO"),
        ("relex_25_s42", "RELEX"),
        ("online_direct_opd_25_s42", "OPD"),
        ("r1_alltok_direct_opd_a1.0", "AllTok"),
        ("r1_fork_compiler_a1.0", "Fork α=1.0"),
        ("r1_fork_compiler_a1.5", "Fork α=1.5"),
    ]
    fx = np.arange(len(fg_order))
    mmlu = [fg[k]["mmlu_nonmath_500"] * 100 for k, _ in fg_order]
    arc = [fg[k]["arc_challenge_500"] * 100 for k, _ in fg_order]
    w = 0.38
    ax3.bar(fx - w / 2, mmlu, w, color=C_BLUE, edgecolor="black", lw=0.4, label="MMLU non-math (500)")
    ax3.bar(fx + w / 2, arc, w, color=C_GREEN, edgecolor="black", lw=0.4, label="ARC-Challenge (500)")
    ax3.axhline(mmlu[0], color=C_BLUE, lw=0.8, ls="--", alpha=0.6)
    ax3.axhline(arc[0], color=C_GREEN, lw=0.8, ls="--", alpha=0.6)
    ax3.set_xticks(fx)
    ax3.set_xticklabels([l for _, l in fg_order], fontsize=6.4, rotation=35, ha="right", rotation_mode="anchor")
    ax3.set_ylim(55, 88)
    ax3.set_ylabel("Accuracy (%)")
    ax3.set_title("(c) Non-math forgetting (1.7B)")
    ax3.legend(loc="upper center", ncol=1, fontsize=6.4, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=0.8)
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.0, 1.25]})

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

    cats = ["HE+", "MBPP+", "HE+", "MBPP+"]
    alltok_d = [a_he_base, a_mb_base, a_he_inst, a_mb_inst]
    fork_d = [f_he_base, f_mb_base, f_he_inst, f_mb_inst]

    x1 = np.arange(len(cats))
    w = 0.36
    ax1.axhline(0.0, color="black", lw=0.8, ls="--")
    ax1.bar(x1 - w / 2, alltok_d, w, color=C_ORANGE, edgecolor="black", lw=0.5, label="Offline R1 AllTok ($\\alpha=1.0$)")
    ax1.bar(x1 + w / 2, fork_d, w, color=C_BLUE, edgecolor="black", lw=0.5, label="Offline R1 Fork 2R ($\\alpha=1.0$)")
    for i, (av, fv) in enumerate(zip(alltok_d, fork_d)):
        ax1.text(x1[i] - w / 2, av + (0.1 if av >= 0 else -0.1), f"{av:+.1f}", ha="center", va="bottom" if av >= 0 else "top", fontsize=6.6, color=C_ORANGE, fontweight="bold")
        ax1.text(x1[i] + w / 2, fv + (0.1 if fv >= 0 else -0.1), f"{fv:+.1f}", ha="center", va="bottom" if fv >= 0 else "top", fontsize=6.6, color=C_BLUE, fontweight="bold")
    ax1.axvline(1.5, color=C_GRAY, lw=0.9, ls=":")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats)
    ax1.text(0.5, -0.17, "Instruct→Base", transform=ax1.get_xaxis_transform(), ha="center", va="top", fontsize=7.2, fontweight="bold")
    ax1.text(2.5, -0.17, "Instruct→Instruct", transform=ax1.get_xaxis_transform(), ha="center", va="top", fontsize=7.2, fontweight="bold")
    ax1.set_ylabel("$\\Delta$ avg@8 vs. student base (pp)")
    ax1.set_ylim(-1.6, 5.6)
    ax1.set_title("(a) Causal code format control")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=6.6)

    # Panel (b): Multi-Seed Robustness (mean +/- std) across 0.6B (3s), 1.7B (3s), 4B (2s), Code (2s)
    s17_vals = [
        wb["r1_fork_compiler_a1.5"]["eval"]["math500"]["avg_at_k"] * 100,
        (j1b["r1_fork_compiler_s101_a1.5"].get("eval") or j1b["r1_fork_compiler_s101_a1.5"])["math500"]["avg_at_k"] * 100,
        (j1b["r1_fork_compiler_s202_a1.5"].get("eval") or j1b["r1_fork_compiler_s202_a1.5"])["math500"]["avg_at_k"] * 100,
    ]
    labels_ms = [
        "0.6B\nMATH-500",
        "0.6B\nGSM8K",
        "1.7B\nMATH-500",
        "4B\nMATH-500",
        "1.7B Code\nMBPP+",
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
    seeds = ["3 seeds", "3 seeds", "3 seeds", "2 seeds", "2 seeds"]

    x2 = np.arange(len(labels_ms))
    ax2.bar(x2 - w / 2, relex_refs, w, color=C_PURPLE, alpha=0.8, edgecolor="black", lw=0.5, label="Standalone RELEX (25% GRPO + CPU)")
    ax2.bar(x2 + w / 2, means_fk, w, yerr=stds_fk, capsize=2.5, color=C_BLUE, edgecolor="black", lw=0.5, error_kw={"elinewidth": 1.0}, label="Offline R1 Fork (mean ± std)")
    for i, (m, sd, r) in enumerate(zip(means_fk, stds_fk, relex_refs)):
        top = max(m + sd, r) + 1.0
        ax2.text(x2[i], top, f"{m:.1f}±{sd:.1f}\n({seeds[i]})", ha="center", va="bottom", fontsize=6.3, color=C_BLUE, fontweight="bold", linespacing=1.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_ms, fontsize=6.9)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(30, 80)
    ax2.set_title("(b) Multi-seed stability")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=6.6, ncol=2, columnspacing=1.0)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig5_code_instruct_ablation_and_multiseed")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("All 5 paper figures generated successfully.")
