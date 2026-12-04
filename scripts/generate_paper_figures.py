#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.8.0",
#   "numpy>=1.26.0",
# ]
# ///
"""
Generate all 5 paper figures (vector PDF + 300-DPI PNG) strictly from
results/evals/*.json, results/step0_report.json, and results/all_results.json.
Zero hardcoded experimental numbers.

ICML 2027 print geometry: every canvas is drawn at its exact printed size
(3.25 in for a one-column `figure`, 6.75 in for a two-column `figure*`) and is
saved without bbox cropping, so the PDF is included at 1:1 scale and every
glyph prints at >= 8 pt. Text is typeset by LaTeX (Times via newtx) so the PDFs
embed Type-1 fonts only, as the ICML author instructions require. Panel letters
replace in-figure titles (the caption carries the title).

Displayed numbers use exact half-up rounding of the JSON decimal literals,
identical to the tables in paper/main.tex.
"""

import json
import statistics as st
from decimal import ROUND_HALF_UP, Decimal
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

COL_W = 3.25   # ICML single-column width (in)
FULL_W = 6.75  # ICML two-column text width (in)


def load_json(rel_path: str) -> dict:
    with open(ROOT / rel_path) as f:
        return json.load(f)


def D(x) -> Decimal:
    """Exact decimal of a JSON float (repr round-trips the literal)."""
    return x if isinstance(x, Decimal) else Decimal(repr(x))


def fmt(x, nd: int = 1, scale: int = 1, sign: bool = False) -> str:
    q = (D(x) * scale).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    if q == 0:
        q = abs(q)
    s = f"{q:.{nd}f}"
    s = ("+" + s) if (sign and q >= 0) else s
    return "$" + s + "$"  # math mode: true minus sign


plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{newtxtext}\usepackage{newtxmath}",
    "font.family": "serif",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "legend.title_fontsize": 8.0,
    "legend.framealpha": 0.92,
    "legend.borderaxespad": 0.3,
    "legend.handlelength": 1.8,
    "lines.linewidth": 1.3,
    "lines.markersize": 3.5,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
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
ARROW = r"$\to$"


def panel(ax, letter: str, label: str = ""):
    txt = r"\textbf{(" + letter + r")}" + ((" " + label) if label else "")
    ax.set_title(txt, loc="left", pad=3)


def save_fig(fig, stem: str):
    # No bbox cropping: the canvas is the printed size.
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(PAPER_FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved figures/{stem}.pdf, paper/figures/{stem}.pdf, and figures/{stem}.png")


# =============================================================================
# Figure 1 (figure*): OLMo 3 midtraining saturation + irreducible fork anatomy
# =============================================================================
def make_fig1():
    pb = load_json("results/evals/capstone_probe_b_olmo3_trajectory_and_anatomy.json")["results"]

    ckpts = ["stage1_750k", "stage1_end", "stage2_mid", "stage2_end", "main_stage3"]
    labels = ["S1 750k", "S1 end", "S2 mid", "S2 end", "S3 main"]
    x = np.arange(len(ckpts))
    traj = lambda dom, c: pb[dom]["trajectory_from_s1_300k"][c]
    math_exc_raw = [traj("olmo3_math", c)["vs_pure_rl"]["forks_top20pct"]["excess_absorption_over_null"] for c in ckpts]
    code_exc_raw = [traj("olmo3_code", c)["vs_pure_rl"]["forks_top20pct"]["excess_absorption_over_null"] for c in ckpts]
    math_exc = [v * 100 for v in math_exc_raw]
    code_exc = [v * 100 for v in code_exc_raw]
    math_h = [traj("olmo3_math", c)["mean_entropy"] for c in ckpts]
    code_h = [traj("olmo3_code", c)["mean_entropy"] for c in ckpts]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL_W, 2.4), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.0, 1.0]})

    # (a) excess fork absorption + entropy on a twin axis
    ax1.axhline(0.0, color=C_GRAY, lw=0.8, ls=":", zorder=1)
    span = ax1.axvspan(1.5, 3.5, color="#FDEBD0", alpha=0.6, lw=0, label="Stage-2 midtraining")
    l1 = ax1.plot(x, math_exc, marker="o", color=C_ORANGE, label="Math excess abs.")
    l2 = ax1.plot(x, code_exc, marker="s", color=C_BLUE, label="Code excess abs.")
    for xi, rm, rc, ym, yc in zip(x, math_exc_raw, code_exc_raw, math_exc, code_exc):
        ax1.annotate(fmt(rm, 1, 100, True), (xi, ym), textcoords="offset points", xytext=(0, -5),
                     ha="center", va="top", color=C_ORANGE)
        ax1.annotate(fmt(rc, 1, 100, True), (xi, yc), textcoords="offset points", xytext=(0, 4),
                     ha="center", va="bottom", color=C_BLUE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlim(-0.45, 4.45)
    ax1.set_ylabel("Excess fork absorption (pp)")
    ax1.set_ylim(-14, 64)
    ax1.set_yticks([-10, 0, 10, 20, 30])
    panel(ax1, "a")

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["right"].set_visible(True)
    l3 = ax1r.plot(x, math_h, marker="^", lw=1.0, ls="--", color=C_ORANGE, alpha=0.65, label="Math entropy")
    l4 = ax1r.plot(x, code_h, marker="v", lw=1.0, ls="--", color=C_BLUE, alpha=0.65, label="Code entropy")
    ax1r.set_ylabel(r"Entropy $H_t$ (nats)", labelpad=2)
    ax1r.set_ylim(-2.7, 1.02)
    ax1r.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax1r.grid(False)
    handles = l1 + l2 + l3 + l4 + [span]
    ax1.legend(handles, [h.get_label() for h in handles], loc="upper left", bbox_to_anchor=(1.2, 1.0), ncol=1,
               frameon=False, handlelength=1.6, borderaxespad=0.0)

    # (b) |Delta_RL| on absorbed vs irreducible forks
    lineages = [
        ("OLMo 3\nMath", pb["olmo3_math"]["fork_anatomy_s1_to_s2_pure_rl"]),
        ("OLMo 3\nCode", pb["olmo3_code"]["fork_anatomy_s1_to_s2_pure_rl"]),
        ("Qwen2.5-7B" + ARROW + "\nQwen3-1.7B", pb["qwen25_7b_to_qwen3_17b_math"]["fork_anatomy"]),
    ]
    abs_vals = [an["absorbed_forks"]["mean_abs_delta_rl"] for _, an in lineages]
    irr_vals = [an["irreducible_orthogonal_forks"]["mean_abs_delta_rl"] for _, an in lineages]
    bx = np.arange(len(lineages))
    w = 0.36
    ax2.bar(bx - w / 2, abs_vals, w, color=C_TEAL, edgecolor="black", lw=0.5, label="Absorbed forks")
    ax2.bar(bx + w / 2, irr_vals, w, color=C_RED, edgecolor="black", lw=0.5, label="Irreducible forks")
    for i, (av, iv) in enumerate(zip(abs_vals, irr_vals)):
        ax2.text(bx[i] - w / 2, av + 0.03, fmt(av, 2), ha="center", va="bottom")
        ratio = D(iv) / D(av)
        ax2.text(bx[i] + w / 2, iv + 0.03, fmt(iv, 2) + "\n(" + fmt(ratio, 1)[:-1] + r"\times$)", ha="center", va="bottom",
                 color=C_RED, linespacing=1.0)
    ax2.set_xticks(bx)
    ax2.set_xticklabels([l for l, _ in lineages], linespacing=0.95)
    ax2.set_ylabel(r"Mean $|\Delta_{\mathrm{RL}}|$ on forks (nats)")
    ax2.set_ylim(0, max(irr_vals) * 1.35)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none")
    panel(ax2, "b")
    save_fig(fig, "fig1_absorption_saturation_and_anatomy")


# =============================================================================
# Figure 2 (figure): Proposition 1 empirical phase plane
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

    def delta(a, b):
        return (D(a) - D(b)) * 100

    relex17 = ar["ckpt:qwen3_relex_25_s42/final"]["math500_avg8"]
    pts = [
        ("7B" + ARROW + "1.7B", s0_7b["cold_start_hard_frac"],
         delta(j2b2["r1_7b_fork_2round_moving_a1.0"]["eval"]["math500"]["avg_at_k"], relex17), C_ORANGE, "o", (5, 13), "center"),
        ("1.5B" + ARROW + "1.7B", s0_15b["cold_start_hard_frac"],
         delta(wb["r1_fork_compiler_a1.5"]["eval"]["math500"]["avg_at_k"], relex17), C_ORANGE, "o", (3, -14), "right"),
        ("14B" + ARROW + "4B", s0_4b["math500_120"]["cold_start_hard_frac"],
         delta(p5a_off["r1_14b_to_4b_fork_2round_moving_a1.0"]["eval"]["math500"]["avg_at_k"], p5a_base["qwen3_4b_relex_25_s42"]["math500"]["avg_at_k"]),
         C_BLUE, "D", (-3, -14), "left"),
        ("7B" + ARROW + "0.6B", s0_06b["cold_start_hard_frac"],
         delta(j3b["r1_7b_to_06b_fork_2round_moving_a1.0"]["eval"]["math500"]["avg_at_k"], j3_base["ckpt:qwen3_06b_relex_25_s42/final"]["math500"]["avg_at_k"]),
         C_BLUE, "D", (0, 14), "center"),
        ("14B" + ARROW + "4B Hard", s0_4b["math500_hard_L4_5"]["cold_start_hard_frac"],
         delta(p5a_off["r1_14b_to_4b_fork_2round_moving_a1.0"]["eval"]["math500"]["hard_L4_5_avg_at_k"], p5a_base["qwen3_4b_relex_25_s42"]["math500"]["hard_L4_5_avg_at_k"]),
         C_BLUE, "D", (6, 0), "left"),
        ("Code (HE+)", s0_code["cold_start_hard_frac"],
         delta(p6["offline"]["r1_code_alltok_direct_opd_a1.0"]["eval"]["humaneval_plus"]["avg_at_k"], p6["baselines"]["code_relex_25_s42"]["humaneval_plus"]["avg_at_k"]),
         C_GREEN, "s", (0, 13), "center"),
    ]

    fig, ax = plt.subplots(figsize=(COL_W, 2.45), layout="constrained")
    ax.axvspan(0, 9.8, color="#FDEDEC", alpha=0.7, lw=0)
    ax.axvspan(9.8, 36, color="#E8F8F5", alpha=0.8, lw=0)
    ax.axhline(0.0, color="black", lw=0.8, ls="--", zorder=2)
    ax.axvline(9.8, color=C_GRAY, lw=0.8, ls=":", zorder=2)
    ax.text(6.2, 7.9, "RELEX\nregime", ha="center", va="top", color=C_RED, linespacing=1.0)
    ax.text(23.0, 7.9, r"Migration regime ($\gamma_{\mathrm{CSH}} \geq 10\%$)", ha="center", va="top", color=C_GREEN)
    for lbl, g, dy, col, mk, ofs, ha in pts:
        gx = float(D(g) * 100)
        ax.scatter(gx, float(dy), s=22, color=col, marker=mk, edgecolor="black", lw=0.5, zorder=4)
        ax.annotate(lbl + "\n" + fmt(dy, 1, 1, True), (gx, float(dy)), textcoords="offset points",
                    xytext=ofs, ha=ha, va="center", color=col, linespacing=1.0, multialignment="center")
    ax.set_xlim(2.5, 35.5)
    ax.set_ylim(-6.6, 8.3)
    ax.set_xlabel(r"Cold-start-hard fraction $\gamma_{\mathrm{CSH}}$ (\%)")
    ax.set_ylabel("Offline R1 $-$ RELEX (pp)")
    save_fig(fig, "fig2_relex_phase_boundary")


# =============================================================================
# Figure 3 (figure*): large-k Pass@k support + 1.7B trajectory diversity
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
    STY = {
        "base": ("Base", C_GRAY, "--", "o", 1.1),
        "grpo": (r"25\% Scratch GRPO", C_GOLD, ":", "v", 1.1),
        "relex": ("Standalone RELEX", C_PURPLE, "-.", "^", 1.1),
        "dopd": ("Online Direct-OPD", C_ORANGE, "--", "x", 1.1),
        "ropd": ("Online Res-OPD", C_RED, ":", "d", 1.1),
        "alltok": ("Offline R1 AllTok", C_GREEN, "-", "D", 1.2),
        "fork": ("Offline R1 Fork (ours)", C_BLUE, "-", "s", 1.7),
    }

    fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 3.75), layout="constrained")
    ax_a, ax_b, ax_c = axes[0]
    ax_d, ax_e, ax_f = axes[1]
    ax_f.axis("off")

    def plot_curve(ax, curve, key):
        label, color, ls, marker, lw = STY[key]
        ax.plot(ks, [curve[kk] * 100 for kk in k_keys], label=label, color=color, ls=ls, marker=marker, lw=lw, ms=3.2)

    def finish(ax, letter, label, fork_note):
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.minorticks_off()
        panel(ax, letter, label)
        ax.text(0.97, 0.05, fork_note, transform=ax.transAxes, ha="right", va="bottom", color=C_BLUE)

    plot_curve(ax_a, p64_17b_a["hub:Qwen/Qwen3-1.7B-Base"]["amc23_k64"]["curve"], "base")
    plot_curve(ax_a, p64_17b_a["ckpt:qwen3_scratch_grpo_s42/step_20"]["amc23_k64"]["curve"], "grpo")
    plot_curve(ax_a, p64_17b_a["ckpt:qwen3_relex_25_s42/final"]["amc23_k64"]["curve"], "relex")
    plot_curve(ax_a, p64_17b_a["ckpt:qwen3_direct_opd_25_s42/final"]["amc23_k64"]["curve"], "dopd")
    plot_curve(ax_a, p64_17b_b["ckpt:qwen3_res_opd_25_s42/final"]["amc23_k64"]["curve"], "ropd")
    plot_curve(ax_a, p64_17b_c["r1_fork_compiler_a1.5"]["amc23_k64"]["curve"], "fork")
    finish(ax_a, "a", "1.7B, AMC23", r"Fork $\alpha=1.5$")
    ax_a.set_ylabel(r"Pass@$k$ (\%)")

    plot_curve(ax_b, p64_06b["qwen3_06b_base"]["amc23"]["curve"], "base")
    plot_curve(ax_b, p64_06b["online_7b_to_06b_direct_opd_25_s42"]["amc23"]["curve"], "dopd")
    plot_curve(ax_b, p64_06b["qwen3_06b_relex_25_s42"]["amc23"]["curve"], "relex")
    plot_curve(ax_b, p64_06b["r1_7b_to_06b_alltok_direct_opd_a1.0"]["amc23"]["curve"], "alltok")
    plot_curve(ax_b, p64_06b["r1_7b_to_06b_fork_2round_moving_a1.0"]["amc23"]["curve"], "fork")
    finish(ax_b, "b", "0.6B, AMC23", "Fork 2R Moving")

    plot_curve(ax_c, p64_4b["qwen3_4b_base"]["amc23"]["curve"], "base")
    plot_curve(ax_c, p64_4b["qwen3_4b_relex_25_s42"]["amc23"]["curve"], "relex")
    plot_curve(ax_c, p64_4b["r1_14b_to_4b_alltok_direct_opd_a1.0"]["amc23"]["curve"], "alltok")
    plot_curve(ax_c, p64_4b["r1_14b_to_4b_fork_compiler_a1.0"]["amc23"]["curve"], "fork")
    finish(ax_c, "c", "4B, AMC23", r"Fork $\alpha=1.0$")

    plot_curve(ax_d, p64_code["qwen3_17b_base"]["curve"], "base")
    plot_curve(ax_d, p64_code["online_code_direct_opd_25_s42"]["curve"], "dopd")
    plot_curve(ax_d, p64_code["code_relex_25_s42"]["curve"], "relex")
    plot_curve(ax_d, p64_code["r1_code_alltok_direct_opd_a1.0"]["curve"], "alltok")
    plot_curve(ax_d, p64_code["r1_code_fork_2round_moving_a1.0"]["curve"], "fork")
    finish(ax_d, "d", "1.7B, HumanEval+", "Fork 2R Moving")
    ax_d.set_xlabel(r"Sample budget $k$")
    ax_d.set_ylabel(r"Pass@$k$ (\%)")

    div_keys = [("qwen3_base", "Base"), ("scratch_grpo_25_s42", "GRPO"), ("online_direct_opd_25_s42", "OPD"),
                ("r1_alltok_direct_opd_a1.0", "AllTok"), ("r1_fork_compiler_a1.0", "Fork")]
    dx = np.arange(len(div_keys))
    sb_vals = [div[k]["amc23"]["mean_1_minus_selfbleu_correct"] for k, _ in div_keys]
    fail_vals = [div[k]["amc23"]["mean_distinct_failed_answers"] for k, _ in div_keys]
    w = 0.38
    ax_e.bar(dx - w / 2, sb_vals, w, color=C_BLUE, edgecolor="black", lw=0.5, label=r"$1-$self-BLEU (correct)")
    ax_e.set_xticks(dx)
    ax_e.set_xticklabels([l for _, l in div_keys])
    ax_e.set_ylabel(r"$1-$self-BLEU")
    ax_e.set_ylim(0.55, 0.90)
    panel(ax_e, "e", r"1.7B diversity, $k=64$")
    ax_er = ax_e.twinx()
    ax_er.spines["top"].set_visible(False)
    ax_er.spines["right"].set_visible(True)
    ax_er.bar(dx + w / 2, fail_vals, w, color=C_GOLD, edgecolor="black", lw=0.5, alpha=0.9, label="Distinct failed answers")
    ax_er.set_ylabel("Distinct failed answers")
    ax_er.set_ylim(0, 18.5)
    ax_er.grid(False)

    handles = [plt.Line2D([0], [0], color=c, ls=ls, marker=m, lw=lw, ms=3.2, label=lbl) for lbl, c, ls, m, lw in STY.values()]
    leg1 = ax_f.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.04), frameon=False,
                       title=r"Panels (a)--(d)", labelspacing=0.25, handlelength=2.4)
    leg1._legend_box.align = "left"
    ax_f.add_artist(leg1)
    h1, l1 = ax_e.get_legend_handles_labels()
    h2, l2 = ax_er.get_legend_handles_labels()
    leg2 = ax_f.legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(0.0, -0.06), frameon=False,
                       title="Panel (e)", labelspacing=0.25)
    leg2._legend_box.align = "left"
    save_fig(fig, "fig3_pass64_and_diversity")


# =============================================================================
# Figure 4 (figure*): gradient rank collapse, compute vs. accuracy, forgetting
# =============================================================================
def make_fig4():
    svd = load_json("results/evals/phase4_effective_rank_svd.json")["summary"]
    ar = load_json("results/all_results.json")
    wb = load_json("results/evals/step2_wild_bets_gate.json")["variants"]
    wb_ab = load_json("results/evals/step2_wild_bet1_ablations.json")["variants"]
    fg = load_json("results/evals/phase4_forgetting_audit.json")["results"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(FULL_W, 2.3), layout="constrained",
                                        gridspec_kw={"width_ratios": [1.0, 1.08, 1.08]})

    svd_order = [("raw_endpoint_kd", "End-\npoint\nKD"), ("rand20_direct_opd", r"Rand" + "\n" + r"20\%"),
                 ("fork_af_resopd_anchor", "Fork\n" + r"$\Delta_{\mathrm{AF}}$"), ("alltok_af_resopd", "AllTok\n" + r"$\Delta_{\mathrm{AF}}$"),
                 ("alltok_direct_opd", "AllTok\nDirect")]
    sx = np.arange(len(svd_order))
    eranks = [svd[k]["mean_effective_rank"] for k, _ in svd_order]
    ax1.bar(sx, eranks, 0.62, color=[C_GRAY, C_GOLD, C_BLUE, C_TEAL, C_ORANGE], edgecolor="black", lw=0.5)
    for i, (k, _) in enumerate(svd_order):
        ax1.text(sx[i], eranks[i] + 0.12, fmt(eranks[i], 2), ha="center", va="bottom")
    ax1.set_xticks(sx)
    ax1.set_xticklabels([l for _, l in svd_order], linespacing=0.95)
    ax1.set_ylabel("Mean gradient effective rank")
    ax1.set_ylim(0, 10.6)
    panel(ax1, "a")
    fork_pct = D(svd["fork_af_resopd_anchor"]["mean_fro_norm"]) / D(svd["alltok_af_resopd"]["mean_fro_norm"])
    ax1.text(0.97, 0.97, r"Top-20\% forks carry" + "\n" + fmt(fork_pct, 1, 100) + r"\% of the $\Delta_{\mathrm{AF}}$ norm",
             transform=ax1.transAxes, ha="right", va="top", linespacing=1.0,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#EBF5FB", edgecolor=C_BLUE, lw=0.5))

    tr, ev = ar["training"], ar["evals"]
    wsec = lambda k: tr[k].get("total_wall_sec", tr[k].get("wall_sec"))
    fit_min = lambda v: (v.get("fit") or v.get("compile"))["fit_sec"] / 60.0
    m500 = lambda v: (v["eval"] if "eval" in v else v)["math500"]["avg_at_k"] * 100
    fk, at = wb["r1_fork_compiler_a1.5"], wb_ab["r1_alltok_direct_opd_a1.0"]
    gw = wsec("qwen3_scratch_grpo_s42")
    pts = [
        (r"R1 Fork $\alpha=1.5$", fit_min(fk), m500(fk), C_BLUE, "s", (-4, -10), "left"),
        ("R1 AllTok", fit_min(at), m500(at), C_TEAL, "D", (-4, 9), "left"),
        (r"25\% GRPO", gw * 0.25 / 60.0, ev["ckpt:qwen3_scratch_grpo_s42/step_20"]["math500_avg8"] * 100, C_GOLD, "v", (0, -9), "center"),
        ("Direct-OPD", wsec("qwen3_direct_opd_25_s42") / 60.0, ev["ckpt:qwen3_direct_opd_25_s42/final"]["math500_avg8"] * 100, C_ORANGE, "x", (-6, 0), "right"),
        ("RELEX", (gw * 0.25 + wsec("qwen3_relex_25_s42")) / 60.0, ev["ckpt:qwen3_relex_25_s42/final"]["math500_avg8"] * 100, C_PURPLE, "^", (-4, 5), "right"),
        (r"100\% GRPO", gw / 60.0, ev["ckpt:qwen3_scratch_grpo_s42/final"]["math500_avg8"] * 100, C_GRAY, "o", (0, -9), "center"),
    ]
    base = ev["hub:Qwen/Qwen3-1.7B-Base"]["math500_avg8"] * 100
    ax2.axhline(base, color=C_GRAY, lw=0.8, ls=":")
    ax2.text(1.1, base + 0.3, "Base", color=C_GRAY, va="bottom")
    ax2.axvspan(1.0, 5.0, color="#EBF5FB", alpha=0.8, zorder=0, lw=0)
    ax2.text(1.1, 64.2, "zero verifiers", color=C_BLUE, va="top", style="italic")
    for lbl, mins, acc, col, mk, ofs, ha in pts:
        ax2.scatter(mins, acc, s=20, color=col, marker=mk, edgecolor=None if mk == "x" else "black", lw=0.5, zorder=4)
        ax2.annotate(lbl, (mins, acc), textcoords="offset points", xytext=ofs, ha=ha, va="center", color=col)
    ax2.set_xscale("log")
    ax2.set_xlim(1.0, 400)
    ax2.set_ylim(49.5, 64.5)
    ax2.set_yticks([50, 53, 56, 59, 62])
    ax2.set_xlabel("Fit / training wall-clock (min, log)")
    ax2.set_ylabel(r"MATH-500 avg@8 (\%)")
    panel(ax2, "b")

    fg_order = [("qwen3_base", "Base"), ("scratch_grpo_25_s42", "GRPO"), ("relex_25_s42", "RELEX"),
                ("online_direct_opd_25_s42", "OPD"), ("r1_alltok_direct_opd_a1.0", "AllTok"),
                ("r1_fork_compiler_a1.0", r"F $\alpha$1.0"), ("r1_fork_compiler_a1.5", r"F $\alpha$1.5")]
    fx = np.arange(len(fg_order))
    mmlu = [fg[k]["mmlu_nonmath_500"] * 100 for k, _ in fg_order]
    arc = [fg[k]["arc_challenge_500"] * 100 for k, _ in fg_order]
    w = 0.4
    ax3.bar(fx - w / 2, mmlu, w, color=C_BLUE, edgecolor="black", lw=0.4, label="MMLU non-math")
    ax3.bar(fx + w / 2, arc, w, color=C_GREEN, edgecolor="black", lw=0.4, label="ARC-Challenge")
    ax3.axhline(mmlu[0], color=C_BLUE, lw=0.7, ls="--", alpha=0.7)
    ax3.axhline(arc[0], color=C_GREEN, lw=0.7, ls="--", alpha=0.7)
    ax3.set_xticks(fx)
    ax3.set_xticklabels([l for _, l in fg_order], rotation=40, ha="right", rotation_mode="anchor")
    ax3.set_ylim(55, 90)
    ax3.set_ylabel(r"Accuracy (\%)")
    ax3.legend(loc="upper center", ncol=2, frameon=False, columnspacing=0.8)
    panel(ax3, "c")
    save_fig(fig, "fig4_svd_efficiency_forgetting")


# =============================================================================
# Figure 5 (appendix, full width): code format control + multi-seed stability
# =============================================================================
def make_fig5():
    p6 = load_json("results/evals/phase6_code_migration.json")
    u2 = load_json("results/evals/upgrade2_code_instruct_ablation.json")["variants"]
    u3a = load_json("results/evals/upgrade3a_multiseed_06b_code.json")["summary_3seed"]
    u3b = load_json("results/evals/upgrade3b_multiseed_4b.json")["summary_3seed"]
    j1b = load_json("results/evals/job1b_r1_multiseed.json")["variants"]
    wb = load_json("results/evals/step2_wild_bets_gate.json")["variants"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL_W, 2.6), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.0, 1.3]})

    def dd(a, b):
        return (D(a) - D(b)) * 100

    off = p6["offline"]
    bb = p6["baselines"]["qwen3_17b_base"]
    ib = u2["qwen3_17b_instruct_base"]["eval"]
    ia = u2["r1_code_inst_alltok_direct_opd_a1.0"]["eval"]
    i2 = u2["r1_code_inst_fork_2round_moving_a1.0"]["eval"]
    alltok_d = [dd(off["r1_code_alltok_direct_opd_a1.0"]["eval"]["humaneval_plus"]["avg_at_k"], bb["humaneval_plus"]["avg_at_k"]),
                dd(off["r1_code_alltok_direct_opd_a1.0"]["eval"]["mbpp_plus"]["avg_at_k"], bb["mbpp_plus"]["avg_at_k"]),
                dd(ia["humaneval_plus"]["avg_at_k"], ib["humaneval_plus"]["avg_at_k"]),
                dd(ia["mbpp_plus"]["avg_at_k"], ib["mbpp_plus"]["avg_at_k"])]
    fork_d = [dd(off["r1_code_fork_2round_moving_a1.0"]["eval"]["humaneval_plus"]["avg_at_k"], bb["humaneval_plus"]["avg_at_k"]),
              dd(off["r1_code_fork_2round_moving_a1.0"]["eval"]["mbpp_plus"]["avg_at_k"], bb["mbpp_plus"]["avg_at_k"]),
              dd(i2["humaneval_plus"]["avg_at_k"], ib["humaneval_plus"]["avg_at_k"]),
              dd(i2["mbpp_plus"]["avg_at_k"], ib["mbpp_plus"]["avg_at_k"])]
    x1 = np.arange(4)
    w = 0.36
    ax1.axhline(0.0, color="black", lw=0.7, ls="--")
    ax1.bar(x1 - w / 2, [float(v) for v in alltok_d], w, color=C_ORANGE, edgecolor="black", lw=0.5, label=r"Offline R1 AllTok")
    ax1.bar(x1 + w / 2, [float(v) for v in fork_d], w, color=C_BLUE, edgecolor="black", lw=0.5, label=r"Offline R1 Fork 2R")
    for i, (av, fv) in enumerate(zip(alltok_d, fork_d)):
        for side, xx, v, other, c in ((-1, x1[i] - w / 2, av, fv, C_ORANGE), (+1, x1[i] + w / 2, fv, av, C_BLUE)):
            fv_ = float(v)
            ha = "center"
            if fv_ >= 0 and float(other) > fv_:  # taller neighbour: anchor the label away from it so they do not touch
                xx, ha = xx - side * (w / 2 - 0.03), ("right" if side < 0 else "left")
            ax1.text(xx, fv_ + (0.12 if fv_ >= 0 else -0.12), fmt(v, 1, 1, True), ha=ha, va="bottom" if fv_ >= 0 else "top", color=c)
    ax1.axvline(1.5, color=C_GRAY, lw=0.8, ls=":")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["HE+", "MBPP+", "HE+", "MBPP+"])
    ax1.text(0.5, 5.3, "Instruct" + ARROW + "Base", ha="center", va="top")
    ax1.text(2.5, 5.3, "Instruct" + ARROW + "Instruct", ha="center", va="top")
    ax1.set_ylabel(r"$\Delta$ avg@8 vs.\ student (pp)")
    ax1.set_ylim(-1.7, 5.6)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="none")
    panel(ax1, "a")

    # (b) mean +/- sample std (ddof=1) computed from the raw per-seed floats
    def seeds(d):
        return [D(v) for v in d["seeds"].values() if v is not None]

    s17 = [D(wb["r1_fork_compiler_a1.5"]["eval"]["math500"]["avg_at_k"])] + [
        D((j1b[k].get("eval") or j1b[k])["math500"]["avg_at_k"]) for k in ("r1_fork_compiler_s101_a1.5", "r1_fork_compiler_s202_a1.5")]
    groups = [
        ("0.6B\nMATH-500", seeds(u3a["math_06b"]["r1_7b_to_06b_fork_2round_moving_a1.0"]["math500_avg8"]),
         load_json("results/evals/job3_06b_baselines_eval.json")["results"]["ckpt:qwen3_06b_relex_25_s42/final"]["math500"]["avg_at_k"]),
        ("0.6B\nGSM8K", seeds(u3a["math_06b"]["r1_7b_to_06b_fork_2round_moving_a1.0"]["gsm8k_avg4"]),
         load_json("results/evals/job3_06b_baselines_eval.json")["results"]["ckpt:qwen3_06b_relex_25_s42/final"]["gsm8k"]["avg_at_k"]),
        ("1.7B\nMATH-500", s17, load_json("results/all_results.json")["evals"]["ckpt:qwen3_relex_25_s42/final"]["math500_avg8"]),
        ("4B\nMATH-500", seeds(u3b["r1_14b_to_4b_fork_2round_moving_a1.0"]["math500_avg8"]),
         load_json("results/evals/phase5a_4b_baselines_eval.json")["results"]["qwen3_4b_relex_25_s42"]["math500"]["avg_at_k"]),
        ("1.7B Code\nMBPP+", seeds(u3a["code_17b"]["r1_code_fork_2round_moving_a1.0"]["mbpp_plus_avg8"]),
         p6["baselines"]["code_relex_25_s42"]["mbpp_plus"]["avg_at_k"]),
    ]
    means = [st.mean(v) * 100 for _, v, _ in groups]
    stds = [Decimal(st.stdev([float(x) for x in v]) * 100) for _, v, _ in groups]
    relex = [r * 100 for _, _, r in groups]
    x2 = np.arange(len(groups))
    ax2.bar(x2 - w / 2, relex, w, color=C_PURPLE, alpha=0.85, edgecolor="black", lw=0.5, label=r"Standalone RELEX (25\% GRPO + CPU)")
    ax2.bar(x2 + w / 2, [float(m) for m in means], w, yerr=[float(s) for s in stds], capsize=2.0, color=C_BLUE, edgecolor="black",
            lw=0.5, error_kw={"elinewidth": 0.9}, label=r"Offline R1 Fork (mean $\pm$ sample std)")
    for i, ((_, v, _), m, s, r) in enumerate(zip(groups, means, stds, relex)):
        top = max(float(m) + float(s), r) + 1.0
        ax2.text(x2[i], top, "$" + fmt(m, 1).strip("$") + r" \pm " + fmt(s, 1).strip("$") + "$\n" + f"({len(v)} seeds)", ha="center", va="bottom", color=C_BLUE, linespacing=1.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([g for g, _, _ in groups], linespacing=0.95)
    ax2.set_ylabel(r"Accuracy (\%)")
    ax2.set_ylim(30, 84)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", ncol=1)
    panel(ax2, "b")
    save_fig(fig, "fig5_code_instruct_ablation_and_multiseed")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("All 5 paper figures generated successfully.")
