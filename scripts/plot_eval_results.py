#!/usr/bin/env python3
"""
Generate Figures 3 and 4 from consolidated evaluation results (results/all_results.json).
Run with: uv run --with matplotlib --with numpy scripts/plot_eval_results.py
"""
import json
import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#555555"
C_DARK = "#1F1F1F"
C_RED = "#B2182B"


def load_evals():
    with open("results/all_results.json") as f:
        return json.load(f)


def make_fig3_compute_pareto():
    d = load_evals()
    ev = d["evals"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=300)

    # Scratch GRPO curve on Qwen3-1.7B-Base: 0%, 25%, 50%, 100%
    budgets_scratch = [0, 25, 50, 100]
    ckpts_scratch = [
        "hub:Qwen/Qwen3-1.7B-Base",
        "ckpt:qwen3_scratch_grpo_s42/step_20",
        "ckpt:qwen3_scratch_grpo_s42/step_40",
        "ckpt:qwen3_scratch_grpo_s42/final",
    ]

    # 3-seed means & stds at 25%
    def seed_stats(method, metric):
        vals = [ev[f"ckpt:qwen3_{method}_25_s{s}/final"][metric] * 100 for s in [42, 101, 202]]
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    # Panel A: MATH-500 avg@8 vs Compute Budget
    ax = axes[0]
    y_scr = [ev[c]["math500_avg8"] * 100 for c in ckpts_scratch]
    ax.plot(budgets_scratch, y_scr, color=C_DARK, marker="o", linewidth=2.2, markersize=7, label="Scratch GRPO ($M_2$)")

    # Direct-OPD (25% 3-seed, 50% s42)
    m_d25, s_d25 = seed_stats("direct_opd", "math500_avg8")
    y_d50 = ev["ckpt:qwen3_direct_opd_50_s42/final"]["math500_avg8"] * 100
    ax.errorbar([25], [m_d25], yerr=[s_d25], fmt="s", color=C_ORANGE, markersize=8, capsize=4, label="Direct-OPD (3-seed @ 25%, s42 @ 50%)")
    ax.plot([25, 50], [m_d25, y_d50], color=C_ORANGE, linestyle="--", linewidth=1.6)
    ax.scatter([50], [y_d50], color=C_ORANGE, marker="s", s=65, zorder=5)

    # Res-OPD (25% 3-seed, 50% s42)
    m_r25, s_r25 = seed_stats("res_opd", "math500_avg8")
    y_r50 = ev["ckpt:qwen3_res_opd_50_s42/final"]["math500_avg8"] * 100
    ax.errorbar([26.8], [m_r25], yerr=[s_r25], fmt="D", color=C_BLUE, markersize=7.5, capsize=4, label="Res-OPD (Ours, 3-seed @ 25%, s42 @ 50%)")
    ax.plot([26.8, 51.5], [m_r25, y_r50], color=C_BLUE, linestyle="-", linewidth=1.6)
    ax.scatter([51.5], [y_r50], color=C_BLUE, marker="D", s=60, zorder=5)

    # Mag-Matched (25% 3-seed)
    m_m25, s_m25 = seed_stats("mag_matched", "math500_avg8")
    ax.errorbar([23.2], [m_m25], yerr=[s_m25], fmt="^", color=C_GREEN, markersize=7.5, capsize=4, label="Mag-Matched Direct (3-seed @ 25%)")

    # RELEX (25% + 45s CPU)
    y_relex = ev["ckpt:qwen3_relex_25_s42/final"]["math500_avg8"] * 100
    ax.scatter([25], [y_relex], color=C_RED, marker="*", s=210, zorder=6, edgecolor="white", linewidth=0.6, label="RELEX (25% GRPO + 45s CPU)")
    ax.annotate("RELEX: 62.3%\n(4x cheaper than\n100% GRPO)", xy=(25, y_relex), xytext=(2, 63.4),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2), fontsize=8.0, fontweight="bold", color=C_RED)

    ax.annotate("Direct-OPD 50%: 62.9%", xy=(50, y_d50), xytext=(62, 63.6),
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2), fontsize=8.0, fontweight="bold", color=C_ORANGE)

    ax.set_xlabel("RLVR Compute Budget (% of 80-step Scratch GRPO)")
    ax.set_ylabel("MATH-500 avg@8 (%)")
    ax.set_title("(a) Compute-Matched MATH-500 Accuracy (Qwen3-1.7B)")
    ax.set_xlim(-5, 108)
    ax.set_ylim(50, 67.0)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.94)

    # Panel B: Hard L4-5 Pass@8 (Exploration Ceiling) vs Compute Budget
    ax = axes[1]
    y_scr_h = [ev[c]["math500_hard_pass8"] * 100 for c in ckpts_scratch]
    ax.plot(budgets_scratch, y_scr_h, color=C_DARK, marker="o", linewidth=2.2, markersize=7, label="Scratch GRPO ($M_2$)")

    m_d25_h, s_d25_h = seed_stats("direct_opd", "math500_hard_pass8")
    y_d50_h = ev["ckpt:qwen3_direct_opd_50_s42/final"]["math500_hard_pass8"] * 100
    ax.errorbar([23.5], [m_d25_h], yerr=[s_d25_h], fmt="s", color=C_ORANGE, markersize=8, capsize=4, label="Direct-OPD")
    ax.plot([23.5, 50], [m_d25_h, y_d50_h], color=C_ORANGE, linestyle="--", linewidth=1.6)
    ax.scatter([50], [y_d50_h], color=C_ORANGE, marker="s", s=65, zorder=5)

    m_r25_h, s_r25_h = seed_stats("res_opd", "math500_hard_pass8")
    y_r50_h = ev["ckpt:qwen3_res_opd_50_s42/final"]["math500_hard_pass8"] * 100
    ax.errorbar([26.5], [m_r25_h], yerr=[s_r25_h], fmt="D", color=C_BLUE, markersize=7.5, capsize=4, label="Res-OPD (Ours)")
    ax.plot([26.5, 51.5], [m_r25_h, y_r50_h], color=C_BLUE, linestyle="-", linewidth=1.6)
    ax.scatter([51.5], [y_r50_h], color=C_BLUE, marker="D", s=60, zorder=5)

    m_m25_h, s_m25_h = seed_stats("mag_matched", "math500_hard_pass8")
    ax.errorbar([25.0], [m_m25_h], yerr=[s_m25_h], fmt="^", color=C_GREEN, markersize=7.5, capsize=4, label="Mag-Matched Direct")

    y_sft_h = ev["ckpt:qwen3_rollout_sft_25_s42/final"]["math500_hard_pass8"] * 100
    ax.scatter([21.5], [y_sft_h], color=C_GRAY, marker="x", s=70, linewidth=2.0, label="Rollout-SFT (s42)")

    y_relex_h = ev["ckpt:qwen3_relex_25_s42/final"]["math500_hard_pass8"] * 100
    ax.scatter([25], [y_relex_h], color=C_RED, marker="*", s=210, zorder=6, edgecolor="white", linewidth=0.6, label="RELEX (25% + CPU)")

    ax.annotate("RELEX: 66.7%\n(+10.0 pp vs Base)", xy=(25, y_relex_h), xytext=(55, 67.5),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2), fontsize=8.2, fontweight="bold", color=C_RED)
    ax.annotate("Res-OPD 25%: 57.8%\n(+3.9 pp vs Direct,\nbeats Mag 3/3 seeds)", xy=(26.5, m_r25_h), xytext=(60, 58.2),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2), fontsize=8.0, fontweight="bold", color=C_BLUE)

    ax.set_xlabel("RLVR Compute Budget (% of 80-step Scratch GRPO)")
    ax.set_ylabel("MATH-500 Hard (L4-5) Pass@8 (%)")
    ax.set_title("(b) Hard L4-5 Exploration Ceiling (Pass@8)")
    ax.set_xlim(-5, 108)
    ax.set_ylim(43.5, 71.5)
    ax.legend(loc="lower right", ncol=2, fontsize=7.0, frameon=True, framealpha=0.94)

    fig.tight_layout()
    fig.savefig("figures/fig3_compute_pareto_qwen3.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/fig3_compute_pareto_qwen3.png")


def make_fig4_controls_and_regime():
    d = load_evals()
    ev = d["evals"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300)

    # Panel A: 3-seed Controlled Comparison on Qwen3-1.7B-Base (25% budget)
    ax = axes[0]
    metrics = [
        ("math500_avg8", "MATH-500\navg@8"),
        ("math500_pass8", "MATH-500\nPass@8"),
        ("math500_hard_pass8", "Hard L4-5\nPass@8"),
        ("amc23_pass16", "AMC23\nPass@16"),
        ("gsm8k_avg4", "GSM8K\navg@4"),
    ]
    x = np.arange(len(metrics))
    w = 0.25

    for idx, (mkey, label, col) in enumerate([
        ("direct_opd", "Direct-OPD (3-seed)", C_ORANGE),
        ("mag_matched", "Mag-Matched Direct (3-seed)", C_GREEN),
        ("res_opd", "Res-OPD (Ours, 3-seed)", C_BLUE),
    ]):
        means, stds = [], []
        for mk, _ in metrics:
            vals = [ev[f"ckpt:qwen3_{mkey}_25_s{s}/final"][mk] * 100 for s in [42, 101, 202]]
            means.append(np.mean(vals))
            stds.append(np.std(vals, ddof=1))
        offset = (idx - 1) * w
        bars = ax.bar(x + offset, means, w, yerr=stds, capsize=3.5, label=label, color=col, edgecolor="white", alpha=0.92)
        for b, m, sd in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2, m + sd + 0.8, f"{m:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)

    ax.set_ylabel("Accuracy / Pass@k (%)")
    ax.set_title("(a) Qwen3 25% Budget: 3-Seed Controlled Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics])
    ax.set_ylim(45, 90)
    ax.legend(loc="upper left", ncol=3, fontsize=7.1, frameon=True, framealpha=0.94)

    # Panel B: Regime Contrast — AMC23 Pass@16 across Continual-Math (Qwen2.5-Math) vs Cross-Gen (Qwen3 25% & 50%)
    ax = axes[1]
    regimes = [
        "Qwen2.5-Math\n(Continual, 25%)",
        "Qwen3-1.7B\n(Cross-Gen, 25% 3-seed)",
        "Qwen3-1.7B\n(Cross-Gen, 50% s42)",
    ]
    xr = np.arange(len(regimes))
    wr = 0.20

    base_vals = [
        ev["hub:Qwen/Qwen2.5-Math-1.5B"]["amc23_pass16"] * 100,
        ev["hub:Qwen/Qwen3-1.7B-Base"]["amc23_pass16"] * 100,
        ev["hub:Qwen/Qwen3-1.7B-Base"]["amc23_pass16"] * 100,
    ]
    direct_vals = [
        ev["ckpt:qwen25math_direct_opd_25_s42/final"]["amc23_pass16"] * 100,
        np.mean([ev[f"ckpt:qwen3_direct_opd_25_s{s}/final"]["amc23_pass16"] * 100 for s in [42, 101, 202]]),
        ev["ckpt:qwen3_direct_opd_50_s42/final"]["amc23_pass16"] * 100,
    ]
    mag_vals = [
        ev["ckpt:qwen25math_mag_matched_25_s42/final"]["amc23_pass16"] * 100,
        np.mean([ev[f"ckpt:qwen3_mag_matched_25_s{s}/final"]["amc23_pass16"] * 100 for s in [42, 101, 202]]),
        np.nan,
    ]
    res_vals = [
        ev["ckpt:qwen25math_res_opd_25_s42/final"]["amc23_pass16"] * 100,
        np.mean([ev[f"ckpt:qwen3_res_opd_25_s{s}/final"]["amc23_pass16"] * 100 for s in [42, 101, 202]]),
        ev["ckpt:qwen3_res_opd_50_s42/final"]["amc23_pass16"] * 100,
    ]

    ax.bar(xr - 1.5*wr, base_vals, wr, label="$M_2^{\\mathrm{base}}$ (0% RL)", color=C_GRAY, alpha=0.8)
    ax.bar(xr - 0.5*wr, direct_vals, wr, label="Direct-OPD", color=C_ORANGE)
    # Plot Mag-Matched where available (indices 0, 1)
    ax.bar(xr[:2] + 0.5*wr, mag_vals[:2], wr, label="Mag-Matched Direct", color=C_GREEN)
    ax.bar(xr + 1.5*wr, res_vals, wr, label="Res-OPD (Ours)", color=C_BLUE)

    ax.annotate("-15.0 pp\ncollapse", xy=(0 - 0.5*wr, direct_vals[0] + 0.5), xytext=(0 - 0.5*wr, 63.0),
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2), fontsize=7.8, fontweight="bold", color=C_ORANGE, ha="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_ORANGE, alpha=0.92))
    ax.annotate("+10.0 pp\nvs Direct", xy=(2 + 1.5*wr, res_vals[2] + 0.5), xytext=(1.82, 75.5),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2), fontsize=8.0, fontweight="bold", color=C_BLUE, ha="center")

    ax.set_ylabel("AMC23 Pass@16 (%)")
    ax.set_title("(b) Regime & Budget Contrast on AMC23 Pass@16")
    ax.set_xticks(xr)
    ax.set_xticklabels(regimes)
    ax.set_ylim(42, 82)
    ax.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True, framealpha=0.94)

    fig.tight_layout()
    fig.savefig("figures/fig4_controls_and_regime_contrast.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/fig4_controls_and_regime_contrast.png")


if __name__ == "__main__":
    make_fig3_compute_pareto()
    make_fig4_controls_and_regime()
