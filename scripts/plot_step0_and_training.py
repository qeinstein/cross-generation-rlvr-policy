#!/usr/bin/env python3
"""
Generate Figures 1 and 2 from Step 0 overlap diagnostics and training logs.
Run with: uv run --with matplotlib --with numpy scripts/plot_step0_and_training.py
"""
import json
import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# Colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#666666"
C_DARK = "#222222"


def make_fig1_step0():
    with open("results/step0_report.json") as f:
        s0 = json.load(f)

    ov = s0["overlap_vs_sharpening_null"]
    cross = ov["m2_cross_on_m2_rollouts"]
    same = ov["m2_same_on_m2_rollouts"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300)

    # Panel A: Absorption vs Entropy-Matched Temperature-Sharpening Null (M2 rollouts)
    ax = axes[0]
    cats = ["All Tokens\n(100%)", "Routine Tokens\n(Bottom 80% H)", "Reasoning Forks\n(Top 20% H)"]
    keys = ["all_tokens", "routine_80pct", "forks_top20pct"]
    x = np.arange(len(cats))
    w = 0.20

    cross_gen = [cross[k]["absorbed_frac_gen"] * 100 for k in keys]
    cross_null = [cross[k]["absorbed_frac_temp_null"] * 100 for k in keys]
    same_gen = [same[k]["absorbed_frac_gen"] * 100 for k in keys]
    same_null = [same[k]["absorbed_frac_temp_null"] * 100 for k in keys]

    b1 = ax.bar(x - 1.5*w, cross_gen, w, label=r"Qwen3-1.7B-Base ($\Delta_{\mathrm{Gen}}$)", color=C_BLUE, edgecolor="white")
    b2 = ax.bar(x - 0.5*w, cross_null, w, label=r"Qwen3 Temp Null ($T^*=0.92$)", color=C_SKY, edgecolor="white", hatch="//")
    b3 = ax.bar(x + 0.5*w, same_gen, w, label=r"Qwen2.5-Math-1.5B ($\Delta_{\mathrm{Gen}}$)", color=C_ORANGE, edgecolor="white")
    b4 = ax.bar(x + 1.5*w, same_null, w, label=r"Qwen2.5-Math Temp Null ($T^*=0.65$)", color=C_YELLOW, edgecolor="white", hatch="//")

    for i in range(len(cats)):
        ex_c = cross_gen[i] - cross_null[i]
        ex_s = same_gen[i] - same_null[i]
        ax.annotate(f"{ex_c:+.1f} pp", xy=(x[i] - 1.0*w, max(cross_gen[i], cross_null[i]) + 1.5),
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_BLUE)
        ax.annotate(f"{ex_s:+.1f} pp", xy=(x[i] + 1.0*w, max(same_gen[i], same_null[i]) + 1.5),
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_ORANGE)

    ax.set_ylabel(r"Absorbed Fraction of $|\Delta_{\mathrm{RL}}|$ (%)")
    ax.set_title("(a) Generational vs. Continual Pretraining Absorption")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 96)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=7.6)

    # Panel B: Excess Absorption Above Sharpening Null across Rollout Policies & Token Regimes
    ax = axes[1]
    cross_m1 = ov["m2_cross_on_m1_rollouts"]
    same_m1 = ov["m2_same_on_m1_rollouts"]

    groups = ["Routine\n(80%)", "All\n(100%)", "Forks\n(Top 20%)"]
    gkeys = ["routine_80pct", "all_tokens", "forks_top20pct"]
    xg = np.arange(len(groups))
    wg = 0.19

    vals_c_m2 = [cross[k]["excess_absorption_over_null"] * 100 for k in gkeys]
    vals_c_m1 = [cross_m1[k]["excess_absorption_over_null"] * 100 for k in gkeys]
    vals_s_m2 = [same[k]["excess_absorption_over_null"] * 100 for k in gkeys]
    vals_s_m1 = [same_m1[k]["excess_absorption_over_null"] * 100 for k in gkeys]

    ax.axhline(0, color=C_DARK, linewidth=1.0)
    ax.bar(xg - 1.5*wg, vals_c_m2, wg, label=r"Qwen3 on $M_2$ rollouts (on-policy)", color=C_BLUE)
    ax.bar(xg - 0.5*wg, vals_c_m1, wg, label=r"Qwen3 on $M_1^{\mathrm{RL}}$ rollouts", color=C_SKY)
    ax.bar(xg + 0.5*wg, vals_s_m2, wg, label=r"Qwen2.5-Math on $M_2$ rollouts", color=C_ORANGE)
    ax.bar(xg + 1.5*wg, vals_s_m1, wg, label=r"Qwen2.5-Math on $M_1^{\mathrm{RL}}$ rollouts", color=C_YELLOW)

    ax.annotate("Fork-selective\n+23.1 pp excess", xy=(2 - 1.5*wg, vals_c_m2[2] + 0.5),
                xytext=(0.15, 31.5), arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2, connectionstyle="arc3,rad=-0.12"),
                fontsize=8.3, fontweight="bold", color=C_BLUE, ha="center")
    ax.annotate("Below sharpening\nnull (-33.7 pp)", xy=(0 + 0.5*wg, vals_s_m2[0]),
                xytext=(0.70, -33.5), arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2),
                fontsize=8.3, fontweight="bold", color=C_ORANGE, ha="center")

    ax.set_ylabel("Excess Absorption Above Temp Null (pp)")
    ax.set_title("(b) Excess Absorption Over Entropy-Matched Null")
    ax.set_xticks(xg)
    ax.set_xticklabels(groups)
    ax.set_ylim(-42, 42)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.6)

    fig.tight_layout()
    fig.savefig("figures/fig1_step0_absorption_vs_null.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/fig1_step0_absorption_vs_null.png")


def load_log(name):
    with open(f"results/logs/{name}.json") as f:
        return json.load(f)["logs"]


def make_fig2_training_dynamics():
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2), dpi=300)

    # Panel A: Qwen3 25% Seed 42 - All 6 methods entropy trajectory
    ax = axes[0]
    methods_s42 = [
        ("qwen3_res_opd_25_s42", "Res-OPD (Ours)", C_BLUE, "-", 2.3),
        ("qwen3_direct_opd_25_s42", "Direct-OPD", C_ORANGE, "--", 1.9),
        ("qwen3_mag_matched_25_s42", "Mag-Matched Direct", C_GREEN, "-.", 1.7),
        ("qwen3_rand_gate_25_s42", "Random-Gate Direct", C_PURPLE, ":", 1.7),
        ("qwen3_endpoint_opd_25_s42", "Endpoint OPD", C_YELLOW, "--", 1.5),
        ("qwen3_rollout_sft_25_s42", "Rollout-SFT + GRPO", C_GRAY, "-", 1.6),
    ]
    for run, label, col, ls, lw in methods_s42:
        logs = load_log(run)
        opd = [x["entropy"] for x in logs if x["stage"] == "opd"]
        grpo = [x["entropy"] for x in logs if x["stage"] == "grpo"]
        ys = opd + grpo
        xs = np.arange(1, len(ys) + 1)
        ax.plot(xs, ys, label=label, color=col, linestyle=ls, linewidth=lw, alpha=0.92)
    ax.axvline(9.5, color=C_DARK, linestyle=":", linewidth=1.0, alpha=0.7)
    ax.text(5.0, 0.268, "OPD (1-9)", ha="center", fontsize=8.2, color=C_DARK)
    ax.text(14.5, 0.268, "GRPO (10-19)", ha="center", fontsize=8.2, color=C_DARK)
    ax.set_xlabel("On-Policy Rollout Step (25% Budget)")
    ax.set_ylabel("Policy Token Entropy $H(\\pi_\\theta)$")
    ax.set_title("(a) Qwen3 25% Budget: All 6 Methods (s42)")
    ax.set_ylim(0.105, 0.285)
    ax.legend(loc="lower left", ncol=2, fontsize=6.9, frameon=True, framealpha=0.93)

    # Panel B: Qwen3 25% 3-seed mean ± SE (Res-OPD vs Direct-OPD vs Mag-Matched)
    ax = axes[1]
    for method_key, label, col, ls in [
        ("res_opd", "Res-OPD (3-seed mean)", C_BLUE, "-"),
        ("direct_opd", "Direct-OPD (3-seed mean)", C_ORANGE, "--"),
        ("mag_matched", "Mag-Matched (3-seed mean)", C_GREEN, "-."),
    ]:
        curves = []
        for s in [42, 101, 202]:
            logs = load_log(f"qwen3_{method_key}_25_s{s}")
            ys = [x["entropy"] for x in logs if x["stage"] in ("opd", "grpo")]
            curves.append(ys)
        arr = np.array(curves)
        mean = arr.mean(axis=0)
        se = arr.std(axis=0, ddof=1) / np.sqrt(len(curves))
        xs = np.arange(1, len(mean) + 1)
        ax.plot(xs, mean, label=label, color=col, linestyle=ls, linewidth=2.2)
        ax.fill_between(xs, mean - se, mean + se, color=col, alpha=0.14)
    ax.axvline(9.5, color=C_DARK, linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("Compute-Matched Step (25% Budget)")
    ax.set_ylabel("Policy Token Entropy $H(\\pi_\\theta)$")
    ax.set_title("(b) Qwen3 25% Budget: 3-Seed Mean ± SE")
    ax.set_ylim(0.13, 0.25)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.9)

    # Panel C: Qwen3 50% Budget (18 OPD + 20 GRPO): Entropy & KL-to-Base
    ax = axes[2]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    for run, label, col in [
        ("qwen3_res_opd_50_s42", "Res-OPD (50%)", C_BLUE),
        ("qwen3_direct_opd_50_s42", "Direct-OPD (50%)", C_ORANGE),
    ]:
        logs = load_log(run)
        xs = np.arange(1, len(logs) + 1)
        ent = [x["entropy"] for x in logs]
        kl = [x["kl_to_base"] * 1000 for x in logs]  # milli-nats
        ax.plot(xs, ent, label=f"{label} Entropy", color=col, linestyle="-", linewidth=2.2)
        ax2.plot(xs, kl, label=f"{label} KL ($\\times 10^{{-3}}$)", color=col, linestyle="--", linewidth=1.6, alpha=0.8)
    ax.axvline(18.5, color=C_DARK, linestyle=":", linewidth=1.0, alpha=0.7)
    ax.text(9.5, 0.252, "OPD (18 steps)", ha="center", fontsize=8.2, color=C_DARK)
    ax.text(28.5, 0.252, "GRPO (20 steps)", ha="center", fontsize=8.2, color=C_DARK)
    ax.set_xlabel("On-Policy Rollout Step (50% Budget)")
    ax.set_ylabel("Policy Token Entropy $H(\\pi_\\theta)$")
    ax2.set_ylabel(r"KL to $M_2^{\mathrm{base}}$ ($\times 10^{-3}$ nats)", color=C_GRAY)
    ax.set_title("(c) Qwen3 50% Budget: Entropy & Base Drift")
    ax.set_ylim(0.095, 0.27)
    ax2.set_ylim(0, 10.5)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", bbox_to_anchor=(1.0, 0.91), fontsize=7.0, frameon=True, framealpha=0.93)

    fig.tight_layout()
    fig.savefig("figures/fig2_entropy_and_kl_trajectories.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/fig2_entropy_and_kl_trajectories.png")


if __name__ == "__main__":
    make_fig1_step0()
    make_fig2_training_dynamics()
