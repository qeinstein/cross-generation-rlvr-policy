# Cross-Generation RLVR Policy Migration: Pretraining Absorption, `Res-OPD`, and Trajectory Extrapolation

[![Artifacts on HF Hub](https://img.shields.io/badge/HF%20Artifacts-Fluxx08%2Fres--opd--artifacts-yellow)](https://huggingface.co/datasets/Fluxx08/res-opd-artifacts)

**Full Paper:** [PAPER.md](PAPER.md) | **Proposal:** [PROPOSAL.md](PROPOSAL.md) | **Literature Review (38 Papers):** [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md)

---

## Core Research Question

When migrating an RLVR reasoning policy from an older base model $M_1^{\mathrm{base}}$ (`Qwen2.5-1.5B`) + pure-RLVR teacher $M_1^{\mathrm{RL}}$ (`Qwen-2.5-1.5B-SimpleRL-Zoo`) to a newer base model $M_2^{\mathrm{base}}$ (`Qwen3-1.7B-Base` cross-generation; `Qwen2.5-Math-1.5B` continual-math contrast), **does generational pretraining already absorb part of $M_1$'s RLVR shift ($\Delta_{\mathrm{Gen}} \parallel \Delta_{\mathrm{RL}}$)—causing full-shift distillation (`Direct-OPD`) to double-count pretraining gains—and does transferring only the unabsorbed residual (`Res-OPD`, zero extra forward passes/hyperparameters) outperform `Direct-OPD` and two confound controls (`Magnitude-Matched` & `Random-Gate`)?**

---

## Headline Findings

1. **Generational Pretraining Selectively Absorbs RLVR Reasoning Forks (Step 0):**
   Against an entropy-matched temperature-sharpening null ($T^* = 0.92$), `Qwen3-1.7B-Base` absorbs **32.5%** of $|\Delta_{\mathrm{RL}}|$ vs. **12.8%** for the null (**+19.7 pp excess**), concentrated specifically on **top-20% high-entropy reasoning forks (+23.1 pp excess, `33.8%` vs. `10.7%`)** rather than routine tokens (`+3.8 pp`). By contrast, continual math pretraining (`Qwen2.5-Math-1.5B`, $T^* = 0.65$) falls **-33.7 pp below** the sharpening null on routine tokens and shows only `+1.5 pp` fork excess.
2. **On-Policy Shift Migration Delivers 2–4× Compute Savings Over Scratch GRPO:**
   On `Qwen3-1.7B-Base`, 25%-budget `Direct-OPD` (`MATH-500 avg@8 = 59.2 ± 0.3%` across 3 seeds) matches 100%-budget scratch GRPO (`59.3%`) at **4× lower compute** (`$1.14` vs. `$4.66`). At 50% compute (`$2.25`), `Direct-OPD` reaches **`62.9%` MATH-500 `avg@8`** and **`65.0%` Hard L4–5 `Pass@8`** (+3.6 pp / +11.7 pp over 100% scratch GRPO).
3. **`Res-OPD` Preserves Entropy & Hard-Problem Exploration, With an Honest Exploitation Trade-Off:**
   `Res-OPD` consistently preserves higher post-GRPO training entropy across all 3 seeds at 25% budget (`0.1722` vs. `0.1679` `Direct-OPD` vs. `0.1664` `Mag-Matched`) and at 50% budget (`0.143` vs. `0.130`), achieves the **highest Hard L4–5 `Pass@8`** among all 25%-budget migration methods (**`57.8 ± 1.9%`**, beating `Direct-OPD` by +3.9 pp and `Mag-Matched` on 3/3 seeds), and boosts 50%-budget `AMC23 Pass@16` by **+10.0 pp** (`70.0%` vs. `60.0%`). However, it ties `Direct-OPD` on 25%-budget `MATH-500 avg@8` (`58.9%` vs. `59.2%`) and trails at 50% budget (`59.0%` vs. `62.9%`). In the continual-math sharpening regime (`Qwen2.5-Math-1.5B`), `Mag-Matched` explains the AMC23 recovery (`70.0%` vs. `Direct-OPD` `57.5%`, `Res-OPD` `65.0%`).
4. **Overlooked Non-Migration Baseline (`RELEX`) Dominates 25%-Budget Migration in the Strong-$M_2$ Regime:**
   Running 45 seconds of CPU weight-space extrapolation (`RELEX`, rank-1 explained variance `0.9941`, `$0.00` GPU overhead) on 25%-budget scratch GRPO on `Qwen3-1.7B-Base` reaches **`62.3%` MATH-500 `avg@8`**, **`81.3%` `Pass@8`**, **`66.7%` Hard L4–5 `Pass@8`**, **`25.3%` AMC23 `avg@16`**, and **`79.0%` GSM8K**—beating every 25%-budget migration method and 100%-budget scratch GRPO without any $M_1$ teacher. Future cross-generation migration benchmarks must include `RELEX` and focus on the high-gap regime ($M_1^{\mathrm{RL}} \gg M_2^{\mathrm{base}}$).

---

## Key Figures

| Step 0: Pretraining Absorption vs. Sharpening Null | Training Entropy & Base-Drift Trajectories |
| :---: | :---: |
| ![Figure 1](figures/fig1_step0_absorption_vs_null.png) | ![Figure 2](figures/fig2_entropy_and_kl_trajectories.png) |

| Compute-Matched Pareto Curves (`Qwen3-1.7B-Base`) | 3-Seed Controls & Continual-Math Contrast |
| :---: | :---: |
| ![Figure 3](figures/fig3_compute_pareto_qwen3.png) | ![Figure 4](figures/fig4_controls_and_regime_contrast.png) |

---

## Repository Structure

```text
├── PAPER.md                               # Full Stage 1 empirical paper
├── PROPOSAL.md                            # Pre-registered research proposal & design
├── LITERATURE_REVIEW.md                   # Verified 38-paper literature review (2023–2026)
├── scripts/
│   ├── step0_overlap_gate.py              # Step 0 falsification gate (absorption vs. temp null)
│   ├── generate_m1_rollouts.py            # Verified M1_RL rollout generation for Rollout-SFT
│   ├── train_migration.py                 # Unified GRPO / SFT / Endpoint / Direct / Mag / Rand / Res-OPD trainer
│   ├── run_relex.py                       # CPU rank-1 weight-space trajectory extrapolation (RELEX)
│   ├── eval_suite.py                      # Deterministic MATH-500 / AMC23 / GSM8K evaluation suite
│   ├── consolidate_results.py             # Consolidates all logs & evals into results/all_results.json
│   ├── plot_step0_and_training.py         # Generates Figures 1 & 2
│   └── plot_eval_results.py               # Generates Figures 3 & 4
├── results/
│   ├── step0_report.json                  # Exact Step 0 token-level overlap & cold-start metrics
│   ├── all_results.json                   # Consolidated metrics across all 26 evaluated checkpoints
│   ├── logs/                              # All 21 per-step training JSON logs
│   └── evals/                             # Full per-problem evaluation JSONs
└── figures/                               # 300-DPI publication-ready PNG figures
```
