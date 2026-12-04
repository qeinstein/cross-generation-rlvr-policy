# How Much of RLVR Does Pretraining Absorb? Offline Rank-1 Policy Transfer via Decision Forks

[![Artifacts on HuggingFace](https://img.shields.io/badge/🤗%20HF%20Artifacts-Fluxx08%2Fres--opd--artifacts-blue)](https://huggingface.co/datasets/Fluxx08/res-opd-artifacts)
[![Paper Manuscript](https://img.shields.io/badge/Paper-PAPER.md-green)](PAPER.md)
[![Literature Review](https://img.shields.io/badge/Literature-44%20Papers-orange)](LITERATURE_REVIEW.md)

## TL;DR

Cross-generation RLVR migration is governed by a single unified structure: **newer pretraining absorbs routine RLVR scaffolding until domain entropy saturates, leaving a sparse, `4.0–5.6×` sharper irreducible core on high-entropy decision forks that can be compiled offline into a `2–8 MB` Rank-1 adapter (`28–135 s` adapter fit; `3.8 min` / `230.1 s` full 1-round end-to-end on `1.5B → 1.7B`)—with zero verifiers, zero non-math forgetting, and no `Pass@64` collapse.**

1. **Pretraining Absorption, Causal Saturation & Irreducible Forks:** Across five `Qwen2.5 → Qwen3` pairs (`0.6B`, `1.7B`, `4B`, Math & Code) and six ordered open-data `OLMo 3` checkpoints (`stage1-step300000` → `main`), newer pretraining genuinely absorbs **`+11.1` to `+30.3 pp`** of legacy RLVR fork shifts above an entropy-matched sharpening null (including four zero-sharpening proofs where $T^* = 1.00$ and null $= 0.0\%$). On `OLMo 3`, Stage-2 Dolmino midtraining halves Math entropy (`0.896 → 0.401`) and saturates pure post-midtraining RLVR excess absorption (`+20.4 → -5.9 pp`), whereas Code sustains `+17.2` to `+28.0 pp` through Stage 3. Across all three lineages, **irreducible/orthogonal forks carry `4.0–5.6×` larger $|\Delta_{\mathrm{RL}}|$** and higher entropy than absorbed forks.
2. **Formal Theory (Theorem 1 & Proposition 1):** **Theorem 1** proves strict excess-KL distortion $\frac{1}{2}\mathrm{Var}_{p(\tilde{\lambda})}(\Delta_{\mathrm{abs}}) > 0$, exact geodesic entropy contraction, and exact initialization gradient localization (connected to empirical gradient Roy–Vetterli effective-rank collapse from `7.35` for endpoint KD to `4.42–5.05`, with `75.9%` of $\Delta_{\mathrm{AF}}$ norm on top-20% forks). **Proposition 1** scopes when compilation beats Standalone RELEX (`25% scratch GRPO + CPU RELEX`) via the cold-start-hard threshold $\gamma_{\mathrm{CSH}}^* \approx 10\%$.
3. **Zero-Verifier Offline Rank-1 Fork Compilation (`2–8 MB` across `0.6B–4B`, `28–135 s` adapter fit / `3.8 min` E2E on `1.5B → 1.7B`, 1× A100):** Compiling $\Delta_{\mathrm{AF}}$ over 256 static unlabeled student prefixes matches or beats 25%-budget Online Direct-OPD on the primary metric in every setting where it was run (`0.6B`, `1.7B`, Code), preserves non-math accuracy (`MMLU-500` `63.2–63.6%`, `ARC-C` `77.8–78.8%` vs. `63.2% / 78.0%` Base), and beats Standalone RELEX wherever $\gamma_{\mathrm{CSH}} \ge 10\%$, while preserving `Pass@64` support on `Base → Base` migration (`87.5%` on `4B` AMC23 where all-token compilation drops `-5.0 pp`).

---

## Key Figures

### Figure 1 — `OLMo 3` 6-Checkpoint Pure-RL Saturation Curve & `4.0–5.6×` Irreducible Fork Anatomy
![Figure 1](figures/fig1_absorption_saturation_and_anatomy.png)

### Figure 2 — Proposition 1 Empirical Phase Plane ($\gamma_{\mathrm{CSH}}$ vs. Offline Rank-1 minus Standalone RELEX)
![Figure 2](figures/fig2_relex_phase_boundary.png)

### Figure 3 — Large-$k$ `Pass@64` Support Preservation (`1.7B`, `0.6B`, `4B`, Code) & Trajectory Diversity
![Figure 3](figures/fig3_pass64_and_diversity.png)

### Figure 4 — Gradient SVD Effective Rank Collapse, Wall-Clock Pareto & Zero Non-Math Forgetting
![Figure 4](figures/fig4_svd_efficiency_forgetting.png)

### Figure 5 — Causal Code `Instruct → Instruct` Format Control (U2) & Multi-Seed Stability (U3)
![Figure 5](figures/fig5_code_instruct_ablation_and_multiseed.png)

---

## Headline Results Across Scales & Domains

| Regime ($M_1^{\mathrm{RL}} \to M_2^{\mathrm{base}}$) | $\gamma_{\mathrm{CSH}}$ | Base | Standalone RELEX (`25% GRPO + CPU`) | Online Direct-OPD (25%) | **Offline Rank-1 (Zero Verifiers)** | Fit Time | Key `Pass@64` Support Check |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`1.5B → 1.7B` Math** (`MATH-500`) | `8.3%` | `51.2%` | **`62.3%`** | `59.5%` | `58.5%` (`Fork α=1.5`) / `59.4%` (`AllTok`) | `102.0–105.1 s` | AMC23: Fork `77.5%` (= Base) vs. Online Res-OPD `67.5%` (`-10 pp`) |
| **`7B → 0.6B` Math** (`MATH-500` / `GSM8K`) | `14.2%` | `30.9% / 30.3%` | `39.9% / 49.5%` | `35.3% / 39.0%` | **`43.3% / 60.8%`** (`Fork 2R Mov`) | `105.8 s` | AMC23: Offline R1 `70.0–72.5%` vs. RELEX `65.0%` / Online `57.5%` |
| **`14B → 4B` Math** (`MATH-500` / `Hard L4–5` / `AIME 25/26 Pass@8`) | `10.8%` (`18.8%` Hard) | `49.2% / 28.8% / 8.3%` | `53.3% / 27.1% / 6.7%` | — | **`56.6% / 31.7%`** (`Fork 2R`) / **`11.7%`** AIME (`Fork α=1.0`) | `45.3–59.1 s` | AMC23: Fork `87.5%` (= Base) vs. AllTok `82.5%` (`-5.0 pp`) |
| **`AceCoder-7B → 1.7B` Code** (`HE+` / `MBPP+`) | `30.0%` | `11.7% / 41.9%` | `13.3% / 46.0%` | `12.1% / 38.9%` | **`14.0%`** HE+ (`AllTok`) / **`45.5%`** MBPP+ (`Fork 2R`) | `36.8 s` | HE+: Offline AllTok `78.7%` vs. Online `75.0%` (`-1.2 pp` < Base) |

---

## Repository Structure & Reproduction

- **[`paper/`](paper/)** — ICML 2027 LaTeX submission (`main.tex`, `references.bib`, unmodified `icml2027.sty`/`.bst`, figures, and page previews in `paper/preview/`).
- **[`PAPER.md`](PAPER.md)** — Extended markdown write-up with Theorem 1 & Proposition 1, full proofs (Appendices A–B), and all verified tables.
- **[`LITERATURE_REVIEW.md`](LITERATURE_REVIEW.md)** — Synthesis of 44 foundational and late-2026 frontier papers.
- **[`results/evals/`](results/evals/)** — All raw evaluation, Step-0, SVD, forgetting, diversity, `Pass@64`, and `OLMo 3` JSON artifacts.
- **[`Fluxx08/res-opd-artifacts`](https://huggingface.co/datasets/Fluxx08/res-opd-artifacts)** — Public HuggingFace dataset hosting all compiled Rank-1 adapters (`adapters/r1_*_s42.pt`) and raw JSON logs.

### Regenerate Figures & Verify Every Paper Number
```bash
# Regenerate all 5 vector PDF (Type-1 fonts, ICML print width) + 300-DPI PNG figures from results/
uv run scripts/generate_paper_figures.py

# Print every paper table row and key prose value, computed directly from the result JSONs
python3 scripts/paper_tables.py

# Build the anonymous ICML 2027 submission PDF
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main && cd ..

# Verify PAPER.md, paper/main.tex (every table cell) and paper/main.pdf against the JSONs:
# exact half-up rounding at the displayed precision, plus guardrail and double-blind leak checks
python3 scripts/verify_paper_numbers.py
```

### Key Experiment Scripts (1× A100 80GB via `hf jobs uv run`)
```bash
# OLMo 3 6-checkpoint causal trajectory + 3-lineage fork token anatomy
hf jobs uv run --flavor a100-large --secrets HF_TOKEN scripts/capstone_probe_b_olmo3_trajectory_and_anatomy.py

# Phase 3 (7B -> 0.6B), Phase 5A (14B -> 4B + AIME 25/26), Phase 6 (AceCoder-7B -> 1.7B Code)
hf jobs uv run --flavor a100-large --secrets HF_TOKEN scripts/job3b_06b_offline_suite.py
hf jobs uv run --flavor a100-large --secrets HF_TOKEN scripts/job5a1_4b_offline_suite.py
hf jobs uv run --flavor a100-large --secrets HF_TOKEN scripts/job6b_code_offline_suite.py
```
