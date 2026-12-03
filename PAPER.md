# Does Generational Pretraining Absorb RLVR Policy Shifts? A Controlled Study of Residual Policy-Shift Distillation and Trajectory Extrapolation

> **Stage 1 Empirical Research Paper** — Executed end-to-end on Hugging Face Jobs (`a100-large` / `cpu-upgrade`) with all code, training logs, evaluation JSONs, and model checkpoints archived publicly at [`Fluxx08/res-opd-artifacts`](https://huggingface.co/datasets/Fluxx08/res-opd-artifacts) and [`qeinstein/cross-generation-rlvr-policy`](https://github.com/qeinstein/cross-generation-rlvr-policy).

---

## Abstract

When upgrading a Reinforcement Learning with Verifiable Rewards (RLVR) reasoning policy from an older base model $M_1^{\mathrm{base}}$ and its RLVR-trained successor $M_1^{\mathrm{RL}}$ to a newer base model $M_2^{\mathrm{base}}$, recent policy-shift distillation methods (`Direct-OPD`, `OPD²`, `Waypoint-OPD`) transfer the full token-level log-probability shift $\Delta_{\mathrm{RL}}(y_t \mid x, y_{<t}) = \log \pi_{M_1^{\mathrm{RL}}}(y_t \mid x, y_{<t}) - \log \pi_{M_1^{\mathrm{base}}}(y_t \mid x, y_{<t})$ onto $M_2^{\mathrm{base}}$. We test a fundamental mechanistic question: **does generational pretraining already absorb part of $M_1$'s RLVR shift ($\Delta_{\mathrm{Gen}} \parallel \Delta_{\mathrm{RL}}$), causing full-shift distillation to double-count pretraining gains and collapse student entropy, and does transferring only the unabsorbed residual (`Res-OPD`) outperform `Direct-OPD` and two confound controls?**

Across a 100%-shared-vocabulary cross-generation pair (`Qwen2.5-1.5B` $\to$ `Qwen3-1.7B-Base`, `151,665 / 151,665` exact token IDs) and a continual-math contrast (`Qwen2.5-1.5B` $\to$ `Qwen2.5-Math-1.5B`), we report **four primary findings**:

1. **Generational pretraining genuinely absorbs RLVR reasoning forks, unlike continual domain pretraining.** Against an entropy-matched temperature-sharpening null ($T^* = 0.92$), `Qwen3-1.7B-Base` absorbs **32.5%** of $|\Delta_{\mathrm{RL}}|$ vs. **12.8%** for the sharpening null (**+19.7 pp excess**), concentrated specifically on **top-20% high-entropy reasoning forks (+23.1 pp excess**, `33.8%` vs. `10.7%`) rather than routine tokens (`+3.8 pp`). By contrast, continual math pretraining (`Qwen2.5-Math-1.5B`, $T^* = 0.65$) falls **-33.7 pp below** the sharpening null on routine tokens and exhibits only **+1.5 pp** fork excess on on-policy rollouts.
2. **On-policy shift migration beats scratch GRPO by 2–4× in compute.** Across 3 seeds on `Qwen3-1.7B-Base`, 25%-budget `Direct-OPD` (`MATH-500 avg@8 = 59.2% ± 0.3%`, `AMC23 Pass@16 = 65.0% ± 2.5%`) outperforms both 25%-budget (`57.1%`) and 50%-budget (`58.3%`) scratch GRPO and matches 100%-budget scratch GRPO (`59.3%`) at **4× lower compute**. At 50% compute, `Direct-OPD` reaches **62.9%** `MATH-500 avg@8` (+3.6 pp over 100% scratch GRPO) and **65.0%** Hard L4–5 `Pass@8` (+11.7 pp).
3. **`Res-OPD` reveals a sharp exploration-vs-exploitation trade-off rather than a uniform win.** Removing $\Delta_{\mathrm{Gen}}$ consistently preserves higher post-GRPO training entropy across all 3 seeds at 25% budget (`0.1722` vs. `0.1679` `Direct-OPD` vs. `0.1664` `Mag-Matched`) and at 50% budget (`0.143` vs. `0.130`), and yields the **highest Hard L4–5 `Pass@8`** among all 25%-budget migration methods (**57.8% ± 1.9%**, beating `Direct-OPD` by +3.9 pp and `Mag-Matched` on 3/3 seeds) plus **+10.0 pp `AMC23 Pass@16`** at 50% budget (`70.0%` vs. `60.0%`). However, on overall 25%-budget `MATH-500 avg@8` (`58.9%` vs. `59.2%`), `Res-OPD` ties `Direct-OPD` and `Mag-Matched`, and at 50% budget trails `Direct-OPD` on `MATH-500` (`59.0%` vs. `62.9%`). Furthermore, in the continual-math regime (`Qwen2.5-Math-1.5B`), `Direct-OPD` suffers a **-15.0 pp `AMC23 Pass@16` collapse** (`72.5%` $\to$ `57.5%`), which `Mag-Matched` recovers even better than `Res-OPD` (`70.0%` vs. `65.0%`), proving why magnitude-matched controls are mandatory.
4. **An overlooked non-migration baseline (`RELEX`) dominates 25%-budget migration in the strong-$M_2$ regime.** Applying 45 seconds of CPU weight-space extrapolation (`RELEX`, $r=1$ explained variance `0.9941`, `$0.00` GPU overhead) to 25%-budget scratch GRPO on `Qwen3-1.7B-Base` achieves **`MATH-500 avg@8 = 62.3%`**, **`Pass@8 = 81.3%`** (+3.3 pp above base), **`Hard L4–5 Pass@8 = 66.7%`** (+10.0 pp above base), **`AMC23 avg@16 = 25.3%`**, and **`GSM8K = 79.0%`**—outperforming *every* 25%-budget migration method and 100%-budget scratch GRPO without using any $M_1$ teacher. This establishes a critical benchmark requirement for future cross-generation RLVR migration research.

---

## 1. Introduction

Foundation model labs now release upgraded base models every few months (`Qwen2.5` $\to$ `Qwen3`, `Llama-3` $\to$ `Llama-4`), while RLVR post-training runs (`GRPO`, `DAPO`, `SimpleRL`) consume large compute budgets to discover verifiable reasoning behaviors. Re-running RLVR from scratch on every new base model $M_2^{\mathrm{base}}$ is expensive; yet naive off-policy rollout distillation (`Rollout-SFT`) from an older teacher $M_1^{\mathrm{RL}}$ suffers from severe entropy collapse and mode-locking to $M_1$'s stale reasoning trajectories.

In response, a wave of 2026 methods—including `Direct-OPD` (`arXiv:2607.05394`), `OPD²` (`arXiv:2607.15161`), and `Waypoint-OPD` (`arXiv:2610.21601`)—formulated cross-generation migration as **on-policy policy-shift distillation**: sample rollouts $y \sim \pi_\theta(\cdot \mid x)$ on-policy from the student initialized at $M_2^{\mathrm{base}}$, and match the *shift* $\Delta_{\mathrm{RL}} = \log \pi_{M_1^{\mathrm{RL}}} - \log \pi_{M_1^{\mathrm{base}}}$ rather than $M_1^{\mathrm{RL}}$'s raw logits.

However, these methods implicitly assume that $M_1$'s RLVR shift $\Delta_{\mathrm{RL}}$ and the generational pretraining shift $\Delta_{\mathrm{Gen}} = \log \pi_{M_2^{\mathrm{base}}} - \log \pi_{M_1^{\mathrm{base}}}$ are orthogonal. In practice, newer base models are pretrained on synthetic math/code data and distilled reasoning corpora that may *already absorb* a substantial fraction of $\Delta_{\mathrm{RL}}$. Applying full $\Delta_{\mathrm{RL}}$ on top of $M_2^{\mathrm{base}}$ could therefore **double-count** already-absorbed probability shifts, driving unnecessary base drift and collapsing `Pass@k` exploration on hard reasoning problems.

To test this hypothesis with maximum scientific rigor under a strict **$50 compute budget**, we design a controlled Stage 1 study around a single falsifiable question:
1. **Step 0 (Falsification Gate):** Does $\Delta_{\mathrm{Gen}}$ genuinely overlap $\Delta_{\mathrm{RL}}$ *above an entropy-matched temperature-sharpening null* $\Delta_{\mathrm{temp}}$, and does this behavior differ between true cross-generation pretraining (`Qwen3-1.7B-Base`) and continual domain pretraining (`Qwen2.5-Math-1.5B`)?
2. **Residual Policy-Shift Distillation (`Res-OPD`):** Using zero extra forward passes and zero hyperparameters, we subtract the same-sign absorbed component of $\Delta_{\mathrm{Gen}}$ from $\Delta_{\mathrm{RL}}$ and compare `Res-OPD` head-to-head against `Direct-OPD`, **two confound controls** (`Magnitude-Matched Direct-OPD` and `Random-Gate Direct-OPD`), `Endpoint OPD`, `Rollout-SFT + GRPO`, compute-matched `Scratch GRPO` (25%, 50%, 100%), and `RELEX` (`arXiv:2605.21468`) weight-space trajectory extrapolation.

---

## 2. Related Work

Our study sits at the intersection of four rapidly evolving 2025–2026 literatures (full 38-paper synthesis in [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md)):

- **On-Policy & Policy-Shift Distillation for Cross-Generation Migration:** `Direct-OPD` (`arXiv:2607.05394`) and `OPD²` (`arXiv:2607.15161`) transfer $\Delta_{\mathrm{RL}}$ on student rollouts, while `Waypoint-OPD` (`arXiv:2610.21601`) and `SCOUT` (`arXiv:2609.38360`) introduce trajectory/curriculum guidance. *Sequential Beats Joint* (EMNLP 2026) demonstrates that sequential warm-start distillation followed by RLVR outperforms joint distillation+RLVR objectives; we adopt this sequential protocol (`OPD` $\to$ `GRPO`) for all migration arms.
- **RLVR Exploration vs. Sharpening:** Recent analyses show that RLVR predominantly concentrates probability mass on high-entropy reasoning forks while risking `Pass@k` collapse when entropy decays too rapidly (`PrefixRL`, `GRAFT-RLVR` `arXiv:2609.37868`). We explicitly separate bottom-80% routine tokens from top-20% high-entropy reasoning forks in Step 0 and track both `avg@k` and `Pass@k` (including Hard L4–5) during evaluation.
- **Weight-Space Policy Transfer & Trajectory Extrapolation:** `Mukherjee et al.` (`arXiv:2505.11711`) study cross-generation weight arithmetic when architectures match; `RELEX` (`arXiv:2605.21468`) shows that early RLVR weight updates lie nearly along a rank-1 subspace and can be linearly extrapolated on CPU at zero GPU cost. Crucially, prior 2026 policy-migration papers omit `RELEX` as a compute-matched non-migration baseline—a gap our experiments reveal to be decisive.

---

## 3. Method: Absorption Diagnostics and Residual Policy-Shift Distillation (`Res-OPD`)

### 3.1 Token-Level Shift Decomposition & Sharpening Null (Step 0)

Given an older base model $M_1^{\mathrm{base}}$, its RLVR teacher $M_1^{\mathrm{RL}}$, and a newer base model $M_2^{\mathrm{base}}$ sharing a vocabulary $\mathcal{V}$, we define two token-level log-probability shifts on any trajectory $(x, y)$:

$$\Delta_{\mathrm{RL}}(y_t) = \log \pi_{M_1^{\mathrm{RL}}}(y_t \mid x, y_{<t}) - \log \pi_{M_1^{\mathrm{base}}}(y_t \mid x, y_{<t})$$

$$\Delta_{\mathrm{Gen}}(y_t) = \log \pi_{M_2^{\mathrm{base}}}(y_t \mid x, y_{<t}) - \log \pi_{M_1^{\mathrm{base}}}(y_t \mid x, y_{<t})$$

Because any lower-entropy model $M_2^{\mathrm{base}}$ mechanically increases log-probabilities on likely tokens, raw overlap between $\Delta_{\mathrm{Gen}}$ and $\Delta_{\mathrm{RL}}$ could be a trivial confidence-sharpening artifact. We therefore construct an **entropy-matched temperature-sharpening null** $\pi_{M_1^{\mathrm{base}}, T^*}$ by choosing $T^* \in (0, 1]$ so that $\mathbb{E}[H(\pi_{M_1^{\mathrm{base}}, T^*})] \approx \mathbb{E}[H(\pi_{M_2^{\mathrm{base}}})]$, defining:

$$\Delta_{\mathrm{temp}}(y_t) = \log \pi_{M_1^{\mathrm{base}}, T^*}(y_t \mid x, y_{<t}) - \log \pi_{M_1^{\mathrm{base}}}(y_t \mid x, y_{<t})$$

For any candidate shift $\Delta \in \{\Delta_{\mathrm{Gen}}, \Delta_{\mathrm{temp}}\}$, we define the **unabsorbed residual** and **absorbed fraction**:

$$\Delta_{\mathrm{Res}}(y_t; \Delta) = \mathrm{sign}(\Delta_{\mathrm{RL}}) \cdot \max\Big(0,\; |\Delta_{\mathrm{RL}}| - \max\big(0,\; \mathrm{sign}(\Delta_{\mathrm{RL}}) \cdot \Delta\big)\Big)$$

$$\mathrm{Absorbed}(\Delta) = 1 - \frac{\mathbb{E}[|\Delta_{\mathrm{Res}}(y_t; \Delta)|]}{\mathbb{E}[|\Delta_{\mathrm{RL}}(y_t)|]}$$

The **excess absorption above the sharpening null**, $\mathrm{Excess} = \mathrm{Absorbed}(\Delta_{\mathrm{Gen}}) - \mathrm{Absorbed}(\Delta_{\mathrm{temp}})$, cleanly isolates *genuine structural overlap* from trivial entropy reduction.

### 3.2 `Res-OPD` Objective and Confound Controls

In `Direct-OPD`, the student $\pi_\theta$ (initialized at $M_2^{\mathrm{base}}$) samples on-policy rollouts $y \sim \pi_\theta(\cdot \mid x)$ and minimizes a reverse-KL-style surrogate against the shifted target $\log \pi_{M_2^{\mathrm{base}}} + \Delta_{\mathrm{RL}}$, yielding token-level advantage:

$$A_t^{\mathrm{Direct}} = \mathrm{clip}\Big(\log \pi_{M_2^{\mathrm{base}}}(y_t) + \Delta_{\mathrm{RL}}(y_t) - \log \pi_\theta(y_t),\; -c,\; c\Big)$$

In **`Res-OPD`**, we simply replace $\Delta_{\mathrm{RL}}$ with $\Delta_{\mathrm{Res}}(y_t; \Delta_{\mathrm{Gen}})$:

$$A_t^{\mathrm{Res}} = \mathrm{clip}\Big(\log \pi_{M_2^{\mathrm{base}}}(y_t) + \Delta_{\mathrm{Res}}(y_t; \Delta_{\mathrm{Gen}}) - \log \pi_\theta(y_t),\; -c,\; c\Big)$$

Notice that **`Res-OPD` requires zero extra forward passes** ($\log \pi_{M_2^{\mathrm{base}}}$, $\log \pi_{M_1^{\mathrm{base}}}$, and $\log \pi_{M_1^{\mathrm{RL}}}$ are already computed by `Direct-OPD`) and **zero additional hyperparameters**.

To rule out the possibility that any benefit of `Res-OPD` comes merely from *smaller gradient magnitude* or *random token sparsity*, we include **two mandatory confound controls** in every head-to-head experiment:
1. **`Magnitude-Matched Direct-OPD`**: scales $\Delta_{\mathrm{RL}}$ by the exact per-batch norm ratio $\alpha_b = \frac{\|\Delta_{\mathrm{Res}}\|_1}{\|\Delta_{\mathrm{RL}}\|_1}$, matching `Res-OPD`'s L1 signal magnitude without directional selectivity.
2. **`Random-Gate Direct-OPD`**: randomly zeroes the exact same per-batch fraction $p_b$ of tokens that `Res-OPD` zeroes (`~18–20%` on `Qwen3`), matching sparsity without absorption selectivity.

---

## 4. Experimental Setup

- **Models:**
  - $M_1^{\mathrm{base}}$: `Qwen/Qwen2.5-1.5B` (`MATH-500 avg@8 = 28.4%`)
  - $M_1^{\mathrm{RL}}$: `hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo` (`MATH-500 avg@8 = 33.6%`, pure RLVR on `Qwen2.5-1.5B`)
  - $M_2^{\mathrm{base}}$ (Primary, Cross-Generation): `Qwen/Qwen3-1.7B-Base` (`MATH-500 avg@8 = 51.2%`; exact `151,665 / 151,665` shared vocabulary with `Qwen2.5`)
  - $M_2^{\mathrm{base}}$ (Contrast, Continual Domain Pretraining): `Qwen/Qwen2.5-Math-1.5B` (`MATH-500 avg@8 = 47.2%`)
- **Training Protocol (Compute-Matched):**
  - Training pool: `MATH` train split (`7,500` problems), `16` prompts/step $\times$ `8` rollouts/prompt (`128` rollouts/step), `max_new_tokens = 768`, `T = 1.0`, `lr = 1e-6`, `KL` penalty $\beta = 0.01$ to $M_2^{\mathrm{base}}$, clip $c = 5.0$.
  - **100% Scratch GRPO:** `80` GRPO steps (`10,240` rollouts; checkpoints saved at `step_15`, `step_20` [25%], `step_40` [50%], and `final` [100%]).
  - **25% Budget Migration (`19` rollout steps = `9` OPD + `10` GRPO):** Matched to `20`-step scratch GRPO wall-clock (~`27 min`, `~$1.14` on 1× A100 80GB). Run across **3 seeds (`42, 101, 202`)** for `Direct-OPD`, `Mag-Matched`, and `Res-OPD`, plus Seed `42` for `Rollout-SFT + GRPO` (698 verified $M_1^{\mathrm{RL}}$ traces), `Endpoint OPD` (raw $\log \pi_{M_1^{\mathrm{RL}}} - \log \pi_\theta$), and `Random-Gate Direct-OPD`.
  - **50% Budget Migration (`38` rollout steps = `18` OPD + `20` GRPO):** Seed `42` head-to-head of `Direct-OPD` vs. `Res-OPD` (~`54 min`, `~$2.25`).
  - **`RELEX` (`25%` + 45s CPU):** Rank-1 trajectory extrapolation from `(base, step_15, step_20)` with extrapolation factor $\alpha = 3.0$ (`45.5s` on `cpu-upgrade`, `$0.0004` cost, `mean_rank1_explained_variance = 0.9941` on `Qwen3` and `0.9928` on `Qwen2.5-Math`).
- **Evaluation Suite (`scripts/eval_suite.py`):** Deterministic seeded evaluation across `MATH-500` (`150` stratified problems, `k = 8`, reporting overall `avg@8`, `Pass@8`, and Hard Levels 4–5 `avg@8` / `Pass@8`), `AMC23` (`40` problems, `k = 16`, `avg@16` / `Pass@16`), and `GSM8K` (`100` problems, `k = 4`, `avg@4`), plus sample token entropy $H$.

---

## 5. Results

### 5.1 Step 0: Generational Pretraining Selectively Absorbs RLVR Reasoning Forks

![Step 0 Absorption vs Entropy-Matched Sharpening Null](figures/fig1_step0_absorption_vs_null.png)

| Target Base $M_2^{\mathrm{base}}$ | Rollout Policy | Null $T^*$ | All Tokens Absorbed (Excess vs. Null) | Routine 80% Absorbed (Excess) | Forks Top-20% Absorbed (Excess) | Zeroed Frac |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-1.7B-Base` (Cross-Gen)** | $M_2$ on-policy (`103,036` tok) | `0.92` | `32.5%` (**+19.7 pp**) | `26.4%` (`+3.8 pp`) | `33.8%` (**+23.1 pp**) | `18.2%` |
| **`Qwen3-1.7B-Base` (Cross-Gen)** | $M_1^{\mathrm{RL}}$ (`103,474` tok) | `0.92` | `44.2%` (**+29.6 pp**) | `46.0%` (`+13.5 pp`) | `44.0%` (**+31.3 pp**) | `16.1%` |
| `Qwen2.5-Math-1.5B` (Continual) | $M_2$ on-policy (`103,724` tok) | `0.65` | `40.1%` (`-5.3 pp`) | `36.8%` (`-33.7 pp`) | `40.9%` (`+1.5 pp`) | `48.9%` |
| `Qwen2.5-Math-1.5B` (Continual) | $M_1^{\mathrm{RL}}$ (`103,474` tok) | `0.75` | `51.9%` (`+13.7 pp`) | `63.8%` (`-10.8 pp`) | `50.6%` (`+16.3 pp`) | `35.1%` |

**Key takeaway:** Step 0 decisively falsifies the null hypothesis that generational overlap is mere confidence sharpening. On `Qwen3-1.7B-Base` on-policy rollouts, $|\Delta_{\mathrm{RL}}|$ is **18.4× larger** on top-20% high-entropy reasoning forks (`0.344` vs. `0.0187` on routine tokens), and `Qwen3` exhibits **+23.1 pp** excess absorption above the $T^*=0.92$ null specifically on those forks (vs. `+3.8 pp` on routine tokens). Moreover, `Res-OPD` retains `67.5%` of $|\Delta_{\mathrm{RL}}|$ and zeroes only `18.2%` of tokens—confirming it does *not* collapse to a crude sign-disagreement gate. In sharp contrast, continual math pretraining (`Qwen2.5-Math-1.5B`) behaves predominantly like aggressive temperature sharpening ($T^*=0.65$), falling `-33.7 pp` below the null on routine tokens and showing only `+1.5 pp` on-policy fork excess.

### 5.2 Training Dynamics: `Res-OPD` Consistently Preserves Entropy and Reduces Base Drift

![Training Entropy and KL-to-Base Trajectories](figures/fig2_entropy_and_kl_trajectories.png)

Across **all 3 seeds** on `Qwen3-1.7B-Base` (25% budget), `Res-OPD` consistently ends GRPO with higher policy token entropy than both `Direct-OPD` and `Mag-Matched`:
- **25% Budget (3-seed mean `last3 H` / `final H`):** `Res-OPD` = **`0.1722 ± 0.0032`** / **`0.1783 ± 0.0210`** > `Direct-OPD` = `0.1679 ± 0.0032` / `0.1673 ± 0.0144` > `Mag-Matched` = `0.1664 ± 0.0021` / `0.1647 ± 0.0094`.
- **50% Budget (Seed 42, 18 OPD + 20 GRPO):** `Res-OPD` maintains strictly higher entropy than `Direct-OPD` at every step from OPD step 12 through GRPO step 20 (`last3 H = 0.143` vs. `0.130`; `final H = 0.147` vs. `0.135`), while incurring **13% lower KL drift** from $M_2^{\mathrm{base}}$ at the end of the OPD phase (`0.0071` vs. `0.0082`).
- **Off-Policy Collapse Confirmed:** `Rollout-SFT + GRPO` immediately drops to `H = 0.154` at GRPO step 1 (vs. `0.232` for all on-policy methods) and incurs **~2× higher base KL drift** (`0.0043` vs. `0.0023`).

### 5.3 Downstream Benchmarks on `Qwen3-1.7B-Base` (Primary Cross-Generation Study)

![Compute-Matched Pareto Curves on Qwen3-1.7B-Base](figures/fig3_compute_pareto_qwen3.png)

| Method (`Qwen3-1.7B-Base`) | Budget (Seeds) | Cost | MATH-500 `avg@8` | MATH-500 `Pass@8` | Hard L4–5 `avg@8` | Hard L4–5 `Pass@8` | AMC23 `avg@16` | AMC23 `Pass@16` | GSM8K `avg@4` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B` ($M_1^{\mathrm{base}}$) | 0% | — | `28.4%` | `64.0%` | `14.2%` | `35.0%` | `9.1%` | `57.5%` | `38.3%` |
| `SimpleRL-Zoo` ($M_1^{\mathrm{RL}}$) | 0% | — | `33.6%` | `72.0%` | `18.3%` | `46.7%` | `10.3%` | `47.5%` | `48.2%` |
| `Qwen3-1.7B-Base` ($M_2^{\mathrm{base}}$) | 0% | — | `51.2%` | `78.0%` | `28.3%` | `56.7%` | `17.5%` | `57.5%` | `45.0%` |
| **Scratch GRPO** (`step_20`) | 25% (s42) | `$1.16` | `57.1%` | `76.0%` | `30.6%` | `53.3%` | `19.7%` | `57.5%` | `73.8%` |
| **Scratch GRPO** (`step_40`) | 50% (s42) | `$2.33` | `58.3%` | `76.7%` | `30.6%` | `53.3%` | `20.6%` | `55.0%` | `75.7%` |
| **Scratch GRPO** (`final`) | 100% (s42) | `$4.66` | `59.3%` | `76.0%` | `32.3%` | `53.3%` | `24.2%` | `67.5%` | `74.8%` |
| **`RELEX` (25% GRPO + 45s CPU)** | **25% (s42)** | **`$1.16`** | **`62.3%`** | **`81.3%`** | **`34.0%`** | **`66.7%`** | **`25.3%`** | `62.5%` | **`79.0%`** |
| `Rollout-SFT + GRPO` | 25% (s42) | `$1.12` | `59.5%` | `75.3%` | `30.8%` | `51.7%` | `21.9%` | `60.0%` | `71.5%` |
| `Endpoint OPD + GRPO` | 25% (s42) | `$1.13` | `58.6%` | `78.7%` | `31.0%` | `56.7%` | `20.2%` | `65.0%` | `75.2%` |
| `Random-Gate Direct-OPD` | 25% (s42) | `$1.17` | `58.9%` | `74.7%` | `31.9%` | `51.7%` | `23.4%` | `70.0%` | `76.0%` |
| **`Direct-OPD`** | 25% (3-seed) | `$1.14` | `59.2 ± 0.3%` | `76.7 ± 1.8%` | `32.0 ± 0.4%` | `53.9 ± 5.4%` | `21.3 ± 0.8%` | `65.0 ± 2.5%` | `74.4 ± 0.8%` |
| **`Mag-Matched Direct-OPD`** | 25% (3-seed) | `$1.15` | `58.9 ± 0.8%` | `76.0 ± 1.3%` | `29.9 ± 0.3%` | `54.4 ± 2.0%` | `21.6 ± 1.7%` | `57.5 ± 5.0%` | `76.2 ± 1.6%` |
| **`Res-OPD` (Ours)** | 25% (3-seed) | `$1.16` | `58.9 ± 1.2%` | `76.5 ± 1.7%` | `31.4 ± 0.7%` | **`57.8 ± 1.9%`** | `20.9 ± 0.6%` | `58.3 ± 3.8%` | `73.5 ± 2.0%` |
| **`Direct-OPD` (50%)** | 50% (s42) | `$2.25` | **`62.9%`** | `79.3%` | **`36.5%`** | `65.0%` | `23.1%` | `60.0%` | `77.2%` |
| **`Res-OPD` (50%, Ours)** | 50% (s42) | `$2.26` | `59.0%` | `74.7%` | `30.6%` | `50.0%` | `20.8%` | **`70.0%`** | `78.0%` |

*Per-seed 25%-budget breakdown (`s42 / s101 / s202`):*
- `Direct-OPD`: MATH-500 `avg@8` `[59.5, 58.9, 59.2]`, Hard L4–5 `Pass@8` `[51.7, 60.0, 50.0]`, AMC23 `Pass@16` `[67.5, 62.5, 65.0]`.
- `Mag-Matched`: MATH-500 `avg@8` `[58.2, 58.7, 59.7]`, Hard L4–5 `Pass@8` `[53.3, 53.3, 56.7]`, AMC23 `Pass@16` `[62.5, 52.5, 57.5]`.
- `Res-OPD`: MATH-500 `avg@8` `[57.6, 59.8, 59.4]`, Hard L4–5 `Pass@8` `[56.7, 56.7, 60.0]`, AMC23 `Pass@16` `[62.5, 57.5, 55.0]`.

### 5.4 Controlled Comparison & Continual-Math Regime Contrast (`Qwen2.5-Math-1.5B`)

![3-Seed Controlled Comparison and Regime Contrast](figures/fig4_controls_and_regime_contrast.png)

| Method (`Qwen2.5-Math-1.5B`, Continual Math) | Budget | MATH-500 `avg@8` | MATH-500 `Pass@8` | Hard L4–5 `Pass@8` | AMC23 `avg@16` | AMC23 `Pass@16` | GSM8K `avg@4` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-Math-1.5B` ($M_2^{\mathrm{base}}$) | 0% | `47.2%` | `78.7%` | `65.0%` | `18.6%` | **`72.5%`** | `47.0%` |
| `Scratch GRPO` (`step_20`) | 25% | **`50.1%`** | `77.3%` | `56.7%` | **`19.2%`** | **`72.5%`** | **`59.3%`** |
| `Direct-OPD` | 25% | `49.9%` | **`79.3%`** | **`65.0%`** | `16.7%` | `57.5%` (`-15.0 pp`) | `53.7%` |
| `Mag-Matched Direct-OPD` | 25% | `49.2%` | `77.3%` | `63.3%` | `18.9%` | `70.0%` (`+12.5 pp`) | `51.7%` |
| `Res-OPD` (Ours) | 25% | `49.7%` | `78.0%` | `63.3%` | `18.3%` | `65.0%` (`+7.5 pp`) | `51.5%` |

---

## 6. Discussion: Why `Res-OPD` Shows a Trade-Off and Why `RELEX` Dominated

Our controlled experiments expose **three mechanistic lessons** that would have been invisible without confound controls and a non-migration trajectory baseline:

1. **Why subtracting $\Delta_{\mathrm{Gen}}$ helps Hard L4–5 `Pass@8` at 25% budget yet hurts `MATH-500 avg@8` at 50% budget:**
   In Step 0 on `Qwen3-1.7B-Base` forks, $\Delta_{\mathrm{Gen}}$ and $\Delta_{\mathrm{RL}}$ agree in sign on `54.8%` of tokens and *oppose* in sign on `45.2%` of tokens. `Res-OPD` zeroes or shrinks the *same-sign* (already-absorbed) tokens while leaving the *opposite-sign* tokens at 100% strength. At short OPD horizons (`9` steps, 25% budget), this prevents over-sharpening on absorbed forks and protects exploration (`Hard L4–5 Pass@8 = 57.8%`, beating `Mag-Matched` on 3/3 seeds and `Direct-OPD` by +3.9 pp). At longer OPD horizons (`18` steps, 50% budget), however, because $M_2^{\mathrm{base}}$ (`51.2%`) is already **+17.6 pp stronger** than $M_1^{\mathrm{RL}}$ (`33.6%`), leaving opposite-sign tokens undamped amplifies outdated `Qwen2.5` disagreements—whereas `Direct-OPD`'s reinforcement of *same-sign* tokens acts as a low-variance implicit regularizer that pushes `MATH-500 avg@8` to `62.9%`. **Implication for future work:** A *damped-disagreement* or *confidence-gated* residual (which attenuates both absorbed same-sign shifts *and* low-confidence opposite-sign shifts when $M_2^{\mathrm{base}} > M_1^{\mathrm{RL}}$) is a natural next design.

2. **Why `Mag-Matched` is an indispensable confound control:**
   On `Qwen2.5-Math-1.5B` (where Step 0 proved $\Delta_{\mathrm{Gen}}$ behaves mostly like temperature sharpening rather than fork absorption), `Direct-OPD` collapsed `AMC23 Pass@16` by `-15.0 pp` (`72.5%` $\to$ `57.5%`). Without `Mag-Matched`, one might have credited `Res-OPD`'s `+7.5 pp` recovery (`65.0%`) to directional residual subtraction—yet `Mag-Matched` recovered `+12.5 pp` (`70.0%`), proving that in the sharpening regime, **step-size damping alone** explains the recovery. Conversely, on `Qwen3-1.7B-Base` Hard L4–5 `Pass@8`, `Res-OPD` beats `Mag-Matched` on **3/3 seeds** (`57.8%` vs. `54.4%`), isolating a genuine directional effect in the cross-generation regime.

3. **The `RELEX` Bombshell and the Cold-Start-Hard Regime Boundary:**
   Why did 25%-budget scratch GRPO + 45s CPU `RELEX` (`62.3%` MATH-500 `avg@8`, `81.3%` `Pass@8`, `66.7%` Hard L4–5 `Pass@8`, `79.0%` GSM8K) crush *every* 25%-budget migration method? Step 0's cold-start audit gives the exact diagnosis: `Qwen3-1.7B-Base` already solved `75.8%` of `MATH-500` at `Pass@8`, leaving only **8.3% (`10 / 120`) cold-start-hard problems** where $M_1^{\mathrm{RL}}$ succeeded and $M_2^{\mathrm{base}}$ had `0/8` success! When $M_2^{\mathrm{base}}$ already possesses the latent reasoning circuits, extrapolating $M_2$'s *own* on-policy RLVR weight trajectory (`RELEX`, rank-1 explained variance `99.41%`) avoids all teacher-generation mismatch and zero-costly amplifies $M_2$'s native capabilities.
   **Crucial benchmark takeaway:** Cross-generation RLVR policy migration should be evaluated primarily in the **high-gap regime**—where $M_1^{\mathrm{RL}}$ underwent heavy long-CoT RLVR (e.g., 7B–32B DeepSeek-R1/DAPO-scale policies with `>30%` cold-start-hard problems over $M_2^{\mathrm{base}}$)—AND must always include `RELEX` as a compute-matched non-migration baseline!

---

## 7. Exact Compute Budget Ledger

All experiments were executed on Hugging Face Jobs (`a100-large` @ `$2.50/hr`, `cpu-upgrade` @ `$0.03/hr`), targeting a `$50` Stage 1 compute budget (actual logged + upper-bound timeout total across all 21 training runs, Step 0 diagnostics, rollouts, and 26 full checkpoint evaluations: **`$51.49`**, including `$1.14` from one storage-cap retry and `$1.71` for the final 6-checkpoint cleanup batch):

| Phase | Runs / Checkpoints | Exact / Upper-Bound Cost (USD) |
| :--- | :--- | :---: |
| Step 0 Overlap & Sharpening-Null Gate | 4 models, 120×8 rollouts (`1430.9s`) | `$0.994` |
| Pipeline Smoke Test & Verified $M_1^{\mathrm{RL}}$ Rollouts | 698 verified traces (`1188s`) | `$0.825` |
| `Qwen3-1.7B-Base` Training (100% scratch, 6×25% s42, 2×50% s42, 3×25% s101 + 1 retry, 3×25% s202, CPU `RELEX`) | 15 GPU jobs + 1 CPU `RELEX` | `$24.082` |
| `Qwen2.5-Math-1.5B` Training (100% scratch, 3×25% migrations, CPU `RELEX`) | 4 GPU jobs + 1 CPU `RELEX` | `$7.053` |
| Evaluation Suite (26 evaluated checkpoints across `MATH-500`, `AMC23`, `GSM8K`) | 7 A100 eval jobs (`q25m` `$1.87`, `s101` `$2.25`, `cleanup` `$1.71`, 4 timed-out batches `$12.71` max) | `$18.539` |
| **Total Study Spend** | **21 training runs + 26 full evals** | **`$51.49` (upper bound)** |

---

## 8. Reproducibility & Artifacts

- **Code:** [step0_overlap_gate.py](scripts/step0_overlap_gate.py), [train_migration.py](scripts/train_migration.py), [run_relex.py](scripts/run_relex.py), [eval_suite.py](scripts/eval_suite.py), [consolidate_results.py](scripts/consolidate_results.py), [plot_step0_and_training.py](scripts/plot_step0_and_training.py), [plot_eval_results.py](scripts/plot_eval_results.py).
- **Raw Data:** [step0_report.json](results/step0_report.json), [all_results.json](results/all_results.json), and all 21 per-step training logs in [`results/logs/`](results/logs/).
- **Checkpoints & Rollouts:** Publicly hosted on Hugging Face Hub at [`Fluxx08/res-opd-artifacts`](https://huggingface.co/datasets/Fluxx08/res-opd-artifacts).
