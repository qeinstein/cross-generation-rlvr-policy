# Research Proposal: De-Duplicating Generational Pretraining in RLVR Policy Migration

**Working Title:** *Don't Double-Count Pretraining: Residual Policy-Shift Distillation for Upgrading RLVR Models Across Generations*

**Stage 1 Compute Budget:** **$50.00 hard cap** — **20.0 GPU-hours** on Hugging Face Jobs (`1× NVIDIA A100 80GB @ $2.50/hr`; never interactive HF Spaces or ZeroGPU)

**Publication Path:**
1. **Stage 1 ($50 Focused Study, 1.5B–1.7B):** Standalone, 3-seed controlled proof of **Pretraining–RL Double-Counting** and **Residual Policy-Shift Migration (`Res-OPD`)** (ready for arXiv preprint / ICML–NeurIPS–ICLR workshop or short paper).
2. **Stage 2 (4B–8B Scale-Up):** Once Stage 1 confirms positive signal, scale to `Qwen3-4B/8B-Base`, `Llama-3` $\to$ `Llama-3.1-8B`, `AIME 2025/2026`, and `LiveCodeBench` for a full main-track **ICML / NeurIPS / ICLR** submission.

---

## 1. Problem Statement & The Hidden Flaw in 2026 Policy Migration

Reinforcement Learning with Verifiable Rewards (RLVR) has become the standard engine for eliciting mathematical and coding reasoning in open-weight LLMs, but requires tens to hundreds of thousands of expensive rollouts. Meanwhile, stronger open-weight base models drop every 3–6 months (e.g., `Qwen2.5` $\to$ `Qwen2.5-Math` $\to$ `Qwen3`). Whenever a new base model $M_2^{\text{base}}$ releases, teams holding an expensive legacy policy $M_1^{\text{RL}}$ (trained from an older base $M_1^{\text{base}}$) operate in an asymmetric upgrade regime:

$$\text{Acc}(M_2^{\text{base}}) < \text{Acc}(M_1^{\text{RL}}) < \text{Acc}(M_2^{\text{RL, full}})$$

Crucially, **modern generational pretraining explicitly absorbs synthetic STEM and Chain-of-Thought data from the previous generation into $M_2^{\text{base}}$.** Consequently, a substantial portion of what $M_1^{\text{RL}}$ had to learn via expensive RLVR has *already* been baked into $M_2^{\text{base}}$ during pretraining, while harder search and self-verification behaviors remain unlearned.

### Why Existing Migration Methods Break Across Generations
Define the two token-level log-probability shifts relative to the old base model $M_1^{\text{base}}$ on any state $s_t$ and token $v \in \mathcal{V}_{\cap}$:

$$\Delta_{\text{RL}}(v \mid s_t) = \log \pi_{M_1^{\text{RL}}}(v \mid s_t) - \log \pi_{M_1^{\text{base}}}(v \mid s_t), \qquad \Delta_{\text{Gen}}(v \mid s_t) = \log \pi_{M_2^{\text{base}}}(v \mid s_t) - \log \pi_{M_1^{\text{base}}}(v \mid s_t)$$

Every existing post-hoc migration method treats cross-generation transfer as a two-model problem and falls into one of two opposite traps:

1. **Pretraining Erasure (Vanilla / Sequential Endpoint OPD):**
   Standard On-Policy Distillation (`GKD`, *Agarwal et al., ICLR 2024*; *Sequential Beats Joint*, *Li et al., EMNLP 2026*) pushes $\log \pi_{M_2}$ toward $\log \pi_{M_1^{\text{RL}}} = \log \pi_{M_2^{\text{base}}} + (\Delta_{\text{RL}} - \Delta_{\text{Gen}})$. Wherever Generation-2 pretraining improved beyond $M_1^{\text{RL}}$ ($\Delta_{\text{Gen}} > \Delta_{\text{RL}}$), endpoint OPD actively **erases $M_2^{\text{base}}$'s pretraining upgrade** and caps its ceiling.
2. **Pretraining–RL Double-Counting (2026 Weak-to-Strong Policy-Shift Methods):**
   Recent 2026 methods—*Direct-OPD* (*Feng et al., July 2026*, `arXiv:2607.05394`), *W2S-OPD* (*July 2026*), *OPRD* (*Sept 2026*), and *Waypoint-OPD* (*Oct 2026*, `arXiv:2610.21601`)—isolate $\Delta_{\text{RL}}$ and add it blindly onto the student:
   $$\log \hat{\pi}_{M_2}^{\text{Direct}}(v \mid s_t) \propto \log \pi_{M_2^{\text{base}}}(v \mid s_t) + \Delta_{\text{RL}}(v \mid s_t) = \log \pi_{M_1^{\text{base}}}(v \mid s_t) + \Delta_{\text{Gen}}(v \mid s_t) + \Delta_{\text{RL}}(v \mid s_t)$$
   In within-family size scaling (where teacher and student share the same pretraining generation), adding $\Delta_{\text{RL}}$ works well. Across **base-model generations**, however, wherever Generation-2 pretraining *already absorbed* $M_1$'s RLVR shift ($\operatorname{sign}(\Delta_{\text{RL}})\Delta_{\text{Gen}} > 0$), adding $\Delta_{\text{RL}}$ **double-counts the same update**—over-sharpening token probabilities, accelerating policy entropy collapse (*Cui et al., 2025*, `arXiv:2505.22617`; *OPEFO*, `arXiv:2605.11491`), and shrinking multi-sample exploration (`Pass@k`, *Yue et al., NeurIPS 2025*). Meanwhile, off-policy rollout SFT suffers similar entropy compression (*PrefixRL*, *Setlur et al., Jan 2026*), and cross-generation weight/adapter bridges (`GRAFT-Bridge`, `Cross-LoRA`, `GradFix`) break because RLVR updates are 5–30% sparse yet spatially full-rank (*Mukherjee et al., NeurIPS 2025*, `arXiv:2505.11711`; *Structure Over Scale*, `arXiv:2611.27148`) across unaligned hidden dimensions.

---

## 2. The Single Core Research Question

> **Research Question:** *When migrating an RLVR policy from an older base model $M_1^{\text{base}}$ to a newer generation $M_2^{\text{base}}$, does generational pretraining absorb a substantial fraction of $M_1$'s RLVR policy shift ($\Delta_{\text{Gen}} \parallel \Delta_{\text{RL}}$)—causing state-of-the-art policy-shift distillation (`Direct-OPD`) to double-count pretraining gains and prematurely collapse student entropy—and does transferring **only the unabsorbed RLVR residual (`Res-OPD`)** yield higher sample efficiency, preserved `Pass@k` diversity, and a higher post-RLVR reasoning ceiling at zero extra compute?*

---

## 3. Proposed Method: Residual Policy-Shift Migration (`Res-OPD`)

### 3.1 Parameter-Free Residual Shift Formulation
Cross-generation RLVR migration is inherently a **three-reference problem** involving $(M_1^{\text{base}},\, M_1^{\text{RL}},\, M_2^{\text{base}})$. Over the shared vocabulary intersection $v \in \mathcal{V}_{\cap}$, we subtract out the component of $\Delta_{\text{RL}}$ that $M_2^{\text{base}}$ has **already acquired** in the same direction during generational pretraining via exact same-sign soft-thresholding:

$$\Delta_{\text{res}}(v \mid s_t) \;=\; \operatorname{sign}\!\big(\Delta_{\text{RL}}(v \mid s_t)\big)\,\max\!\Big(0,\; \big|\Delta_{\text{RL}}(v \mid s_t)\big| - \max\!\big(0,\; \operatorname{sign}(\Delta_{\text{RL}}(v \mid s_t))\,\Delta_{\text{Gen}}(v \mid s_t)\big)\Big)$$

The student $M_2$ then minimizes on-policy Reverse KL (followed by pure verifiable GRPO polish, following *Sequential Beats Joint*, *Li et al., 2026*) against the normalized residual target policy:

$$\hat{\pi}_{M_2}^{\text{Res}}(v \mid s_t) \;=\; \operatorname{softmax}_{v \in \mathcal{V}_{\cap}}\!\Big(\log \pi_{M_2^{\text{base}}}(v \mid s_t) + \Delta_{\text{res}}(v \mid s_t)\Big)$$

### 3.2 Exact Boundary Properties & Zero Extra Compute
* **No unlearned skill left behind ($\Delta_{\text{Gen}} = 0$):** When $M_2^{\text{base}}$ has not yet acquired an RLVR behavior, $\Delta_{\text{res}} = \Delta_{\text{RL}}$ (recovering full `Direct-OPD`).
* **Zero double-counting & zero erasure ($|\Delta_{\text{Gen}}| \ge |\Delta_{\text{RL}}|$ with matching sign):** When Generation-2 pretraining already matched or exceeded $M_1^{\text{RL}}$'s shift on token $v$, $\Delta_{\text{res}}(v \mid s_t) = 0$, leaving $\pi_{M_2^{\text{base}}}$'s stronger native distribution untouched.
* **Zero extra hyperparameters, zero extra VRAM, zero extra forward passes:** Standard GRPO / OPD pipelines *already* keep $M_2^{\text{base}}$ in memory and compute $\log \pi_{M_2^{\text{base}}}(v \mid s_t)$ as the student's KL reference policy. Computing $\Delta_{\text{Gen}}$ and $\Delta_{\text{res}}$ adds **zero model loads and zero forward passes** compared to `Direct-OPD`.

---

## 4. $50 Controlled Experimental Design

Focusing all 20.0 A100-hours on this single question allows us to run **clean compute-matched baselines plus 3-seed confirmation** on the primary cross-generation comparison.

### 4.1 Model Upgrade Pairs (Single Shared Source $M_1$)

| Upgrade Regime | Old Base ($M_1^{\text{base}}$) | Trained Teacher ($M_1^{\text{RL}}$) | New Base ($M_2^{\text{base}}$) | Expected $\Delta_{\text{Gen}} \parallel \Delta_{\text{RL}}$ Overlap |
| --- | --- | --- | --- | --- |
| **A. Continual Math Upgrade** | `Qwen/Qwen2.5-1.5B` | `Qwen2.5-1.5B` + GRPO | `Qwen/Qwen2.5-Math-1.5B` | High (math-specialized pretraining) |
| **B. Cross-Generation Upgrade** | `Qwen/Qwen2.5-1.5B` | `Qwen2.5-1.5B` + GRPO | `Qwen/Qwen3-1.7B-Base` | Moderate–High (36T STEM-enriched pretraining + QK-Norm) |

*Tokenizer handling (`Qwen2.5` $\to$ `Qwen3`):* Both models share Qwen's core BBPE token IDs while differing in `vocab_size` padding and special control tokens (`<think>`, `</think>`, `eos_token_id`). All token-level KL / shift losses apply **shared-vocabulary intersection masking** ($\mathcal{V}_{\cap}$) with standardized prompt/stop formatting.

### 4.2 Benchmarks & Cold-Start Stratification
* **Training Prompts:** Verifiable math prompts (MATH Levels 1–5 / difficulty-filtered DAPO-Math subset; max response length 1,536–2,048 tokens; full-parameter BF16 + `AdamW8bit` + colocated vLLM on 1× A100 80GB).
* **Evaluation Suite:** **MATH-500** (overall + **Levels 4–5 hard split**), **AMC23** (`avg@16` and `Pass@16`), **GSM8K**, and zero-shot **MBPP+** out-of-domain check.
* **Warm-Startable vs. Cold-Start-Hard Split:** Stratified by $\text{Pass@16}(M_2^{\text{base}}) > 0$ vs. $\text{Pass@16}(M_2^{\text{base}}) \approx 0 \land \text{Pass@16}(M_1^{\text{RL}}) > 0$ (where standard GRPO suffers all-fail zero-advantage groups—cf. *GRAFT-RLVR*, `arXiv:2609.37868`, disambiguated from `GRAFT-Bridge`—and early `RELEX` lacks reward signal).

### 4.3 Compute-Matched Methods (25% & 50% of 100% Scratch Budget)
All teacher forward passes ($M_1^{\text{RL}}$, $M_1^{\text{base}}$, and $M_2^{\text{base}}$) are strictly counted in FLOPs and A100 wall-clock hours:

1. **From-Scratch RLVR (100% Reference):** 150 steps of full-parameter GRPO directly on $M_2^{\text{base}}$ (checkpoints every 15 steps yield the 20%/40%/60%/100% curve).
2. **From-Scratch RLVR + `RELEX` (20% Fast Scratch Baseline):** Rank-1 temporal extrapolation (`arXiv:2605.21468`) from the 30-step checkpoint, cross-checked directly against `RELEX`'s published `Qwen2.5-Math-1.5B` results.
3. **Off-Policy `Rollout-SFT` $\to$ GRPO:** SFT on verified $M_1^{\text{RL}}$ trajectories (reporting both zero-cost *logged-rollout* and *fresh-rollout* accounting) followed by GRPO polish.
4. **`Sequential Endpoint OPD` $\to$ GRPO (*Li et al., EMNLP 2026*):** On-policy Reverse KL toward $\pi_{M_1^{\text{RL}}}$ followed by GRPO polish (*tests Pretraining Erasure*).
5. **`Direct-OPD` $\to$ GRPO (*Feng et al., July 2026*):** On-policy Reverse KL toward $\operatorname{softmax}(\log \pi_{M_2^{\text{base}}} + \Delta_{\text{RL}})$ followed by GRPO polish (*tests Pretraining–RL Double-Counting*).
6. **`Res-OPD` $\to$ GRPO (Proposed):** On-policy Reverse KL toward $\operatorname{softmax}(\log \pi_{M_2^{\text{base}}} + \Delta_{\text{res}})$ followed by GRPO polish (*tests De-Duplicated Residual Transfer*).

### 4.4 Four Targeted Mechanistic Measurements
1. **Direct Overlap & Double-Counting Audit:** Token-level correlation and absorbed-energy fraction $\frac{\sum \min(|\Delta_{\text{RL}}|, \max(0, \operatorname{sign}(\Delta_{\text{RL}})\Delta_{\text{Gen}}))}{\sum |\Delta_{\text{RL}}|}$, stratified by routine execution tokens vs. high-entropy reasoning forks (*Wang et al., NeurIPS 2025*, `arXiv:2506.01939`).
2. **Policy Entropy Curves ($H(\pi_\theta)$):** Directly tests whether `Direct-OPD` collapses student entropy faster than `Res-OPD` during warm-start and restricts subsequent GRPO exploration.
3. **`Pass@1` vs. `Pass@16` (and `avg@16`):** Tests whether `Res-OPD` preserves multi-trajectory diversity (`Pass@16`) and lifts $M_2$'s final post-GRPO ceiling above both $M_1^{\text{RL}}$ and `Direct-OPD`.
4. **Off-Policy Teacher Prefix Drift (*SCOUT*, `arXiv:2609.38360`):** Tracks teacher surprise on $M_2$-generated prefixes across training steps to quantify cross-generation distribution shift.

---

## 5. Line-Item $50 Compute Budget Ledger (HF Jobs)

All runs execute via **Hugging Face Jobs (`1× NVIDIA A100 80GB @ $2.50/hr`)** with hard `--timeout` limits and automatic Hub checkpointing.

| Step | Work Package | Scope & Falsification Purpose | A100 Hours | Cost ($2.50/hr) |
| --- | --- | --- | :---: | :---: |
| **0** | **15-Min Overlap & Cold-Start Gate** | Load public `Qwen2.5-1.5B` pure-RLVR checkpoint + `Qwen2.5-1.5B` + `Qwen2.5-Math-1.5B` + `Qwen3-1.7B-Base` on ~200 math problems; measure exact $\Delta_{\text{RL}}$ vs. $\Delta_{\text{Gen}}$ overlap, `Pass@16` cold-start slice, and single-A100 step time | **0.5 hr** | **$1.25** |
| **1** | **Train Clean Source $M_1^{\text{RL}}$** | 150-step full-parameter GRPO on `Qwen/Qwen2.5-1.5B` (logging all verified rollouts for `Rollout-SFT`) | **2.6 hrs** | **$6.50** |
| **2** | **100% From-Scratch References** | 150-step GRPO on `Qwen/Qwen2.5-Math-1.5B` (2.6h) and `Qwen/Qwen3-1.7B-Base` (2.6h); yields 20–100% scratch curves + free 20% `RELEX` baseline | **5.2 hrs** | **$13.00** |
| **3** | **Core Compute-Matched Matrix** | Across both targets at **25% & 50%** FLOP-matched budgets: `Rollout-SFT`$\to$GRPO (1.7h), `Endpoint OPD`$\to$GRPO (1.8h), `Direct-OPD`$\to$GRPO (2.1h), and **`Res-OPD`$\to$GRPO** (2.1h) | **7.7 hrs** | **$19.25** |
| **4** | **3-Seed Confirmation & Evals** | **2 extra seeds** (total **3 seeds**) on `Direct-OPD` vs. `Res-OPD` on `Qwen3-1.7B-Base` (2.2h) + batched vLLM `Pass@1`/`Pass@16`/`avg@16` across MATH-500, AMC23, GSM8K, MBPP+ (1.2h) + retry buffer (0.6h) | **4.0 hrs** | **$10.00** |
| **Total** | **Focused Stage 1 Paper** | **Single-question, 3-seed controlled study** | **20.0 hrs** | **$50.00** |

### Execution Rigor & Falsification Discipline
* **Step 0 Go/No-Go Falsification ($1.25 Gate):** Before spending the remaining $48.75, Step 0 directly measures the absorbed-energy fraction between $\Delta_{\text{RL}}$ and $\Delta_{\text{Gen}}$. If empirical overlap is negligible (<5%), we stop immediately at $1.25 spent rather than forcing a non-existent effect.
* **Strong, Non-Strawman Baselines:** Tune LR, clipping, and group size ($G=8$) on From-Scratch GRPO and cross-check our `Qwen2.5-Math-1.5B` `RELEX` number against *Wei et al.* (`arXiv:2605.21468`).
* **Early Cold-Start-Hard Verification:** Verify in Step 0 that `MATH Levels 4–5` + `AMC23` contain sufficient prompts with $\text{Pass@16}(M_2^{\text{base}}) = 0 \land \text{Pass@16}(M_1^{\text{RL}}) > 0$; weight training prompts accordingly before Step 2.
* **3-Seed Variance Control & Strict Timeouts:** Concentrate saved compute into **3 random seeds** on the headline `Direct-OPD` vs. `Res-OPD` comparison (`avg@16` / `Pass@16`), and enforce `--timeout` flags on every HF Job so total spend cannot exceed $50.00.

---

## 6. Stage 2 Scale-Up Path (4B–8B Main-Track Expansion)

If Stage 1 confirms that generational double-counting degrades `Direct-OPD` and `Res-OPD` lifts `Pass@16` and final post-GRPO accuracy across 3 seeds:
1. **Scale Models:** Upgrade to `Qwen2.5-Math-7B-Base` $\to$ `Qwen3-4B-Base` and `Qwen3-8B-Base`, plus `Llama-3-8B` $\to$ `Llama-3.1-8B` (on 8× H100/H200 nodes).
2. **Scale Benchmarks & Domains:** Add **AIME 2025/2026** (`avg@32` / `Pass@32`), **OlympiadBench**, and unit-test-verified **Code Generation** (`LiveCodeBench`, `MBPP+`).
3. **Predictive Overlap Law:** Test across 6+ model pairs whether Step 0's zero-training overlap ratio quantitatively predicts the entropy drop of `Direct-OPD` and the accuracy gain of `Res-OPD`.
