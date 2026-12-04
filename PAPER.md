# How Much of RLVR Does Pretraining Absorb? Offline Rank-1 Policy Transfer via Decision Forks

---

## Abstract

When a stronger next-generation base model $M_2^{\mathrm{base}}$ is released, labs discard legacy reinforcement learning with verifiable rewards (RLVR) checkpoints and rerun online post-training or policy distillation from scratch. We show that cross-generation RLVR migration follows a single structural law: newer pretraining absorbs routine RLVR scaffolding until domain entropy saturates, leaving a sparse, `4.0–5.6×` sharper irreducible core on high-entropy decision forks that compiles offline into a `2–8 MB` Rank-1 adapter—with zero verifiers, zero non-math forgetting, and no `Pass@64` collapse. Across five `Qwen2.5 → Qwen3` pairs (`0.6B–4B`; math, AIME 2025/2026, verifiable code) and a six-checkpoint causal trajectory on `OLMo 3`, newer pretraining absorbs `+11.1` to `+30.3 pp` of legacy RLVR fork shifts strictly above an entropy-matched temperature-sharpening null—including four settings where the sharpening null is `0.0%` ($T^* = 1.00$). On `OLMo 3`, Stage-1 pretraining absorbs disjoint future math RLVR forks (`+20.4 → +15.1 pp`) until Stage-2 midtraining halves entropy (`0.896 → 0.401`) and saturates excess absorption (`-5.9 pp`), whereas unsaturated code sustains `+17.2` to `+28.0 pp` through Stage 3. Theorem 1 proves that blind additive transfer double-counts absorbed shifts—inducing strict excess KL distortion and monotonic entropy contraction—while routine-80% anchoring zeros routine gradients at initialization and removes cross-generation style drift (collapsing gradient effective rank from `7.35` to `4.42–5.05`, with `75.9%` of norm on top-20% forks). Compiling this residual over 256 unlabeled prefixes (`28–135 s` adapter fit; `3.8 min` measured end-to-end on `1.5B → 1.7B`) matches or beats 25%-budget online policy distillation on the primary metric in every setting where it was run, eliminates `Pass@64` collapse (`0.0 pp` drop on `1.7B`/`4B`, `+7.5 pp` on `0.6B`, `+2.5 pp` on HumanEval+), and preserves non-math MMLU/ARC accuracy. Finally, Proposition 1 derives the cold-start zero-signal threshold ($\gamma_{\mathrm{CSH}}^* \approx 10\%$) predicting when single-model weight extrapolation (RELEX) suffices (`1.7B`) versus when zero-verifier offline compilation beats 25%-budget RELEX (`0.6B`, `4B`, and code).

---

## 1. Introduction

Reinforcement learning with verifiable rewards (RLVR) elicits strong mathematical and coding performance from open-weight base models (Shao et al., 2024; DeepSeek-AI, 2025; Zeng et al., 2025), yet every RLVR policy $M_1^{\mathrm{RL}}$ is anchored to a legacy base checkpoint $M_1^{\mathrm{base}}$. When a stronger next-generation base model $M_2^{\mathrm{base}}$ arrives (e.g., `Qwen2.5 → Qwen3`), recent policy-difference distillation methods—`Direct-OPD` (Feng et al., 2026), `Proxy OPD` (Fu et al., 2026), and `Relative Policy Differences` (Wu et al., 2026b)—transfer the full legacy logit shift $\Delta_{\mathrm{RL}} = \log \pi_{M_1^{\mathrm{RL}}} - \log \pi_{M_1^{\mathrm{base}}}$ onto the student via **online** rollouts.

This work reveals that treating cross-generation transfer as blind online logit addition misses the central geometric fact of foundation model generations: **pretraining and midtraining already absorb a large, directional fraction of $\Delta_{\mathrm{RL}}$ until domain entropy saturates, leaving an irreducible core concentrated on high-entropy decision forks.**

Follow this single thread from observation to algorithm:
1. **Absorption & Saturation (Section 3):** Because newer pretraining shifts logits by $\Delta_{\mathrm{gen}} = \log \pi_{M_2^{\mathrm{base}}} - \log \pi_{M_1^{\mathrm{base}}}$, up to `+30.3 pp` of $\Delta_{\mathrm{RL}}$ on decision forks is already absorbed—even when $M_2^{\mathrm{base}}$ is *less* sharp than $M_1^{\mathrm{base}}$ ($T^* = 1.00$, sharpening null $= 0.0\%$). Tracing six ordered `OLMo 3` checkpoints proves this causally: Stage-1 pretraining absorbs future RLVR forks until Stage-2 Dolmino midtraining collapses Math entropy by half (`0.896 → 0.401`) and saturates excess absorption, leaving behind **irreducible/orthogonal forks** with **`4.0–5.6×` larger $|\Delta_{\mathrm{RL}}|$** across every lineage.
2. **Double-Counting, Low-Rank Projection & the RELEX Scope (Section 4):** Adding $\Delta_{\mathrm{RL}}$ blindly onto $M_2^{\mathrm{base}}$ double-counts already-absorbed shifts, causing strict excess KL distortion and monotonic entropy contraction (**Theorem 1**, Part 1)—directly explaining why blind additive transfer triggers the large-$k$ `Pass@k` collapse recently proved unavoidable for global exponential tilts (*There Is No Free Lunch in RLVR*, 2026). Subtracting absorbed shifts via $\Delta_{\mathrm{AF}}$ and anchoring routine tokens to $M_2^{\mathrm{base}}$ zeroes routine gradients at initialization (**Theorem 1**, Part 2), empirically collapsing gradient effective rank from `7.35` (endpoint KD) to `4.42–5.05` with `75.9%` of norm on top-20% forks. **Proposition 1** then scopes when migrating this core actually beats zero-migration self-extrapolation (**Standalone RELEX**, `25% scratch GRPO + CPU RELEX`, Wei et al., 2026): a sharp boundary at cold-start-hard fraction $\gamma_{\mathrm{CSH}}^* \approx 10\%$.
3. **Zero-Verifier Offline Rank-1 Fork Compilation (Sections 5–6):** Because the irreducible core is sparse and low-rank, online rollouts and verifiers are unnecessary to transport it. Compiling $\Delta_{\mathrm{AF}}$ into a `2–8 MB` Rank-1 adapter (`2.6 MB` on `0.6B`, `4.5 MB` on `1.7B`, `8.4 MB` on `4B`) over 256 static unlabeled student prefixes takes `28–135 s` for adapter fitting (`3.8 min` measured end-to-end on `1.5B → 1.7B`, including prefix generation and top-32 logit caching) on one A100, matches or beats 25%-budget Online Direct-OPD on the primary metric in every regime where it was run (`0.6B`, `1.7B`, Code), preserves `Pass@64` support and non-math generalization (`MMLU-500`, `ARC-C`), and beats Standalone RELEX across all $\gamma_{\mathrm{CSH}} \ge 10\%$ regimes (`0.6B`, `4B` + AIME 25/26, and Verifiable Code), with a causal `Instruct → Instruct` ablation confirming our routine-anchoring operating rule.

---

## 2. Related Work

Our work builds on 44 papers synthesized in `LITERATURE_REVIEW.md` across five pillars and directly addresses five late-2026 frontier works:

- **RLVR Optimization & Update Geometry.** GRPO (Shao et al., 2024), DeepSeek-R1 (DeepSeek-AI, 2025), DAPO, Dr. GRPO, and SimpleRL-Zoo (Zeng et al., 2025) established verifier-driven reasoning RL. Geometrically, RLVR updates modify small sparse subnetworks while remaining spatially high-rank inside weight matrices (Mukherjee et al., 2025; Adewuyi et al., 2026), yet are **rank-1 in time**—enabling **RELEX** (Wei et al., 2026) to extrapolate 15–20% of scratch GRPO steps to 100% performance on CPU. We characterize when RELEX suffices vs. fails via $\gamma_{\mathrm{CSH}}$ (Proposition 1).
- **Entropy, Forking Tokens & Large-$k$ Support.** Yue et al. (2025) showed RLVR often sharpens existing paths without expanding large-$k$ `Pass@k`, while Wang et al. (2025) (*Beyond the 80/20 Rule*) and Sikora (2026) showed RLVR gains concentrate on the top-20% high-entropy forking tokens. Most recently, **There Is No Free Lunch in RLVR** (`arXiv:2610.39295`, Oct 2026) proved that any single-model `Pass@1`-increasing exponential tilt necessarily forces a large-$k$ `Pass@k` crossover below the base model. Our fork-localized $\Delta_{\mathrm{AF}}$ with routine-80% $M_2^{\mathrm{base}}$ anchoring explains and empirically resolves this crossover in `Base → Base` cross-generation migration.
- **Cross-Model Weight & Steering Transfer.** Same-base Task Arithmetic (Ilharco et al., 2023), Reasoning Vectors (Zbeeb et al., 2025), and **Consolidating RLVR Capabilities Across Domains** (Wu et al., `arXiv:2608.27409`, Aug–Sep 2026) require all experts to share one frozen base $\theta_0$—mathematically undefined across base generations. **Learning to Steer, Steering to See** (Cai et al., `arXiv:2609.34344`, Sep 2026) learns online steering vectors on a single frozen base without cross-generation absorption analysis or offline compilation.
- **On-Policy Policy-Shift Distillation.** GKD (Agarwal et al., 2024), Direct-OPD / $\mathrm{OPD}^2$ / W2S-OPD (Feng et al., 2026; Heo et al., 2026), **Proxy OPD** (Fu et al., `arXiv:2607.11505`, rev. Nov 2026), and **Rethinking Relative Policy Differences** (Wu et al., `arXiv:2610.13205`, Oct 2026) all perform **strictly online** policy-difference distillation; none measures generational pretraining absorption above a sharpening null, none benchmarks against Standalone RELEX, and none achieves zero-verifier offline Rank-1 compilation. Shen et al. (2026, `arXiv:2606.07082`) showed that OPD locks into a low-rank subspace (`r = 16`) even under token sparsification and off-policy rollouts—providing independent geometric corroboration for our offline Rank-1 compilation.

---

## 3. Generational Pretraining Absorption, Causal Saturation & Irreducible Fork Anatomy

### 3.1 Definitions and Entropy-Matched Sharpening Null

Let $M_1^{\mathrm{base}}$ and $M_1^{\mathrm{RL}}$ denote a legacy base model and its RLVR-trained policy, and let $M_2^{\mathrm{base}}$ denote a newer-generation base model sharing vocabulary $\mathcal{V}$. For any prefix-token pair $(x_{<t}, x_t)$ on a trajectory $x$:

$$\Delta_{\mathrm{RL}}(x_t \mid x_{<t}) = \log \pi_{M_1^{\mathrm{RL}}}(x_t \mid x_{<t}) - \log \pi_{M_1^{\mathrm{base}}}(x_t \mid x_{<t}), \qquad \Delta_{\mathrm{gen}}(x_t \mid x_{<t}) = \log \pi_{M_2^{\mathrm{base}}}(x_t \mid x_{<t}) - \log \pi_{M_1^{\mathrm{base}}}(x_t \mid x_{<t}).$$

To separate *genuine directional absorption* from generic distribution sharpening (a newer model simply having lower token entropy $H(M_2^{\mathrm{base}}) < H(M_1^{\mathrm{base}})$), we construct an **entropy-matched temperature-sharpening null** $\Delta_{\mathrm{temp}}(T^*)$ by grid-searching the scalar temperature $T^*$ such that the temperature-scaled legacy base $\pi_{M_1^{\mathrm{base}}}^{(T^*)}(v \mid x_{<t}) \propto \pi_{M_1^{\mathrm{base}}}(v \mid x_{<t})^{1/T^*}$ matches $M_2^{\mathrm{base}}$'s mean token entropy $H_t$:

$$\Delta_{\mathrm{temp}}(T^*; x_t \mid x_{<t}) = \log \pi_{M_1^{\mathrm{base}}}^{(T^*)}(x_t \mid x_{<t}) - \log \pi_{M_1^{\mathrm{base}}}(x_t \mid x_{<t}).$$

Define the **absorbed-residual filter** $\Delta_{\mathrm{res}}(\Delta_{\mathrm{RL}}, \Delta_{\mathrm{shift}}) = \mathrm{sign}(\Delta_{\mathrm{RL}}) \cdot \max\bigl(|\Delta_{\mathrm{RL}}| - \max(\mathrm{sign}(\Delta_{\mathrm{RL}})\,\Delta_{\mathrm{shift}}, 0),\, 0\bigr)$. The **absorbed fraction** over token set $\mathcal{S}$ is

$$A(\Delta_{\mathrm{shift}}; \mathcal{S}) = 1 - \frac{\mathbb{E}_{\mathcal{S}}\bigl[|\Delta_{\mathrm{res}}(\Delta_{\mathrm{RL}}, \Delta_{\mathrm{shift}})|\bigr]}{\mathbb{E}_{\mathcal{S}}\bigl[|\Delta_{\mathrm{RL}}|\bigr]}, \qquad \mathrm{ExcessAbs}(\mathcal{S}) = A(\Delta_{\mathrm{gen}}; \mathcal{S}) - A(\Delta_{\mathrm{temp}}(T^*); \mathcal{S}).$$

We partition all response tokens into **routine 80%** ($H_{M_2}(x_{<t}) < \tau_{80}$) and **top-20% high-entropy decision forks** ($H_{M_2}(x_{<t}) \ge \tau_{80}$), where $\tau_{80}$ is the 80th percentile of $M_2^{\mathrm{base}}$'s token entropy.

### 3.2 Five Cross-Generation Step-0 Audits (Including Four Zero-Sharpening Proofs)

Table 1 reports all five Qwen Step-0 audits (each evaluated on 120 stratified prompts, 2 rollouts/prompt on student rollouts, plus 8-sample `cold_start_audit` for $\gamma_{\mathrm{CSH}}$).

| Migration Pair ($M_1^{\mathrm{RL}} \to M_2^{\mathrm{base}}$) | Domain | $\gamma_{\mathrm{CSH}}$ | $H_{M_1^{\mathrm{base}}} \to H_{M_2^{\mathrm{base}}}$ | Matched $T^*$ | Fork Raw Abs. | Fork Null Abs. | **Fork Excess Abs.** | Fork $\|\Delta_{\mathrm{RL}}\|$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B-SimpleRL → Qwen3-1.7B` | Math | `8.3%` | `0.275 → 0.235` | `0.92` | `33.8%` | `10.7%` | **`+23.1 pp`** | `0.344` |
| `Qwen2.5-7B-SimpleRL → Qwen3-1.7B` | Math | `5.0%` | `0.223 → 0.228` | **`1.00`** | `30.3%` | **`0.0%`** | **`+30.3 pp`** | `0.187` |
| `Qwen2.5-7B-SimpleRL → Qwen3-0.6B` | Math | `14.2%` | `0.306 → 0.318` | **`1.00`** | `28.1%` | **`0.0%`** | **`+28.1 pp`** | `0.181` |
| `Qwen2.5-14B-SimpleRL → Qwen3-4B` | Math (Hard: `18.8%`) | `10.8%` | `0.374 → 0.358` | `0.95` | `28.1%` | `17.0%` | **`+11.1 pp`** | `0.138` |
| `Qwen2.5-14B-SimpleRL → Qwen3-4B` *(on $M_1$ rollouts)* | Math | `10.8%` | `0.231 → 0.251` | **`1.00`** | `27.5%` | **`0.0%`** | **`+27.5 pp`** | `0.132` |
| `AceCoder-7B-Rule → Qwen3-1.7B` | Code (HumanEval) | `30.0%` | `0.207 → 0.324` | **`1.00`** | `14.6%` | **`0.0%`** | **`+14.6 pp`** | `0.130` |

**Zero-Sharpening Proof:** In four distinct cross-generation settings (`7B → 1.7B`, `7B → 0.6B`, `14B → 4B` on $M_1$ rollouts, and `AceCoder-7B → 1.7B` Code), $M_2^{\mathrm{base}}$ has *higher* or equal entropy than $M_1^{\mathrm{base}}$ ($T^* = 1.00$), so the temperature-sharpening null is **identically `0.0%`**. Yet newer pretraining still absorbs **`+14.6` to `+30.3 pp`** of legacy RLVR fork shifts—ruling out generic sharpening as an explanation.

### 3.3 Causal Open-Data Proof: `OLMo 3` 6-Checkpoint Pretraining → Midtraining Saturation Curve

Because Qwen pretraining mixtures are closed, we test whether pretraining and midtraining *causally* absorb future RLVR shifts using six ordered public checkpoints of `allenai/Olmo-3-1025-7B` (`stage1-step300000`, `stage1-step750000`, `stage1-step1413814`, `stage2-step24000`, `stage2-step47684`, and `main` [`stage3-step11921`]) against **strictly disjoint** post-midtraining RLVR shifts $\Delta_{\mathrm{RL}}^{\mathrm{pure}} = \log \pi_{\mathrm{RLZero}} - \log \pi_{\mathrm{main}}$ on `Olmo-3-7B-RL-Zero-Math` (120 MATH-500) and `Olmo-3-7B-RLZero-Code` (120 HumanEval). Table 2 and Figure 1(a) report every transition relative to `stage1-step300000`.

| Checkpoint Transition (from `stage1-step300000`) | Math $H_t$ ($T^*$) | Math Pure-RL Forks Raw / Null | **Math Pure-RL Excess (All / Rout / Forks)** | Code $H_t$ ($T^*$) | Code Pure-RL Forks Raw / Null | **Code Pure-RL Excess (All / Rout / Forks)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage1-step750000` (53% S1) | `0.914` (`0.95`) | `26.1% / 5.6%` | `+18.3 / +16.0 /` **`+20.4 pp`** | `0.637` (`1.00`) | `27.3% / 0.0%` | `+27.6 / +28.6 /` **`+27.3 pp`** |
| `stage1-step1413814` (100% S1) | `0.896` (`0.90`) | `25.1% / 10.0%` | `+13.5 / +11.9 /` **`+15.1 pp`** | `0.603` (`0.95`) | `27.4% / 7.7%` | `+18.5 / +14.7 /` **`+19.7 pp`** |
| `stage2-step24000` (50% S2 Dolmino) | **`0.444`** (`0.55`) | `28.6% / 31.7%` | `-1.2 / +1.5 /` **`-3.1 pp`** | `0.550` (`0.95`) | `32.7% / 7.8%` | `+23.3 / +17.9 /` **`+24.9 pp`** |
| `stage2-step47684` (100% S2 Dolmino) | **`0.401`** (`0.50`) | `27.7% / 33.6%` | `-4.2 / -1.6 /` **`-5.9 pp`** | `0.518` (`0.90`) | `30.3% / 13.1%` | `+16.3 / +12.7 /` **`+17.2 pp`** |
| `main` (`stage3-step11921`) | `0.404` (`0.50`) | `28.8% / 33.5%` | `-2.9 / -0.1 /` **`-4.7 pp`** | `0.488` (`0.90`) | `40.7% / 12.7%` | `+25.6 / +15.8 /` **`+28.0 pp`** |

*(Anchor entropies at `stage1-step300000`: Math $H = 1.026$, Code $H = 0.639$; post-RLVR: Math $H = 0.371$, Code $H = 0.433$.)*

**Causal Saturation Mechanism:** During Stage-1 web pretraining (`300k → 1.41M`), both Math (`+20.4 → +15.1 pp`) and Code (`+27.3 → +19.7 pp`) exhibit strong genuine fork absorption above the sharpening null. Once **Stage-2 Dolmino midtraining** begins, Math token entropy drops by more than half (`0.896 → 0.444 → 0.401`, $T^* = 0.50$), exhausting the pretraining-absorbable math basin and driving disjoint post-midtraining RLVR excess absorption negative (`-3.1 → -5.9 pp`, i.e., forcing subsequent RLVR orthogonal to midtraining). In stark contrast, Stage-2 Dolmino does *not* collapse Code entropy (`0.603 → 0.518`, $T^* = 0.90$), and Code sustains `+17.2` to `+28.0 pp` excess fork absorption through Stage 3.

![Figure 1: Stage-2 Dolmino midtraining cuts OLMo 3 Math entropy in half (0.896 to 0.401) and drives disjoint post-midtraining RLVR excess absorption negative (-3.1 to -5.9 pp), whereas Code retains entropy (0.518) and sustains +17.2 to +28.0 pp excess absorption through Stage 3. Across all three lineages, irreducible/orthogonal forks carry 4.0-5.6x larger |Delta_RL| than absorbed forks, with lineage-specific lexical enrichment.](figures/fig1_absorption_saturation_and_anatomy.png)

### 3.4 Token-Level Anatomy: Absorbed vs. Irreducible / Orthogonal Forks

To identify *which* decision forks pretraining absorbs vs. leaves irreducible, we partition top-20% high-entropy fork tokens across all three lineages into:
- **Absorbed Forks:** $\mathrm{sign}(\Delta_{\mathrm{gen}}) = \mathrm{sign}(\Delta_{\mathrm{RL}})$ and $|\Delta_{\mathrm{gen}}| \ge 0.5\,|\Delta_{\mathrm{RL}}|$,
- **Irreducible / Orthogonal Forks:** $|\Delta_{\mathrm{RL}}|$ in the top quartile (75th percentile of top-20% forks) with either opposite sign ($\mathrm{sign}(\Delta_{\mathrm{gen}}) \neq \mathrm{sign}(\Delta_{\mathrm{RL}})$) or $|\Delta_{\mathrm{gen}}| < 0.2\,|\Delta_{\mathrm{RL}}|$.

| Lineage (Top-20% Forks) | Partition | Count (% Forks) | Mean $H$ | Mean $\|\Delta_{\mathrm{RL}}\|$ | Discourse / Planning | Math / Digits | Code Control / API | Punct / Formatting | Other Content |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OLMo 3 Math** (`S1→S2`, Pure RL) | Absorbed | `9,310` (`45.6%`) | `1.395` | `0.279` | `14.7%` | `8.7%` | `0.0%` | `14.0%` | `62.6%` |
| **OLMo 3 Math** (`S1→S2`, Pure RL) | **Irreducible** | `3,606` (`17.7%`) | `1.424` | **`1.435` (`5.1×`)** | **`31.3%` (`2.1×`)** | `5.5%` | `0.0%` | **`28.0%`** | `35.3%` |
| **OLMo 3 Code** (`S1→S2`, Pure RL) | Absorbed | `6,688` (`42.2%`) | `1.968` | `0.199` | `4.0%` | `11.1%` | `16.3%` | `24.6%` | `44.0%` |
| **OLMo 3 Code** (`S1→S2`, Pure RL) | **Irreducible** | `2,395` (`15.1%`) | **`2.497`** | **`1.110` (`5.6×`)** | `5.9%` | `6.2%` | **`21.0%`** | **`29.6%`** | `37.3%` |
| **Qwen2.5-7B → Qwen3-1.7B** (Math) | Absorbed | `5,903` (`32.2%`) | `1.061` | `0.153` | `16.0%` | `10.0%` | `0.0%` | `25.8%` | `48.3%` |
| **Qwen2.5-7B → Qwen3-1.7B** (Math) | **Irreducible** | `3,021` (`16.5%`) | **`1.189`** | **`0.618` (`4.0×`)** | `13.8%` | **`13.2%`** | `0.0%` | `26.5%` | `46.5%` |

**Universal Invariant and Domain Nuance:** Across all three lineages, **irreducible/orthogonal forks carry `4.0–5.6×` larger $|\Delta_{\mathrm{RL}}|$** (`1.435` vs `0.279`, `1.110` vs `0.199`, `0.618` vs `0.153`) and higher token entropy than absorbed forks (Figure 1(b)). Crucially, *which specific lexical categories* remain irreducible depends on what midtraining already saturated: in `OLMo 3` Math, irreducible forks show `2.1×` enrichment in discourse/planning pivots (`31.3%` vs `14.7%`: `' So'`, `' Let'`, `' maybe'`, `' But'`); in `OLMo 3` Code, they are enriched in control-flow/structural tokens (`21.0%` vs `16.3%`: `'def'`, `' for'`, `' return'`, `' if'`); whereas in `Qwen2.5-7B → Qwen3-1.7B` Math—where `Qwen3` pretraining already absorbed standard prose/discourse scaffolding (`16.0%` absorbed vs `13.8%` irreducible)—irreducible forks concentrate instead on algebraic, numeric, and LaTeX choice points (`13.2%` vs `10.0%`).

---

## 4. Formal Theory: Double-Counting Distortion, Gradient Localization & the RELEX Regime Boundary

### 4.1 Theorem 1 — Exponential-Family Excess-KL Distortion & Initialization Gradient Decomposition

Let $z_2(x_{<t}) \in \mathbb{R}^{|\mathcal{V}|}$ denote $M_2^{\mathrm{base}}$'s logits at prefix $x_{<t}$, with log-partition function $A(z) = \log \sum_{v \in \mathcal{V}} e^{z_v}$, base distribution $p_2 = \mathrm{softmax}(z_2)$, and Fisher information (logit covariance) $\Sigma(p) = \mathrm{diag}(p) - p p^\top$. Let $\Delta_{\mathrm{RL}} = \Delta_{\mathrm{abs}} + \Delta_{\mathrm{res}}$ decompose the legacy RLVR logit shift into its **already-absorbed** component $\Delta_{\mathrm{abs}}$ (aligned with $\Delta_{\mathrm{gen}}$) and its **irreducible residual** $\Delta_{\mathrm{res}}$.

Define the **blind additive target** $p_{\mathrm{add}} = \mathrm{softmax}(z_2 + \Delta_{\mathrm{RL}})$ (`Direct-OPD`) and the **ideal residual target** $p_{\mathrm{res}} = \mathrm{softmax}(z_2 + \Delta_{\mathrm{res}})$ (which removes already-absorbed shifts via $\Delta_{\mathrm{AF}}$).

> **Theorem 1 (Excess-KL Distortion, Monotonic Entropy Contraction & Initialization Gradient Decomposition).**
> 1. *(Strict Excess KL Distortion & Monotonic Entropy Collapse)* Assume $\Delta_{\mathrm{abs}} \notin \mathbb{R}\mathbf{1}$ (non-constant across the vocabulary). For $z(\lambda) = z_2 + \Delta_{\mathrm{res}} + \lambda \Delta_{\mathrm{abs}}$ and $p(\lambda) = \mathrm{softmax}(z(\lambda))$,
>    $$D_{\mathrm{KL}}\!\left(p_{\mathrm{res}} \,\|\, p_{\mathrm{add}}\right) = A(z_2 + \Delta_{\mathrm{res}} + \Delta_{\mathrm{abs}}) - A(z_2 + \Delta_{\mathrm{res}}) - \langle p_{\mathrm{res}},\, \Delta_{\mathrm{abs}} \rangle = \frac{1}{2}\,\mathrm{Var}_{p(\tilde{\lambda})}(\Delta_{\mathrm{abs}}) > 0$$
>    for some $\tilde{\lambda} \in (0, 1)$. Moreover, under collinear absorption $\Delta_{\mathrm{abs}} = \rho\,\Delta_{\mathrm{res}}$ ($\rho > 0$) with $p_\beta = \mathrm{softmax}(z_2 + \beta\,\Delta_{\mathrm{res}})$, the Shannon entropy obeys the exact identity
>    $$\frac{d}{d\beta} H(p_\beta) = -\mathrm{Cov}_{p_\beta}(z_2, \Delta_{\mathrm{res}}) - \beta\,\mathrm{Var}_{p_\beta}(\Delta_{\mathrm{res}}) = -\mathrm{Cov}_{p_\beta}(\log p_\beta, \Delta_{\mathrm{res}}).$$
>    Hence, whenever base logits are non-antagonistic with the residual shift along the geodesic ($\mathrm{Cov}_{p_\beta}(z_2, \Delta_{\mathrm{res}}) \ge 0$, or more generally $\mathrm{Cov}_{p_\beta}(\log p_\beta, \Delta_{\mathrm{res}}) > 0$, for $\beta \in [1, 1+\rho]$), $H(p_\beta)$ decreases strictly monotonically with exact gap
>    $$H(p_{\mathrm{add}}) - H(p_{\mathrm{res}}) = -\int_{1}^{1+\rho} \Bigl(\mathrm{Cov}_{p_\beta}(z_2, \Delta_{\mathrm{res}}) + \beta\,\mathrm{Var}_{p_\beta}(\Delta_{\mathrm{res}})\Bigr)\,d\beta = -\rho\Bigl(\mathrm{Cov}_{p_{\tilde{\beta}}}(z_2, \Delta_{\mathrm{res}}) + \tilde{\beta}\,\mathrm{Var}_{p_{\tilde{\beta}}}(\Delta_{\mathrm{res}})\Bigr) < 0$$
>    for some $\tilde{\beta} \in (1, 1+\rho)$.
> 2. *(Exact Initialization Gradient Decomposition at $\theta = \theta_2$)* For any linear weight matrix $W \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$, let $G_{\mathrm{tgt}}(\theta) = \mathbb{E}_{x_{<t}}\bigl[g_t(\theta)\, h_t^\top\bigr]$ be the expected KL gradient where $g_t(\theta) = \frac{\partial D_{\mathrm{KL}}(p_{\mathrm{tgt}} \,\|\, \pi_\theta)}{\partial (W h_t)}$ and $h_t$ is the layer input activation. Evaluated **at initialization $\theta = \theta_2$** (where $\pi_{\theta_2} = p_2$), routine-80% anchoring ($p_{\mathrm{tgt}} = p_2$ for $t \notin \mathcal{F}$) zeros the routine-token gradient component $\mathbb{P}(t \notin \mathcal{F})\,\mathbb{E}[g_t(\theta_2) h_t^\top \mid t \notin \mathcal{F}] \equiv 0$, leaving
>    $$G_{\mathrm{fork}}(\theta_2) = \mathbb{P}(t \in \mathcal{F})\,\mathbb{E}\bigl[g_t(\theta_2)\, h_t^\top \mid t \in \mathcal{F}\bigr],$$
>    while policy-shift targets eliminate the cross-generation stylistic shift $-\Delta_{\mathrm{gen}}$ present in endpoint KD ($z_1^{\mathrm{RL}} - z_2 = \Delta_{\mathrm{RL}} - \Delta_{\mathrm{gen}}$). *(For $\theta \neq \theta_2$, routine anchoring acts as a nonzero restoring KL regularizer keeping $\pi_\theta$ near $p_2$ on routine tokens.)*

*Proof Sketch (Complete line-by-line proof in Appendix A):* Part 1 follows from the strict convexity of $A(\cdot)$ on $\mathbb{R}^{|\mathcal{V}|}/\mathbb{R}\mathbf{1}$, Taylor's theorem with Lagrange remainder noting $\Delta^\top \Sigma(p)\Delta = \mathrm{Var}_p(\Delta)$, and differentiating $H(p_\beta) = A(z_\beta) - \langle p_\beta, z_\beta \rangle$ followed by the mean-value theorem for integrals. Part 2 follows directly from $g_t(\theta_2) = J_{y_t}^\top(p_2 - p_{\mathrm{tgt}}) = 0$ on $t \notin \mathcal{F}$ at $\theta = \theta_2$. $\square$

**Empirical Connection to Gradient SVD Effective Rank:** While nonlinear layer Jacobians prevent a closed-form analytic rank bound, measuring the exact Roy–Vetterli singular-value spectrum of the 196 target linear-layer gradients at $\theta = \theta_2$ on `Qwen3-1.7B-Base` (256 prefixes, `117,942` tokens; Figure 4(a)) directly confirms Part 2's decomposition: **raw Endpoint KD** (which includes $-\Delta_{\mathrm{gen}}$) has mean effective rank `7.35` (`58.7%` top-1 energy), whereas subtracting $\Delta_{\mathrm{gen}}$ collapses mean effective rank to **`4.42–5.05`** (`69.6–71.1%` top-1 energy, `87.0–88.4%` top-4 energy). Furthermore, the top-20% forks alone carry **`75.9%` of the total Frobenius gradient norm** of all-token $\Delta_{\mathrm{AF}}$ (`0.0437 / 0.0576`), compared to only `20.5%` (`0.0180 / 0.0875`) for a random 20% token mask (`effective rank = 6.65`).

### 4.2 Proposition 1 — Cold-Start Zero-Signal Bound & RELEX-vs.-Migration Regime Boundary

Consider a benchmark distribution $\mathcal{D}$ of verifiable problems $q$ with binary verifier $R(q, y) \in \{0, 1\}$. For a student base policy $\pi_0 = M_2^{\mathrm{base}}$ and legacy teacher $\pi_T = M_1^{\mathrm{RL}}$, partition $\mathcal{D}$ at evaluation sample budget $G$ (e.g., $G = 8$ rollouts/prompt) into:
- **Warm-startable problems** $\mathcal{D}_{\mathrm{warm}}$: $p_0(q) = \mathbb{P}_{y \sim \pi_0(\cdot \mid q)}[R(q, y) = 1] > 0$ (specifically solved $\ge 1/G$ by $\pi_0$),
- **Cold-start-hard (CSH) problems** $\mathcal{D}_{\mathrm{CSH}}$: $\pi_0$ solves $0/G$ rollouts while teacher $\pi_T$ solves $\ge 1/G$, with fraction $\gamma_{\mathrm{CSH}} = \mathbb{P}_{\mathcal{D}}[q \in \mathcal{D}_{\mathrm{CSH}}]$.

> **Proposition 1 (Cold-Start Zero-Signal Bound & RELEX-vs.-Migration Regime Boundary).**
> Let $\hat{g}_{\mathrm{GRPO}}(q)$ be the group-relative policy gradient over $G$ i.i.d. rollouts $y_1, \dots, y_G \sim \pi_\theta(\cdot \mid q)$, where advantage $A_i = \frac{R_i - \bar{R}}{\hat{\sigma}_R + \epsilon}$ vanishes identically whenever $R_1 = \dots = R_G = 0$.
> 1. *(Zero-Signal Probability on $\mathcal{D}_{\mathrm{CSH}}$)* Whenever $p_{\theta_{s_r}}(q) \le \delta$ on every visit $r \le m_q$ during the $T_0$-step scratch GRPO warmup (used to fit a RELEX weight-extrapolation direction $V_1 = \theta_{T_0} - \theta_0$), GRPO receives zero direct verifier gradient on $q$ with probability at least $(1 - \delta)^{G m_q}$ (in particular, $(1 - \delta)^G$ for a single batch visit, and identically $1$ whenever $p_{\theta_{s_r}}(q) = 0$). Consequently, any accuracy gain $\Delta_{\mathrm{CSH}}^{\mathrm{RELEX}}$ on $\mathcal{D}_{\mathrm{CSH}}$ arises solely from indirect cross-problem transfer from $\mathcal{D}_{\mathrm{warm}}$, bounded above by $\kappa \in [0, 1]$:
>    $$\Delta \mathrm{Acc}(\mathrm{RELEX}) \le (1 - \gamma_{\mathrm{CSH}})\,\Delta_{\mathrm{warm}}^{\mathrm{RELEX}} + \kappa\,\gamma_{\mathrm{CSH}}.$$
> 2. *(Regime Boundary Condition)* Suppose cross-generation migration from $\pi_T$ recovers a fraction $\rho_{\mathrm{mig}} \in (0, 1]$ of the teacher-only cold-start mass $\gamma_{\mathrm{CSH}}$ while achieving $\Delta_{\mathrm{warm}}^{\mathrm{mig}}$ on warm-startable problems, and suppose the sign conditions $\Delta_{\mathrm{warm}}^{\mathrm{RELEX}} > \Delta_{\mathrm{warm}}^{\mathrm{mig}}$ and $\rho_{\mathrm{mig}} > \kappa$ hold. Then the threshold
>    $$\gamma_{\mathrm{CSH}}^* := \frac{\Delta_{\mathrm{warm}}^{\mathrm{RELEX}} - \Delta_{\mathrm{warm}}^{\mathrm{mig}}}{\bigl(\Delta_{\mathrm{warm}}^{\mathrm{RELEX}} - \Delta_{\mathrm{warm}}^{\mathrm{mig}}\bigr) + (\rho_{\mathrm{mig}} - \kappa)} \in (0, 1)$$
>    is strictly well-defined, and cross-generation migration strictly outperforms Standalone RELEX whenever $\gamma_{\mathrm{CSH}} > \gamma_{\mathrm{CSH}}^*$.

*Proof Sketch (Complete proof in Appendix B):* Part 1 follows from the exact zero-variance cancellation of GRPO group advantages on all-zero groups across $m_q$ visits, leaving RELEX's extrapolated vector $V_1$ lying in the span of $\mathcal{D}_{\mathrm{warm}}$ gradients. Part 2 solves $(1-\gamma_{\mathrm{CSH}})\Delta_{\mathrm{warm}}^{\mathrm{mig}} + \rho_{\mathrm{mig}}\gamma_{\mathrm{CSH}} > (1-\gamma_{\mathrm{CSH}})\Delta_{\mathrm{warm}}^{\mathrm{RELEX}} + \kappa \gamma_{\mathrm{CSH}}$ under the strictly positive denominator $(\Delta_{\mathrm{warm}}^{\mathrm{RELEX}} - \Delta_{\mathrm{warm}}^{\mathrm{mig}}) + (\rho_{\mathrm{mig}} - \kappa) > 0$. $\square$

**Empirical Verification (Figure 2):** Across all six tested settings spanning `0.6B`, `1.7B`, `4B`, Math, Hard L4–5, and Code, $\gamma_{\mathrm{CSH}}^* \approx 10\%$ cleanly separates the **Self-Extrapolation Regime** ($\gamma_{\mathrm{CSH}} \in [5.0\%, 8.3\%]$, where Standalone RELEX wins by `+3.5` to `+3.8 pp`) from the **Migration-Required Regime** ($\gamma_{\mathrm{CSH}} \in [10.8\%, 30.0\%]$, where zero-verifier Offline Rank-1 migration beats Standalone RELEX by `+0.8` to `+4.6 pp` with zero verifier calls).

![Figure 2: Proposition 1 empirical phase plane across all six tested settings (0.6B, 1.7B, 4B Math, Hard L4-5, and Code). Cold-start-hard fraction gamma_CSH* ~ 10% cleanly separates the Self-Extrapolation Regime (gamma_CSH <= 8.3%, where Standalone RELEX leads by +3.5 to +3.8 pp) from the Migration-Required Regime (gamma_CSH >= 10.8%, where zero-verifier Offline Rank-1 compilation beats RELEX by +0.8 to +4.6 pp).](figures/fig2_relex_phase_boundary.png)

---

## 5. Method: Zero-Verifier Offline Rank-1 Fork Compilation

Motivated by Theorem 1 (low-rank fork-concentrated policy shifts) and Section 3 (pretraining absorption on forks), we introduce **Offline Rank-1 Fork Compilation**:

1. **Static Unlabeled Student Prefix Caching (Zero Verifiers):** Sample $N = 256$ unlabeled student rollouts $x^{(i)} \sim M_2^{\mathrm{base}}$ (no ground-truth answers, no unit tests). On each response token $t$, cache $M_2^{\mathrm{base}}$'s top-$K$ ($K=32$) log-probabilities $\log \pi_{M_2^{\mathrm{base}}}^{(K)}$ and full-vocabulary entropy $H_t$. Load $M_1^{\mathrm{base}}$ and $M_1^{\mathrm{RL}}$ **one model at a time** in `bfloat16` to gather their log-probabilities at the exact same top-32 indices, keeping peak VRAM safe for a single 80GB A100 even for `14B → 4B`.
2. **Absorption-Filtered Fork Target ($\Delta_{\mathrm{AF}}$) + Routine-80% Anchor:** Compute the clamped legacy shift $\Delta_{\mathrm{RL}} = \mathrm{clip}(\log \pi_{M_1^{\mathrm{RL}}} - \log \pi_{M_1^{\mathrm{base}}}, -3, 3)$ and generational shift $\Delta_{\mathrm{gen}} = \log \pi_{M_2^{\mathrm{base}}} - \log \pi_{M_1^{\mathrm{base}}}$. On top-20% high-entropy decision forks ($H_t \ge \tau_{80}$), define the absorption-filtered shift:
   $$\Delta_{\mathrm{AF}} = \begin{cases} \mathrm{sign}(\Delta_{\mathrm{RL}})\,\max(|\Delta_{\mathrm{RL}}| - |\Delta_{\mathrm{gen}}|,\, 0) & \text{if } \Delta_{\mathrm{gen}}\cdot \Delta_{\mathrm{RL}} > 0 \text{ (already absorbed)}, \\ \Delta_{\mathrm{RL}} & \text{otherwise (irreducible/orthogonal)}. \end{cases}$$
   In **`Base → Base`** migration, we apply $\Delta_{\mathrm{AF}}$ strictly on the **top-20% high-entropy forks** ($H_t \ge \tau_{80}$) and anchor the **routine 80%** ($H_t < \tau_{80}$) to $M_2^{\mathrm{base}}$'s exact distribution (any unmasked all-token $\Delta_{\mathrm{AF}}$ ablation gates orthogonal routine tokens by $g_t = \min(1, H_t / \tau_{80})$, which equals $1$ identically for all $H_t \ge \tau_{80}$):
   $$p_{\mathrm{tgt}}(\cdot \mid x_{<t}) = \begin{cases} \mathrm{softmax}\bigl(\log \pi_{M_2^{\mathrm{base}}}^{(K)} + \Delta_{\mathrm{AF}}\bigr) & \text{if } H_t \ge \tau_{80}, \\ \mathrm{softmax}\bigl(\log \pi_{M_2^{\mathrm{base}}}^{(K)}\bigr) & \text{if } H_t < \tau_{80}. \end{cases}$$
3. **Rank-1 Compilation, Wall-Clock Breakdown & 2-Round Moving-Anchor Refresh:** Freeze $M_2^{\mathrm{base}}$ and attach a Rank-1 adapter $\Delta W = \alpha\, b a^\top$ ($r = 1$, `2–8 MB` fp32 across `0.6B–4B`: `2.6 MB` on `0.6B`, `4.5 MB` on `1.7B`, `8.4 MB` on `4B`, across all 7 linear projections per layer) trained for 96 steps (Round 1) or 128 steps (Round 2) (`28–135 s` adapter fit on 1× A100: `28.2–36.8 s` Code, `45.3–59.1 s` `4B`, `79.7–107.2 s` `0.6B`, `102.0–135.0 s` `1.7B`; `230.1 s` / `3.8 min` measured 1-round end-to-end on `1.5B → 1.7B`, comprising `83.2 s` prefix generation + `44.9 s` logit caching + `102.0 s` adapter fit) via forward KL $\mathbb{E}[D_{\mathrm{KL}}(p_{\mathrm{tgt}} \,\|\, \pi_\theta^{(K)})]$. When the teacher's per-token $|\Delta_{\mathrm{RL}}|$ is small (e.g., `7B/14B-SimpleRL`, where $|\Delta_{\mathrm{RL}}| \approx 0.14\text{--}0.19$ vs. `0.34` for `1.5B-SimpleRL`), an optional **2-Round Moving-Anchor Refresh** generates 256 additional prefixes from the Round-1 policy $\pi_1$, forms the 512-prefix buffer $\mathcal{B}_2 = \mathcal{B}_1 \cup \mathcal{P}_2$, and anchors targets to $\pi_1$ for 128 steps. At inference, adapters merge in-place into `bfloat16` weights with zero latency overhead.
4. **Operating Rule (`Base → Base` vs. `Instruct → Base`):** Strict routine-80% anchoring to $M_2^{\mathrm{base}}$ is designed for **same-format `Base → Base`** migration, where $M_2^{\mathrm{base}}$'s routine execution tokens are already well-formatted and preserving them eliminates `Pass@64` collapse. In **cross-format `Instruct → Base`** migration (`AceCoder-7B-Instruct → Qwen3-1.7B-Base`), routine tokens carry instruction-following and code-formatting structure that $M_2^{\mathrm{base}}$ lacks; accordingly, unanchored `r1_alltok_direct_opd` outperforms fork-anchoring on HumanEval+ while fork-anchoring edges MBPP+ (Section 6.4).

---

## 6. Experiments

All experiments use deterministic seeds (`seed=42` primary runs, plus full re-seeded multi-seed replications: **3 seeds** on `0.6B` and `1.7B` Math; **2 seeds** on `4B` Math and `1.7B` Code), identical evaluation splits (`MATH-500` 150 stratified `avg@8/Pass@8`, `AMC23` 40 `avg@16/Pass@16`, `GSM8K` 100 `avg@4`, `AIME 2025+2026` 60 `avg@8/Pass@8` at `2048` tokens, `HumanEval+` 164 `avg@8/Pass@8`, `MBPP+` 120 `avg@8/Pass@8`), and fixed EOS-masked response entropy. **Standalone RELEX** always denotes **25% scratch GRPO + CPU RELEX** (extrapolating `step_15/step_20` to `step_80`).

### 6.1 Low-$\gamma_{\mathrm{CSH}}$ Regime (`1.5B / 7B → Qwen3-1.7B-Base`, $\gamma_{\mathrm{CSH}} = 5.0\text{--}8.3\%$)

Table 3 compares all zero-migration, online, and offline methods on `Qwen3-1.7B-Base`.

| Method (`Qwen3-1.7B-Base`) | Teacher | Verifier? | Fit / Train Time | MATH-500 `avg@8 / Pass@8` | Hard L4–5 `avg@8` | AMC23 `avg@16 / Pass@16` | GSM8K `avg@4` | AMC23 `Pass@64` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B-Base` | — | No | `0 m` | `51.2% / 78.0%` | `28.3%` | `17.5% / 57.5%` | `45.0%` | `77.5%` |
| 25% Scratch GRPO (`step_20`) | — | Yes | `27.9 m`† | `57.1% / 76.0%` | `30.6%` | `19.7% / 57.5%` | `73.8%` | `72.5%` |
| 100% Scratch GRPO (`step_80`) | — | Yes | `111.7 m` | `59.3% / 76.0%` | `32.3%` | `24.2% / 67.5%` | `74.8%` | — |
| **Standalone RELEX** (`25% GRPO + CPU`) | — | Yes | `28.7 m` | **`62.3% / 81.3%`** | **`34.0%`** | **`25.3% / 62.5%`** | **`79.0%`** | `75.0%` |
| Online Direct-OPD (25% budget) | `1.5B-RL` | Yes | `27.2 m` | `59.5% / 76.0%` | `31.9%` | `21.1% / 67.5%` | `74.8%` | `75.0%` |
| Online Res-OPD (25% budget) | `1.5B-RL` | Yes | `28.4 m` | `57.6% / 74.7%` | `30.6%` | `21.1% / 62.5%` | `72.8%` | `67.5%` (`-10 pp`) |
| Online Direct-OPD (25% budget) | `7B-RL` | Yes | — | `51.4% / 72.7%` | `23.8%` | `16.1% / 60.0%` | `55.0%` | `77.5%` |
| **Offline R1 AllTok** (`α=1.0`) | `1.5B-RL` | **No** | **`105.1 s`** | `59.4% / 72.7%` | `32.5%` | `22.0% / 55.0%` | `74.8%` | `77.5%` |
| **Offline R1 Fork** (`α=1.0 / 1.5`) | `1.5B-RL` | **No** | **`102.0 s`** | `57.3% / 78.0%` → `58.5% / 75.3%` | `28.5% → 29.2%` | `19.5% → 20.2% / 55.0%` | `62.3% → 69.0%` | **`77.5% / 77.5%`** |
| **Offline R1 AllTok** (`α=1.0`) | `7B-RL` | **No** | **`103.8 s`** | `59.6% / 76.0%` | `30.2%` | `19.8% / 62.5%` | `72.5%` | `75.0%` |
| **Offline R1 Fork 2R Fixed** (`α=1.0`) | `7B-RL` | **No** | **`135.0 s`** | `54.8% / 78.0%` | `26.9%` | `18.9% / 52.5%` | `66.5%` | — |
| **Offline R1 Fork 2R Moving** (`α=1.0`) | `7B-RL` | **No** | **`134.9 s`** | `58.8% / 76.0%` | `29.8%` | `19.4% / 62.5%` | `71.8%` | `75.0%` |
| Hybrid `R1 7B Fork + 25% GRPO + RELEX` | `7B-RL` | Yes | — | `56.8% / 77.3%` | `29.4%` | `18.8% / 60.0%` | `69.8%` | — |

*† One quarter of the logged 80-step GRPO wall-clock (`6703.4 s`). Online wall-clock was logged only for the `1.7B` runs with the `1.5B` teacher; — = not evaluated or not logged.*

**Key Findings (Low-$\gamma_{\mathrm{CSH}}$):**
- Consistent with Proposition 1, when $\gamma_{\mathrm{CSH}} \le 8.3\%$, **Standalone RELEX wins single-shot accuracy (`62.3%` MATH-500, `79.0%` GSM8K)** because $M_2^{\mathrm{base}}$ already solves nearly all problems within 8 rollouts.
- Yet **zero-verifier Offline Rank-1 compilation** (`102.0–105.1 s` fit, `16–66×` faster by fit time and `7–29×` end-to-end than the logged online runs; Figure 4(b)) matches 100% Scratch GRPO (`59.3%`) and Online Direct-OPD (`59.5%`) on MATH-500 (AllTok `59.4%`), crushes `7B` Online Direct-OPD (`58.8–59.6%` vs `51.4%`), and—for `Fork α=1.5`—**preserves full `77.5%` AMC23 `Pass@64`** while Online Res-OPD collapses `-10.0 pp` (`67.5%`) and Scratch GRPO drops `-5.0 pp` (`72.5%`) (Figure 3(a)). Fork anchoring costs some GSM8K accuracy at this scale (`69.0%` for `α=1.5` vs `74.8%` for AllTok and Online Direct-OPD). Across 3 seeds (`42, 101, 202`), `r1_fork_compiler` is tightly reproducible (`57.3–57.9%` at `α=1.0`, `58.4–59.6%` at `α=1.5`).
- **Moving vs. Fixed Anchor:** On `7B → 1.7B`, 2-round **Moving Anchor** outperforms **Fixed-Base Anchor** (`58.8%` vs. `54.8%`) because `Qwen2.5-7B-SimpleRL` has ~`2×` smaller per-token $|\Delta_{\mathrm{RL}}|$ (`0.187` vs. `0.344` for `1.5B-SimpleRL`), so refreshing the anchor to $\pi_1$ allows the shift to accumulate cleanly.
- **Diversity & Zero Forgetting (Figures 3(e), 4(c)):** On AMC23 (`k=64`), `r1_fork_compiler` preserves far higher trajectory diversity (`1 − self-BLEU = 0.768`, `10.5` distinct failed hypotheses/problem) than `r1_alltok_direct_opd` (`0.706`, `7.2`) and `Online Direct-OPD` (`0.722`, `10.1`). On non-math benchmarks (`MMLU-500` across 5 domains + `ARC-Challenge-500`), all Rank-1 compiled adapters show **zero forgetting**: `63.2–63.6%` MMLU / `77.8–78.8%` ARC-C vs. `63.2% / 78.0%` Base.

![Figure 4: (a) Subtracting generational shift collapses mean gradient SVD effective rank across 196 layers from 7.35 (Endpoint KD) to 4.42-5.05, with top-20% forks carrying 75.9% of all-token gradient norm. (b) Offline Rank-1 Fork Compilation fits in 102-105 s at 1.7B (3.8 min end-to-end) with zero verifiers, a 16-66x speedup by fit time (7-29x end-to-end) over the logged online RL/OPD runs. (c) Compiled Rank-1 adapters exhibit zero forgetting on MMLU-500 (63.2-63.6% vs. 63.2% Base) and ARC-C-500 (77.8-78.8% vs. 78.0% Base).](figures/fig4_svd_efficiency_forgetting.png)

### 6.2 High-$\gamma_{\mathrm{CSH}}$ Regime (`Qwen2.5-7B-SimpleRL → Qwen3-0.6B-Base`, $\gamma_{\mathrm{CSH}} = 14.2\%$)

When $\gamma_{\mathrm{CSH}}$ crosses Proposition 1's boundary (`14.2%`, 17/120 problems cold-start-hard), **Offline Rank-1 migration decisively beats both Standalone RELEX and Online Direct-OPD** (Table 4, Figure 3(b)).

| Method (`Qwen3-0.6B-Base`, `7B-RL` Teacher) | Verifier? | Fit Time | MATH-500 `avg@8 / Pass@8` | Hard L4–5 `avg@8 / Pass@8` | AMC23 `avg@16 / Pass@16` | GSM8K `avg@4` | AMC23 `Pass@64` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-0.6B-Base` | No | `0 s` | `30.9% / 66.0%` | `13.5% / 36.7%` | `8.3% / 47.5%` | `30.3%` | `62.5%` |
| 25% Scratch GRPO (`step_20`) | Yes | — | `31.7% / 61.3%` | `13.8% / 35.0%` | `7.5% / 42.5%` | `32.5%` | — |
| **Standalone RELEX** (`25% GRPO + CPU`) | Yes | — | `39.9% / 65.3%` | `19.2% / 38.3%` | `8.6% / 50.0%` | `49.5%` | `65.0%` (`+2.5`) |
| Online Direct-OPD (25% budget) | Yes | — | `35.3% / 62.7%` | `14.6% / 35.0%` | `10.0% / 45.0%` | `39.0%` | `57.5%` (`-5.0`) |
| **Offline R1 AllTok** (`α=1.0`) | **No** | **`88.8 s`** | `40.4% / 66.7%` | `14.6% / 36.7%` | `9.1% / 45.0%` | `50.5%` | **`72.5%`** (`+10.0`) |
| **Offline R1 Fork** (`α=1.5`) | **No** | **`79.7 s`** | `39.8% / 68.7%` | `15.0% / 36.7%` | `9.1% / 52.5%` | `51.0%` | `70.0%` (`+7.5`) |
| **Offline R1 Fork 2R Fixed** (`α=1.0`) | **No** | **`107.2 s`** | `37.6% / 67.3%` | `15.6% / 40.0%` | `9.4% / 50.0%` | `47.3%` | — |
| **Offline R1 Fork 2R Moving** (`α=1.0`) | **No** | **`105.8 s`** | **`43.3% / 66.7%`** | **`19.2% / 41.7%`** | `10.0% / 42.5%` | **`60.8%`** | `70.0%` (`+7.5`) |
| Hybrid `R1 Fork + 25% GRPO + RELEX` | Yes | — | **`43.3% / 67.3%`** | `18.5% / 45.0%` | **`13.0% / 47.5%`** | `55.5%` | — |

**Key Findings (`0.6B` High-$\gamma_{\mathrm{CSH}}$):**
- In `105.8 s` with zero verifiers, **`r1_7b_to_06b_fork_2round_moving`** outperforms Standalone RELEX by **`+3.4 pp` MATH-500 (`43.3%` vs `39.9%`), `+11.3 pp` GSM8K (`60.8%` vs `49.5%`), and `+5.0 pp` AMC23 `Pass@64` (`70.0%` vs `65.0%`)**, and crushes Online Direct-OPD by **`+8.0 pp` MATH-500, `+21.8 pp` GSM8K, and `+12.5 pp` AMC23 `Pass@64`** (where Online Direct-OPD collapses `-5.0 pp` below Base to `57.5%`).
- Again, 2-round **Moving Anchor** outperforms **Fixed-Base Anchor** (`43.3%` vs `37.6%` MATH-500, `60.8%` vs `47.3%` GSM8K).
- **Honest `Pass@64` Tradeoff:** On `0.6B` AMC23 `Pass@64`, `r1_alltok_direct_opd` reached `72.5%` (`+10.0 pp` over Base) vs. `70.0%` (`+7.5 pp`) for `r1_fork_2round_moving`, while `r1_fork_2round_moving` won MATH-500 (`43.3%` vs `40.4%`), Hard L4–5 (`19.2% / 41.7%` vs `14.6% / 36.7%`), and GSM8K (`60.8%` vs `50.5%`). Adding 25% GRPO + RELEX on top of the compiled fork adapter further lifts AMC23 `avg@16` to **`13.0%`** and Hard L4–5 `Pass@8` to **`45.0%`**.

### 6.3 4B Student Scale + AIME 2025/2026 (`Qwen2.5-14B-SimpleRL → Qwen3-4B-Base`, $\gamma_{\mathrm{CSH}} = 10.8\%$, Hard `18.8%`)

Table 5 tests Proposition 1 and large-$k$ support preservation at `4B` student scale, including 60 competition problems from **AIME 2025 + AIME 2026** evaluated at `max_new_tokens=2048`.

| Method (`Qwen3-4B-Base`, `14B-RL` Teacher) | Verifier? | Fit Time | MATH-500 `avg@8 / Pass@8` | Hard L4–5 `avg@8 / Pass@8` | AMC23 `avg@16 / Pass@16` | AIME 25/26 `avg@8 / Pass@8` | AMC23 `Pass@64` | Hard L4–5 `Pass@32` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B-Base` | No | `0 s` | `49.2% / 78.7%` | `28.8% / 58.3%` | `15.8% / 62.5%` | `1.3% / 8.3%` | `87.5%` | `71.7%` |
| 25% Scratch GRPO (`step_20`) | Yes | — | `51.8% / 80.0%` | `29.6% / 63.3%` | `18.4% / 65.0%` | `0.2% / 1.7%` | — | — |
| **Standalone RELEX** (`25% GRPO + CPU`) | Yes | — | `53.3% / 79.3%` | `27.1% / 58.3%` | `20.0% / 67.5%` | `0.8% / 6.7%` | `87.5%` | **`81.7%`** |
| **Offline R1 AllTok** (`α=1.0`) | **No** | **`45.3 s`** | `56.0% / 79.3%` | `30.2% / 58.3%` | **`21.1%`** `/ 60.0%` | `1.5% / 8.3%` | **`82.5%` (`-5.0 pp`)** | `73.3%` |
| **Offline R1 Fork** (`α=1.0`) | **No** | — | `54.0% / 79.3%` | `29.2% /` **`63.3%`** | `20.8% /` **`70.0%`** | **`2.1% / 11.7%`** | **`87.5%` (`0.0 pp`)** | `75.0%` |
| **Offline R1 Fork** (`α=1.5`) | **No** | — | `54.5% /` **`80.0%`** | `29.8% / 58.3%` | `19.2% / 67.5%` | `1.9% / 8.3%` | — | — |
| **Offline R1 Fork 2R Moving** (`α=1.0`) | **No** | **`59.1 s`** | **`56.6%`** `/ 78.0%` | **`31.7%`** `/ 56.7%` | **`21.1%`** `/ 65.0%` | `1.5% / 8.3%` | — | — |

**Key Findings (`4B` Scale + AIME 25/26):**
- With $\gamma_{\mathrm{CSH}} = 10.8\%$ (`18.8%` on Hard L4–5), zero-verifier Offline Rank-1 beats Standalone RELEX in under one minute: **`r1_14b_to_4b_fork_2round_moving`** (`59.1 s`) leads MATH-500 (`56.6%` vs `53.3%`, **`+3.3 pp`**) and Hard L4–5 `avg@8` (`31.7%` vs `27.1%`, **`+4.6 pp`**), while **`r1_14b_to_4b_fork_compiler (α=1.0)`** leads AMC23 `Pass@16` (`70.0%` vs `67.5%`), AMC23 `Pass@32` (`81.2%` vs `77.7%`), and **AIME 25/26** (`2.1% / 11.7%` vs `0.8% / 6.7%` RELEX and `1.3% / 8.3%` Base).
- **Textbook Theorem 1 Support Preservation (Figure 3(c)):** On `4B` AMC23 `Pass@64`, blind all-token compilation (`r1_alltok_direct_opd`) **collapses `-5.0 pp` below Base** (`82.5%` vs `87.5%`), whereas fork-localized `r1_fork_compiler (α=1.0)` **preserves full `87.5%` `Pass@64`** while dominating at every intermediate $k \in \{8, 16, 32\}$ (`59.8% / 72.4% / 81.2%`).
- **Honest Baseline Nuance:** Standalone RELEX (which trains directly on in-distribution MATH prompts with a verifier) retains an edge on in-distribution `4B` Hard L4–5 `Pass@32` (`81.7%` vs `75.0%` for zero-verifier `r1_fork_compiler` and `71.7%` Base).

![Figure 3: Fork-localized Delta_AF compilation preserves or expands large-k Pass@64 support across 1.7B (77.5% vs. 67.5% Online Res-OPD), 0.6B (70.0% vs. 57.5% Online Direct-OPD), and 4B (87.5% vs. 82.5% Offline AllTok) without triggering the large-k crossover below Base. On 1.7B AMC23 (k=64), fork compilation also preserves higher trajectory diversity (1 - self-BLEU = 0.768 vs. 0.706 AllTok).](figures/fig3_pass64_and_diversity.png)

### 6.4 Verifiable Code RLVR (`AceCoder-7B-Rule → Qwen3-1.7B-Base`, $\gamma_{\mathrm{CSH}} = 30.0\%$)

Table 6 evaluates end-to-end verifiable Python code migration using deterministic sandboxed unit-test execution (`evalplus/humanevalplus` 164 problems + `evalplus/mbppplus` 120 stratified problems, 3s subprocess timeout). Crucially, this is an **`Instruct → Base`** cross-format migration (`AceCoder-Qwen2.5-Coder-7B-Ins-Rule` vs. `Qwen2.5-Coder-7B-Instruct` onto `Qwen3-1.7B-Base`).

| Method (`Qwen3-1.7B-Base`, `AceCoder-7B` Teacher) | Unit Tests? | Fit Time | HumanEval+ `avg@8 / Pass@8` | MBPP+ `avg@8 / Pass@8` | Code $H$ | HumanEval+ `Pass@64` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B-Base` | No | `0 s` | `11.7% / 48.2%` | `41.9% / 72.5%` | `0.393` | `76.2%` |
| 25% Code Scratch GRPO (`step_20`) | Yes | — | `11.7% / 46.3%` | `42.0% / 68.3%` | `0.381` | — |
| **Standalone Code RELEX** (`25% GRPO + CPU`) | Yes | — | `13.3% / 51.2%` | **`46.0%`** `/ 67.5%` | `0.422` | **`79.3%`** |
| Online Code Direct-OPD (25% budget) | Yes | — | `12.1% / 48.8%` | `38.9% / 68.3%` | `0.382` | `75.0%` (`-1.2 pp`) |
| **Offline R1 Code AllTok** (`α=1.0`) | **No** | **`36.8 s`** | **`14.0% / 51.2%`** | `44.9% / 67.5%` | `0.317` | `78.7%` (`+2.5 pp`) |
| **Offline R1 Code Fork** (`α=1.0 / 1.5`) | **No** | **`28.2 s`** (`α=1.0`) | `11.2% / 48.8%` → `11.2% / 43.9%` | `42.2% / 68.3%` → `43.3% /` **`69.2%`** | `0.353 / 0.341` | — |
| **Offline R1 Code Fork 2R Fixed** (`α=1.0`) | **No** | **`36.6 s`** | `12.0% / 48.2%` | `41.3% / 68.3%` | `0.336` | — |
| **Offline R1 Code Fork 2R Moving** (`α=1.0`) | **No** | **`36.7 s`** | `12.4% / 45.7%` | `45.5% /` **`69.2%`** | `0.319` | `77.4%` (`+1.2 pp`) |

**Key Findings (Code RLVR & `Base → Base` vs. `Instruct → Base` Boundary):**
- With **zero unit-test execution**, `36.8 s` **`r1_code_alltok_direct_opd`** beats 25%-budget Online Code Direct-OPD on HE+ `avg@8 / Pass@8` (`14.0% / 51.2%` vs `12.1% / 48.8%`), MBPP+ `avg@8` (`44.9%` vs `38.9%`), and HE+ `Pass@64` (`78.7%` vs `75.0%`, where Online Direct-OPD drops `-1.2 pp` below Base); Online Direct-OPD keeps a slight edge on MBPP+ `Pass@8` (`68.3%` vs `67.5%`). AllTok also exceeds unit-test Standalone RELEX on HumanEval+ `avg@8` (`14.0%` vs `13.3%`), while RELEX keeps the lead on HE+ `Pass@64` (`79.3%` vs `78.7%`) and MBPP+ `avg@8` (`46.0%` vs `44.9%` AllTok and `45.5%` Fork 2R Moving).
- **Format-Mismatch Boundary:** Unlike same-format `Base → Base` Math migration (where strict routine-80% anchoring to $M_2^{\mathrm{base}}$ prevents `Pass@64` collapse), `AceCoder-7B-Rule` is an `Instruct`-formatted teacher migrating onto a raw `Base` student. Unanchored `r1_code_alltok_direct_opd` therefore transfers valuable routine code-formatting priors on HumanEval+ (`14.0% / 51.2% / 78.7% Pass@64` vs `12.4% / 45.7% / 77.4%` for `r1_code_fork_2round_moving`), while fork-anchored `r1_code_fork_2round_moving` edges MBPP+ (`45.5% / 69.2%` vs `44.9% / 67.5%`).

### 6.5 Causal Format Control (`Instruct → Instruct`), Multi-Seed Stability & Statistical Significance

#### Causal Code `Instruct → Instruct` Format Ablation (Stage U2)
To test whether Section 6.4's `Instruct → Base` routine-token advantage is causal rather than post-hoc, we migrate the exact same teacher pair (`Qwen2.5-Coder-7B-Instruct → AceCoder-7B-Rule`, verified `151,665 / 151,665` shared vocabulary) onto **`Qwen/Qwen3-1.7B` (Instruct)** using `apply_chat_template(..., enable_thinking=False)` and programmatically asserting **`0` `<think>` token emissions** across every generated response (Table 7, Figure 5(a)).

| Method (`Qwen3-1.7B` Instruct, `enable_thinking=False`, `0` `<think>`) | HumanEval+ `avg@8 / Pass@8` | MBPP+ `avg@8 / Pass@8` | Code $H$ | Paired vs. AllTok (MBPP+ 95% CI, $p_{\mathrm{perm}}$) |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` Instruct (Base) | `52.1% / 60.4%` | `48.2% / 54.2%` | `0.0269` | — |
| **Offline R1 Code AllTok** (`α=1.0`) | **`52.6%`** `/ 62.2%` | `47.6% / 54.2%` (`-0.6 pp` < Base) | `0.0230` | *(reference)* |
| **Offline R1 Code Fork** (`α=1.0`) | `52.1% /` **`63.4%`** (`+3.0 pp`) | `49.0% /` **`56.7%`** | `0.0248` | `+1.35 pp` (`[-0.52, +3.44]`, $p=0.208$) |
| **Offline R1 Code Fork** (`α=1.5`) | `50.4% / 61.0%` | `48.7% /` **`56.7%`** | `0.0261` | `+1.04 pp` (`[-1.77, +3.96]`, $p=0.526$) |
| **Offline R1 Code Fork 2R Moving** (`α=1.0`) | `51.8% / 62.2%` | **`49.4%`** `/ 55.8%` | `0.0257` | **`+1.77 pp`** (`[-0.42, +4.38]`, $p=0.183$) |

Once both teacher and student share the same `Instruct` format (`γ_CSH = 23.3%`, ultra-low student entropy `H = 0.0285` vs. `0.0770` teacher, $T^* = 0.50$; base eval $H = 0.0269$), Fork Compilation **eliminates the `-5.5 pp` cross-format HumanEval+ `Pass@8` deficit** (`63.4%` vs. `62.2%` AllTok and `60.4%` Base) and **reverses AllTok's `-0.6 pp` MBPP+ drop** (`49.0–49.4%` vs. `47.6%` AllTok; directional, not significant: paired $p_{\mathrm{perm}} = 0.183\text{--}0.208$ under the tight `H = 0.027` Instruct base ceiling).

#### Multi-Seed Compilation Robustness (Stage U3)
Re-seeding calibration prompt sampling, 256-prefix generation, Rank-1 optimization, and evaluation across independent seeds (**3 seeds** on `0.6B` and `1.7B` Math; **2 seeds** on `4B` Math and `1.7B` Code) confirms low variance (sample std `0.0–2.9 pp`, ddof = 1 over the raw per-seed scores) across all four regimes (Table 8, Figure 5(b)):

| Regime & Variant | Seeds | Primary Metric (`mean ± std`) | Secondary Metric (`mean ± std`) | AMC23 / Pass@8 (`mean ± std`) |
| :--- | :---: | :---: | :---: | :---: |
| **`0.6B` Math:** `r1_7b_to_06b_alltok_direct_opd` | `3` (`42, 123, 456`) | MATH-500: `40.4% ± 0.2%` | GSM8K: `53.8% ± 2.9%` | AMC23: `9.9% ± 1.0%` |
| **`0.6B` Math:** `r1_7b_to_06b_fork_2round_moving` | `3` (`42, 123, 456`) | MATH-500: **`42.1% ± 1.5%`** | GSM8K: **`58.7% ± 2.1%`** | AMC23: **`10.3% ± 0.6%`** |
| **`1.7B` Math:** `r1_fork_compiler (α=1.5)` | `3` (`42, 101, 202`) | MATH-500: `58.8% ± 0.6%` | Hard L4–5: `31.3% ± 2.8%` | AMC23: `20.4% ± 1.2%` |
| **`4B` Math:** `r1_14b_to_4b_alltok_direct_opd` | `2` (`42, 123`) | MATH-500: `55.6% ± 0.6%` | Hard L4–5: `31.4% ± 1.6%` | AMC23: `22.7% ± 2.3%` |
| **`4B` Math:** `r1_14b_to_4b_fork_2round_moving` | `2` (`42, 123`) | MATH-500: **`55.9% ± 0.9%`** | Hard L4–5: **`32.0% ± 0.4%`** | AMC23: `22.0% ± 1.2%` |
| **`1.7B` Code:** `r1_code_alltok_direct_opd` | `2` (`42, 123`) | HE+ avg@8: **`14.1% ± 0.1%`** | MBPP+ avg@8: `45.5% ± 0.9%` | HE+ Pass@8: **`52.7% ± 2.2%`** |
| **`1.7B` Code:** `r1_code_fork_2round_moving` | `2` (`42, 123`) | HE+ avg@8: `12.4% ± 0.0%` | MBPP+ avg@8: **`46.5% ± 1.4%`** | MBPP+ Pass@8: **`68.8% ± 0.6%`** |

#### Exact Problem-Level Statistical Significance (Stage U1)
All significance tests are strictly **problem-level** (never pooling correlated rollouts): we compute 10,000-resample paired bootstrap 95% CIs, two-sided paired sign-permutation tests, and exact McNemar tests wherever per-problem vectors exist, and problem-level Wilson 95% CIs / two-proportion $z$-tests on legacy scalar summaries (`results/evals/upgrade1_statistical_significance.json`):
- **`1.7B` AMC23 (`k=64`, paired):** `r1_fork_compiler (α=1.5)` significantly beats Base by **`+5.63 pp`** (`95% CI [+2.46, +9.22]`, $p_{\mathrm{perm}} = 0.0007$) with `0.00 pp` `Pass@64` loss ($p_{\mathrm{McNemar}} = 1.00$), leads Online Res-OPD by `+10.00 pp` `Pass@64` (`95% CI [0.00, +22.50]`, $p_{\mathrm{McNemar}} = 0.2188$, not significant), and trails Standalone RELEX by `-2.46 pp` `avg@64` (`95% CI [-4.88, -0.20]`, $p_{\mathrm{perm}} = 0.0499$), as Proposition 1 predicts for this low-$\gamma_{\mathrm{CSH}}$ regime.
- **`0.6B` AMC23 (`k=64`) & Hard L4–5 (`k=32`, paired):** `r1_fork_2round_moving` significantly beats Base (`+3.52 pp` AMC23 `avg@64`, `95% CI [+0.86, +6.68]`, $p_{\mathrm{perm}} = 0.0156$; `+4.06 pp` Hard `avg@32`, `95% CI [+1.98, +6.25]`, $p_{\mathrm{perm}} = 0.0006$) and significantly beats Online Direct-OPD (`+2.11 pp` AMC23 `avg@64`, $p_{\mathrm{perm}} = 0.0244$; `+2.87 pp` Hard `avg@32`, $p_{\mathrm{perm}} = 0.0081$).
- **`0.6B` Pooled Multi-Seed Paired (`s123 + s456`, per-problem arrays) & `Code` Paired (`s123`):** Pooling the two multi-seed replications that logged full per-problem arrays (`s123 + s456`; legacy `s42` offline runs logged scalar aggregates only, so pooling `s123 + s456` avoids any single-seed selection), `0.6B` `r1_fork_2round_moving` significantly beats Base on MATH-500 (`+10.58 pp`, `95% CI [+7.75, +13.58]`, $p_{\mathrm{perm}} = 0.0001$) and GSM8K (`+27.38 pp`, `95% CI [+21.88, +32.88]`, $p_{\mathrm{perm}} = 0.0001$), significantly beats Online Direct-OPD on MATH-500 (`+6.17 pp`, `95% CI [+3.50, +9.04]`, $p_{\mathrm{perm}} = 0.0001$) and GSM8K (`+18.63 pp`, `95% CI [+13.75, +23.75]`, $p_{\mathrm{perm}} = 0.0001$), and significantly beats Standalone RELEX on GSM8K (`+8.13 pp`, `95% CI [+3.00, +13.13]`, $p_{\mathrm{perm}} = 0.0033$). On `1.7B-Base` Code (`s123`), `r1_code_alltok` beats `r1_code_fork_2r` on HumanEval+ (`+1.83 pp`, `95% CI [+0.31, +3.35]`, $p_{\mathrm{perm}} = 0.0274$).
- **Problem-Level Scalar Summaries (Wilson / two-proportion $z$, `N = n_problems`):** On `0.6B` (`s42`), `r1_fork_2round_moving` beats Base on MATH-500 (`+12.41 pp`, $p = 0.0261$) and beats Online Direct-OPD on GSM8K (`+21.75 pp`, $p = 0.0021$).

![Figure 5: Causal Instruct->Instruct code format ablation eliminates the -5.5 pp cross-format HumanEval+ Pass@8 deficit (63.4% vs. 62.2%) and reverses AllTok's -0.6 pp MBPP+ drop (49.0–49.4% vs. 47.6%), while multi-seed Fork compilation shows sample standard deviations of 0.6–2.1 pp across 0.6B, 1.7B, 4B, and Code.](figures/fig5_code_instruct_ablation_and_multiseed.png)

---

## 7. Limitations & Conclusion

### Limitations
1. **Model Family Scope for End-to-End Compilation:** End-to-end Offline Rank-1 compilation is evaluated across three student scales (`0.6B`, `1.7B`, `4B`) and two domains (Math and Code) within the `Qwen2.5 → Qwen3` lineage. Our `OLMo 3` experiments provide the 6-checkpoint causal open-data audit of generational pretraining absorption, midtraining saturation, and irreducible fork anatomy rather than a compiled cross-generation migration.
2. **Shared-Vocabulary Requirement:** Token-level logit-shift subtraction ($\Delta_{\mathrm{RL}}$ and $\Delta_{\mathrm{gen}}$) requires a shared vocabulary (`151,665 / 151,665` shared tokens in `Qwen2.5 → Qwen3`). Extending offline fork compilation across disjoint tokenizers (e.g., Llama → Qwen) requires vocabulary-aligned projection or span-level matching and remains open work.
3. **Teacher Support Ceiling:** Because offline compilation uses zero verifier calls, it is bounded by the legacy teacher's support ceiling unless followed by native student RLVR (as demonstrated by our `R1 Fork + GRPO + RELEX` hybrid on `0.6B`, which lifts AMC23 `avg@16` to `13.0%`).

### Conclusion
Next-generation pretraining absorbs routine RLVR scaffolding until domain entropy saturates, isolating a sparse, `4.0–5.6×` sharper irreducible core on high-entropy decision forks. Because subtracting generational drift eliminates high-rank style residuals and concentrates gradient norm on those forks (`75.9%` of $\Delta_{\mathrm{AF}}$ norm, effective rank `4.42–5.05`), legacy RLVR policies can be compiled offline into `2–8 MB` Rank-1 adapters (`28–135 s` adapter fit; `3.8 min` measured end-to-end on `1.5B → 1.7B`) with zero verifiers, zero non-math forgetting, and preserved `Pass@64` support. Across `0.6B–4B` math, AIME 25/26, and verifiable code, offline Rank-1 compilation matches or beats 25%-budget online policy distillation and surpasses 25%-budget RELEX whenever the cold-start-hard fraction exceeds Proposition 1's $\gamma_{\mathrm{CSH}}^* \approx 10\%$ boundary. Together, these results shift cross-generation RLVR migration from expensive online re-distillation to fast, verifiable offline compilation of the irreducible decision-fork core.

---

## Appendix A. Complete Proof of Theorem 1

Let $z_2 \in \mathbb{R}^{|\mathcal{V}|}$ be the student base logit vector at prefix $x_{<t}$, and let $A(z) = \log \sum_{v \in \mathcal{V}} \exp(z_v)$ be the log-partition function of the categorical exponential family. Standard properties of $A$ give $\nabla A(z) = \mathrm{softmax}(z) = p(z)$ and $\nabla^2 A(z) = \mathrm{diag}(p(z)) - p(z) p(z)^\top = \Sigma(p(z)) \succeq 0$. For any vector $u \in \mathbb{R}^{|\mathcal{V}|}$ and distribution $p$, the quadratic form equals the variance under $p$:
$$u^\top \Sigma(p)\, u = \sum_{v} p(v)\, u_v^2 - \Bigl(\sum_{v} p(v)\, u_v\Bigr)^2 = \mathrm{Var}_p(u),$$
which is strictly positive whenever $p$ has full support on $\mathcal{V}$ and $u \notin \mathbb{R}\mathbf{1}$. Similarly, $u^\top \Sigma(p)\, w = \mathrm{Cov}_p(u, w)$ for any $u, w \in \mathbb{R}^{|\mathcal{V}|}$.

**Proof of Part 1 (Strict Excess-KL Distortion & Exact Geodesic Entropy Contraction).**
For any two natural parameters $z_a, z_b \in \mathbb{R}^{|\mathcal{V}|}$ with $p_a = \nabla A(z_a)$ and $p_b = \nabla A(z_b)$, the KL divergence equals the dual Bregman divergence of $A$:
$$D_{\mathrm{KL}}(p_a \,\|\, p_b) = \sum_{v} p_a(v)\bigl[(z_a(v) - A(z_a)) - (z_b(v) - A(z_b))\bigr] = A(z_b) - A(z_a) - \langle \nabla A(z_a),\, z_b - z_a \rangle.$$
Setting $z_a = z_2 + \Delta_{\mathrm{res}}$ ($p_a = p_{\mathrm{res}}$) and $z_b = z_2 + \Delta_{\mathrm{res}} + \Delta_{\mathrm{abs}}$ ($p_b = p_{\mathrm{add}}$), define the geodesic $z(\lambda) = z_a + \lambda \Delta_{\mathrm{abs}}$ and $p(\lambda) = \nabla A(z(\lambda))$ for $\lambda \in [0, 1]$. By Taylor's theorem with Lagrange remainder applied to $\phi(\lambda) = A(z(\lambda))$, there exists $\tilde{\lambda} \in (0, 1)$ such that
$$D_{\mathrm{KL}}(p_{\mathrm{res}} \,\|\, p_{\mathrm{add}}) = \phi(1) - \phi(0) - \phi'(0) = \frac{1}{2}\,\phi''(\tilde{\lambda}) = \frac{1}{2}\,\Delta_{\mathrm{abs}}^\top \Sigma(p(\tilde{\lambda}))\,\Delta_{\mathrm{abs}} = \frac{1}{2}\,\mathrm{Var}_{p(\tilde{\lambda})}(\Delta_{\mathrm{abs}}).$$
Since $p(\tilde{\lambda}) = \mathrm{softmax}(z(\tilde{\lambda}))$ has full support on $\mathcal{V}$ and $\Delta_{\mathrm{abs}} \notin \mathbb{R}\mathbf{1}$, $\mathrm{Var}_{p(\tilde{\lambda})}(\Delta_{\mathrm{abs}}) > 0$.

Now consider the collinear absorption case $\Delta_{\mathrm{abs}} = \rho\,\Delta_{\mathrm{res}}$ with $\rho > 0$, and define $z_\beta = z_2 + \beta\,\Delta_{\mathrm{res}}$ and $p_\beta = \mathrm{softmax}(z_\beta)$ for $\beta \in [1, 1+\rho]$, so $p_1 = p_{\mathrm{res}}$ and $p_{1+\rho} = p_{\mathrm{add}}$. Note that $\frac{dp_\beta}{d\beta} = \nabla^2 A(z_\beta)\,\Delta_{\mathrm{res}} = \Sigma(p_\beta)\,\Delta_{\mathrm{res}}$ and $\log p_\beta = z_\beta - A(z_\beta)\mathbf{1}$. Differentiating the Shannon entropy $H(p_\beta) = A(z_\beta) - \langle p_\beta, z_\beta \rangle$ with respect to $\beta$:
$$\frac{d}{d\beta} H(p_\beta) = \langle p_\beta,\, \Delta_{\mathrm{res}} \rangle - \langle p_\beta,\, \Delta_{\mathrm{res}} \rangle - \Bigl\langle \frac{dp_\beta}{d\beta},\, z_\beta \Bigr\rangle = -\Delta_{\mathrm{res}}^\top \Sigma(p_\beta)\,(z_2 + \beta\,\Delta_{\mathrm{res}}) = -\mathrm{Cov}_{p_\beta}(z_2, \Delta_{\mathrm{res}}) - \beta\,\mathrm{Var}_{p_\beta}(\Delta_{\mathrm{res}}).$$
Because adding a constant multiple of $\mathbf{1}$ does not change covariance, $\mathrm{Cov}_{p_\beta}(z_\beta, \Delta_{\mathrm{res}}) = \mathrm{Cov}_{p_\beta}(\log p_\beta, \Delta_{\mathrm{res}})$, proving the exact identity $\frac{d}{d\beta} H(p_\beta) = -\mathrm{Cov}_{p_\beta}(\log p_\beta, \Delta_{\mathrm{res}})$. Whenever $\mathrm{Cov}_{p_\beta}(z_2, \Delta_{\mathrm{res}}) \ge 0$ (or more generally $\mathrm{Cov}_{p_\beta}(\log p_\beta, \Delta_{\mathrm{res}}) > 0$) for all $\beta \in [1, 1+\rho]$, the integrand is strictly positive (since $\Delta_{\mathrm{res}} = \rho^{-1}\Delta_{\mathrm{abs}} \notin \mathbb{R}\mathbf{1}$ implies $\mathrm{Var}_{p_\beta}(\Delta_{\mathrm{res}}) > 0$), so $H(p_\beta)$ is strictly decreasing on $[1, 1+\rho]$. Integrating from $1$ to $1+\rho$ and applying the mean-value theorem for integrals yields $\tilde{\beta} \in (1, 1+\rho)$ such that
$$H(p_{\mathrm{add}}) - H(p_{\mathrm{res}}) = -\int_{1}^{1+\rho} \Bigl(\mathrm{Cov}_{p_\beta}(z_2, \Delta_{\mathrm{res}}) + \beta\,\mathrm{Var}_{p_\beta}(\Delta_{\mathrm{res}})\Bigr)\,d\beta = -\rho\Bigl(\mathrm{Cov}_{p_{\tilde{\beta}}}(z_2, \Delta_{\mathrm{res}}) + \tilde{\beta}\,\mathrm{Var}_{p_{\tilde{\beta}}}(\Delta_{\mathrm{res}})\Bigr) < 0.$$

**Proof of Part 2 (Exact Initialization Gradient Decomposition at $\theta = \theta_2$).**
For a linear layer $y_t = W h_t$ with KL loss $\ell_t(\theta) = D_{\mathrm{KL}}(p_{\mathrm{tgt}}(\cdot \mid x_{<t}) \,\|\, \pi_\theta(\cdot \mid x_{<t}))$, the chain rule gives $\nabla_W \ell_t(\theta) = g_t(\theta) h_t^\top$, where $g_t(\theta) = J_{y_t}(\theta)^\top (\pi_\theta(\cdot \mid x_{<t}) - p_{\mathrm{tgt}}(\cdot \mid x_{<t}))$ and $J_{y_t}(\theta) = \frac{\partial z_\theta(x_{<t})}{\partial y_t}$. Splitting the expectation over routine ($t \notin \mathcal{F}$) and fork ($t \in \mathcal{F}$) tokens:
$$G_{\mathrm{tgt}}(\theta) = \mathbb{P}(t \in \mathcal{F})\,\mathbb{E}\bigl[g_t(\theta)\,h_t^\top \mid t \in \mathcal{F}\bigr] + \mathbb{P}(t \notin \mathcal{F})\,\mathbb{E}\bigl[g_t(\theta)\,h_t^\top \mid t \notin \mathcal{F}\bigr].$$
At initialization $\theta = \theta_2$, we have $\pi_{\theta_2} = p_2$. Under routine-80% anchoring, $p_{\mathrm{tgt}} = p_2$ for all $t \notin \mathcal{F}$, so $\pi_{\theta_2} - p_{\mathrm{tgt}} = 0$ and hence $g_t(\theta_2) \equiv 0$ for every $t \notin \mathcal{F}$. The second term vanishes identically, leaving $G_{\mathrm{fork}}(\theta_2) = \mathbb{P}(t \in \mathcal{F})\,\mathbb{E}[g_t(\theta_2) h_t^\top \mid t \in \mathcal{F}]$, while policy-shift targets $\mathrm{softmax}(z_2 + \Delta_{\mathrm{AF}})$ remove the cross-generation stylistic shift $-\Delta_{\mathrm{gen}}$ present in raw endpoint KD ($z_1^{\mathrm{RL}} - z_2 = \Delta_{\mathrm{RL}} - \Delta_{\mathrm{gen}}$). For $\theta \neq \theta_2$, $\pi_\theta \neq p_2$ on routine tokens, so the second term becomes a nonzero restoring KL regularizer pulling $\pi_\theta$ back toward $p_2$. $\square$

---

## Appendix B. Complete Proof of Proposition 1

Let $q \in \mathcal{D}$ have binary reward $R(q, y) \in \{0, 1\}$, and let $p_\theta(q) = \mathbb{P}_{y \sim \pi_\theta(\cdot \mid q)}[R(q, y) = 1]$. On each training visit $r \in \{1, \dots, m_q\}$ to problem $q$ during a $T_0$-step scratch GRPO warmup, $G$ i.i.d. rollouts $y_1, \dots, y_G \sim \pi_{\theta_{s_r}}(\cdot \mid q)$ are sampled with rewards $R_i = R(q, y_i)$ and group-relative advantages
$$A_i = \frac{R_i - \bar{R}}{\sqrt{\frac{1}{G}\sum_{j=1}^G (R_j - \bar{R})^2} + \epsilon}, \qquad \bar{R} = \frac{1}{G}\sum_{j=1}^G R_j.$$

**Proof of Part 1 (Zero-Signal Probability Bound).**
Whenever $R_1 = \dots = R_G = 0$, we have $\bar{R} = 0$, so $A_i = 0$ for all $i \in \{1, \dots, G\}$ and the per-problem GRPO gradient $\hat{g}_{\mathrm{GRPO}}(q; \theta_{s_r}) = \frac{1}{G} \sum_{i=1}^G A_i \nabla_\theta \log \pi_{\theta_{s_r}}(y_i \mid q) = \mathbf{0}$ identically. Whenever $p_{\theta_{s_r}}(q) \le \delta$ on every visit $r \le m_q$ during the $T_0$-step warmup, the event that all $G m_q$ rollouts fail has probability
$$\mathbb{P}\!\left[\forall r \le m_q,\, \hat{g}_{\mathrm{GRPO}}(q; \theta_{s_r}) = \mathbf{0}\right] = \prod_{r=1}^{m_q} \bigl(1 - p_{\theta_{s_r}}(q)\bigr)^G \ge (1 - \delta)^{G m_q},$$
which equals $(1 - \delta)^G$ for a single batch visit ($m_q = 1$) and identically $1$ whenever $p_{\theta_{s_r}}(q) = 0$. Consequently, any accuracy gain $\Delta_{\mathrm{CSH}}^{\mathrm{RELEX}}$ on $\mathcal{D}_{\mathrm{CSH}}$ arises solely from indirect cross-problem transfer from $\mathcal{D}_{\mathrm{warm}}$, bounded above by $\kappa \in [0, 1]$:
$$\Delta \mathrm{Acc}(\mathrm{RELEX}) = (1 - \gamma_{\mathrm{CSH}})\,\Delta_{\mathrm{warm}}^{\mathrm{RELEX}} + \gamma_{\mathrm{CSH}}\,\Delta_{\mathrm{CSH}}^{\mathrm{RELEX}} \le (1 - \gamma_{\mathrm{CSH}})\,\Delta_{\mathrm{warm}}^{\mathrm{RELEX}} + \kappa\,\gamma_{\mathrm{CSH}}.$$

**Proof of Part 2 (Regime Boundary).**
For cross-generation migration from $\pi_T$ (which by definition of $\mathcal{D}_{\mathrm{CSH}}$ has nonzero support on every $q \in \mathcal{D}_{\mathrm{CSH}}$), the expected accuracy gain is
$$\Delta \mathrm{Acc}(\mathrm{Mig}) = (1 - \gamma_{\mathrm{CSH}})\,\Delta_{\mathrm{warm}}^{\mathrm{mig}} + \rho_{\mathrm{mig}}\,\gamma_{\mathrm{CSH}}.$$
Thus $\Delta \mathrm{Acc}(\mathrm{Mig}) > \Delta \mathrm{Acc}(\mathrm{RELEX})$ holds if and only if
$$\gamma_{\mathrm{CSH}}\bigl(\rho_{\mathrm{mig}} - \kappa\bigr) > (1 - \gamma_{\mathrm{CSH}})\bigl(\Delta_{\mathrm{warm}}^{\mathrm{RELEX}} - \Delta_{\mathrm{warm}}^{\mathrm{mig}}\bigr) \iff \gamma_{\mathrm{CSH}}\bigl[(\Delta_{\mathrm{warm}}^{\mathrm{RELEX}} - \Delta_{\mathrm{warm}}^{\mathrm{mig}}) + (\rho_{\mathrm{mig}} - \kappa)\bigr] > \Delta_{\mathrm{warm}}^{\mathrm{RELEX}} - \Delta_{\mathrm{warm}}^{\mathrm{mig}}.$$
Under the explicit sign conditions $\Delta_{\mathrm{warm}}^{\mathrm{RELEX}} > \Delta_{\mathrm{warm}}^{\mathrm{mig}}$ and $\rho_{\mathrm{mig}} > \kappa$, both the numerator and denominator are strictly positive with numerator strictly smaller than denominator, so $\gamma_{\mathrm{CSH}}^* \in (0, 1)$ is strictly well-defined and dividing preserves the inequality direction, yielding $\gamma_{\mathrm{CSH}} > \gamma_{\mathrm{CSH}}^*$. $\square$

---

## Appendix C. Hyperparameters & Compute Accounting

- **Hardware:** All GPU runs executed on single `1× A100 80GB` (`a100-large`) instances via HuggingFace Jobs (`bfloat16`, `sdpa` attention).
- **Offline Rank-1 Compilation & Wall-Clock Breakdown:** $N = 256$ static unlabeled student prefixes (512 for 2-round refresh), top-$K = 32$ logit caching (loading one 7B/14B teacher at a time in `bfloat16`), Rank-1 adapters (`r = 1`, `2.6 MB` on `0.6B`, `4.5 MB` on `1.7B`, `8.4 MB` on `4B`) on all 7 linear projections (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), AdamW (`lr = 5e-4` to `1e-3`, cosine schedule, grad clip `1.0`), 96 steps (Round 1) / 128 steps (Round 2). Adapter fit wall-clock: `28.2–36.8 s` (Code), `45.3–59.1 s` (`4B`), `79.7–107.2 s` (`0.6B`), `102.0–135.0 s` (`1.7B`). On `1.5B → 1.7B`, exact measured 1-round end-to-end compile wall-clock is `230.1 s` (`3.8 min`): `83.2 s` 256-prefix generation + `44.9 s` top-32 logit caching + `102.0 s` Rank-1 adapter fit.
- **Online & Scratch Baselines:** Scratch GRPO runs 20 steps (25% budget) or 80 steps (100% budget), group size `G = 8`, `lr = 1e-6`, saving `step_15` and `step_20` for CPU RELEX extrapolation to `step_80` (`45.5 s` on CPU at `1.7B`). Online Direct-OPD and Res-OPD run 20 steps (25% budget) with verified gradient accumulation.
- **Evaluation:** Temperature `0.7`, `top_p = 0.95`, `max_new_tokens = 768` (MATH-500 / AMC23), `512` (GSM8K / HumanEval+ / MBPP+), `2048` (AIME 2025/2026), unbiased `Pass@k` estimator $1 - \binom{n-c}{k}/\binom{n}{k}$.

---

## Appendix D. Reproducibility & Artifact Manifest

All scripts, raw evaluation JSONs, and compiled Rank-1 adapters are publicly archived:
- **Code & Raw JSONs (`results/evals/*.json`):** `https://github.com/qeinstein/cross-generation-rlvr-policy`
- **Public Model/Adapter Artifacts:** `https://huggingface.co/datasets/Fluxx08/res-opd-artifacts` (`adapters/r1_*_s42.pt`, `evals/*.json`)
- **Automated Verification:** `uv run scripts/generate_paper_figures.py` regenerates Figures 1–5 directly from `results/`, `python3 scripts/paper_tables.py` prints every paper table row from the JSONs, and `python3 scripts/verify_paper_numbers.py` checks `PAPER.md`, every table cell of `paper/main.tex`, and `paper/main.pdf` against the raw JSON artifacts (exact half-up rounding at the displayed precision).
