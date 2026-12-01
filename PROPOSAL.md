# Research Proposal: Migrating RLVR Policies Across Model Generations

**Working Title:** *Upgrading Reasoning Policies: A Compute-Matched Study of Weight Transport, Distillation, and Adaptive Handoff for Cross-Generation RLVR Migration*

**Target Venues:** ICML / NeurIPS / ICLR

---

## 1. Problem Statement & Motivation

Reinforcement Learning with Verifiable Rewards (RLVR) has become a primary driver of reasoning capabilities in open-weight models across mathematics, code generation, and structured tool-use workflows. However, RLVR post-training is computationally expensive—frequently consuming hundreds of thousands of long-horizon rollouts across multi-stage verifiable environments.

At the same time, open-weight foundation models refresh every 3–6 months (e.g., Qwen2.5 $\to$ Qwen3, Llama-3 $\to$ Llama-3.1). Whenever a stronger base model $M_2^{\text{base}}$ is released, teams operating an expensive legacy policy $M_1^{\text{RL}}$ face a recurring **post-hoc migration** problem: **how to transfer the reasoning policy learned on $M_1^{\text{RL}}$ onto $M_2^{\text{base}}$ without modifying $M_1$'s architecture in advance, without re-running full RLVR from scratch, and without silently capping $M_2$'s final reasoning ceiling?**

### The Weak-Teacher-to-Strong-Base Ceiling Paradox
Unlike classical knowledge distillation—which transfers from a *stronger* teacher (e.g., 671B) to a *weaker* student (e.g., 8B)—cross-generation base upgrades place practitioners in an asymmetric regime:

$$\text{Acc}(M_2^{\text{base}}) < \text{Acc}(M_1^{\text{RL}}) < \text{Acc}(M_2^{\text{RL, full}})$$

Here, $M_1^{\text{RL}}$ is *initially stronger* than the unaligned $M_2^{\text{base}}$ (making migration valuable for accelerating early learning and breaking sparse-reward cold starts), yet *asymptotically weaker* than $M_2$'s own RLVR ceiling. Any migration strategy that binds $M_2$ too rigidly to $M_1^{\text{RL}}$'s parameters or trajectory distribution risks locking $M_2$ into a suboptimal ceiling.

### Gaps in Existing Literature
Existing transfer and distillation work does not resolve this regime:

* **Same-base and pre-planned RLVR transfer do not cover post-hoc cross-generation upgrades.** Recent work on *Reasoning Vectors*, *Selective-RL*, and *DoTS* transfers or merges RLVR task vectors across models sharing the same initialization or sibling backbone, not across independently pretrained generations. *GrowRL* (Oct 2026) isolates RL updates into modular pathways for cross-model reuse, but requires altering $M_1$'s architecture *before* RL training—inapplicable when migrating an existing legacy checkpoint $M_1^{\text{RL}}$.
* **SFT transfer bridges remain untested under RLVR update geometry.** Adapter transport methods such as *GRAFT*, *Cross-LoRA*, and *GradFix* focus on Supervised Fine-Tuning (SFT) / PEFT adapters. Yet RLVR updates exhibit markedly different geometry: *RELEX* (May 2026) shows RLVR trajectories evolve near-linearly along a rank-1 temporal direction ($\Delta W(t) \approx c(t) V_1$), *Structure Over Scale* (TMLR, Oct 2026) documents sensitivity to update manifold structure and spectral rank collapse in cold-start LoRA under RLVR, and *DoTS* / *SparseRL-Sync* show RLVR deltas are sparse and roughly an order of magnitude smaller in norm than SFT deltas. Whether SFT activation/weight bridges break on RLVR due to effective spatial rank, norm disparity, or cross-generation input-trigger ($v^\top x$) misalignment is an open empirical question rather than a settled fact.
* **Recent distillation and fast-RL baselines leave the compute–ceiling trade-off unmapped.** Recent work on *Entropy-Aware OPD*, *Relaxed OPD*, and *OPEFO* (2026) studies entropy preservation in same-model or strong-teacher distillation, while *RELEX* shows from-scratch RLVR can be extrapolated at 15–20% compute on warm-startable benchmarks. Practitioners still lack a compute-matched comparison across weight transport, off-policy rollout SFT, on-policy distillation, and fast from-scratch RLVR (`RELEX`)—especially in the weak-teacher-to-strong-base regime and on sparse-reward cold-start tasks.

---

## 2. Core Research Questions

1. **RQ1 (Controlled SFT vs. RLVR Geometric Transportability):** In an apples-to-apples comparison on identical $(M_1, M_2)$ pairs across **same-lineage** vs. **cross-generation** upgrades, how does transporting $\Delta W_{\text{RLVR}}$ compare to transporting $\Delta W_{\text{SFT}}$ under direct addition, activation bridges (`GRAFT`-style), and rank-1 temporal projection (`RELEX` $V_1$)? What fraction of any failure is explained by effective rank, update norm disparity, or input-trigger ($v^\top x$) misalignment?
2. **RQ2 (The Compute–Ceiling Frontier & Fast From-Scratch Baselines):** At strictly matched total compute (FLOPs / GPU-hours) covering 20%, 40%, and 60% of full GRPO, how do Weight/Bridge Transport, Off-Policy Rollout-SFT, Static On-Policy Distillation, and **Adaptive-Handoff On-Policy Migration** compare against both **From-Scratch RLVR** and **From-Scratch RLVR + `RELEX`**, particularly when stratified into warm-startable vs. **cold-start-hard / sparse-reward** problems?
3. **RQ3 (The Weak-Teacher Ceiling & Entropy Tax):** Does initializing $M_2$ via Off-Policy Rollout-SFT induce policy entropy collapse ($H(\pi_\theta)$) and mode-locking that cap Pass@$k$ ($k \in \{1, 8, 32\}$)? Conversely, does static On-Policy Distillation preserve entropy yet still cap $M_2$ below $M_2^{\text{RL, full}}$ unless KL supervision from the weaker teacher $M_1^{\text{RL}}$ is dynamically annealed?
4. **RQ4 (Actionable Migration Decision Matrix):** Can lightweight pre-migration diagnostics—specifically base-model representation alignment, cold-start reward sparsity on $M_2^{\text{base}}$, and teacher-student KL/win-rate gap—form a reliable decision matrix for choosing among From-Scratch RLVR (+ `RELEX`), Rollout-SFT, and Adaptive-Handoff OPD, validated out-of-sample on held-out 1.5B–4B model pairs?

---

## 3. Experimental Design

To separate backbone refresh effects from genuine representation-space shifts—and to ensure $M_2^{\text{base}}$ does not start ahead of $M_1^{\text{RL}}$—all target models are explicitly **`-Base`** checkpoints (unless testing a modality/instruct-aligned sibling pair).

### 3.1 Model Upgrade Regimes

| Regime | Source Model ($M_1$) | Target Base ($M_2$) | Structural / Pretraining Shift |
| --- | --- | --- | --- |
| **A. Same-Lineage** | `Qwen2.5-7B-Base` | `Qwen2.5-Math-7B-Base` (or `Qwen2.5-Coder-7B-Base`) | Shared architecture & initialization; continual pretraining shift |
| **A. Same-Lineage (Alt)** | `Llama-3-8B` | `Llama-3.1-8B` (or `Qwen2.5-7B-Base` $\to$ `Qwen2.5-VL-7B`) | Same-family backbone / modality refresh |
| **B. Cross-Generation** | `Qwen2.5-Math-7B-Base` / `Qwen2.5-7B-Base` | `Qwen3-4B-Base` and `Qwen3-8B-Base` | Independent pretraining, QK-Norm, unaligned neuron basis |

*Out-of-sample validation pairs (Phase 3, lightweight 1.5B–4B scale):* Additional cross-family and cross-size pairs (e.g., `Qwen2.5-1.5B-Base` $\to$ `Qwen3-1.7B-Base`, `Qwen2.5-3B-Base` $\to$ `Qwen3-4B-Base`, and `Llama-3.2-3B` $\to$ `Qwen3-4B-Base` via outcome/importance-weighted migration) to test RQ4 beyond $N=4$ pairs.

### 3.2 Verifiable Domains, Cold-Start Stratification & Benchmarks

* **Mathematics:** Train on verifiable math prompts (e.g., DAPO-Math / OpenR1-Math / MATH train); evaluate on **MATH-500**, **AIME 2025/2026** (reporting both **avg@32** and **Pass@$k$** to control for 30-problem variance), and **OlympiadBench**.
* **Code Generation:** Train on unit-test-verified coding tasks; evaluate on **LiveCodeBench** and **MBPP+**.
* **Warm-Startable vs. Cold-Start-Hard Stratification:** Partition training/evaluation prompts using $M_2^{\text{base}}$'s initial Pass@16:
  * *Warm-startable:* $\text{Pass@16}(M_2^{\text{base}}) > 0$ (where standard GRPO and `RELEX` have immediate non-zero reward gradients).
  * *Cold-start-hard / Sparse-reward:* $\text{Pass@16}(M_2^{\text{base}}) \approx 0$ while $\text{Pass@16}(M_1^{\text{RL}}) > 0$. On these prompts, standard GRPO suffers zero-advantage groups and early `RELEX` has minimal reward signal to extrapolate, isolating where teacher migration provides irreplaceable value.

### 3.3 Migration Methods & Strict Compute Accounting

Every migration pipeline is evaluated at **20%, 40%, and 60%** of the total FLOPs / GPU-hours used by **From-Scratch RLVR on $M_2^{\text{base}}$** (100% reference budget).

#### Compute-Accounting Rules
To ensure fair FLOP- and wall-clock-matched comparisons:
1. **From-Scratch RLVR (100%):** Counts all $M_2$ rollout generation, verifier execution, and policy forward/backward updates.
2. **From-Scratch RLVR + `RELEX`:** Counts the 15–20% GRPO prefix plus checkpoint SVD/extrapolation overhead.
3. **Weight-Space & Activation Bridges:** Counts paired activation collection and bridge-optimization FLOPs/GPU-hours plus subsequent GRPO polish.
4. **Off-Policy Rollout-SFT:** Reports **two accounting conventions**: *(i) Logged-rollout* (zero sampling cost, assuming verified trajectories were already logged during $M_1^{\text{RL}}$'s training) and *(ii) Fresh-rollout* (explicitly charging $M_1^{\text{RL}}$ rollout generation FLOPs/GPU-hours to the migration budget).
5. **On-Policy Distillation (Static & Adaptive-Handoff):** Explicitly includes the **$M_1^{\text{RL}}$ teacher forward-pass FLOPs/GPU-hours** required to score $M_2$'s on-policy rollouts, in addition to $M_2$ rollout generation and gradient updates.

#### Candidate Methods
1. **From-Scratch RLVR (Reference):** Standard GRPO run directly on $M_2^{\text{base}}$ to convergence.
2. **From-Scratch RLVR + `RELEX` (Fast Scratch Baseline):** Rank-1 trajectory extrapolation from the first 15–20% of GRPO checkpoints on $M_2^{\text{base}}$, matching the 20% compute slice.
3. **Weight-Space & Activation-Bridge Transport (+ Short GRPO):**
   * *Direct Delta Addition:* $W_{M_2} + \alpha \Delta W_{M_1}$ (same-lineage pairs).
   * *Activation-Space Bridge (`GRAFT`-style):* Lightweight linear/orthogonal alignment mapping $M_1$'s RLVR updates into $M_2$'s hidden-state space.
   * *Rank-1 Temporal Direction (`RELEX` $V_1$) / SVD Transport:* Projecting only the dominant RLVR update direction into $M_2$ to test whether the temporal 1D ray survives base-model shifts.
   * *Controlled SFT-vs-RLVR Bridge Ablation:* On the exact same $(M_1, M_2)$ pair, train matched SFT and RLVR checkpoints on $M_1$ and apply the identical weight/activation bridge to $\Delta W_{\text{SFT}}$ vs. $\Delta W_{\text{RLVR}}$.
4. **Off-Policy Rollout-SFT (+ Short GRPO):** Rejection-sample verified rollouts from $M_1^{\text{RL}}$, run 1–2 epochs of SFT on $M_2^{\text{base}}$, followed by GRPO polish.
5. **Static On-Policy Distillation (+ Short GRPO):** $M_2$ samples rollouts on-policy; $M_1^{\text{RL}}$ provides token-level Reverse-KL supervision alongside verifiable outcome rewards, followed by pure GRPO polish.
   * *Cross-Generation Tokenizer Alignment (`Qwen2.5` $\to$ `Qwen3`):* Although `Qwen2.5` and `Qwen3` share the same core BBPE family, their `vocab_size` padding and special/control tokens (`<think>`, `</think>`, agent tags, `eos_token_id`) differ. Token-level Reverse-KL will restrict KL computation via **shared-vocabulary intersection masking** and standardize CoT prompt/stop-token formatting across $M_1^{\text{RL}}$ and $M_2$.
6. **Adaptive-Handoff On-Policy Migration (Proposed Method):** To resolve the *Weak-Teacher-to-Strong-Base Ceiling Paradox*, combine verifiable outcome rewards with a **per-prompt, performance-gated Reverse-KL weight** $\beta(x, t)$:
   * Maintain KL guidance from $M_1^{\text{RL}}$ on prompts where $M_2$ still trails $M_1^{\text{RL}}$ or suffers near-zero reward variance (cold-start-hard regime).
   * Automatically anneal $\beta(x, t) \to 0$ once $M_2$'s rolling empirical win-rate/reward on prompt $x$ (or global batch entropy/reward) matches or exceeds $M_1^{\text{RL}}$, smoothly handing control to pure verifiable RLVR (and optionally combining with `RELEX` extrapolation post-handoff).

---

## 4. Mechanistic Diagnostics

Every accuracy curve will be paired with four quantitative diagnostics:

1. **Pass@1 vs. Pass@32 (and avg@32 on AIME):** Distinguishes genuine exploration expansion (Pass@32 improves or holds) from mode sharpening (Pass@1 rises early while Pass@32 collapses).
2. **Policy Entropy Trajectories ($H(\pi_\theta)$):** Tracks token-level entropy across warm-start and GRPO polish to test whether Rollout-SFT triggers irreversible entropy collapse relative to Static OPD, Adaptive-Handoff OPD, and From-Scratch RLVR.
3. **Controlled SFT vs. RLVR Update Geometry:** Compares $\Delta W_{\text{SFT}}$ and $\Delta W_{\text{RLVR}}$ on identical $(M_1, M_2)$ pairs along three axes:
   * *Effective rank* (singular value spectrum / stable rank per weight matrix),
   * *Update norm disparity* ($\|\Delta W\|_F$ ratio), and
   * *Input-trigger alignment* (cosine alignment and sign-flip rate of $v^\top x$ when projecting source rank-$k$ components onto $M_2$'s hidden states).
4. **KL-to-Base Drift & Teacher-Exceedance Rate:** Measures $D_{\text{KL}}(\pi_{\text{migrated}} \Vert \pi_{M_2^{\text{base}}})$ during warm-start and tracks the fraction of training prompts on which $M_2$ surpasses $M_1^{\text{RL}}$'s reward ceiling over time.

---

## 5. Phased Execution Plan & Falsification Gates (12 Weeks)

### Phase 1: Falsification Pilot (Weeks 1–3)
* **Scope:** Math domain only (`MATH-500`, `AIME 2025/2026` avg@32, cold-start-hard slice); two clean pairs: `Qwen2.5-7B-Base` $\to$ `Qwen2.5-Math-7B-Base` (same-lineage) and `Qwen2.5-Math-7B-Base` $\to$ `Qwen3-4B-Base` (cross-generation).
* **Experiments:**
  * Train $M_1^{\text{RL}}$ once (plus matched $M_1^{\text{SFT}}$ for the controlled RQ1 ablation).
  * Run **From-Scratch RLVR** (100% reference), **From-Scratch RLVR + `RELEX`** (20%), **Weight/Bridge Transport**, **Rollout-SFT**, **Static OPD**, and **Adaptive-Handoff OPD** at 25% compute.
* **Go/No-Go Gate:**
  * *Strong Positive:* Adaptive-Handoff OPD preserves Pass@32, breaks the weak-teacher ceiling on `Qwen3-4B-Base`, and beats From-Scratch RLVR + `RELEX` on the cold-start-hard slice at $\le$30% compute.
  * *Clean Negative (Still Publishable):* If weight/bridge transport fails on $\Delta W_{\text{RLVR}}$ while succeeding on $\Delta W_{\text{SFT}}$ on the identical pair, isolate the geometric cause (rank vs. norm vs. $v^\top x$ sign flips) and establish the compute–ceiling trade-off across distillation recipes.

### Phase 2: Full Compute-Matched Matrix & Code Domain (Weeks 4–8)
* Scale cross-generation experiments to **`Qwen3-8B-Base`** and add **`Llama-3-8B` $\to$ `Llama-3.1-8B`**.
* Add the **Code Generation** domain (`LiveCodeBench`, `MBPP+`) to test generality beyond math CoT.
* Sweep **20%, 40%, 60%, and 100%** compute budgets (under both logged-rollout and fresh-rollout Rollout-SFT accounting) and run ablations on KL temperature, handoff gating threshold, and Migration + `RELEX` synergy.

### Phase 3: Out-of-Sample Decision Matrix & Release (Weeks 9–12)
* Validate the RQ4 migration decision matrix out-of-sample on lightweight 1.5B–4B pairs (`Qwen2.5-1.5B-Base` $\to$ `Qwen3-1.7B-Base`, `Qwen2.5-3B-Base` $\to$ `Qwen3-4B-Base`, `Llama-3.2-3B` $\to$ `Qwen3-4B-Base`).
* Finalize figures, statistical error bars (multi-seed GRPO + avg@32), manuscript, and open-source release of training/evaluation scripts and migration benchmarks.

### Execution Rigor & Baseline Standards
* **Strong, Well-Tuned Scratch Baselines:** Tune learning rate, clipping/KL penalties, and group size for the From-Scratch GRPO (+ `RELEX`) reference so any migration gains reflect real sample-efficiency or cold-start advantages rather than an under-tuned baseline.
* **Early Cold-Start-Hard Slice Verification:** Before launching the full pilot matrix, measure the empirical mass of prompts satisfying $\text{Pass@16}(M_2^{\text{base}}) \approx 0$ and $\text{Pass@16}(M_1^{\text{RL}}) > 0$. If standard math sets are too easy for `Qwen3-4B-Base`, immediately shift training/evaluation weight toward harder subsets (`DeepMath-Hard`, `OlympiadBench`, `AIME`) and `LiveCodeBench`.
* **Variance Control:** Report `avg@32` and `Pass@k` across multiple random seeds on all primary comparisons so separated Pareto curves stand clearly above RLVR optimization noise.

---

## 6. Expected Contributions & Risk Mitigation

### Primary Contributions
1. **First Compute-Matched Taxonomy of Post-Hoc RLVR Policy Migration:** Evaluates weight/activation bridges, off-policy rollout SFT, static OPD, adaptive-handoff migration, and fast from-scratch RLVR (`RELEX`) on equal FLOP/GPU-hour budgets.
2. **Controlled Mechanistic Account of RLVR Transfer Failure:** Apples-to-apples ablation of $\Delta W_{\text{SFT}}$ vs. $\Delta W_{\text{RLVR}}$ on identical model pairs, separating effective rank, norm disparity, and input-trigger misalignment, paired with Pass@1 vs. Pass@32 and entropy trajectories.
3. **Adaptive-Handoff Migration for Weak-Teacher-to-Strong-Base Upgrades:** A simple, architecture-agnostic method that leverages $M_1^{\text{RL}}$ to overcome sparse-reward cold starts while annealing KL supervision before $M_1^{\text{RL}}$ caps $M_2$'s ceiling.

### Risk Mitigation
* **Risk 1: From-Scratch RLVR + `RELEX` matches migration on standard math.**
  * *Mitigation:* Explicitly stratify evaluation into warm-startable vs. cold-start-hard slices (where early GRPO gradients are near zero) and test **Adaptive-Handoff Migration + `RELEX`**, verifying whether migration unlocks earlier extrapolatable trajectories on hard reasoning tasks.
* **Risk 2: Off-Policy Rollout-SFT matches OPD on Pass@1.**
  * *Mitigation:* Compare at both low (20%) and higher (60%) compute budgets and examine Pass@32 and harder out-of-distribution splits (`AIME 2025/2026`, `LiveCodeBench`). If Rollout-SFT genuinely matches OPD without Pass@32 collapse under logged-rollout accounting, that counter-intuitive empirical finding is valuable in its own right.
* **Risk 3: Static OPD caps $M_2$ below $M_2^{\text{RL, full}}$.**
  * *Mitigation:* Directly motivates and tests **Adaptive-Handoff OPD** ($\beta(x, t) \to 0$ upon teacher exceedance) as a core algorithmic contribution.
* **Risk 4: Compute constraints at 8B scale.**
  * *Mitigation:* Validate all pipelines on `Qwen3-4B-Base` in Phase 1 before scaling to `Qwen3-8B-Base`, use vLLM/SGLang for rollout throughput, and reuse a single trained $M_1^{\text{RL}}$ checkpoint across all target $M_2$ runs.
