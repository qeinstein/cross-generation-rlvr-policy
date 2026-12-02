# Research Proposal: Migrating RLVR Policies Across Model Generations

**Working Title:** *Upgrading Reasoning Policies: A Compute-Matched Study of Weight Transport, Distillation, and Adaptive Handoff for Cross-Generation RLVR Migration*

**Stage 1 Compute Budget:** **$50.00 hard cap** — **20.0 GPU-hours** on Hugging Face Jobs (`1× NVIDIA A100 80GB @ $2.50/hr`; do **not** use HF Spaces or ZeroGPU for RLVR training)

**Publication Path:**
1. **Stage 1 ($50 Small-Scale Paper):** Complete, standalone empirical & mechanistic study at the **1.5B–1.7B** scale (suitable for an arXiv preprint / ICML–NeurIPS–ICLR workshop paper or short paper).
2. **Stage 2 (Expanded Scale-Up):** Once Stage 1 passes the Go/No-Go gate with positive results, expand budget to **4B–8B** models, multi-seed runs, `AIME 2025/2026` + `LiveCodeBench`, and out-of-sample cross-family validation for a full main-track **ICML / NeurIPS / ICLR** submission.

---

## 1. Problem Statement & Motivation

Reinforcement Learning with Verifiable Rewards (RLVR) has become a primary driver of reasoning capabilities in open-weight models across mathematics, code generation, and structured workflows. However, RLVR post-training is computationally expensive—frequently consuming tens to hundreds of thousands of long-horizon rollouts.

At the same time, open-weight foundation models refresh every 3–6 months (e.g., Qwen2.5 $\to$ Qwen3, Llama-3 $\to$ Llama-3.1). Whenever a stronger base model $M_2^{\text{base}}$ is released, teams operating an expensive legacy policy $M_1^{\text{RL}}$ face a recurring **post-hoc migration** problem: **how to transfer the reasoning policy learned on $M_1^{\text{RL}}$ onto $M_2^{\text{base}}$ without modifying $M_1$'s architecture in advance, without re-running full RLVR from scratch, and without silently capping $M_2$'s final reasoning ceiling?**

### The Weak-Teacher-to-Strong-Base Ceiling Paradox
Unlike classical knowledge distillation—which transfers from a *stronger* teacher (e.g., 671B) to a *weaker* student (e.g., 8B)—cross-generation base upgrades place practitioners in an asymmetric regime:

$$\text{Acc}(M_2^{\text{base}}) < \text{Acc}(M_1^{\text{RL}}) < \text{Acc}(M_2^{\text{RL, full}})$$

Here, $M_1^{\text{RL}}$ is *initially stronger* than the unaligned $M_2^{\text{base}}$ (making migration valuable for accelerating early learning and breaking sparse-reward cold starts), yet *asymptotically weaker* than $M_2$'s own RLVR ceiling. Any migration strategy that binds $M_2$ too rigidly to $M_1^{\text{RL}}$'s parameters or trajectory distribution risks locking $M_2$ into a suboptimal ceiling.

### Gaps in Existing Literature
Existing transfer and distillation work does not resolve this regime across the **three candidate transport spaces**—**Weight/Activation Space** ($\Delta W_{M_1}$), **Trajectory Space** (rollout SFT / mixed-policy RL), and **Logit/Policy-Shift Space** ($\pi_{M_1^{\text{RL}}}$ and $\Delta \log \pi_{M_1} = \log \pi_{M_1^{\text{RL}}} - \log \pi_{M_1^{\text{base}}}$):

* **Same-base and pre-planned RLVR transfer do not cover post-hoc cross-generation upgrades.** Recent work on *Reasoning Vectors*, *Selective-RL*, and *DoTS* transfers or merges RLVR task vectors across models sharing the same initialization or sibling backbone, not across independently pretrained generations. *GrowRL* (Oct 2026) isolates RL updates into modular pathways for cross-model reuse, but requires altering $M_1$'s architecture *before* RL training—inapplicable when migrating an existing legacy checkpoint $M_1^{\text{RL}}$.
* **RLVR's temporal-vs-spatial geometric paradox leaves SFT transfer bridges untested.** Adapter transport methods such as *GRAFT*, *Cross-LoRA*, and *GradFix* focus on SFT/PEFT adapters. Yet RLVR updates exhibit a striking geometric duality: *RELEX* (May 2026) shows RLVR trajectories are **rank-1 in time** ($\Delta W(t) \approx c(t) V_1$), whereas *Mukherjee et al.* (NeurIPS 2025, `arXiv:2505.11711`) show RLVR natively updates **5–30% of parameters sparsely while remaining nearly full-rank spatially** inside weight matrices (consistent with *RL's Razor* on KL-minimal online updates, *Structure Over Scale* on cold-start LoRA spectral collapse, and *DoTS*/*SparseRL-Sync* on ~30× smaller norms vs. SFT). Whether SFT activation/weight bridges fail on RLVR due to spatial rank, norm disparity, or cross-generation input-trigger ($v^\top x$) misalignment must be tested empirically rather than assumed.
* **Weak-to-strong logit/trajectory methods and fast-RL baselines remain unbenchmarked across generations under matched compute.** *LUFFY* (NeurIPS 2025) mixes off-policy traces into GRPO, *Yue et al.* (NeurIPS 2025) and *Cui et al.* (`arXiv:2505.22617`) establish the Pass@$k$ and entropy scaling limits ($R = -a e^H + b$) of RLVR, and *EOPD*/*REOPOLD*/*OPEFO* (2026) stabilize OPD/RLVR entropy. Most directly, *Direct-OPD* (July 2026) and *OPRD* (Sept 2026) transfer a weak teacher's policy shift $\Delta \log \pi_{M_1}$ onto a stronger student's rollouts, while *SCOUT* (Sept 2026) shows student rollouts are **off-policy for the teacher** and degrade teacher logit quality on long prefixes. Nobody has yet evaluated Weight-Delta ($\Delta W$) vs. Trajectory (`Rollout-SFT`) vs. Endpoint OPD ($\pi_{M_1^{\text{RL}}}$) vs. Policy-Shift (`Direct-OPD`, $\Delta \log \pi_{M_1}$) vs. fast from-scratch RLVR (`RELEX`) on equal compute in the **cross-generation** (`Qwen2.5` $\to$ `Qwen3`) regime—where off-policy teacher prefix drift is sharpest.

---

## 2. Core Research Questions

1. **RQ1 (Controlled SFT vs. RLVR Geometric Transportability):** In an apples-to-apples comparison on identical $(M_1, M_2)$ pairs across **same-lineage** vs. **cross-generation** upgrades, how does transporting $\Delta W_{\text{RLVR}}$ compare to transporting $\Delta W_{\text{SFT}}$ under direct addition, activation bridges (`GRAFT`-style), and rank-1 temporal projection (`RELEX` $V_1$)? What fraction of any failure is explained by effective rank, update norm disparity, or input-trigger ($v^\top x$) misalignment?
2. **RQ2 (The Compute–Ceiling Frontier Across Transport Spaces):** At strictly matched total compute (FLOPs / A100-hours) against a 100% GRPO reference, how do Weight/Bridge Transport ($\Delta W$), Off-Policy Rollout-SFT, Endpoint Static OPD ($\pi_{M_1^{\text{RL}}}$), Logit-Shift OPD (`Direct-OPD`, $\Delta \log \pi_{M_1}$), and **Adaptive-Handoff On-Policy Migration** compare against both **From-Scratch RLVR** and **From-Scratch RLVR + `RELEX`**, particularly when stratified into warm-startable vs. **cold-start-hard / sparse-reward** problems?
3. **RQ3 (The Weak-Teacher Ceiling, Off-Policy Teacher Drift & Entropy Tax):** Does initializing $M_2$ via Off-Policy Rollout-SFT induce policy entropy collapse ($H(\pi_\theta)$) and mode-locking that cap Pass@$k$ ($k \in \{1, 16\}$)? Conversely, does static Endpoint OPD or Logit-Shift `Direct-OPD` suffer cross-generation teacher prefix drift (`SCOUT`) and cap $M_2$ below $M_2^{\text{RL, full}}$ unless KL/shift supervision from $M_1^{\text{RL}}$ is dynamically annealed?
4. **RQ4 (Actionable Migration Decision Matrix):** Can lightweight pre-migration diagnostics—base-model representation alignment, cold-start reward sparsity on $M_2^{\text{base}}$, and teacher-student KL/win-rate gap—form a reliable decision matrix for choosing among From-Scratch RLVR (+ `RELEX`), Rollout-SFT, and Adaptive-Handoff OPD, calibrated on the 1.5B–1.7B pairs (with optional sanity check on `Qwen/Qwen3-0.6B-Base` if budget remains, and full out-of-sample validation in Stage 2)?

---

## 3. $50 Small-Scale Experimental Design

To maximize scientific signal per dollar, Stage 1 trains **one shared source policy** $M_1^{\text{RL}}$ (plus one matched $M_1^{\text{SFT}}$ for RQ1) and migrates it onto two carefully chosen `-Base` target models covering both regimes.

### 3.1 Model Upgrade Regimes (Single Shared Source $M_1$)

| Regime | Source Model ($M_1$) | Target Base ($M_2$) | Structural / Pretraining Shift |
| --- | --- | --- | --- |
| **A. Same-Lineage** | `Qwen/Qwen2.5-1.5B` | `Qwen/Qwen2.5-Math-1.5B` | Shared architecture & initialization; continual math pretraining shift |
| **B. Cross-Generation** | `Qwen/Qwen2.5-1.5B` | `Qwen/Qwen3-1.7B-Base` | Independent pretraining, QK-Norm, unaligned neuron basis |

*Why full-parameter training on 1× A100 80GB works cleanly here:* At 1.5B–1.7B scale, full-parameter BF16 training with `AdamW8bit` + gradient checkpointing uses ~15–18 GB VRAM, a frozen BF16 teacher ($M_1^{\text{RL}}$) adds ~3 GB, and colocated vLLM rollout generation comfortably uses the remaining ~55+ GB of HBM on a single A100 80GB. Running full-parameter GRPO also avoids LoRA rank-collapse confounds (*Structure Over Scale*, 2026) during the Stage 1 study.

### 3.2 Verifiable Benchmarks Matched to 1.5B–1.7B Signal

* **Training Corpus:** Verifiable mathematics prompts (MATH Levels 1–5 / DAPO-Math difficulty-filtered subset), with max response length capped at **1,536–2,048 tokens** to keep single-A100 rollout throughput high.
* **Primary Evaluation Suite:**
  * **MATH-500** (overall accuracy + **Levels 4–5 hard split**),
  * **AMC23** (reporting **avg@16** and **Pass@16** to control small-benchmark variance),
  * **GSM8K** (sanity/regression check), and
  * **MBPP+** (lightweight zero-shot transfer check; full Code RLVR on `LiveCodeBench` and `AIME 2025/2026` are deferred to Stage 2 at 4B–8B scale where base models have non-trivial signal).
* **Warm-Startable vs. Cold-Start-Hard Stratification:** Partition training and evaluation prompts using $M_2^{\text{base}}$'s initial Pass@16:
  * *Warm-startable:* $\text{Pass@16}(M_2^{\text{base}}) > 0$ (where standard GRPO and `RELEX` receive immediate non-zero reward gradients).
  * *Cold-start-hard / Sparse-reward:* $\text{Pass@16}(M_2^{\text{base}}) \approx 0$ while $\text{Pass@16}(M_1^{\text{RL}}) > 0$. Here standard GRPO suffers zero-advantage groups and early `RELEX` lacks reward signal to extrapolate, isolating where teacher migration provides decisive value.

### 3.3 Migration Methods & Strict Compute Accounting

#### Reference Scale & Zero-Cost Checkpoint Reuse
* **100% Reference Run:** **150 GRPO steps** on a single A100 80GB (64 prompts/step × 8 rollouts/prompt = 512 rollouts/step $\approx$ 76,800 rollouts total; ~62 seconds/step $\approx$ **2.6 hours** per full run using `verl` or `TRL` + colocated vLLM).
* **Free Intermediate & `RELEX` Baselines:** Saving checkpoints every 15 steps during the 100% From-Scratch runs automatically yields the **20%, 40%, 60%, and 100%** scratch curves *and* the **20% From-Scratch + `RELEX`** rank-1 extrapolation baseline at zero extra training cost.

#### Compute-Accounting Rules
1. **From-Scratch RLVR (100%):** Counts all $M_2$ rollout generation, verifier checks, and policy updates.
2. **From-Scratch RLVR + `RELEX` (20%):** Uses the 30-step (20%) GRPO prefix plus negligible CPU/GPU SVD extrapolation cost.
3. **Weight-Space & Activation Bridges:** Counts paired activation extraction and bridge-fitting time plus subsequent GRPO polish.
4. **Off-Policy Rollout-SFT:** Reports **two conventions**: *(i) Logged-rollout* (zero sampling cost, reusing verified trajectories logged during $M_1^{\text{RL}}$'s prior run) and *(ii) Fresh-rollout* (charging $M_1^{\text{RL}}$ rollout generation hours to the budget).
5. **On-Policy Distillation (Endpoint, Logit-Shift `Direct-OPD`, & Adaptive-Handoff):** Explicitly charges the **$M_1^{\text{RL}}$** (and, for `Direct-OPD`, $M_1^{\text{base}}$) teacher forward-pass time required to score $M_2$'s on-policy rollouts, alongside $M_2$ rollouts and gradient updates. (Note: both frozen BF16 models $M_1^{\text{base}}$ and $M_1^{\text{RL}}$ together take only ~6 GB VRAM on the 80 GB A100.)

#### Candidate Methods
1. **From-Scratch RLVR (Reference):** Standard GRPO directly on $M_2^{\text{base}}$ (150 steps = 100%).
2. **From-Scratch RLVR + `RELEX` (Fast Scratch Baseline):** Rank-1 trajectory extrapolation from the first 30 steps (20% budget).
3. **Weight-Space & Activation-Bridge Transport (+ Short GRPO):**
   * *Direct Delta Addition:* $W_{M_2} + \alpha \Delta W_{M_1}$ (Regime A same-lineage).
   * *Activation-Space Bridge (`GRAFT`-style):* Lightweight linear/orthogonal alignment mapping $M_1$'s updates into $M_2$'s hidden states.
   * *Rank-1 Temporal Direction (`RELEX` $V_1$) / SVD Transport:* Projecting only the dominant RLVR update direction into $M_2$.
   * *Controlled SFT-vs-RLVR Bridge Ablation (RQ1):* Using $M_1^{\text{SFT}}$ and $M_1^{\text{RL}}$ trained from the identical `Qwen/Qwen2.5-1.5B` base, apply the exact same bridge to $\Delta W_{\text{SFT}}$ vs. $\Delta W_{\text{RLVR}}$.
4. **Off-Policy Rollout-SFT (+ Short GRPO):** Rejection-sample verified rollouts from $M_1^{\text{RL}}$, run 1–2 epochs of SFT on $M_2^{\text{base}}$, followed by short GRPO polish.
5. **Static On-Policy Distillation (+ Short GRPO):** Compare two teacher formulations on $M_2$'s on-policy rollouts, followed by pure GRPO polish:
   * *Endpoint Static OPD:* $M_1^{\text{RL}}$ supplies token-level Reverse-KL supervision alongside verifiable outcome rewards.
   * *Logit-Shift On-Policy Migration (`Direct-OPD`, July 2026):* Uses the weak teacher's RL policy shift $\Delta \log \pi_{M_1} = \log \pi_{M_1^{\text{RL}}} - \log \pi_{M_1^{\text{base}}}$ as a dense token-level implicit reward on $M_2$'s rollouts, serving as the logit-space twin of $\Delta W_{M_1}$.
   * *Cross-Generation Tokenizer Alignment (`Qwen2.5` $\to$ `Qwen3`):* Because `Qwen2.5` and `Qwen3` share the core BBPE family but differ in `vocab_size` padding and special/control tokens (`<think>`, `</think>`, `eos_token_id`), token-level Reverse-KL and $\Delta \log \pi_{M_1}$ apply **shared-vocabulary intersection masking** and standardized CoT/stop-token templates across both models.
6. **Adaptive-Handoff On-Policy Migration (Proposed Method):** To resolve both the *Weak-Teacher-to-Strong-Base Ceiling Paradox* and cross-generation off-policy teacher prefix drift (`SCOUT`), combine verifiable outcome rewards with a **per-prompt, performance-gated supervision weight** $\beta(x, t)$ (tested on top of both Endpoint OPD and Logit-Shift `Direct-OPD`):
   * Retain dense guidance from $M_1$ on prompts where $M_2$ still trails $M_1^{\text{RL}}$ or suffers near-zero reward variance (cold-start-hard slice).
   * Automatically anneal $\beta(x, t) \to 0$ once $M_2$'s rolling empirical reward/win-rate on prompt $x$ matches or exceeds $M_1^{\text{RL}}$, handing control smoothly to pure verifiable RLVR.

---

## 4. Mechanistic Diagnostics

Every accuracy curve will be paired with five quantitative diagnostics:

1. **Pass@1 vs. Pass@16 (and avg@16 on AMC23 / MATH-500 Hard):** Separates genuine exploration expansion (Pass@16 rises or holds) from mode sharpening (Pass@1 rises early while Pass@16 collapses, per *Yue et al.*).
2. **Policy Entropy Trajectories ($H(\pi_\theta)$):** Tracks token-level entropy across warm-start and GRPO polish (referencing *Cui et al.*'s $R = -a e^H + b$ scaling law) to test whether Rollout-SFT causes irreversible entropy collapse compared to Endpoint OPD, `Direct-OPD`, Adaptive-Handoff OPD, and From-Scratch RLVR.
3. **Controlled SFT vs. RLVR Update Geometry:** Compares $\Delta W_{\text{SFT}}$ and $\Delta W_{\text{RLVR}}$ from `Qwen/Qwen2.5-1.5B` along four axes:
   * *Parameter sparsity* (fraction of weights with significant $|\Delta W|$ change, per *Mukherjee et al.*),
   * *Effective rank* (singular value spectrum / stable rank per weight matrix),
   * *Update norm disparity* ($\|\Delta W\|_F$ ratio), and
   * *Input-trigger alignment* (cosine alignment and sign-flip rate of $v^\top x$ when projecting source rank-$k$ components onto $M_2$'s hidden states).
4. **KL-to-Base Drift & Teacher-Exceedance Rate:** Tracks $D_{\text{KL}}(\pi_{\text{migrated}} \Vert \pi_{M_2^{\text{base}}})$ during warm-start (per *RL's Razor*) and the fraction of prompts where $M_2$ surpasses $M_1^{\text{RL}}$'s reward over training.
5. **Cross-Generation Off-Policy Teacher Prefix Drift (`SCOUT`-Motivated):** Measures $M_1^{\text{RL}}$'s perplexity and $\Delta \log \pi_{M_1}$ variance/noise when scoring $M_2$'s cross-generation prefixes (`Qwen3-1.7B-Base`) vs. same-lineage prefixes (`Qwen2.5-Math-1.5B`) across rollout length.

---

## 5. Line-Item $50 Compute Budget Ledger (HF Jobs)

All jobs run on **Hugging Face Jobs (`1× NVIDIA A100 80GB @ $2.50/hr`)** with strict `--timeout` wall-clock caps and automatic checkpoint saving to HF Hub so zero idle GPU time is billed.

| Step | Work Package | Runs / Scope | A100 Hours | Cost ($2.50/hr) |
| --- | --- | --- | :---: | :---: |
| **0** | **Smoke Test & Cold-Start Audit** | End-to-end `verl`/vLLM throughput benchmark, `Qwen2.5`$\leftrightarrow$`Qwen3` shared-vocab KL mask check, Pass@16 cold-start-hard slice verification | **1.0 hr** | **$2.50** |
| **1** | **Shared Source $M_1$ Training** | 100% GRPO on `Qwen/Qwen2.5-1.5B` $\to M_1^{\text{RL}}$ (150 steps, 2.6h) + matched $M_1^{\text{SFT}}$ on verified traces (0.4h) | **3.0 hrs** | **$7.50** |
| **2** | **100% From-Scratch Baselines** | Full 150-step GRPO on `Qwen2.5-Math-1.5B` (2.6h) and `Qwen3-1.7B-Base` (2.6h); checkpoints every 15 steps yield 20–100% curve + free 20% `RELEX` | **5.2 hrs** | **$13.00** |
| **3** | **RQ1 Weight/Bridge Transport** | Controlled $\Delta W_{\text{SFT}}$ vs. $\Delta W_{\text{RLVR}}$ direct/bridge/SVD geometry diagnostics (0.6h) + 25% GRPO polish on both targets (1.4h) | **2.0 hrs** | **$5.00** |
| **4** | **RQ2/RQ3 Distillation Matrix** | Across both targets at 25% & 50% matched budgets: Rollout-SFT + GRPO (1.6h), Endpoint OPD + Logit-Shift `Direct-OPD` (2.2h), Adaptive-Handoff OPD (2.0h) | **5.8 hrs** | **$14.50** |
| **5** | **Evals, 2nd Seed & Buffer** | Batched vLLM Pass@16 / avg@16 across MATH-500, AMC23, GSM8K, MBPP+ (1.2h) + 1 headline confirmation seed on `Qwen3-1.7B-Base` (1.0h) + retry buffer (0.8h) | **3.0 hrs** | **$7.50** |
| **Total** | **Complete Stage 1 Study** | **Full small-scale empirical & mechanistic paper** | **20.0 hrs** | **$50.00** |

### Execution Rigor & Cost Guardrails
* **Strong, Well-Tuned Scratch Baselines:** Spend Step 0 verifying LR, KL penalty, and group size ($G=8$) so the 100% From-Scratch GRPO (+ `RELEX`) curves are genuinely competitive—not strawmen.
* **Early Cold-Start-Hard Slice Verification:** Measure $\text{Pass@16}(M_2^{\text{base}}) \approx 0$ vs. $\text{Pass@16}(M_1^{\text{RL}}) > 0$ in Step 0. If standard MATH Levels 1–3 are already too easy for `Qwen/Qwen3-1.7B-Base`, immediately weight the training and evaluation slices toward MATH Levels 4–5 and AMC-difficulty prompts before spending Step 2 compute.
* **Variance Control:** Report `avg@16` and `Pass@16` on all benchmarks and allocate 1.0 hr in Step 5 to confirm the headline Adaptive-Handoff vs. Rollout-SFT/Scratch gap on a second random seed.
* **Platform Discipline:** Always launch via **HF Jobs** with hard wall-clock timeouts (e.g., `--timeout 3h`) and automated artifact push—never leave an interactive HF Space running idle. If single-A100 step time exceeds ~75s/step in Step 0, trim the 100% reference budget from 150 steps to 110–120 steps (scaling 20–60% slices proportionally) to stay strictly inside the $50.00 cap.

---

## 6. Go/No-Go Gate & Stage 2 Scale-Up Path (4B–8B)

### Stage 1 Go/No-Go Signal (End of $50 Study)
* **Strong Positive (Proceed to Stage 2):** Adaptive-Handoff OPD preserves Pass@16 and entropy $H(\pi_\theta)$, breaks past $M_1^{\text{RL}}$'s accuracy ceiling on `Qwen/Qwen3-1.7B-Base`, and beats From-Scratch GRPO + `RELEX` at $\le$30–40% compute on the cold-start-hard slice, while RQ1 cleanly isolates why weight/activation bridges behave differently on $\Delta W_{\text{SFT}}$ vs. $\Delta W_{\text{RLVR}}$.
* **Clean Negative (Still Publishable at Small Scale):** Weight/bridge transport fails on $\Delta W_{\text{RLVR}}$ while succeeding on $\Delta W_{\text{SFT}}$ on the exact same pair, and/or Rollout-SFT vs. OPD vs. `RELEX` reveals a clean Pareto law under strict FLOP accounting.

### Stage 2 Expansion Plan (Once Positive Results Are Confirmed)
With Stage 1 validated for $50, expand compute (~$2,500–$5,000 on 8× H100/H200 cloud nodes for 2–3× better rollout throughput per dollar than 8× A100) to upgrade the study into a full **ICML / NeurIPS / ICLR** submission:
1. **Model Scale-Up:** `Qwen2.5-Math-7B-Base` $\to$ `Qwen3-4B-Base` and `Qwen3-8B-Base`, plus `Llama-3-8B` $\to$ `Llama-3.1-8B`.
2. **Harder Benchmarks & Second Domain:** Add **AIME 2025/2026** (avg@32 / Pass@32), **OlympiadBench**, and full RLVR in **Code Generation** (`LiveCodeBench`, `MBPP+`).
3. **Full Multi-Seed & Out-of-Sample RQ4 Validation:** 3-seed error bars across 20%/40%/60%/100% budgets and out-of-sample testing of the RQ4 decision matrix across additional cross-family pairs (`Llama-3.2-3B` $\to$ `Qwen3-4B-Base`).

---

## 7. Expected Contributions & Risk Mitigation

### Primary Contributions
1. **First Compute-Matched Taxonomy of Post-Hoc RLVR Policy Migration:** Evaluates weight/activation bridges, off-policy rollout SFT, static OPD, adaptive-handoff migration, and fast from-scratch RLVR (`RELEX`) on equal FLOP/GPU-hour budgets.
2. **Controlled Mechanistic Account of RLVR Transfer Failure:** Apples-to-apples ablation of $\Delta W_{\text{SFT}}$ vs. $\Delta W_{\text{RLVR}}$ on identical model pairs, separating effective rank, norm disparity, and input-trigger misalignment alongside Pass@1 vs. Pass@16 and entropy trajectories.
3. **Adaptive-Handoff Migration for Weak-Teacher-to-Strong-Base Upgrades:** An architecture-agnostic method that uses $M_1^{\text{RL}}$ to overcome sparse-reward cold starts while annealing KL supervision before $M_1^{\text{RL}}$ caps $M_2$'s ceiling.

### Risk Mitigation
* **Risk 1: `Qwen/Qwen2.5-1.5B` + GRPO ($M_1^{\text{RL}}$) is weaker than `Qwen/Qwen3-1.7B-Base` on standard math.**
  * *Mitigation:* Checked immediately in Step 0. If `Qwen3-1.7B-Base` starts too strong on MATH Levels 1–3, train/eval on the verified cold-start-hard slice (Levels 4–5 + AMC23) or start $M_1^{\text{RL}}$ from `Qwen/Qwen2.5-Math-1.5B` for the cross-generation pair while keeping `Qwen/Qwen2.5-1.5B` $\to$ `Qwen/Qwen2.5-Math-1.5B` for same-lineage.
* **Risk 2: From-Scratch RLVR + `RELEX` catches up on warm-startable math.**
  * *Mitigation:* Cold-start-hard stratification isolates zero-gradient prompts where early `RELEX` has no signal to extrapolate, and we also test **Adaptive-Handoff Migration + `RELEX`**.
* **Risk 3: Single-A100 step time runs slower than ~75s/step.**
  * *Mitigation:* Benchmark step time in Step 0; if slower, reduce 100% reference from 150 to 110–120 steps or tighten `max_tokens` from 2048 to 1536 so the entire matrix stays strictly within 20.0 A100 hours ($50.00).
