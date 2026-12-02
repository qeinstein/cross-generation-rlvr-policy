# Literature Review: Cross-Generation RLVR Policy Migration (2023–2026)

This document synthesizes **32 foundational and recent papers (2023–late 2026)** across RLVR optimization, parameter geometry, cross-model weight/adapter transfer, entropy dynamics, and weak-to-strong on-policy distillation.

---

## 1. Framing the Problem: Three Transport Spaces & the Ceiling Paradox

When a new, stronger open-weight base model $M_2^{\text{base}}$ is released, teams operating an expensive legacy policy $M_1^{\text{RL}}$ face a **post-hoc migration** problem in an asymmetric **weak-teacher-to-strong-base** regime:

$$\text{Acc}(M_2^{\text{base}}) < \text{Acc}(M_1^{\text{RL}}) < \text{Acc}(M_2^{\text{RL, full}})$$

Existing literature addresses isolated pieces of this problem across **three distinct transport spaces**, without providing a compute-matched comparison across them in the cross-generation RLVR upgrade setting:

1. **Weight / Activation Space ($\Delta W_{M_1} = W_{M_1^{\text{RL}}} - W_{M_1^{\text{base}}}$):** Task arithmetic, selective/sparse deltas, SVD direction projection, or learned activation bridges (`GRAFT`, `GradFix`, `Cross-LoRA`, `Reasoning Vectors`).
2. **Trajectory Space:** Off-policy rollout SFT (rejection sampling) or mixed-policy RL (`LUFFY`, `UFT`).
3. **Logit / Policy-Shift Space ($\pi_{M_1^{\text{RL}}}$ and $\Delta \log \pi_{M_1} = \log \pi_{M_1^{\text{RL}}} - \log \pi_{M_1^{\text{base}}}$):** On-policy distillation (`GKD`, `EOPD`, `REOPOLD`) and weak-to-strong policy-shift distillation (`Direct-OPD`, `OPRD`), alongside our proposed **Adaptive-Handoff On-Policy Migration**.

---

## 2. Surveyed Literature Across Five Pillars (32 Papers)

### Pillar A — RLVR & GRPO Foundations (5 Papers)

| # | Paper | Authors / Venue / Date | Reference | Core Finding Relevant to Migration |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **DeepSeekMath** | Shao et al., 2024 | `arXiv:2402.03300` | Introduced **GRPO**, replacing the PPO critic with group-relative advantage estimation. |
| 2 | **DeepSeek-R1** | DeepSeek-AI, Jan 2025 | `arXiv:2501.12948` | Demonstrated pure RLVR elicits long-CoT reasoning and self-reflection without an SFT warmup. |
| 3 | **DAPO** | ByteDance Seed & Tsinghua AIR, Mar/May 2025 | *DAPO: An Open-Source LLM RL System at Scale* | Introduced decoupled clipping (`clip-higher`) and dynamic sampling to filter zero-gradient prompt groups in RLVR. |
| 4 | **Dr. GRPO** | Liu et al. (Sea AI Lab), Mar 2025 | *Understanding R1-Zero-Like Training* | Identified length and std-normalization biases in vanilla GRPO that inflate incorrect outputs; proposed unbiased **Dr. GRPO**. |
| 5 | **SimpleRL-Zoo** | Zeng et al., Mar 2025 | *Zero RL for Open Base Models* | Evaluated zero-RL across 10 base models (0.5B–32B), showing pretraining priors strongly govern RLVR emergence. |

---

### Pillar B — RLVR Update Geometry, Sparsity & Forgetting (6 Papers)

| # | Paper | Authors / Venue / Date | Reference | Core Finding Relevant to Migration |
| :-: | :--- | :--- | :--- | :--- |
| 6 | **RL Finetunes Small Subnetworks in LLMs** | Mukherjee et al., NeurIPS 2025 | `arXiv:2505.11711` | **Critical:** RL/RLVR natively modifies only **5–30% of parameters** (sparse), yet updates remain **nearly full-rank spatially** inside weight matrices. |
| 7 | **The Multiple Ticket Hypothesis** | Adewuyi et al., Feb 2026 | `arXiv:2602.01599` | Training even 1% of *randomly* masked weights matches full-parameter RLVR due to implicit per-step KL bounds. |
| 8 | **RELEX** | Wei et al., May 2026 | `arXiv:2605.21468` | RLVR trajectories are **rank-1 in time** ($\Delta W(t) \approx c(t) V_1$); extrapolating from 15–20% of steps matches 100% RLVR on warm-startable math. |
| 9 | **SparseRL-Sync** | May 2026 | `arXiv:2605.07330` | Exploited extreme element-wise sparsity of RLVR updates for ~100× lossless weight-sync compression. |
| 10 | **Structure Over Scale** | Kazakov & Javat, TMLR Oct 2026 | *Rethinking Adaptation for RLVR* | Standard high-rank LoRA suffers spectral rank collapse in cold-start RLVR; structured adapters (DoRA/QuanTA) stay stable. |
| 11 | **RL's Razor** | Shenfeld et al., NeurIPS 2025 | `arXiv:2509.04259` | Online RL forgets dramatically less than SFT because on-policy updates stay implicitly **KL-minimal** to the base model. |

---

### Pillar C — Weight-Delta, Task-Vector & Cross-Model Adapter Transfer (10 Papers)

| # | Paper | Authors / Venue / Date | Reference | Core Finding Relevant to Migration |
| :-: | :--- | :--- | :--- | :--- |
| 12 | **Task Arithmetic** | Ilharco et al., ICLR 2023 | *Editing Models with Task Arithmetic* | Established linear composition of weight deltas $\tau = \theta_{\text{ft}} - \theta_{\text{base}}$ under shared initialization. |
| 13 | **TIES-Merging** | Yadav et al., NeurIPS 2023 | *Minimizing Interference in Model Merging* | Resolved multi-vector parameter conflicts via magnitude trimming and sign election. |
| 14 | **Chat Vector** | Huang et al., ACL 2024 | *Chat Vector* | Transferred instruction alignment across continually pretrained same-lineage models via $\theta_{\text{chat}} - \theta_{\text{base}}$. |
| 15 | **Trans-LoRA** | May 2024 | `arXiv:2405.17258` | Enabled data-free cross-family LoRA transfer using LLM-generated synthetic task data. |
| 16 | **Cross-LoRA** | Aug 2025 | `arXiv:2508.05232` | Data-free, training-free cross-model SFT LoRA transfer via SVD subspace alignment (`LoRA-Align`) and projection (`LoRA-Shift`). |
| 17 | **Reasoning Vectors** | Zbeeb et al., Sept 2025 | *Transferring CoT via Task Arithmetic* | Extracted $v_{\text{reason}} = \theta_{\text{GRPO}} - \theta_{\text{SFT}}$; transfers CoT gains across models with **identical base initialization**. |
| 18 | **GradFix** | ICLR 2026 | `arXiv:2510.09658` | Re-bases SFT task vectors onto differently pretrained models by masking against target-model gradient signs. |
| 19 | **GRAFT** | 2025/2026 | *Cross-Backbone LoRA Reuse* | Uses learned linear activation bridges to transfer SFT LoRAs across related backbones (e.g., `Qwen2.5` $\to$ `Qwen2.5-VL`). |
| 20 | **DoTS / Consolidating RLVR / Selective-RL** | May–Oct 2026 | `DoTS`; `arXiv:2608.27409`; `arXiv:2610.08659` | Showed RLVR deltas are ~30× smaller in norm than SFT deltas (~45% sign conflict in `DoTS`); selective dominant-direction transfer works on sibling backbones (`Selective-RL`). |
| 21 | **GrowRL** | Tian et al., Oct 2026 | `arXiv:2610.16489` | Freezes backbone and grows modular attention/FFN pathways during RL for cross-model transfer, *but requires changing $M_1$'s architecture before RL*. |

---

### Pillar D — SFT vs. RL, Pass@k Limits & Entropy Collapse (5 Papers)

| # | Paper | Authors / Venue / Date | Reference | Core Finding Relevant to Migration |
| :-: | :--- | :--- | :--- | :--- |
| 22 | **SFT Memorizes, RL Generalizes** | Chu et al., ICML 2025 | *Comparative Study of Post-training* | SFT memorizes training rules while outcome-based RL generalizes OOD (though SFT stabilizes format). |
| 23 | **Does RL Really Incentivize Reasoning Beyond the Base Model?** | Yue et al., NeurIPS 2025 Oral | *Limit of RLVR (Pass@k)* | RLVR raises Pass@1 by sharpening existing paths while base models often match or beat RLVR at large Pass@$k$. |
| 24 | **The Entropy Mechanism of RL for Reasoning LLMs** | Cui et al., May 2025 | `arXiv:2505.22617` | Established the empirical scaling law $R = -a e^H + b$: performance is traded from entropy and plateaus when $H \to 0$. |
| 25 | **STEER & Revisiting Entropy in RL** | Hao et al. (Oct 2025); Jin et al. (Nov 2025) | `arXiv:2510.10150`; `arXiv:2511.05993` | Characterized token-level entropy change driven by advantage-logit covariance and proposed entropy-modulated reweighting (`STEER`). |
| 26 | **OPEFO** | May 2026 | `arXiv:2605.11491` | Showed entropy-decreasing tokens dominate GRPO updates; balanced on-policy entropy flow to prevent collapse. |

---

### Pillar E — On-Policy Distillation & Weak-to-Strong RLVR (6+ Papers)

| # | Paper | Authors / Venue / Date | Reference | Core Finding Relevant to Migration |
| :-: | :--- | :--- | :--- | :--- |
| 27 | **Weak-to-Strong Generalization** | Burns et al., ICML 2024 | `arXiv:2312.09390` | Framed how strong students supervised by weaker models can exceed the weak teacher's performance. |
| 28 | **GKD (On-Policy Distillation)** | Agarwal et al., ICLR 2024 | *Learning from Self-Generated Mistakes* | Introduced on-policy student rollouts + dense teacher logit supervision (Reverse KL / JSD) to cure exposure bias. |
| 29 | **LUFFY & UFT** | Yan et al. (NeurIPS 2025); Liu et al. (May 2025) | `arXiv:2504.14945`; `arXiv:2505.16984` | Blended off-policy stronger-model traces directly into GRPO via regularized importance sampling (`LUFFY`) or unified SFT+RFT (`UFT`). |
| 30 | **EOPD & REOPOLD** | Jin et al. (ICML 2026); Ko et al. (2026) | `arXiv:2603.07079`; *REOPOLD* | Prevented OPD entropy collapse via dynamic forward/reverse KL mixing (`EOPD`) and clipped token-credit relaxation (`REOPOLD`). |
| 31 | **Direct-OPD & OPRD** | Feng et al. (July 2026); Park, Bae et al. (Sept 2026) | *Direct-OPD*; *OPRD* | **Critical:** Isolated the weak teacher's RL *policy shift* $\Delta \log \pi_{M_1} = \log \pi_{M_1^{\text{RL}}} - \log \pi_{M_1^{\text{base}}}$ as a dense reward (`Direct-OPD`) or gradient amplifier (`OPRD`) on the strong student's rollouts. |
| 32 | **SCOUT** | Huang et al., Sept 2026 / NeurIPS | `arXiv:2609.38360` | Demonstrated that student rollouts in OPD are **off-policy for the teacher**, degrading teacher logit quality on long student prefixes without adaptation. |

---

## 3. Synthesis of Open Gaps Targeted by This Project

1. **Temporal Rank-1 vs. Spatial Full-Rank Sparse Paradox:** RLVR updates are rank-1 in time (`RELEX`) yet element-wise sparse and nearly full-rank spatially inside matrices (`Mukherjee et al.`), with ~30× smaller norms than SFT (`DoTS`). Nobody has run a controlled $\Delta W_{\text{SFT}}$ vs. $\Delta W_{\text{RLVR}}$ transport ablation on the identical $(M_1, M_2)$ pair to isolate why SFT bridges fail on RLVR across generations.
2. **Weight-Delta vs. Logit-Shift vs. Endpoint Distillation Under Equal Compute:** `Direct-OPD` ($\Delta \log \pi_{M_1}$) is the logit-space counterpart of a weight delta ($\Delta W_{M_1}$), while `Rollout-SFT` operates in trajectory space and endpoint `OPD` matches $\pi_{M_1^{\text{RL}}}$. No study compares all three spaces head-to-head against fast from-scratch RLVR (`RELEX`) under strict FLOP/GPU-hour accounting—nor across both warm-startable and sparse-reward cold-start-hard slices.
3. **Cross-Generation Off-Policy Teacher Shift (`SCOUT`) & Adaptive Handoff:** When $M_1$ and $M_2$ come from *different* pretraining generations (`Qwen2.5` $\to$ `Qwen3`), $M_2$'s CoT prefixes are even further off-policy for $M_1^{\text{RL}}$ than in same-generation scaling. Testing whether static `Direct-OPD` / endpoint OPD degrades or caps $M_2$ across generations—and whether **Adaptive-Handoff** ($\beta(x, t) \to 0$ once $M_2$ matches/beats $M_1^{\text{RL}}$) resolves the ceiling—is completely open.

---

## 4. Recommended 3-Paper Starter Reading List

1. **Geometry Pillar:** Mukherjee et al. (NeurIPS 2025) — *Reinforcement Learning Finetunes Small Subnetworks in Large Language Models* (`arXiv:2505.11711`), paired with skimming **RELEX** (`arXiv:2605.21468`) for the rank-1-in-time vs. full-rank-in-space contrast.
2. **Evaluation & Entropy Pillar:** Yue et al. (NeurIPS 2025 Oral) — *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*, paired with skimming **Cui et al.** (`arXiv:2505.22617`) for the $R = -a e^H + b$ entropy law.
3. **Closest 2026 Frontier Pillar:** Feng et al. (July 2026) — *Weak-to-Strong Generalization via Direct On-Policy Distillation (`Direct-OPD`)*, directly motivating our logit-shift vs. weight-delta vs. adaptive-handoff cross-generation comparison.
