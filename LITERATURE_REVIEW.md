# Literature Review: Cross-Generation RLVR Policy Migration (2023–2026)

This document synthesizes **47 foundational and recent papers (2023–late 2026)** across RLVR optimization, parameter geometry, cross-model weight/adapter transfer, entropy dynamics, and weak-to-strong on-policy distillation.

---

## 1. Framing the Problem: Pretraining–RL Overlap Across Generations

When a new, stronger open-weight base model $M_2^{\text{base}}$ is released, teams operating an expensive legacy policy $M_1^{\text{RL}}$ face a **post-hoc migration** problem in an asymmetric **weak-teacher-to-strong-base** regime:

$$\text{Acc}(M_2^{\text{base}}) < \text{Acc}(M_1^{\text{RL}}) < \text{Acc}(M_2^{\text{RL, full}})$$

Existing literature explores **three distinct transport spaces**—**Weight / Activation Space** ($\Delta W_{M_1}$), **Trajectory Space** (`Rollout-SFT`, `PrefixRL`, `LUFFY`, `GRAFT-RLVR`), and **Logit / Policy-Shift Space** (`GKD`, `Direct-OPD`, `OPRD`, `Waypoint-OPD`, `Sequential OPD`$\to$`RL`)—while treating transfer as a two-model problem and overlooking **Pretraining–RL Double-Counting** ($\Delta_{\text{Gen}} \parallel \Delta_{\text{RL}}$), which motivates our **Residual Policy-Shift Migration (`Res-OPD`)**.

---

## 2. Surveyed Literature Across Five Pillars (44 Papers)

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
| 9 | **SparseRL-Sync** | May 2026 | `arXiv:2605.07330` | Systems work showing per-step RL parameter changes are 99%+ sparse, enabling ~100× weight-sync compression. |
| 10 | **Structure Over Scale** | Kazakov & Javat, 2026 (ICML WS / TMLR) | `arXiv:2611.27148` | Standard high-rank LoRA suffers spectral rank collapse in cold-start RLVR; structured adapters (DoRA/QuanTA) stay stable. |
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
| 19 | **GRAFT-Bridge** *(disambiguated)* | 2025/2026 | *Cross-Backbone LoRA Reuse* | Uses learned linear activation bridges to transfer SFT LoRAs across related backbones (distinct from **GRAFT-RLVR**, #32 below). |
| 20 | **DoTS / Consolidating RLVR / Selective-RL / SAR-Merging** | May–Oct 2026 | `DoTS`; `arXiv:2608.27409`; `arXiv:2610.08659`; KDD 2026 | `DoTS` reports ~30× smaller $L_2$ norm in RLVR vs. SFT deltas; `SAR-Merging` shows standard merging degrades sparse RLVR updates ("Sparsity Curse"). |
| 21 | **GrowRL** | Tian et al., Oct 2026 | `arXiv:2610.16489` | Freezes backbone and grows modular attention/FFN pathways during RL for cross-model transfer, *but requires changing $M_1$'s architecture before RL*. |

---

### Pillar D — SFT vs. RL, Pass@k Limits & Entropy Collapse (6 Papers)

| # | Paper | Authors / Venue / Date | Reference | Core Finding Relevant to Migration |
| :-: | :--- | :--- | :--- | :--- |
| 22 | **SFT Memorizes, RL Generalizes** | Chu et al., ICML 2025 | *Comparative Study of Post-training* | SFT memorizes training rules while outcome-based RL generalizes OOD (though SFT stabilizes format). |
| 23 | **Does RL Really Incentivize Reasoning Beyond the Base Model?** | Yue et al., NeurIPS 2025 Oral | *Limit of RLVR (Pass@k)* | RLVR raises Pass@1 by sharpening existing paths while base models often match or beat RLVR at large Pass@$k$. |
| 24 | **Beyond the 80/20 Rule** | Wang et al., NeurIPS 2025 | `arXiv:2506.01939` | ~80% of reasoning tokens are low-entropy execution; RLVR gains come primarily from the ~20% high-entropy "forking" tokens. |
| 25 | **The Entropy Mechanism of RL for Reasoning LLMs** | Cui et al., May 2025 | `arXiv:2505.22617` | Established the empirical scaling law $R = -a e^H + b$: performance is traded from entropy and plateaus when $H \to 0$. |
| 26 | **STEER & Revisiting Entropy in RL** | Hao et al. (Oct 2025); Jin et al. (Nov 2025) | `arXiv:2510.10150`; `arXiv:2511.05993` | Characterized token-level entropy change driven by advantage-logit covariance and proposed entropy-modulated reweighting (`STEER`). |
| 27 | **OPEFO** | May 2026 | `arXiv:2605.11491` | RLVR optimization method showing entropy-decreasing tokens dominate GRPO updates; balances on-policy entropy flow to prevent collapse. |

---

### Pillar E — Off-Policy Trajectories, On-Policy Distillation & Weak-to-Strong RLVR (10 Papers)

| # | Paper | Authors / Venue / Date | Reference | Core Finding Relevant to Migration |
| :-: | :--- | :--- | :--- | :--- |
| 28 | **Weak-to-Strong Generalization** | Burns et al., ICML 2024 | `arXiv:2312.09390` | Framed how strong students supervised by weaker models can exceed the weak teacher's performance. |
| 29 | **GKD (On-Policy Distillation)** | Agarwal et al., ICLR 2024 | *Learning from Self-Generated Mistakes* | Introduced on-policy student rollouts + dense teacher logit supervision (Reverse KL / JSD) to cure exposure bias. |
| 30 | **LUFFY & UFT** | Yan et al. (NeurIPS 2025); Liu et al. (May 2025) | `arXiv:2504.14945`; `arXiv:2505.16984` | Blended off-policy stronger-model traces into GRPO via regularized importance sampling (`LUFFY`) or unified SFT+RFT (`UFT`). |
| 31 | **PrefixRL** | Setlur et al., Jan 2026 | *Reuse your FLOPs* | Conditions on-policy RL on successful off-policy prefixes when correct traces are rare, avoiding the entropy collapse of naive trace SFT. |
| 32 | **GRAFT-RLVR** *(disambiguated)* | Sept 2026 | `arXiv:2609.37868` | *Gated Replacement of Answer-Failed groups with peer Trajectories*: replaces all-fail GRPO groups with successful peer-model rollouts at $\le$3B. |
| 33 | **EOPD & REOPOLD** | Jin et al. (ICML 2026); Ko et al. (2026) | `arXiv:2603.07079`; *REOPOLD* | Prevented OPD entropy collapse via dynamic forward/reverse KL mixing (`EOPD`) and clipped token-credit relaxation (`REOPOLD`). |
| 34 | **Sequential Beats Joint** | Li et al., EMNLP 2026 | *Interplay between OPD and RLVR* | Two-stage sequential `OPD` $\to$ `RLVR` consistently outperforms joint weighted optimization by separating coverage expansion from sharpening. |
| 35 | **Direct-OPD, $\text{OPD}^2$, & W2S-OPD** | Feng et al. (July 2026); Heo et al. (NAVER AI, July 2026) | `arXiv:2607.05394`; `arXiv:2607.15161`; *W2S-OPD* | **Closest baselines:** Transfer $\Delta_{\text{RL}} = \log \pi_{M_1^{\text{RL}}} - \log \pi_{M_1^{\text{base}}}$ onto the student's rollouts (`Direct-OPD`, On-Policy Delta Distillation $\text{OPD}^2$), but add $\Delta_{\text{RL}}$ blindly without accounting for generational pretraining shift $\Delta_{\text{Gen}}$. |
| 36 | **OPRD & Waypoint-OPD** | Park et al. (Sept 2026); Oct 2026 | *OPRD*; `arXiv:2610.21601` | Amplify verifier-aligned teacher shifts (`OPRD`) or gate endpoint shifts via intermediate teacher checkpoint agreement (`Waypoint-OPD`), tested on same-generation scaling. |
| 37 | **SCOUT** | Huang et al., Sept 2026 / NeurIPS | `arXiv:2609.38360` | Co-training framework adapting the teacher via RLVR on student prefixes after documenting that teacher continuation performance degrades as off-policy student prefixes grow longer. |
| 38 | **On the Geometry of On-Policy Distillation** | Shen, Li, Yin, Leong, Wang, Chen, Han, Lee, & Fung (June 2026) | `arXiv:2606.07082` | Shows OPD operates in a "relaxed off-principal regime" that rapidly locks into a narrow low-rank subspace (rank-16 preserves OPD while degrading SFT), and that token sparsification and off-policy rollouts preserve these rank dynamics—directly supporting our offline low-rank policy compilation. |
| 39 | **Separating Base-Model and RL Contributions to Math Reasoning Gains** | Tomas Sikora (Brno Univ. of Technology, Nov 30, 2026) | `arXiv:2612.00364v1` | Proves on single-model GRPO that the base model dictates *where* changes occur (top-20% most uncertain positions recover 67%–85% of GSM8K gains vs. 25%–38% random), while RL dictates *which* token is picked (injecting GRPO choices at the first 10 disagreement points fixes 85%–88% of GRPO-corrected errors). Remains **single-model / single-generation**—whereas we discover *cross-generation* pretraining absorption on those exact top-20% forks (`+23.1 pp` above sharpening null) and exploit fork localization for offline Rank-1 compilation with zero `Pass@64` collapse. |
| 40 | **Proxy OPD** | Fu et al., rev. Nov 2026 | `arXiv:2607.11505` | Uses a proxy policy difference to guide strictly **online** cross-scale / cross-generation OPD. Does not measure generational pretraining absorption ($\Delta_{\mathrm{Gen}}$ vs. $\Delta_{\mathrm{RL}}$), does not benchmark against single-model **RELEX** (`arXiv:2605.21468`), and does not achieve offline Rank-1 compilation. |
| 41 | **Rethinking Relative Policy Differences** | Wu et al., Oct 2026 | `arXiv:2610.13205` | Analyzes and refines relative policy-difference objectives for strictly **online** cross-scale / cross-generation OPD. Like Proxy OPD, does not quantify generational pretraining absorption above a sharpening null, omits RELEX as a zero-migration baseline, and requires online rollouts rather than offline Rank-1 compilation. |
| 42 | **Consolidating RLVR Capabilities Across Domains** | Wu et al., Aug–Sep 2026 | `arXiv:2608.27409` | Compares same-base Task Arithmetic vs. Mix RL vs. Multi-Teacher OPD (MOPD) for combining RLVR domain skills. **Crucial limitation:** Task Arithmetic strictly requires all domain experts to share one frozen base initialization $\theta_0$—making it mathematically undefined across base generations, whereas our offline Rank-1 fork compilation enables cross-generation policy algebra across *distinct* previous-generation teachers (e.g., `Qwen2.5` Math + `AceCoder-7B` Code onto `Qwen3-1.7B-Base`). |
| 43 | **Learning to Steer, Steering to See** | Cai et al., Sep 2026 | `arXiv:2609.34344` | Learns online steering vectors on a single frozen base model to modulate reasoning exploration. Remains strictly single-model and online—no cross-generation pretraining absorption analysis and no offline fork-localized compilation. |
| 44 | **There Is No Free Lunch in RLVR** | Oct 2026 | `arXiv:2610.39295` | **Theoretical anchor:** Proves that single-model Pass@1-increasing exponential tilts inevitably force a large-$k$ Pass@$k$ crossover below the base model. Directly frames why single-model RLVR, RELEX, and blind all-token OPD can compress large-$k$ coverage, and motivates evaluating Fork-20% vs. AllTok-raw on both `avg@k` and `Pass@k` across scales. |

*(Additional late-2026 baselines tracked in [`goal.md`](goal.md) and implemented in [`src/online/`](src/online/) / [`src/compiler/cross_tokenizer.py`](src/compiler/cross_tokenizer.py): **S²D-OPD** [Not Every Token Is Worth Distilling, Sept 2026], **Byte-Prefix Marginalization** [`arXiv:2607.22334`, July 2026], and **Rethinking Cross-Tokenizer OPD** [`arXiv:2610.08448`, Oct 2026].)*

---

### Closest prior work: adding a shift while decoding (added 2026-12-22)

These were missing from the review, and RAST is the closest work we have found. All three add the difference between a tuned and an untuned small model to a larger model's scores at every decoding step. None trains the target model.

| Paper | Authors / Date | Reference | What it does | Difference from ours |
| :--- | :--- | :--- | :--- | :--- |
| **RAST: Reasoning Activation in LLMs via Small-model Transfer** | Ouyang et al., May 2025 | `arXiv:2506.15710` | Adds a small model's RL shift to a larger base model. Reports that these shifts barely depend on model size. | Same signal as ours. It needs the teacher and its base loaded at inference time and one shared vocabulary; we compile the shift into a small adapter once. |
| **Tuning Language Models by Proxy** | Liu et al., Jan 2024 | `arXiv:2401.08565` | Adds the shift from a tuned small model to a large, possibly black-box, model. | Not about RL. Same inference-time cost as RAST. |
| **Logit Arithmetic Elicits Long Reasoning Capabilities Without Training** (ThinkLogit) | Zhang et al., Jul 2025 | `arXiv:2507.12759` | Uses a small reasoning model to push a large model towards long reasoning. | The shift comes from a distilled reasoning model. Same inference-time cost. |

**What this means for novelty:** "the RL shift moves between models" is already published. What we can still claim, if the experiments support it, is that the shift fits in a very small adapter, that it survives a change of model family and tokenizer, and a measurement of how much of the gain it carries. RAST is therefore the main reference in [`plan.md`](plan.md).

### Overlap check, 2026-12-23

| Paper | Reference | What it already shows | What it does not do |
| :--- | :--- | :--- | :--- |
| **Direct-OPD** | `arXiv:2607.05394` | Trains a stronger model on a weaker model's RL shift. Qwen3-1.7B goes from 48.3 to 58.3 on AIME 2024 in 4 hours on 8 A100s. | Trains on the student's own rollouts, not offline; the paper text mentions no small adapter |
| **CompassOPD** | `arXiv:2609.10154` | Moves a within-family likelihood shift to a student from another family; up to 5.5 points better than plain cross-family distillation. | The shift is strong teacher minus a weaker model of the same family, not RL minus its base; trains on student rollouts |
| **Direct-OPD, read again 2026-12-23** | `arXiv:2607.05394` | Weak teacher into stronger students works there (JustRL-1.5B into Qwen3-1.7B, Qwen3-4B and R1-Distill-7B), copying the weak teacher itself hurts, and the shift beats direct RL on R1-Distill-7B at equal steps. | All its models descend from Qwen or R1-Distill-Qwen. Direct RL is matched by steps, not trained to the end. So "nobody compared with real RL" would be false |
| **The Arithmetic of LLM Post-Training** | `arXiv:2612.17722` | Moves a fixed RL update between Qwen3 lineages of the same base that differ in seed: helps early recipients, hurts mature ones. | Same base model on both sides; the paper leaves other families open |
| **RL Can Be Recovered From Its Own Rollouts** | `arXiv:2611.33102` | Maximum-likelihood training on an RL run's archived answers recovers its performance. | Same base in the main result; makes SFT on teacher answers a strong, expected baseline |
| **When Do We Need On-Policy Distillation?** (Semi-OPD, added 2026-12-23) | `arXiv:2610.11291` | Distils on answers the initial student wrote once. Beats online distillation in 14 of 17 teacher-student pairs, up to 11.4x faster. **So "offline matches online" is already published for ordinary distillation.** | Copies the whole teacher. A text search of the paper finds no RL-minus-base shift, no Llama or Gemma, no LoRA. Our `--shift teacher` arm is close to this method |
| **Lightning OPD, DistOPD, R3-OPD** (added 2026-12-23) | `arXiv:2611.18648`, `arXiv:2612.21623` | More offline distillation with cached teacher scores, reported on par with or better than online | Whole teacher; agents and vision-language models |
| **ThinkLogit, later version** (added 2026-12-23) | `arXiv:2510.09354` | One 1.5B Qwen guider with its base steers Llama-3.3-70B, OLMo-2-32B and EXAONE-3.5-32B at answer time, no training, up to +25.9 points on MATH-500. RL-trained guiders are tested too | "One module for any family" exists, but as two extra models running beside every answer, not as a file. The guider in the cross-family test is distilled, not RL-trained |
| **PorTAL** (added 2026-12-23) | labs.ramp.com, Jul 2026 | A shared core learned on Qwen3-1.7B and 4B plus a thin refitted converter keeps about 98% of LoRA's lift on Qwen3-8B and 94% on Gemma-3-4B; Cross-LoRA keeps about 14% on Qwen3-8B | 14 multiple-choice tasks; generation is listed as future work; no RL |
| **Universal Activation Bus** (added 2026-12-23) | `arXiv:2608.09521` | One linear converter pair per model, fitted on unlabelled matched text, lets probes and SAE features be shared across five models | Reading tools, not skills |
| **What Will Post-Training Fix?** (added 2026-12-23) | `arXiv:2610.04978` | Eighteen public RL and distillation runs on two base models (R1-Distill-Qwen-1.5B, Qwen2.5-Math-1.5B): runs on one base agree on which rarely solved problems improve (noise ceiling about 0.9), the two bases agree only at 0.25. "The shared component belongs to the base model." | Compares finished runs only; never moves one base's RL change into another base. Overlaps with any plan to map whose problems improve, so it must be cited and used as the starting point |
| **Delta Steering: Can RLVR Math Reasoning Transfer Across Models?** (added 2026-12-23) | `arXiv:2612.29747` | Moves rank-1 RL weight directions between Qwen2.5-1.5B models: +2.25 points on 400 MATH-500 problems, not significant (p = 0.298). Calls reliable cross-model improvement an open problem and lists cross-family transfer as unexplored. | Moves weights, not the change in probabilities; one family |
| **What RL Brings to Reasoning** (added 2026-12-23) | `arXiv:2610.24663` | Borrowing the RL model's token at about 4% of positions recovers 90.5% of the pass@1 gain on AIME; sharpening recovers 18 to 27% on MATH-500. | Each RL model steers only its own base |
| **ReasonMaxxer** (*Rethinking RL for LLM Reasoning*) | `arXiv:2605.06241` | A rank-32 adapter distilled from the RL model matches it on MATH-500 and GSM8K. An RL-free method matches full RL in minutes on one GPU. | The adapter is for the RL model's own base; nothing is moved to another model |

**Effect on our claims:** "the RL shift moves to another model", "a shift can cross model families" and "RL's change fits in a small adapter" are each published separately. What we did not find: extracting the shift once, offline, into a rank-1 adapter for a different base model, and measuring what share of a real RL run on that model it gives. ReasonMaxxer is also a possible baseline, since it needs no RL teacher. This was a quick search, not a full review; repeat it before restarting.

### One small file for every model family (added 2026-12-23)

Found by five Opus research agents and checked against each other. Read by me: TFRT's project page and PORT's introduction. The rest was read by
the agents, in part or in full; numbers are theirs. OpenReview blocks automated reading, so ICLR 2027 submissions are only partly covered.

| Paper | Where | What it shows | What it leaves |
|---|---|---|---|
| **TFRT: Training-Free RL Transfer Across LLMs** | tfrt-llm.github.io (Microsoft Research and others; no paper or code found yet) | One gradient of the target on its OWN answers, weighted by the source pair's RL shift, layer sizes copied from the source. Qwen3-4B to 8B: 17.3 to 45.3 (90% of direct RL); to OLMo-3-7B: 34.0 to 43.3 | Needs the source pair at install time; no SFT baseline; one foreign family |
| **PORT: Plug-In Capability Transfer** | `arXiv:2612.32946` | Fixed 0.5B modules plug unchanged into four families through byte matching | Medicine and safety, not reasoning; 0.5B, not megabytes |
| **Command-V**, **Anchor-Projected Representations**, **Ariadne** | `arXiv:2506.19140`, `2605.09875`, `2610.32581` | Move adapters, vectors or RL activation changes through maps fitted on fixed text | Translate after the fact; no gain shown on generated maths across families |
| **RISER**, **Master Key** | `arXiv:2601.09269`, `2604.06377` | Steering across Qwen and Llama on MATH: -0.4 to +0.2; with a map, at or below a step-by-step prompt | Same |
| **Cross-model Control**, **Inverse Value Learning** | `arXiv:2410.17599`, `2410.21027` | One small output model steers other models; across vocabularies only a module trained on several hosts worked acceptably | 15M to 7B parameters; no RL reasoning |
| **RL of Thoughts**, **rSIM** | `arXiv:2505.14140`, `2512.08300` | A small RL-trained planner moves unchanged between families (2,566 parameters: +0.5 to +5.2 on MATH) | Chooses strategies, not words |
| **Token cues** | `arXiv:2610.06851` | One or two opening tokens lift OLMo-3-7B from 42 to 78 on MATH-500 (its RL: 75); nothing works on Llama-3.1-8B; the best cue differs per model | A control every method here needs |
| **Universal Textual Teaching** | `arXiv:2610.12114` | One text file made with DeepSeek Flash lifts Qwen3.6-27B from 34.3 to 60.1 | Strong chat models only |

Read on OpenReview by me, 2026-12-23 (abstract and reviews, not the papers):

| Paper | Where | What it does | Outcome and lesson |
|---|---|---|---|
| **SpanShift** | ICLR 2027 submission `i26Cjm6qSf` | Trains each student ONLINE on its own answers, rewarded by the RL teacher's shift on raw text; Llama, Gemma and Mistral students | Rejected: +0.6 (maths) and +1.2 (code) over the best baseline, no intervals, 230 GPU-hours. No shared file, no one-step install, no unseen family |
| **Pilot, Pilot-X** | ICLR 2027 submission `mVHVsRvooy` | A transfer operator meta-trained with labels for ONE source and target pair, reused for other adapters; across architectures it uses the source's answers and one target backward pass | Withdrawn after three weak rejects: seven multiple-choice tasks, plain LoRA on the target is simpler and better, trained again for every pair |

Read on arXiv by me, 2026-12-23 (abstract, related work, porting section and conclusion):

| Paper | Where | What it does | What it leaves |
|---|---|---|---|
| **Internalizer** | `arXiv:2610.11715` | One shared network, pre-trained on five small open models, reads a host's activations on a document and writes a LoRA; carried over to the 284B DeepSeek v4 Flash | Every new model needs its own entry and exit layers trained (about 10% of the parameters). Tested on repeating documents, not on tasks or RL. It is the closest network to a shared scanner: "one shared network makes adapters for many models" is NOT ours to claim; "nothing is trained for the new model" and "it carries an RL gain" still are |

Titles seen but pages not read (the site's human check came back): CrossGMN `poJTvNuPke`, Logit Grafting `tzXBBz5tmq`, From Weights to Words
`kpcp40UgGj`, Training-Free Latent Memory Transfer `eUUqg3Cjf6`, MetaOPD. Read them before claiming novelty.

### Explicit Positioning vs. Late-2026 Frontier (Jul–Nov 2026)

| Dimension | Proxy OPD (`2607.11505`) & Rel. Policy Diff (`2610.13205`) | Consolidating RLVR (`2608.27409`) | Learning to Steer (`2609.34344`) | No Free Lunch in RLVR (`2610.39295`) | **Ours (Cross-Gen Fork Compilation)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Measures Generational Absorption ($\Delta_{\mathrm{Gen}}$ vs. Null)?** | No | No | No | No | **Yes** (`Qwen2.5→3`, `OLMo 3` 6-ckpt, `Llama-3.1`, `Qwen3.5`) |
| **Benchmarks Zero-Migration RELEX?** | No | No | No | No | **Yes** (`0.6B`–`14B`, `OLMo 3`, `Llama-3.1`, `Qwen3.5`, Math & Code) |
| **Offline Rank-1 Compilation (Zero Verifier)?** | No (strictly online) | No | No (online steering) | Theory only | **Yes** (`r=1`, 256 static prefixes, 0 verifiers, pure BF16) |
| **Cross-Generation Multi-Domain Policy Algebra?** | No | Same-base $\theta_0$ only | Single-model only | No | **Yes** (Step 17: `OLMo-3-7B` & `Qwen3-8B` additive `Math + Code`, `Fork+Fork` vs. `AllTok+AllTok`) |
| **Cross-Tokenizer / Cross-Architecture Offline Transfer?** | No (online only) | No | No | No | **Yes** (Steps 18–19: byte-aligned shared-support & BPM across `Qwen2.5 → Llama-3.1`, `OLMo-3 → Qwen3-8B`, `Qwen2.5 → Qwen3.5-9B` DeltaNet) |

---

## 3. The Core Open Gap Targeted by This Project ([`goal.md`](goal.md) / [`plan.md`](plan.md))

Every 2026 policy-shift method (`Direct-OPD`, `W2S-OPD`, `OPRD`, `Waypoint-OPD`) was designed and tested on **same-generation size scaling** (e.g., `Qwen3-4B` $\to$ `Qwen3-8B`), implicitly assuming the student base model has not already absorbed part of the teacher's RLVR update during newer pretraining.

When upgrading **across base-model generations** (`Qwen2.5` $\to$ `Qwen3`, `OLMo 3` Stage 1 $\to$ Stage 2, or cross-lab/cross-architecture), generational pretraining shifts $\Delta_{\text{Gen}} = \log \pi_{M_2^{\text{base}}} - \log \pi_{M_1^{\text{base}}}$ overlap with $M_1$'s RLVR shift $\Delta_{\text{RL}} = \log \pi_{M_1^{\text{RL}}} - \log \pi_{M_1^{\text{base}}}$:
* **Endpoint OPD** (`GKD`, `Sequential OPD`$\to$`RL`) erases pretraining progress wherever $\Delta_{\text{Gen}} > \Delta_{\text{RL}}$.
* **Blind Policy-Shift OPD** (`Direct-OPD`, `W2S-OPD`) **double-counts** pretraining progress wherever $\mathrm{sign}(\Delta_{\text{RL}})\Delta_{\text{Gen}} > 0$, over-sharpening logits and accelerating entropy collapse.
* **Residual Policy-Shift Migration (`Res-OPD` / $\Delta_{\mathrm{AF}}$)** was initially tested to subtract out the already-absorbed generational component.

*Empirical outcome (Gate A, Step 3):* neither online `Res-OPD` nor offline $\Delta_{\mathrm{AF}}$ outperformed raw $\Delta_{\mathrm{RL}}$ (`Gate A` MATH-500 3-seed avg@8 on `1.7B`: `AllTok-raw 53.61`, `Fork-20% raw 52.68` vs. `AllTok-AF 51.43`, `Fork-20% AF 49.29`; on `4B`: `48.31 / 45.48` vs. `47.07 / 44.94`). Accordingly, absorption is positioned as the **scientific measurement/diagnostic**, while the locked offline compiler (`ForkCompile-Default` in [`src/compiler/default_recipe.py`](src/compiler/default_recipe.py)) compiles the **raw** $\Delta_{\mathrm{RL}}$ shift on top-20% high-entropy decision forks (with `AllTok-raw` evaluated head-to-head across Steps 13–21; see [`README.md`](README.md) and [`paper/main.tex`](paper/main.tex)).

---

## 4. Recommended 3-Paper Starter Reading List

1. **Geometry Pillar:** Mukherjee et al. (NeurIPS 2025) — *Reinforcement Learning Finetunes Small Subnetworks in Large Language Models* (`arXiv:2505.11711`), paired with skimming **RELEX** (`arXiv:2605.21468`) for the rank-1-in-time vs. full-rank-in-space contrast.
2. **Evaluation & Entropy Pillar:** Yue et al. (NeurIPS 2025 Oral) — *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*, paired with skimming **Cui et al.** (`arXiv:2505.22617`) for the $R = -a e^H + b$ entropy law.
3. **Closest 2026 Frontier Pillar:** Feng et al. (July 2026) — *Weak-to-Strong Generalization via Direct On-Policy Distillation (`Direct-OPD`)*, directly motivating our logit-shift vs. weight-delta vs. adaptive-handoff cross-generation comparison.
