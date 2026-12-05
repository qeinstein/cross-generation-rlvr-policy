# Master Research, Scaling & Strategy Blueprint: Turning *How Much of RLVR Does Pretraining Absorb?* into an ICML 2027 Oral / Best Paper Contender

---

## 1. Honest Calibration & The Best-Paper Bar

Keep the base rates clear: an ICML or NeurIPS Best Paper goes to roughly 2–5 submissions out of 10,000+ (<0.05%), and an Oral to ~1%. Even flawless execution never guarantees an award because reviewer and committee variance are real. What separates a **Borderline / Solid Accept** from an **Oral / Best Paper** is not just bigger tables—it is **overturning a dominant field assumption with airtight, multi-family evidence** (just as ICML 2026's *The Flexibility Trap* overturned diffusion LLMs' core arbitrary-order decoding assumption).

**Current status (Dec 5 draft):** A solid, unusually honest paper sitting right on the ICML main-track borderline.

* **What already works:** A sharp scientific question; an entropy-matched temperature-sharpening null proving genuine `+11` to `+30 pp` absorption; the `OLMo 3` 6-checkpoint causal trajectory showing Math saturates after midtraining while Code keeps absorbing; a practical 2.6–8.4 MB zero-verifier compiler with zero non-math forgetting; and automated number verification.
* **Why it is NOT yet an Oral:** Simply scaling seeds and adding one 8B run moves it to a *Solid Accept*. To make Area Chairs fight for an Oral or Best Paper, the paper must deliver **one unmistakable paradigm-flipping headline** backed across scales, families, and tokenizers:

> **Target Paradigm Flip:** *Cross-generation RLVR transfer does not require online rollouts, verifiers, or even a shared tokenizer. Pretraining absorbs routine RLVR scaffolding until domain entropy saturates; the irreducible core lives on high-entropy decision forks, compiles offline in minutes via one drop-in algorithm across model families and architectures, preserves large-$k$ coverage, composes across domains without interference, and strictly dominates both full-budget online distillation and scratch RL/RELEX across the entire compute-accuracy frontier.*

---

## 2. Complete Red-Team Audit: Every Technical, Statistical & Baseline Crack to Close

Every single vulnerability flagged across the coding-agent review and the technical/VC red-team audit is mapped below to its mandatory fix. None can be left open.

| # | Vulnerability / Reviewer Kill Shot | Exact Evidence Currently Vulnerable | Mandatory Fix in Scaling Plan |
| --- | --- | --- | --- |
| **1** | **The Shared-Tokenizer Wall** *(Technical & Commercial)* | Section 7 admits token-level shift subtraction requires shared vocab (`151,665` shared IDs in `Qwen2.5 → Qwen3`). Breaks for `Qwen → Llama`, `Qwen → DeepSeek`, `Qwen → Gemma`, or `Qwen3 → Qwen4` if vocab changes. | Build & validate **Cross-Tokenizer Offline Fork Compilation** via exact UTF-8 byte-boundary alignment + shared-support / Byte-Prefix Marginalization (`arXiv:2607.22334`, `arXiv:2610.08448`), beating *online* cross-tokenizer OPD. (§3.4) |
| **2** | **The "Upgrade Inversion" Problem** *(Biggest Hidden Catch)* | Currently beats Standalone RELEX *only* when compressing a `3.5×–12×` larger old teacher into a tiny student (`7B→0.6B`, `14B→4B`, `7B→1.7B code`), while losing to RELEX by `3.5–3.8 pp` on MATH-500 (and up to `10 pp` GSM8K) on same-size/forward upgrades (`1.5B→1.7B`, `7B→1.7B math`, $\gamma_{\mathrm{CSH}} \le 8.3\%$). | Two-pronged fix: (a) Evaluate real same-size & forward frontier upgrades (`7B→8B`, `14B→14B`, `32B→32B`) on hard benchmarks (`AIME`, `OlympiadBench`, `LiveCodeBench`, `SWE-bench`) where $\gamma_{\mathrm{CSH}}$ stays high; (b) Prove **Offline Compile + Short Online RL/RELEX** strictly dominates Scratch RL/RELEX at *every* compute budget, even at low $\gamma_{\mathrm{CSH}}$. (§3.2) |
| **3** | **Fork vs. AllTok Ambiguity & Variant-Picking** | Figure 2 cherry-picks `Fork α=1.5`, `Fork 2R Moving`, or `AllTok` by domain. `AllTok` beats `Fork` on `1.7B` Math (all 4 suites) and `1.7B` Code HE+ (`14.1%` vs `12.4%`). `4B Fork 2R` leaves AMC23 `Pass@64` and Hard `Pass@32` blank (`—`). A customer with no ML team wouldn't know which variant to run. | (a) Run a **2×2 Causal Factorial + Negative Controls (`Random-20%`, `Routine-80%`) + Pass@1–Pass@64 Pareto Sweep**; (b) Prove **Multi-Domain Compositionality** (`Fork(Math)+Fork(Code)` zero interference vs. `AllTok` interference); (c) Lock **one unified, zero-tuning default algorithm** with zero missing cells. (§3.1, §3.3) |
| **4** | **Under-Budgeted, Missing & Untuned Online Baselines** | Online baselines (`GRPO`, `RELEX`, `Direct-OPD`) capped at 25% budget (20 steps); `Direct-OPD` missing entirely on `4B`; `7B→1.7B` Direct-OPD collapsed to `51.4%` (flat vs. `51.2%` base, looks untuned); **`S²D-OPD`** (*Not Every Token Is Worth Distilling*, Sept 2026) and **Online Cross-Tokenizer OPD** are missing from citations and experiments; wall-clock only logged end-to-end at `1.7B`. | Debug & tune `Direct-OPD`; run **100%-budget** properly tuned `Direct-OPD`, **`S²D-OPD`**, `GRPO`, `RELEX`, and **Online CT-OPD** across scales; log full wall-clock breakdown (prefix gen, caching, fit, online RL/OPD) on *every* scale. (§4.4) |
| **5** | **Scale, Sample Size & Single-Family Generality** | Students capped at `0.6B–4B` within `Qwen2.5 → Qwen3` only (`OLMo 3` audit-only). Subsampled evals (`N=150` MATH-500, `N=100` GSM8K). Most headline rows 1 seed (`1–3 pp` in noise). Tight `2048`-token cap on AIME 25/26 (`11.7%` vs `8.3%` = literally 2 problems out of 60). `Instruct → Instruct` Code shows `0.0 pp` on HE+ `avg@8` and `p=0.18–0.21` on MBPP+. | Scale compilation to **`7B/8B`, `14B`, `32B` (and `70B` if compute permits)** across **≥ 3 model families** (`Qwen`, `OLMo 2→3`, `Llama 3→3.1/3.2/4`, `Gemma`, `Qwen3.5` hybrid linear attention). Run **full benchmarks** (`N=500` MATH-500, `N=1,319` GSM8K, `N=90` AIME 24–26 at `4096–8192` tokens, `OlympiadBench`, `LiveCodeBench`, full `HE+`/`MBPP+`, `SWE-bench` Lite/Verified subset) with **3+ seeds** everywhere. (§4.1, §4.3) |
| **6** | **Thin Theory & Post-Hoc $\gamma_{\mathrm{CSH}}^*$** | Theorem 1 uses standard exponential-family identities; Part 2 follows by construction; Proposition 1 is a linear inequality with $\gamma^* \approx 10\%$ read off ~6 points post-hoc. | **Pre-register $\gamma_{\mathrm{CSH}}^*$ predictions** in a timestamped git commit from Step-0 audits *before* running transfers on 4+ unseen pairs. Add two genuinely non-trivial theoretical results: **Shared-Support Cross-Tokenizer Distortion Bound** and **Fork-Anchored Compositional Orthogonality Bound**. (§4.2, §6) |
| **7** | **Novelty Dismissal ("Well-Engineered Combination")** | Individual pieces exist (`80/20` forks, `Direct-OPD`, `Rank-1 LoRA`, `RELEX`). | Prove emergent properties no individual piece achieves alone: (i) zero-verifier offline cross-tokenizer/cross-architecture transfer, (ii) outward shift of the Pass@1–Pass@64 Pareto frontier, and (iii) zero-interference multi-domain adapter composition across generations. (§3) |

---

## 3. The Four Novelty Breakthroughs (Why Nobody Can Dismiss the Combination)

### 3.1 Resolving Fork vs. AllTok & Delivering One Unified Drop-In Algorithm

Right now, `Fork` vs. `AllTok` conflates **two distinct axes** (absorption filtering $\Delta_{\mathrm{AF}}$ vs. raw $\Delta_{\mathrm{RL}}$; and routine-80% anchoring vs. all-token shifting) and forces variant-shopping across regimes.

**Experiment 1A — Exact 2×2 Causal Factorial + Two Negative Controls** *(3 seeds, full MATH-500 `N=500`, AMC23 `k=64`, across `1.7B`, `4B`, `8B`)*:

1. `AllTok + raw Δ_RL` (plain offline Direct-OPD)
2. `AllTok + Δ_AF` *(isolates absorption filtering without fork masking)*
3. `Fork-20% + raw Δ_RL` *(isolates routine anchoring without absorption filtering)*
4. `Fork-20% + Δ_AF` *(full method)*
5. **`Random-20% + Δ_AF`** *(equal-budget negative control — proves entropy-selected forks drive downstream `Pass@64`, not merely gradient norm)*
6. **`Bottom-80% Routine-Only + Δ_AF`** *(double-dissociation negative control — shifts 80% routine tokens while anchoring the top-20% forks; must show minimal reasoning gain and/or `Pass@64` degradation)*

**Experiment 1B — Pass@1 vs. Pass@64 Pareto Frontier Sweep** *(confronting `arXiv:2610.39295`, There Is No Free Lunch in RLVR)*:

* Sweep fork budget $p \in \{5\%, 10\%, 20\%, 40\%, 100\%\}$ and plot `avg@8` vs. `Pass@64` against `100% Scratch GRPO`, `RELEX`, `100% Online Direct-OPD`, `100% S²D-OPD`, `Random-20%`, and `Routine-80%`.
* **Decision rule:** If `Fork` strictly dominates the Pass@1–Pass@64 Pareto frontier across scales and families, Fork Localization stays the central mechanism. If `AllTok + Δ_AF` matches `Fork` on single-domain `avg@8`, frame the paper cleanly around **Offline Absorption-Filtered Rank-1 Compilation** with routine-anchored forks as the coverage-preserving and composition-enabling operator.

**Experiment 1C — One Unified, Zero-Tuning Default Recipe (No Variant-Picking):**
Replace the 4-variant menu (`AllTok`, `Fork α=1.0`, `Fork α=1.5`, `Fork 2R Moving`) with **one automatic default algorithm** (`ForkCompile-Default`) that any engineer or customer with zero ML team can run on Day 1:

* **Automatic shift-strength check (from Step-0 cache, zero labels):** Trigger 2-Round Moving-Anchor automatically iff median fork shift $\mathrm{median}(|\Delta_{\mathrm{RL}}|) < \tau_{\Delta}$ (e.g., `0.25`), otherwise run 1-Round. Fix $\alpha = 1.0$ globally.
* **Automatic format-gap check (from Step-0 cache, zero labels):** Measure routine-token KL divergence $D_{\mathrm{KL}}^{\mathrm{rout}}(M_1^{\mathrm{base}} \| M_2^{\mathrm{base}})$ or format mismatch. Instead of a binary hard switch between `AllTok` and `Fork`, use a **continuous entropy-weighted routine anchor** $\lambda_{\mathrm{rout}}(t) = 1 - \sigma\bigl((H_t - \tau_{80})/\tau\bigr)$ (or automatic routine-unanchoring only when teacher is `Instruct` and student is raw `Base`).
* Report **this single default recipe** across every main-table row and Figure 2 with **zero missing cells** (every model gets `avg@8`, `Pass@8`, `Pass@64`, `Hard Pass@32`, and `AIME`).

---

### 3.2 Cracking the "Upgrade Inversion" Problem

You cannot leave an asterisk saying *"if your new base model is strong, throw our method away and run RELEX."* Kill Upgrade Inversion from **both** directions:

1. **Frontier-Difficulty Same-Size & Forward Upgrades (Where Even Strong Next-Gen Bases Have High $\gamma_{\mathrm{CSH}}$):**
* On easy/saturated benchmarks (`GSM8K`, easy `MATH-500` L1–3), `Qwen3-1.7B` already has $\gamma_{\mathrm{CSH}} \le 8.3\%$, so RELEX wins.
* Test realistic enterprise and lab forward upgrades—**`Qwen2.5-7B-SimpleRL → Qwen3-8B-Base`**, **`Qwen2.5-14B-SimpleRL → Qwen3-14B-Base`**, **`Qwen2.5-32B-SimpleRL → Qwen3-32B-Base`**, and **`OLMo-2-13B/32B-RL → OLMo-3-7B/32B`**—on **genuinely hard reasoning and coding suites**: **AIME 2024+2025+2026 (`N=90`, `4096–8192` tokens)**, **OlympiadBench**, **LiveCodeBench (hard/recent)**, and a deterministic **SWE-bench Verified / Lite** subset (or BigCodeBench-Hard).
* On hard benchmarks, even a stronger next-gen base model maintains high $\gamma_{\mathrm{CSH}}$ (`15–40%+`), flipping the same-size/forward upgrade back into the **Migration-Dominant Regime**.


2. **Universal Compute-Budget Dominance via Offline Warm-Start + Short Online RL/RELEX (`Compile → RELEX`):**
* Even in the *low-$\gamma_{\mathrm{CSH}}$* regime (`1.5B→1.7B`, `7B→8B` on easy MATH), test **Offline Rank-1 Compile (`~4 min`, zero verifiers) + Short Scratch GRPO + RELEX** against **Standalone Scratch GRPO / RELEX** at matched total GPU minutes (`5, 10, 15, 25, 50, 100%` budget).
* **Important check:** On `7B→1.7B` earlier, `Hybrid` underperformed Standalone RELEX (`56.8%` vs `62.3%`) because `1.7B` was initialized with a weak-shift `7B` adapter without tuning the transition LR / KL anchor to $\pi_{\text{compiled}}$ (re-anchoring KL back to `Base` pulls GRPO backward!). Fix the KL reference in `Compile → RELEX` to anchor to the **compiled policy** (or merge weights before GRPO with proper KL coefficient) and prove the **Offline-Compiled Warm-Start curve strictly dominates Scratch RL / RELEX across all compute budgets**—even at low $\gamma_{\mathrm{CSH}}$.



---

### 3.3 Zero-Interference Multi-Domain Compositional Transfer (The "Why Fork Matters" Mic Drop)

Prior RLVR consolidation work (`arXiv:2608.27409`) requires all domain experts to share **one frozen base checkpoint $\theta_0$**. Offline Rank-1 Fork Compilation unlocks **cross-generation AND cross-domain linear composition**:

* Independently compile legacy domain RLVR policies onto the *same* next-generation base $M_2^{\mathrm{base}}$:
* **Qwen lineage (`Qwen3-1.7B` & `Qwen3-8B`):** Legacy Math RLVR ($\Delta W_{\mathrm{math}}$) + Legacy Code RLVR ($\Delta W_{\mathrm{code}}$).
* **OLMo 3 lineage (`OLMo-3-7B`):** `RLZero-Math` ($\Delta W_{\mathrm{math}}$) + `RLZero-Code` ($\Delta W_{\mathrm{code}}$) + `RLZero-IF` / instruction-following ($\Delta W_{\mathrm{if}}$).


* **Evaluate direct additive weight composition** $W_2 + \Delta W_{\mathrm{math}} + \Delta W_{\mathrm{code}}$ with **zero joint training and zero verifiers**.
* **Measure two things directly:**
1. **Cross-domain interference:** Compare `Fork(Math) + Fork(Code)` vs. `AllTok(Math) + AllTok(Code)` on Math, Code, and MMLU. Routine-80% anchoring prevents both adapters from colliding on shared formatting/syntax tokens, yielding near-zero degradation where `AllTok + AllTok` interferes.
2. **Geometric subspace orthogonality:** Compute the exact layer-wise cosine similarity $|\langle a_{\mathrm{math}}, a_{\mathrm{code}} \rangle|$ and $|\langle b_{\mathrm{math}}, b_{\mathrm{code}} \rangle|$ of the Rank-1 factors for `Fork` vs. `AllTok`, proving geometrically why fork-anchored Rank-1 updates compose cleanly.



---

### 3.4 Breaking the Shared-Tokenizer & Cross-Architecture Wall (Cross-Family Offline Compilation)

Every competing cross-tokenizer transfer method—**Byte-Prefix Marginalization** (`arXiv:2607.22334`, July 2026) and **Rethinking Cross-Tokenizer OPD** (`arXiv:2610.08448`, Oct 2026)—is **strictly online**. Cracking **offline** cross-tokenizer compilation eliminates Limitation #2 and delivers the unmistakable Best-Paper headline.

1. **New Scientific Measurement — Tokenizer Invariance of Decision Forks:**
* Across disjoint tokenizers (`Qwen2.5 151k` ↔ `Llama-3 128k` ↔ `Gemma 256k` ↔ `OLMo 3 100k` ↔ `Qwen3.5 248k`), measure UTF-8 byte-boundary alignment rate and shared top-$K$ probability mass separately on **top-20% high-entropy forks** vs. **routine 80% tokens**.
* *Hypothesis:* High-entropy reasoning pivots (`' So'`, `' Let'`, `'def'`, `' return'`, digits, operators, structural delimiters) have substantially higher cross-tokenizer atomicity and alignment than routine mid-word subword continuations.


2. **Algorithm — Cross-Tokenizer Offline Fork Compilation (Zero Learned Projections, Zero Verifiers):**
* Generate $N = 256$ unlabeled prefixes $x \sim M_2^{\mathrm{base}}$ in student tokenizer $\mathcal{T}_2$.
* Identify top-20% student fork positions $t$ whose prefix $x_{<t}$ lands on an **exact UTF-8 byte boundary** in teacher tokenizer $\mathcal{T}_1$ (85–97% of positions per `arXiv:2610.08448`).
* **Variant A (Exact Shared-Support Fork Projection):** Intersect $M_2$'s top-$K$ ($K=32\text{--}64$) next-token byte strings with $\mathcal{V}_1$ to form shared support $\mathcal{S}_t$. Renormalize both student and teacher distributions onto $\mathcal{S}_t$: $\tilde{\pi}(v \mid \mathcal{S}_t) = \pi(v) / \sum_{u \in \mathcal{S}_t} \pi(u)$ (strictly invariant to vocabulary size!). Compute absorption-filtered $\Delta_{\mathrm{AF}}(v)$ on $\mathcal{S}_t$, leave non-shared $v \notin \mathcal{S}_t$ unshifted ($\Delta = 0$), and anchor routine 80% tokens to $M_2^{\mathrm{base}}$.
* **Variant B (Offline Byte-Prefix Marginalization on Forks):** For any non-atomic student candidate $v \in \text{top-}K$ whose UTF-8 string spans multiple teacher subwords in $\mathcal{T}_1$, marginalize teacher log-probabilities over matching byte-prefix continuations (`arXiv:2607.22334`) *offline* on the cached fork positions only—avoiding the massive online compute cost of byte-prefix marginalization.


3. **Showstopper Cross-Tokenizer & Cross-Architecture Transfers:**
* **Cross-Family + Cross-Tokenizer:** `Qwen2.5-14B/32B-SimpleRL` → **`Llama-3.1-8B` / `Gemma-2/3-9B/12B**` AND **`OLMo-3-7B-RLZero-Math` → `Qwen3-8B-Base**` AND **`Llama-3.1-8B-SimpleRL-Zoo` → `Qwen3-8B-Base**`.
* **Cross-Architecture (Standard Transformer → Hybrid Linear Attention!):** `Qwen2.5-14B-SimpleRL` (`151k` vocab, standard MHA/GQA Transformer) → **`Qwen3.5-4B-Base` / `Qwen3.5-9B-Base**` (`248k` vocab, hybrid **Gated DeltaNet** linear attention + Gated Attention).
* **Head-to-Head Baseline:** Benchmark directly against **Online Cross-Tokenizer OPD** (`CT-OPD` / Byte-Prefix Marginalization) at matched and full compute budgets.



---

## 4. The Complete Scaling, Multi-Family & Baseline Matrix

### 4.1 Multi-Family & Frontier Scale Matrix (Killing "0.6B–4B Qwen Quirk")

Proving identical pretraining absorption curves, midtraining saturation, and offline Rank-1 compilation across **≥ 3 independent labs** and **up to 14B–32B+ (and 70B if compute permits)** converts a neat finding into a universal empirical law.

| Tier | Migration Pair ($M_1^{\mathrm{RL}} \to M_2^{\mathrm{base}}$) | Family / Arch | Vocab / Tokenizer | Scale Regime | Reviewer Attack Killed |
| --- | --- | --- | --- | --- | --- |
| **Core Same-Vocab** | `Qwen2.5-7B-RL → Qwen3-0.6B`, `1.5B/7B → 1.7B`, `14B → 4B`, `AceCoder-7B → 1.7B` | Qwen2.5 → Qwen3 | Shared (`151k`) | Small–Mid | Upgraded to full benchmarks + 3 seeds + 100% online baselines |
| **Forward Same-Size** | **`Qwen2.5-7B-RL → Qwen3-8B-Base`** | Qwen2.5 → Qwen3 | Shared (`151k`) | **8B Same-Size** | Kills "≤ 4B only" + Upgrade Inversion |
| **Frontier Scale** | **`Qwen2.5-14B-RL → Qwen3-14B-Base`** & **`Qwen2.5-32B-RL → Qwen3-32B-Base`** | Qwen2.5 → Qwen3 | Shared (`151k`) | **14B–32B Forward** | Kills "toy scale" + proves enterprise frontier upgrade |
| **Open-Data Family #2** | **`OLMo-3 stage1-1413814 RLVR → stage2-47684`** & **`OLMo-2-13B/32B-RL → OLMo-3-7B/32B`** | **Ai2 OLMo** | Shared (`100k`) | **7B–32B Open Data** | Kills "OLMo was audit-only / Qwen synthetic-data artifact" |
| **Family #3 (Meta)** | **`Llama-3.1-8B-SimpleRL → Llama-3.2-3B`** & **`Llama-3.1-8B-RL → Llama-3.1/3.3-70B`** *(or Llama-3→4 if open)* | **Meta Llama** | Shared (`128k`) | **3B–70B** | Proves universal law across Meta family + 70B ceiling |
| **Cross-Tokenizer + Arch** | **`Qwen2.5-14B-RL → Qwen3.5-9B-Base`** *(Transformer → Gated DeltaNet)* | **Cross-Arch** | **Disjoint (`151k→248k`)** | **9B Hybrid** | Kills shared-vocab + same-architecture limits |
| **Cross-Lab + Disjoint** | **`OLMo-3-7B-RLZero-Math → Qwen3-8B-Base`** & **`Qwen2.5-14B-RL → Llama-3.1-8B` / `Gemma-2/3-9B**` | **Cross-Lab** | **Disjoint** | **8B–9B** | Proves true cross-family zero-verifier migration |

*(Note on 70B: If compute covers a single 70B run, prioritize **`Llama-3.1-70B` or `Qwen2.5-72B → Qwen3-32B` / `OLMo-3-32B**` offline compile + Step-0 absorption audit, because offline sequential teacher scoring only needs 1–2× H100/A100 80GB in bf16/int8 rather than an 8-node online RL cluster—which directly demonstrates the economic thesis in Section 5.)*

---

### 4.2 Pre-Registered Prospective $\gamma_{\mathrm{CSH}}^*$ Law (Zero Post-Hoc Fitting)

1. Run **Step-0 audits ONLY** on all new unseen pairs (`Qwen3-8B`, `Qwen3-14B/32B`, `OLMo-3 7B`, `Llama-3.2-3B`, `Qwen3.5-9B`, `OLMo-3 → Qwen3-8B`, `Qwen → Llama/Gemma`).
2. Using the **already-frozen threshold $\gamma_{\mathrm{CSH}}^* = 10\%$** from the Dec 5 draft, write down the exact binary prediction (*Offline Compilation beats Standalone RELEX* vs. *RELEX beats Offline Compilation*) for every unseen pair into `PREREGISTERED_PREDICTIONS.json` and lock it with a timestamped `git commit` (and optional public hash).
3. Only *after* the lock commit, train Standalone RELEX and Offline Compilation on every pair and score the prospective prediction accuracy (e.g., `6/6` or `7/7` out-of-sample hits). This turns Proposition 1 from a post-hoc curve fit into a verified scientific law.

---

### 4.3 Full Benchmarks, Fixed Token Budgets & 3+ Seeds Everywhere

Zero subsampling anywhere in the paper. Accelerate merged-weight evaluation with `vLLM` / `SGLang` so full-suite evaluation is cheap and fast:

| Domain | Benchmarks (Full — Zero Subsets) | Sampling & Token Budget | Fixes Which Flaw |
| --- | --- | --- | --- |
| **Core Math** | **MATH-500 (`N=500`)**, **GSM8K (`N=1,319`)**, **AMC23 (`N=40`)** | `avg@8/Pass@8` (`N=500`), `avg@4` (`N=1,319`), **`k=64` on AMC23 & Hard L4–5** | Kills `N=150` / `N=100` noise critique |
| **Frontier Hard Math** | **AIME 2024 + 2025 + 2026 (`N=90`)**, **OlympiadBench-Math (`N=675`)** | `avg@8/Pass@8`, **`max_new_tokens = 4096–8192`** | Kills "2 extra problems out of 60 at 2048-token cap" & resolves Upgrade Inversion |
| **Verifiable Code** | **HumanEval+ (`N=164`, `k=64`)**, **MBPP+ (`N=378`, `avg@8/Pass@8`)**, **LiveCodeBench (recent/hard)**, **SWE-bench Lite/Verified subset** *(for 8B–32B)* | Sandboxed unit tests; test both `Instruct→Base` and `Instruct→Instruct` on **LiveCodeBench** | Kills `Instruct→Instruct` low-entropy ceiling (`H=0.027` on HE+) & proves hard-code wins |
| **Non-Domain Forgetting** | **Full MMLU-Redux / MMLU-500 + ARC-Challenge** | Tested on `1.7B`, `8B`, `14B/32B`, and `OLMo 3 7B` | Proves zero forgetting at scale & under multi-domain composition |
| **Statistical Rigor** | **3 independent seeds (`42, 123, 456`)** across **every** headline row | Save 100% per-problem arrays for every model & seed; strict problem-level paired bootstrap CIs, sign-permutation $p$-values, and McNemar exact tests (zero rollout-level $z$-tests) | Kills single-seed and `s123`-only objections |

---

### 4.4 Full 100%-Budget, Properly Tuned Online Baselines (Including `S²D-OPD` & Online CT-OPD)

A hostile reviewer will reject any paper that beats crippled 25%-budget or broken online baselines. Fix every baseline cleanly:

1. **Debug & Tune `7B → 1.7B` Online Direct-OPD:** Diagnose why it collapsed to `51.4%` (likely LR, KL β, shift-clipping, or student-rollout mismatch). Run a brief LR/KL sweep so `Online Direct-OPD` is genuinely competitive, not a strawman.
2. **Run 100%-Budget (`80–100` steps, converged) Online Baselines:**
* **100% Scratch GRPO** + **Standalone RELEX** (`25% GRPO + CPU RELEX`) across `0.6B`, `1.7B`, `4B`, `8B`, `OLMo 3 7B`, and `Code`.
* **100% Online Direct-OPD** on `0.6B`, `1.7B`, **`4B` (previously missing!)**, `8B`, and `Code`.
* **100% Online `S²D-OPD` (*Not Every Token Is Worth Distilling*, Sept 2026):** Explicitly cite and implement state-selective / divergence-masked online OPD (masking low-divergence tokens during online distillation) on `1.7B`, `4B`, and `8B`. Either beat it outright on accuracy/`Pass@64` OR match it at **20×–50× lower total wall-clock compute** across the full Pareto curve.
* **Online Cross-Tokenizer OPD (`CT-OPD` / Byte-Prefix Marginalization, `arXiv:2607.22334`, `arXiv:2610.08448`):** Run head-to-head against our Offline Cross-Tokenizer Fork Compiler on `Qwen2.5-14B-RL → Llama-3.1-8B` / `Qwen3.5-9B`.


3. **Complete Wall-Clock & GPU-Hour Accounting Across Every Scale:** Log exact wall-clock seconds for `(a) prefix generation`, `(b) teacher logit caching`, `(c) adapter fit`, `(d) end-to-end offline compile`, `(e) 25%/100% online Direct-OPD & S²D-OPD`, and `(f) 25%/100% Scratch GRPO & RELEX` on **every** tested scale (`0.6B`, `1.7B`, `4B`, `8B`, `14B`, `32B`). Zero extrapolation from `1.7B`.

---

### 4.5 Mechanism & Ablation Sweeps

Add one crisp 2-panel mechanism figure proving the hyperparameters are physically grounded, not arbitrary:

* **Adapter Rank Sweep** $r \in \{1, 2, 4, 8, 16, 32\}$ on `4B` and `8B`: maps accuracy, `Pass@64`, and forgetting against adapter rank, verifying empirically where `r = 1` sits relative to the effective-rank knee (`4.4–5.0`).
* **Unlabeled Prefix Budget Sweep** $N_{\mathrm{prefix}} \in \{32, 64, 128, 256, 512, 1024\}$: demonstrates sample efficiency of static unlabeled student rollouts.

---

## 5. Offline Economics & Ecosystem Impact (Why This Actually Changes the Field)

Include a tight quantitative **Compute & Infrastructure Accounting** subsection (supported by exact multi-scale wall-clock logs) showing *why* moving cross-generation RLVR transfer offline rips out the three largest line items in post-training compute:

1. **Kills the Autoregressive Rollout & "Straggler" Tax (70–85% of online compute):** Online GRPO, Direct-OPD, `S²D-OPD`, and CT-OPD generate thousands of long chain-of-thought rollouts every training step, sync weights between trainer GPUs and `vLLM`/`SGLang` rollout engines, and stall clusters waiting on the longest straggler trace. Offline Fork Compilation generates **256 static unlabeled prefixes once** (512 for 2-round), caches top-$K$ logits once, and runs 96–128 supervised-style gradient steps at near-100% MFU.
2. **Eliminates Verifier & Sandbox Infrastructure Completely:** Zero Docker container fleets, zero unit-test sandboxes, zero math symbolic parsers, and zero LLM-as-a-judge APIs during transfer—only unlabeled prompts.
3. **Collapses Multi-Node Clusters to Single-GPU Sequential Scoring:** Online OPD must keep student, reference, legacy base, and legacy RL models live simultaneously—forcing multi-node H100/B200 clusters at `14B–70B`. Offline compilation loads each legacy model **one at a time** solely to score the 256 cached prefixes to disk, unloads it completely, and fits a `2–20 MB` Rank-1 LoRA on **1 GPU** (already `7×–29×` faster end-to-end at `1.7B`: `3.8 min` vs. `27.2–111.7 min`, scaling to tens/hundreds of thousands of dollars saved per checkpoint upgrade at `32B–70B`).

### Who This Hits in the Field

* **Online OPD teams (`Direct-OPD` at Tsinghua AIR / ByteDance Seed, `S²D-OPD`, `Proxy-OPD`, `CT-OPD`, Thinking Machines):** Undercuts the 2026 dogma that exposure bias makes online rollouts mandatory for cross-generation policy migration. Online OPD remains relevant for teaching brand-new multi-turn agentic skills from scratch, but running full online OPD just to migrate an existing RLVR policy across base checkpoints becomes wasteful.
* **Single-model RLVR acceleration teams (`RELEX`):** Boxes `RELEX` into its exact theoretical operating region (low-$\gamma_{\mathrm{CSH}}$ warm-start regimes), while offline compilation owns cold-start regimes and accelerates RELEX as a warm-start everywhere else.
* **Frontier & open-weight labs (Qwen, DeepSeek, Meta, AllenAI, Anthropic, OpenAI):** Provides (a) a minutes-long offline warm-start for every base-model release, and (b) an **absorption saturation diagnostic** telling pretraining teams the exact point where Stage-2 midtraining collapses domain entropy and starts eroding downstream RL headroom.
* **Post-training infrastructure startups:** Commoditizes the raw migration algorithm itself, pushing durable enterprise value toward **private verifiers, domain evaluation harnesses, and production deployment pipelines**.

---

## 6. Deepening the Theory & Your 45-Second Live Proof Defense

### 6.1 Upgrading the Theory Beyond "Standard Exponential-Family Identities"

Keep the verified **Theorem 1** and **Proposition 1**, and add two genuinely new theoretical results tied directly to the new breakthroughs:

* **Proposition 2 (Shared-Support Cross-Tokenizer Invariance & Distortion Bound):** Prove that conditioning on the byte-aligned shared top-$K$ support $\mathcal{S}_t \subset \mathcal{V}_1 \cap \mathcal{V}_2$ makes $\Delta_{\mathrm{gen}}(v \mid \mathcal{S}_t)$ strictly invariant to vocabulary size ($|\mathcal{V}_1| \neq |\mathcal{V}_2|$) and non-shared partition mass, while bounding the truncation KL error strictly by the unshared tail probability mass $1 - P_{M_2}(\mathcal{S}_t)$ (which is empirically smallest on high-entropy decision forks).
* **Proposition 3 (First-Order Compositional Interference Bound for Fork-Anchored Adapters):** Given two domain adapters $\Delta W_A, \Delta W_B$ compiled onto $M_2^{\mathrm{base}}$, bound the cross-domain KL degradation on domain $A$'s routine tokens by the routine-token gradient leakage; show that routine-80% anchoring zeros cross-domain routine interference at first order, reducing composition interference strictly to fork-subspace overlap $|\langle a_A, a_B \rangle \langle b_A, b_B \rangle|$.

### 6.2 The Anti-AI-Slop Live Proof Defense (Own This Cold, Zero Notes)

If an investor, advisor, or ICML panelist puts you on the spot without a screen:

> **Q1: Why does blind additive transfer cause monotonic entropy contraction in Theorem 1, and what exact covariance condition must hold?**
> * **45-second verbal walkthrough:** Let $p_\beta = \mathrm{softmax}(z_2 + \beta \Delta_{\mathrm{res}})$, where $\beta = 1$ is the ideal unabsorbed target $p_{\mathrm{res}}$ and $\beta = 1 + \rho$ is blind additive transfer $p_{\mathrm{add}}$ when pretraining already absorbed $\Delta_{\mathrm{abs}} = \rho \Delta_{\mathrm{res}}$. Write Shannon entropy in exponential-family form: $H(p_\beta) = A(z_\beta) - \langle p_\beta, z_\beta \rangle$. Differentiate in $\beta$: the $\nabla A(z_\beta) \cdot \Delta_{\mathrm{res}}$ and $\langle p_\beta, \Delta_{\mathrm{res}} \rangle$ terms cancel identically, leaving only $-\langle \frac{dp_\beta}{d\beta}, z_\beta \rangle$. Since $\frac{dp_\beta}{d\beta} = \Sigma(p_\beta)\Delta_{\mathrm{res}}$ (the Fisher covariance matrix times $\Delta_{\mathrm{res}}$), you get the exact identity:
> 
> $$\frac{d}{d\beta} H(p_\beta) = -\mathrm{Cov}_{p_\beta}(z_2, \Delta_{\mathrm{res}}) - \beta\,\mathrm{Var}_{p_\beta}(\Delta_{\mathrm{res}}) = -\mathrm{Cov}_{p_\beta}(\log p_\beta, \Delta_{\mathrm{res}}).$$
> 
> 
> * **The exact sign condition:** $\mathrm{Var}_{p_\beta}(\Delta_{\mathrm{res}}) > 0$ always pushes entropy down, *except* when the base logits $z_2$ fight against $\Delta_{\mathrm{res}}$. So monotonic contraction holds whenever the base logits are **non-antagonistic** along the geodesic—specifically $\mathrm{Cov}_{p_\beta}(z_2, \Delta_{\mathrm{res}}) \ge 0$ (or more generally $\mathrm{Cov}_{p_\beta}(\log p_\beta, \Delta_{\mathrm{res}}) > 0$) on $\beta \in [1, 1+\rho]$. Integrating that strictly negative derivative from $1$ to $1+\rho$ gives strict entropy collapse $H(p_{\mathrm{add}}) < H(p_{\mathrm{res}})$.
> 
> 

> **Q2: Why did OLMo 3 Stage-2 midtraining drive Math excess absorption negative (`-5.9 pp`) while Code stayed at `+17` to `+28 pp`?**
> * **30-second verbal walkthrough:** During Stage-1 web pretraining, both Math (`+20.4 → +15.1 pp`) and Code (`+27.3 → +19.7 pp`) absorb future RLVR forks well above the temperature-sharpening null. When Stage-2 Dolmino midtraining hits, it heavily targets math reasoning data and **halves Math token entropy** (`0.896 → 0.401`, matched $T^* = 0.50$). That exhausts the pretraining-absorbable math basin: the generic sharpening null jumps to `33.6%` while raw absorption stays flat at `27.7%`, so *disjoint* post-midtraining RLVR is forced into orthogonal directions (`-5.9 pp` excess). Code midtraining does *not* collapse Code entropy (`0.603 → 0.518`, $T^* = 0.90$), leaving an unsaturated entropy basin where pretraining/midtraining keeps absorbing `+17.2` to `+28.0 pp` of future Code RLVR all the way through Stage 3.
> 
> 

The Goal!
