# Master Research, Scaling & Strategy Blueprint: Turning *How Much of RLVR Does Pretraining Absorb?* into an ICML 2027 Oral / Best Paper Contender

> **Historical document (2026-12-22).** This was the strategy for the original project. The live plan is [`plan.md`](plan.md), which asks a narrower question: how much of RL is small and portable? Scores below used an evaluation setup that under-measured the teachers, so do not cite them.

> **Empirical Calibration & Living Status (`2026-12-21`):** This blueprint preserves the original Dec 5 strategic framing and section numbering referenced by [`plan.md`](plan.md). Subsequent Gate A–C experiments and pipeline runs (Steps 1–12 complete; `20 / 70` jobs done in Steps 13–21 — see [`README.md`](README.md) and [`plan.md`](plan.md)) calibrated three core points implemented in actual code:
> 1. **Raw $\Delta_{\mathrm{RL}}$ replaces $\Delta_{\mathrm{AF}}$ as the transfer target:** Gate A (Step 3) showed raw $\Delta_{\mathrm{RL}}$ outperforms $\Delta_{\mathrm{AF}}$ on both `1.7B` and `4B`, and `AllTok-raw` beats `Fork-20%` on single-domain MATH-500 (`53.61 vs. 52.68` on `1.7B`, `48.31 vs. 45.48` on `4B`). `ForkCompile-Default` (`src/compiler/default_recipe.py`) therefore compiles **raw $\Delta_{\mathrm{RL}}$** on top-20% forks (1R/2R trigger $\tau_\Delta=0.25$, fixed $\alpha=1.0$), absorption serves as the scientific diagnostic/measurement, and `AllTok-raw` is run head-to-head across Steps 13–21 to isolate where Fork Localization wins (causal ablation, multi-domain composition, cross-tokenizer/cross-arch transfer, and hard-math coverage).
> 2. **Earlier RELEX & Llama 0-shot numbers withdrawn:** `src/online/relex.py` now implements faithful Wei et al. (`arXiv:2605.21468`, all steps `1..20 -> 80`, affine OLS), and Llama-3.1-8B uses `math_4shot` (`16.03%` base vs. broken `2.23%` 0-shot).
> 3. **Code teacher availability:** Because `TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Base-Rule` was removed from HuggingFace (HTTP 404), the pipeline uses `TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule` (via index-only snapshot) and matched Instruct→Instruct Step 15 code (`1.7B_code_inst_v2`).

---

## 1. Honest Calibration & The Best-Paper Bar

Keep the base rates clear: an ICML or NeurIPS Best Paper goes to roughly 2–5 submissions out of 10,000+ (<0.05%), and an Oral to ~1%. Even flawless execution never guarantees an award because reviewer and committee variance are real. What separates a **Borderline / Solid Accept** from an **Oral / Best Paper** is not just bigger tables—it is **overturning a dominant field assumption with airtight, multi-family evidence** (just as ICML 2026's *The Flexibility Trap* overturned diffusion LLMs' core arbitrary-order decoding assumption).

**Current status (Dec 5 draft):** A solid, unusually honest paper sitting right on the ICML main-track borderline.

* **What already works:** A sharp scientific question; an entropy-matched temperature-sharpening null proving genuine `+11` to `+30 pp` absorption; the `OLMo 3` 6-checkpoint causal trajectory showing Math saturates after midtraining while Code keeps absorbing; a practical 2.6–8.4 MB zero-verifier compiler with zero non-math forgetting; and automated number verification.
* **Why it is NOT yet an Oral:** Simply scaling seeds and adding one 8B run moves it to a *Solid Accept*. To make Area Chairs fight for an Oral or Best Paper, the paper must tell **one unified, paradigm-flipping story** backed across scales, families, and tokenizers:

> **The One Story (Target Paradigm Flip):** *Next-generation pretraining absorbs routine RLVR scaffolding until domain entropy saturates, leaving a sparse, tokenizer-invariant irreducible core on high-entropy decision forks. Anchoring routine tokens to $M_2^{\mathrm{base}}$ and compiling only that residual fork core offline into a Rank-1 adapter is the **single mechanism** that (1) eliminates double-counting and `Pass@64` collapse, (2) prevents cross-domain functional interference during linear composition, and (3) unlocks zero-projection offline transfer across disjoint tokenizers and architectures (`Transformer → Gated DeltaNet`)—with zero verifiers, dominating full-budget online distillation and scratch RL/RELEX across the entire compute-accuracy frontier.*

---

## 2. Complete Red-Team Audit: Every Technical, Statistical & Baseline Crack to Close

Every single vulnerability flagged across the coding-agent review and the technical/VC red-team audit is mapped below to its mandatory fix. None can be left open.

| # | Vulnerability / Reviewer Kill Shot | Exact Evidence Currently Vulnerable | Mandatory Fix in Scaling Plan |
| --- | --- | --- | --- |
| **1** | **The Shared-Tokenizer Wall** *(Technical & Commercial)* | Section 7 admits token-level shift subtraction requires shared vocab (`151,665` shared IDs in `Qwen2.5 → Qwen3`). Breaks for `Qwen → Llama`, `Qwen → DeepSeek`, `Qwen → Gemma`, or `Qwen3 → Qwen4` if vocab changes. | Build & validate **Cross-Tokenizer Offline Fork Compilation** via exact UTF-8 byte-boundary alignment + shared-support / Byte-Prefix Marginalization (`arXiv:2607.22334`, `arXiv:2610.08448`), beating *online* cross-tokenizer OPD. (§3.4) |
| **2** | **The "Upgrade Inversion" Problem** *(Biggest Hidden Catch)* | Currently beats Standalone RELEX *only* when compressing a `3.5×–12×` larger old teacher into a tiny student (`7B→0.6B`, `14B→4B`, `7B→1.7B code`), while losing to RELEX by `3.5–3.8 pp` on MATH-500 (and up to `10 pp` GSM8K) on same-size/forward upgrades (`1.5B→1.7B`, `7B→1.7B math`, $\gamma_{\mathrm{CSH}} \le 8.3\%$). | Two-pronged fix: (a) Evaluate real same-size & forward upgrades (`7B→8B`, `14B→14B`, `OLMo-3 S1→S2`) on hard benchmarks (`AIME 24–26`, `OlympiadBench`, `LiveCodeBench`) where $\gamma_{\mathrm{CSH}}$ stays high; (b) Prove **Offline Compile + Short Online RL/RELEX** strictly dominates Scratch RL/RELEX at *every* compute budget, even at low $\gamma_{\mathrm{CSH}}$. (§3.2) |
| **3** | **Fork vs. AllTok Ambiguity & Variant-Picking** | Figure 2 cherry-picks `Fork α=1.5`, `Fork 2R Moving`, or `AllTok` by domain. `AllTok` beats `Fork` on `1.7B` Math (all 4 suites) and `1.7B` Code HE+ (`14.1%` vs `12.4%`). `4B Fork 2R` leaves AMC23 `Pass@64` and Hard `Pass@32` blank (`—`). A customer with no ML team wouldn't know which variant to run. | (a) Run a **2×2 Causal Factorial + Negative Controls (`Random-20%`, `Routine-80%`) + Pass@1–Pass@64 Pareto Sweep**; (b) Prove **Functional Multi-Domain Compositionality** (`Fork(Math)+Fork(Code)` zero routine-token interference vs. `AllTok` interference); (c) Lock **one unified, zero-tuning default algorithm** with zero missing cells. (§3.1, §3.3) |
| **4** | **Under-Budgeted, Missing & Untuned Online Baselines** | Online baselines (`GRPO`, `RELEX`, `Direct-OPD`) capped at 25% budget (20 steps); `Direct-OPD` missing entirely on `4B`; `7B→1.7B` Direct-OPD collapsed to `51.4%` (flat vs. `51.2%` base, looks untuned); **`S²D-OPD`** (*Not Every Token Is Worth Distilling*, Sept 2026) and **Online Cross-Tokenizer OPD** are missing from citations and experiments; wall-clock only logged end-to-end at `1.7B`. | Debug & tune `Direct-OPD`; run **100%-budget** properly tuned `Direct-OPD`, **`S²D-OPD`**, `GRPO`, `RELEX`, and **Online CT-OPD** across scales; log full wall-clock breakdown (prefix gen, caching, fit, online RL/OPD) on *every* scale. (§4.4) |
| **5** | **Scale, Sample Size & Single-Family Generality** | Students capped at `0.6B–4B` within `Qwen2.5 → Qwen3` only (`OLMo 3` audit-only). Subsampled evals (`N=150` MATH-500, `N=100` GSM8K). Most headline rows 1 seed (`1–3 pp` in noise). Tight `2048`-token cap on AIME 25/26 (`11.7%` vs `8.3%` = literally 2 problems out of 60). `Instruct → Instruct` Code shows `0.0 pp` on HE+ `avg@8` and `p=0.18–0.21` on MBPP+. | Scale compilation across **4 surgical pillars up to `14B`** and **3 independent labs** (`Qwen2.5→Qwen3` `8B/14B`, `OLMo 3` `7B` open-data, `Llama-3.1-8B` cross-lab/cross-tokenizer, `Qwen3.5-9B` hybrid linear attention). Run **full benchmarks** (`N=500` MATH-500, `N=1,319` GSM8K, `N=90` AIME 24–26 at `4096–8192` tokens, `OlympiadBench`, `LiveCodeBench`, full `HE+`/`MBPP+`) with **3 seeds** everywhere. (§4.1, §4.3) |
| **6** | **Thin Theory & Post-Hoc $\gamma_{\mathrm{CSH}}^*$** | Theorem 1 uses standard exponential-family identities; Part 2 follows by construction; Proposition 1 is a linear inequality with $\gamma^* \approx 10\%$ read off ~6 points post-hoc. | **Pre-register $\gamma_{\mathrm{CSH}}^*$ predictions** in a timestamped git commit from Step-0 audits *before* running transfers on 4+ unseen pairs. Add two genuinely non-trivial theoretical results: **Shared-Support Cross-Tokenizer Distortion Bound** and **First-Order Logit-Space Compositional Non-Interference Bound**. (§4.2, §6) |
| **7** | **Novelty Dismissal ("Well-Engineered Combination")** | Individual pieces exist (`80/20` forks, `Direct-OPD`, `Rank-1 LoRA`, `RELEX`). | Prove emergent properties no individual piece achieves alone: (i) zero-verifier offline cross-tokenizer/cross-architecture transfer, (ii) outward shift of the Pass@1–Pass@64 Pareto frontier, and (iii) zero-interference multi-domain adapter composition across generations. (§3) |

---

## 3. One Unified Story: Four Interlocking Consequences of Fork Localization

Every experiment below flows from a single mechanism: **routine tokens are absorbed, format-specific, tokenizer-specific glue that should stay anchored to $M_2^{\mathrm{base}}$; only the residual shift on high-entropy decision forks should be compiled.**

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
* Test realistic lab forward upgrades—**`Qwen2.5-7B-SimpleRL → Qwen3-8B-Base`**, **`Qwen2.5-14B-SimpleRL → Qwen3-14B-Base`**, and **`OLMo-3 Stage 1 → Stage 2` (`7B`)**—on **genuinely hard reasoning and coding suites**: **AIME 2024+2025+2026 (`N=90`, `4096–8192` tokens)**, **OlympiadBench**, and **LiveCodeBench (hard/recent)**.
* On hard benchmarks, even a stronger next-gen base model maintains high $\gamma_{\mathrm{CSH}}$ (`15–40%+`), flipping the same-size/forward upgrade back into the **Migration-Dominant Regime**.


2. **Universal Compute-Budget Dominance via Offline Warm-Start + Short Online RL/RELEX (`Compile → RELEX`):**
* Even in the *low-$\gamma_{\mathrm{CSH}}$* regime (`1.5B→1.7B`, `7B→8B` on easy MATH), test **Offline Rank-1 Compile (`~4 min`, zero verifiers) + Short Scratch GRPO + RELEX** against **Standalone Scratch GRPO / RELEX** at matched total GPU minutes (`5, 10, 15, 25, 50, 100%` budget).
* **Important check:** On `7B→1.7B` earlier, `Hybrid` underperformed Standalone RELEX (`56.8%` vs `62.3%`) because `1.7B` was initialized with a weak-shift `7B` adapter without tuning the transition LR / KL anchor to $\pi_{\text{compiled}}$ (re-anchoring KL back to `Base` pulls GRPO backward!). Fix the KL reference in `Compile → RELEX` to anchor to the **compiled policy** (or merge weights before GRPO with proper KL coefficient) and prove the **Offline-Compiled Warm-Start curve strictly dominates Scratch RL / RELEX across all compute budgets**—even at low $\gamma_{\mathrm{CSH}}$.



---

### 3.3 Zero-Interference Multi-Domain Compositional Transfer (Functional Routine Anchoring)

Prior RLVR consolidation work (`arXiv:2608.27409`) requires all domain experts to share **one frozen base checkpoint $\theta_0$**. Offline Rank-1 Fork Compilation unlocks **cross-generation AND cross-domain linear composition**—and directly explains *why* routine-80% anchoring matters in output space.

* **Empirical grounding from our existing probe (`capstone_probe_a_policy_algebra.json`):** In high dimensions ($d \ge 2048$), *both* `AllTok` and `Fork` Rank-1 adapters already have near-zero weight-space matrix cosine similarity (`0.00081` vs. `0.00097`, near the `0.00029` random Gaussian null) by concentration of measure. Yet behaviorally, `AllTok(Math) + AllTok(Code)` still degraded MBPP+ (`44.9% → 39.4%`) while `Fork(Math) + Fork(Code)` preserved/lifted MBPP+ (`45.5% → 46.4%`). Thus compositionality is governed by **functional (logit-space) non-interference on routine tokens**, not raw weight-vector orthogonality.
* **Clean same-format composition experiments** (avoiding `Instruct → Base` format confounds):
  * **`OLMo-3-7B` (open-data, same-format):** `RLZero-Math` ($\Delta W_{\mathrm{math}}$) + `RLZero-Code` ($\Delta W_{\mathrm{code}}$) compiled onto `OLMo-3-7B`.
  * **`Qwen3-8B` (same-format):** Legacy Math RLVR ($\Delta W_{\mathrm{math}}$) + Legacy Code RLVR ($\Delta W_{\mathrm{code}}$).
* **Evaluate direct additive weight composition** $W_2 + \Delta W_{\mathrm{math}} + \Delta W_{\mathrm{code}}$ with **zero joint training and zero verifiers**, measuring:
  1. **Cross-domain task retention:** `Fork(Math) + Fork(Code)` vs. `AllTok(Math) + AllTok(Code)` on Math, Code, and MMLU.
  2. **Functional routine-token KL drift:** Measure $D_{\mathrm{KL}}\bigl(\pi_{\mathrm{math}} \,\|\, \pi_{\mathrm{math+code}}\bigr)$ and logit perturbation $\|\Delta z_{\mathrm{code}}(x_{<t})\|$ separately on domain-A routine tokens vs. fork tokens—directly verifying that routine-80% anchoring suppresses cross-domain output collision where `AllTok` leaks into shared syntax/formatting tokens.



---

### 3.4 Breaking the Shared-Tokenizer & Cross-Architecture Wall (The Best-Paper Payoff)

Every competing cross-tokenizer transfer method—**Byte-Prefix Marginalization** (`arXiv:2607.22334`, July 2026) and **Rethinking Cross-Tokenizer OPD** (`arXiv:2610.08448`, Oct 2026)—is **strictly online**. Because routine tokens are tokenizer-specific subword glue (which we anchor to $M_2^{\mathrm{base}}$) while high-entropy decision forks are semantic pivots, **fork anchoring naturally unlocks zero-projection offline transfer across disjoint tokenizers and architectures**—eliminating Limitation #2 and unifying the entire paper.

1. **New Scientific Measurement — Tokenizer Invariance of Decision Forks:**
* Across disjoint tokenizers (`Qwen2.5 151k` ↔ `Llama-3.1 128k` ↔ `OLMo 3 100k` ↔ `Qwen3.5 248k`), measure UTF-8 byte-boundary alignment rate and shared top-$K$ probability mass separately on **top-20% high-entropy forks** vs. **routine 80% tokens**.
* *Hypothesis:* High-entropy reasoning pivots (`' So'`, `' Let'`, `'def'`, `' return'`, digits, operators, structural delimiters) have substantially higher cross-tokenizer atomicity and alignment than routine mid-word subword continuations.

2. **Algorithm — Cross-Tokenizer Offline Fork Compilation (Zero Learned Projections, Zero Verifiers):**
* Generate $N = 256$ unlabeled prefixes $x \sim M_2^{\mathrm{base}}$ in student tokenizer $\mathcal{T}_2$.
* Identify top-20% student fork positions $t$ whose prefix $x_{<t}$ lands on an **exact UTF-8 byte boundary** in teacher tokenizer $\mathcal{T}_1$ (85–97% of positions per `arXiv:2610.08448`).
* **Variant A (Exact Shared-Support Fork Projection):** Intersect $M_2$'s top-$K$ ($K=32\text{--}64$) next-token byte strings with $\mathcal{V}_1$ to form shared support $\mathcal{S}_t$. Renormalize both student and teacher distributions onto $\mathcal{S}_t$: $\tilde{\pi}(v \mid \mathcal{S}_t) = \pi(v) / \sum_{u \in \mathcal{S}_t} \pi(u)$ (strictly invariant to vocabulary size!). Compute absorption-filtered $\Delta_{\mathrm{AF}}(v)$ on $\mathcal{S}_t$, leave non-shared $v \notin \mathcal{S}_t$ unshifted ($\Delta = 0$), and anchor routine 80% tokens to $M_2^{\mathrm{base}}$.
* **Variant B (Offline Byte-Prefix Marginalization on Forks):** For any non-atomic student candidate $v \in \text{top-}K$ whose UTF-8 string spans multiple teacher subwords in $\mathcal{T}_1$, marginalize teacher log-probabilities over matching byte-prefix continuations (`arXiv:2607.22334`) *offline* on the cached fork positions only—avoiding the massive online compute cost of byte-prefix marginalization.

3. **Two Surgical Showstopper Transfers (No Sprawl):**
* **Cross-Architecture + Cross-Tokenizer (Transformer → Hybrid Linear Attention):** `Qwen2.5-14B-SimpleRL` (`151k` vocab, standard GQA Transformer) → **`Qwen3.5-9B-Base`** (`248k` vocab, hybrid **Gated DeltaNet** linear attention + Gated Attention).
* **Cross-Lab + Cross-Tokenizer:** `Qwen2.5-14B-SimpleRL` → **`Llama-3.1-8B-Base`** (`128k` vocab) AND **`OLMo-3-7B-RLZero-Math` → `Qwen3-8B-Base`** (`100k → 151k`).
* **Head-to-Head Baseline:** Benchmark directly against **Online Cross-Tokenizer OPD** (`CT-OPD` / Byte-Prefix Marginalization) at matched and full compute budgets.



---

## 4. The Focused 4-Pillar Scaling, Multi-Family & Baseline Matrix

### 4.1 Four Surgical Pillars (Killing "0.6B–4B Qwen Quirk" Without Scope Explosion)

Rather than chasing every model size (`70B`, `Gemma`, `SWE-bench`) and diluting an 8-page ICML paper, we concentrate compute into **four interlocking pillars** across **3 independent labs** up to **`14B`** (with a single `32B` offline compile as an optional stretch *only* after all 4 pillars are complete):

| Pillar | Migration Pair ($M_1^{\mathrm{RL}} \to M_2^{\mathrm{base}}$) | Family / Arch | Vocab / Tokenizer | Role in the One Story |
| --- | --- | --- | --- | --- |
| **1. Core & Forward Same-Size** | `Qwen2.5-1.5B/7B → Qwen3-1.7B`, `7B → 0.6B`, `14B → 4B`, **`7B → Qwen3-8B-Base`**, **`14B → Qwen3-14B-Base`**, `AceCoder-7B → 1.7B` | Qwen2.5 → Qwen3 | Shared (`151k`) | 2×2 factorial, unified default, `Compile → RELEX`, kills "≤ 4B" & Upgrade Inversion |
| **2. Open-Data Causal + Composition** | **`OLMo-3 stage1-1413814 RLVR → stage2-47684`** (`7B`) + **`RLZero-Math + RLZero-Code`** composition | **Ai2 OLMo 3** | Shared (`100k`) | Kills "OLMo was audit-only / Qwen artifact" + proves same-format functional composition |
| **3. Cross-Lab + Cross-Tokenizer** | **`Qwen2.5-14B-RL → Llama-3.1-8B-Base`** & **`OLMo-3-7B-RLZero-Math → Qwen3-8B-Base`** | **Cross-Lab** | **Disjoint (`151k↔128k`, `100k→151k`)** | Proves tokenizer-invariance of decision forks & beats Online CT-OPD |
| **4. Cross-Arch + Cross-Tokenizer** | **`Qwen2.5-14B-RL → Qwen3.5-9B-Base`** *(Transformer → Gated DeltaNet)* | **Cross-Arch** | **Disjoint (`151k→248k`)** | Kills shared-vocab + same-architecture limits in one shot |

---

### 4.2 Pre-Registered Prospective $\gamma_{\mathrm{CSH}}^*$ Law (Zero Post-Hoc Fitting)

1. Run **Step-0 audits ONLY** on all new unseen pairs (`Qwen3-8B`, `Qwen3-14B`, `OLMo-3 7B`, `Llama-3.1-8B`, `Qwen3.5-9B`, `OLMo-3 → Qwen3-8B`).
2. Using the **already-frozen threshold $\gamma_{\mathrm{CSH}}^* = 10\%$** from the Dec 5 draft, write down the exact binary prediction (*Offline Compilation beats Standalone RELEX* vs. *RELEX beats Offline Compilation*) for every unseen pair into `PREREGISTERED_PREDICTIONS.json` and lock it with a timestamped `git commit` (and optional public hash).
3. Only *after* the lock commit, train Standalone RELEX and Offline Compilation on every pair and score the prospective prediction accuracy (e.g., `6/6` out-of-sample hits). This turns Proposition 1 from a post-hoc curve fit into a verified scientific law.

---

### 4.3 Full Benchmarks, Fixed Token Budgets & 3 Seeds Everywhere

Zero subsampling anywhere in the paper. Accelerate merged-weight evaluation with `vLLM` / `SGLang` so full-suite evaluation is cheap and fast:

| Domain | Benchmarks (Full — Zero Subsets) | Sampling & Token Budget | Fixes Which Flaw |
| --- | --- | --- | --- |
| **Core Math** | **MATH-500 (`N=500`)**, **GSM8K (`N=1,319`)**, **AMC23 (`N=40`)** | `avg@8/Pass@8` (`N=500`), `avg@4` (`N=1,319`), **`k=64` on AMC23 & Hard L4–5** | Kills `N=150` / `N=100` noise critique |
| **Frontier Hard Math** | **AIME 2024 + 2025 + 2026 (`N=90`)**, **OlympiadBench-Math (`N=675`)** | `avg@8/Pass@8`, **`max_new_tokens = 4096–8192`** | Kills "2 extra problems out of 60 at 2048-token cap" & resolves Upgrade Inversion |
| **Verifiable Code** | **HumanEval+ (`N=164`, `k=64`)**, **MBPP+ (`N=378`, `avg@8/Pass@8`)**, **LiveCodeBench (recent/hard)** | Sandboxed unit tests; test both `Instruct→Base` and `Instruct→Instruct` on **LiveCodeBench** | Kills `Instruct→Instruct` low-entropy ceiling (`H=0.027` on HE+) & proves hard-code wins |
| **Non-Domain Forgetting** | **Full MMLU-Redux / MMLU-500 + ARC-Challenge** | Tested on `1.7B`, `8B`, `14B`, and `OLMo 3 7B` | Proves zero forgetting at scale & under multi-domain composition |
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


3. **Complete Wall-Clock & GPU-Hour Accounting Across Every Scale:** Log exact wall-clock seconds for `(a) prefix generation`, `(b) teacher logit caching`, `(c) adapter fit`, `(d) end-to-end offline compile`, `(e) 25%/100% online Direct-OPD & S²D-OPD`, and `(f) 25%/100% Scratch GRPO & RELEX` on **every** tested scale (`0.6B`, `1.7B`, `4B`, `8B`, `14B`). Zero extrapolation from `1.7B`.

---

### 4.5 Mechanism & Ablation Sweeps

Add one crisp 2-panel mechanism figure proving the hyperparameters are physically grounded, not arbitrary:

* **Adapter Rank Sweep** $r \in \{1, 2, 4, 8, 16, 32\}$ on `4B` and `8B`: maps accuracy, `Pass@64`, and forgetting against adapter rank, verifying empirically where `r = 1` sits relative to the effective-rank knee (`4.4–5.0`).
* **Unlabeled Prefix Budget Sweep** $N_{\mathrm{prefix}} \in \{32, 64, 128, 256, 512, 1024\}$: demonstrates sample efficiency of static unlabeled student rollouts.

---

### 4.6 Gate-First Execution Order (De-Risk Cheaply Before Full Scaling)

1. **Gate A (Mechanism & Default Lock):** Run the `2×2` Causal Factorial + Negative Controls (`Random-20%`, `Routine-80%`) on `1.7B` & `4B` (full `MATH-500`, `AMC23 k=64`) to lock `ForkCompile-Default`.
2. **Gate B (Cross-Tokenizer / Cross-Arch Proof-of-Concept):** Run the cheap Step-0 **Tokenizer Invariance of Decision Forks** audit (`Qwen2.5 ↔ Llama-3.1 ↔ OLMo-3 ↔ Qwen3.5`) + prototype offline compile on `Qwen2.5-14B-RL → Llama-3.1-8B` and `→ Qwen3.5-9B-Base` before launching full Online CT-OPD baselines.
3. **Gate C (Baseline & Hybrid Fixes):** Debug `7B → 1.7B` Online Direct-OPD (`51.4%` collapse) and verify `Compile → RELEX` (KL anchored to $\pi_{\text{compiled}}$) beats Standalone RELEX at matched GPU minutes.
4. **Full Scale Execution:** Lock `PREREGISTERED_PREDICTIONS.json` from Step-0 audits, then run the 4 surgical pillars (`3 seeds`, full `vLLM` benchmarks, 100%-budget tuned online baselines) and `OLMo-3` / `Qwen3-8B` same-format multi-domain composition.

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
* **Proposition 3 (First-Order Logit-Space Compositional Non-Interference Bound):** Given two domain adapters $\Delta W_A, \Delta W_B$ compiled onto $M_2^{\mathrm{base}}$, bound the cross-domain KL degradation $D_{\mathrm{KL}}\bigl(\pi_A(\cdot \mid x_{<t}) \,\|\, \pi_{A+B}(\cdot \mid x_{<t})\bigr)$ on domain $A$'s routine tokens by the second-order quadratic form in the cross-adapter logit perturbation $\Delta z_B(x_{<t})$. Show that because routine-80% anchoring drives $\Delta z_A(x_{<t}) \approx 0$ and $\Delta z_B(x_{<t}) \approx 0$ on shared routine/formatting tokens, cross-domain routine interference vanishes at first order—restricting functional collision strictly to the sparse positions where both domains fire on high-entropy forks (explaining why `Fork + Fork` avoids `AllTok + AllTok`'s MBPP+ drop even when both have near-zero weight-space cosine).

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
