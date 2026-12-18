# Execution Plan — Turning `goal.md` into an ICML 2027 Oral / Best Paper Contender

Follow strictly in order (`1` → `28`). Do not jump ahead until the current box is checked `[x]` and its artifacts are verified.

---

### Phase 0: Shared Evaluation & Accounting Infrastructure
1. [x] Build the unified `vLLM` / `SGLang` merged-weight evaluation harness covering all full benchmarks with zero subsampling (`MATH-500` N=500, `GSM8K` N=1,319, `AMC23` N=40 at `k=64`, `AIME 2024–2026` N=90 at `4096–8192` tokens, `OlympiadBench-Math` N=675, `HumanEval+` N=164 at `k=64`, `MBPP+` N=378, `LiveCodeBench`, `MMLU-Redux/500`, `ARC-C`), saving 100% per-problem outcome arrays for every run.
2. [x] Standardize the wall-clock & GPU-hour logger across all compile and online training scripts so every scale logs exact seconds for `(a) prefix generation`, `(b) teacher logit caching`, `(c) adapter fit`, `(d) end-to-end offline compile`, and `(e) online RL / OPD`.

---

### Phase 1: Gate A — Mechanism Proof & Locking One Unified Default Algorithm (§3.1)
3. [x] Run the **2×2 Causal Factorial + Two Negative Controls** (`AllTok + raw Δ_RL`, `AllTok + Δ_AF`, `Fork-20% + raw Δ_RL`, `Fork-20% + Δ_AF`, `Random-20% + Δ_AF`, `Bottom-80% Routine-Only + Δ_AF`) on `1.7B` and `4B` (3 seeds, full `MATH-500` N=500 + `AMC23 k=64`).
4. [x] Run the **Pass@1 vs. Pass@64 Pareto Frontier Sweep** over fork budget $p \in \{5\%, 10\%, 20\%, 40\%, 100\%\}$ on `1.7B` and `4B` to confirm `Fork` dominates the Pass@1–Pass@64 frontier.
5. [x] Lock the single zero-tuning **`ForkCompile-Default`** recipe (automatic 1R vs. 2R trigger from Step-0 `median(|Δ_RL|) < τ_Δ`, fixed `α = 1.0`, automatic continuous routine anchor / format-gap handling) and verify zero missing cells on `0.6B`, `1.7B`, and `4B`.

---

### Phase 2: Gate B — Cross-Tokenizer & Cross-Architecture Proof-of-Concept (§3.4)
6. [x] Run the Step-0 **Tokenizer Invariance of Decision Forks** audit across `Qwen2.5 (151k)` ↔ `Llama-3.1 (128k)` ↔ `OLMo 3 (100k)` ↔ `Qwen3.5 (248k)`, measuring UTF-8 byte-boundary alignment and shared top-$K$ probability mass on top-20% forks vs. routine-80% tokens.
7. [x] Implement **Cross-Tokenizer Offline Fork Compilation** (Variant A: Exact Shared-Support Fork Projection; Variant B: Offline Byte-Prefix Marginalization on Forks) with zero learned projections and zero verifiers.
8. [x] Run Gate B prototype compiles on **`Qwen2.5-14B-SimpleRL → Llama-3.1-8B-Base`** and **`Qwen2.5-14B-SimpleRL → Qwen3.5-9B-Base`** (Transformer → Gated DeltaNet) to verify offline cross-tokenizer / cross-architecture transfer works before full scaling.

---

### Phase 3: Gate C — Fixing Existing Baseline & Hybrid Weak Spots (§3.2, §4.4)
9. [x] Debug and tune **`7B → 1.7B` Online Direct-OPD** (diagnose the `51.4%` collapse via LR / KL β / clipping sweep) so `Online Direct-OPD` is a genuinely strong, non-strawman baseline.
10. [x] Fix **`Compile → RELEX`** by anchoring GRPO's KL reference to the compiled policy $\pi_{\text{compiled}}$ (instead of frozen $M_2^{\mathrm{base}}$) and run matched GPU-minute curves (`5, 10, 15, 25, 50, 100%` budget) on `1.7B` vs. Standalone Scratch GRPO / RELEX.
    - **Correction (2026-12-10):** the Step 10 RELEX numbers (`step10_*_relex_eval.json`: 45.0 / 41.7 MATH-500) came from a non-faithful RELEX (only steps 15 and 20 observed, coefficient fit forced through the origin), which extrapolated *below* its own step-20 checkpoints. They are withdrawn. `src/online/relex.py` now implements the published algorithm (every step 1..T_cut, uncentered per-tensor rank-1 SVD, affine OLS c(t)=at+b; verified against a reference port); Step 15 re-runs Standalone RELEX and Compile → RELEX with T_cut = 20 of 80.

---

### Phase 4: Prospective Pre-Registration Lock (§4.2)
11. [x] Run **Step-0 audits ONLY** (excess fork absorption, $T^*$, and $\gamma_{\mathrm{CSH}}$) on all unseen pairs: `Qwen2.5-7B → Qwen3-8B`, `Qwen2.5-14B → Qwen3-14B`, `OLMo-3 Stage 1 → Stage 2 (7B)`, `Qwen2.5-14B → Llama-3.1-8B`, `OLMo-3-7B-RLZero-Math → Qwen3-8B`, and `Qwen2.5-14B → Qwen3.5-9B`.
12. [x] Write binary out-of-sample regime predictions (using the frozen $\gamma_{\mathrm{CSH}}^* = 10\%$ threshold) into `PREREGISTERED_PREDICTIONS.json` and lock it with a timestamped `git commit` **before** running any unseen transfers or RELEX baselines.

---

### Phase 5: Pillar 1 — Core & Forward Same-Size `Qwen2.5 → Qwen3` (3 Seeds, Full Benchmarks, 100% Online Baselines)
13. [x] Upgrade existing small/mid pairs (`0.6B`, `1.7B`, `4B` Math + `1.7B` Code `Instruct → Base` and `Instruct → Instruct` on `LiveCodeBench`) to `ForkCompile-Default`, 3 seeds (`42, 123, 456`), and full benchmarks (`N=500` MATH-500, `N=1,319` GSM8K, `N=90` AIME 24–26, `HE+`/`MBPP+`/`LiveCodeBench`).
    - **Completed (2026-12-11).** Math 0.6B/1.7B/4B: `step5_default_*` (3 seeds, full suites). Code 1.7B: `step13_code_base_*` (AceCoder-7B → Qwen3-1.7B-Base, base prompts) and `step13_code_inst_*` (→ Qwen3-1.7B, chat prompts), 3 seeds, HE+ k=64 / MBPP+ / LiveCodeBench, each with the AllTok-raw arm on shared prefixes. Code γ_CSH re-measured: `step13_code_step0_audit.json` (supersedes `phase6_step0_code_rlvr`). Evaluation-format diagnostic: `diag_math_eval_format.json` (OLMo models; the Llama run was skipped, already settled by Step 11's 4-shot result).
    - **Sandbox correction (2026-12-11).** On the 256-core pod, OpenBLAS's per-core thread pool hung `import numpy` under the 1 GB RLIMIT_AS, so every HE+/MBPP+ program (their checkers import numpy) timed out and scored 0. Fixed in `verifiers.py` (single-threaded BLAS in test programs); all 13d/13e code scores were re-verified from the archived generations with `scripts/rescore_code_from_generations.py` (each entry carries a `rescored` record with the previous value). The 13f audit ran after the fix.
    - **Pending, not part of the original Step 13:** the AllTok-raw arm on the math pairs (`13g_alltok_*`) did not fit the remaining credit; it runs first on the next GPU session.
    - **Addition (2026-12-10): AllTok-raw comparison arm.** Gate A showed AllTok on the raw shift beats Fork-20% on pass@1 (1.7B 53.61 vs 52.68; 4B 48.31 vs 45.47). Every ForkCompile-Default compile job (13d/13e, 14, 16) and the completed Step 13 math pairs (`13g_alltok_*`, keys `alltok_raw_compile` / `alltok_raw_eval` in `step5_default_*`) now also fit and evaluate an AllTok-raw arm: the locked Round-1 fit with every token shifted, one round. This is a comparison arm only; the locked recipe and the pre-registered predictions are unchanged. For the Step 13 math pairs the Round-1 caches no longer existed, so the arm regenerates them from the same prompts and seeds (`prefixes_shared_with_default: false`).
    - **Locked v2 Code pillar fix (2026-12-19):** Step 13 v1 code went flat/negative due to three root causes: (i) Qwen3 `<think>`/`</think>` tokens (`>= 151665`) were clipped to `<|im_end|>` during `code_inst` teacher scoring (`offline_compiler.py`), (ii) `code_base` scored Instruct teachers (`AceCoder-7B-Ins`) on raw base prompts where AceCoder collapses (`74.6% → 12.8%` on MBPP+) while calibration used MBPP format only, and (iii) `load_unlabeled_code_calibration_prompts` leaked 147/378 (38.9%) MBPP+ test `task_id`s. All three are now fixed in code (attention-masking OOV tokens, `task_id` dedup, 50/50 MBPP + HumanEval-docstring base prompts, harder Alpaca instruct prompts), and `gpu_pipeline.py` runs clean v2 jobs: `13d_code_base_v2` using the true **Base → Base RLVR pair** (`Qwen/Qwen2.5-Coder-7B` → `TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Base-Rule`), `13e_code_inst_v2` (Instruct → Instruct after `<think>` fix), and `13f_code_step0_base_v2`.
14. [ ] Run forward same-size **`Qwen2.5-7B-SimpleRL → Qwen3-8B-Base`** and **`Qwen2.5-14B-SimpleRL → Qwen3-14B-Base`** (3 seeds, `ForkCompile-Default` + `AllTok-raw`) on full Math + `AIME 24–26` (`4096–8192` tokens) + `OlympiadBench`, plus **`14c_teacher_hard_math_{7b,14b}`** (evaluating `M1_RL` on `AIME 24–26` + `OlympiadBench` to compute frontier-difficulty $\gamma_{\mathrm{CSH}}$ on forward upgrades).
15. [ ] Implement and run **100%-budget properly tuned online baselines** AND **matched-data Rank-1 offline baselines** across Pillar 1 (`0.6B`, `1.7B`, `4B`, `8B`, `1.7B_code_base_v2` using `AceCoder-Base`): `Rank-1 LoRA SFT` (donor $M_1^{\mathrm{RL}}$ rollouts on exact same 256 prompts), `Rank-1 Offline DPO` ($M_1^{\mathrm{RL}}$ vs. $M_1^{\mathrm{base}} / M_2^{\mathrm{base}}$ on exact same 256 prompts), `100% Scratch GRPO`, `Standalone RELEX`, `100% Online Direct-OPD`, `100% Online S²D-OPD`, and `Compile → RELEX` (with full wall-clock logging on every scale).
    - **Locked upgrades (2026-12-19):** (i) `run_offline_baselines.py` preserves `eos_token_id` on retokenized `chosen_seqs` and excludes vLLM eval from SFT/DPO `gpu_hours`; (ii) all single-GPU scripts pass `n_gpus=1` and log eval-excluded, apples-to-apples wall-clock (`online_train_sec` excluding vLLM startup & CPU RELEX); (iii) `Standalone RELEX` / `Compile → RELEX` use the faithful Wei et al. `1..20` prefix with KL anchored to $\pi_{\text{compiled}}$; and (iv) **matched-GPU-minute compute curves** (`--curve-steps 10 20 40 --eval-curve`) are enabled on `s42` for `1.7B`, `8B`, and `14B` (`grpo` and `compile_relex`, including new `15_compile_relex_14B_s42`) to resolve Upgrade Inversion across the full compute frontier.

---

### Phase 6: Pillar 2 — Open-Data Causal `OLMo 3 7B` & Same-Format Functional Composition (§3.3, §4.1)
16. [ ] Execute **`OLMo-3-1025-7B` Stage 1 (`stage1-step1413814`) → Stage 2 (`stage2-step47684`)** pre-registered causal migration (`16_olmo_compile` + 3-seed `16_grpo_olmo_s*` Standalone RELEX at `--eval-max-new-tokens 4096`).
    - **Locked Option 1 (2026-12-19):** `diag_math_eval_format.json` proved OLMo-3 models truncate by 62–97% at `max_new_tokens=768` (`stage2` 23.6% → 42.2% at 4096; `RL-Zero-Math` 9.0% → 50.4–62.0% at 4096), while the Stage-1 teacher `olmo3_s1_rl_teacher_s42.pt` stays at **6.4%** even at 4096 (vs 42.2% Stage-2 base). Step 16 therefore runs `16_olmo_compile` + `16_grpo_olmo_s*` at 4096 eval tokens to cleanly score the locked `relex_dominant` prediction in `PREREGISTERED_PREDICTIONS.json` (directly demonstrating Dolmino midtraining saturation), omits the 6 uninformative `16_direct_opd`/`16_s2d_opd` jobs on the 6.4% teacher, and leaves strong OLMo-3 RLVR transfer to Steps 17 & 18.
17. [ ] Run **Same-Format Multi-Domain Functional Composition** (`W_2 + ΔW_math + ΔW_code`, zero joint training) on `OLMo-3-7B` (`RLZero-Math + RLZero-Code`) and `Qwen3-8B` (`Qwen2.5-7B-SimpleRL + AceCoder-Qwen2.5-Coder-7B-Base-Rule`), comparing `Fork + Fork` vs. `AllTok + AllTok` on task retention, MMLU, and **routine-token functional KL drift** $D_{\mathrm{KL}}(\pi_A \| \pi_{A+B})$ / $\|\Delta z_B\|$.
    - **Locked upgrades (2026-12-19):** Pass `--eval-math-max-new-tokens 4096` for `OLMo-3-7B` (math suites only, preserving 512-tok speed on code suites), and switch `17_qwen3_8b` to strictly Base → Base `Qwen/Qwen2.5-Coder-7B` → `TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Base-Rule` so both composition families have zero Instruct → Base format mismatch.

---

### Phase 7: Pillars 3 & 4 — Cross-Lab, Cross-Tokenizer & Cross-Architecture Transfers (§3.4, §4.1)
18. [ ] Run **Pillar 3 (Cross-Lab + Cross-Tokenizer)** full 3-seed evaluations on **`Qwen2.5-14B-SimpleRL → Llama-3.1-8B-Base`** (`151k → 128k`) and **`OLMo-3-7B-RLZero-Math → Qwen3-8B-Base`** (`100k → 151k`), including `Standalone RELEX`, full-budget **Online CT-OPD** head-to-head, and a 1-seed **`AllTok` cross-tokenizer ablation** (`18_ct_alltok_llama31_8b_s42`, `fork_frac=1.0`, 1R) to isolate Fork vs. AllTok across disjoint tokenizers.
19. [ ] Run **Pillar 4 (Cross-Architecture + Cross-Tokenizer)** full 3-seed evaluations on **`Qwen2.5-14B-SimpleRL → Qwen3.5-9B-Base`** (`151k → 248k`, Transformer → Gated DeltaNet), including `Standalone RELEX`, full-budget **Online CT-OPD** head-to-head, and a 1-seed **`AllTok` cross-tokenizer ablation** (`19_ct_alltok_qwen35_9b_s42`, `fork_frac=1.0`, 1R).
    - **Locked fixes (2026-12-19):** `run_online_baselines.py` keeps `drop_vision_tower=False` when saving `Qwen3.5-9B` GRPO/RELEX checkpoints, and `run_online_ct_opd.py` sets `student.eval()` during reference scoring and excludes vLLM eval from logged `gpu_hours`.

---

### Phase 8: Mechanism Sweeps, Forgetting Audits & Statistical Verification (§4.2, §4.3, §4.5)
20. [ ] Run the **Adapter Rank Sweep** $r \in \{1, 2, 4, 8, 16, 32\}$ on `4B` and `8B` and the **Unlabeled Prefix Budget Sweep** $N_{\mathrm{prefix}} \in \{32, 64, 128, 256, 512, 1024\}$ for the 2-panel mechanism figure.
    - **Audit note (2026-12-18):** Explicitly tagged as a 1-round mechanism sweep (`sweep_rounds: 1`) so `r=1, N=256` is not miscompared against 2-round `ForkCompile-Default` on 4B/8B.
21. [ ] Run the **Non-Domain Forgetting Audit** (`MMLU-Redux / MMLU-500` + `ARC-Challenge`) across `1.7B`, `8B`, `14B`, `OLMo 3 7B`, and the composed multi-domain adapters — evaluating **both `ForkCompile-Default` AND `AllTok-raw`** (`--alltok-adapters`) in the same single-session vLLM call to directly test whether routine-80% anchoring reduces non-domain forgetting.
22. [ ] Score **`PREREGISTERED_PREDICTIONS.json`** against all unseen Pillar 1–4 outcomes and run the **Problem-Level Statistical Significance Suite** (10,000-resample paired bootstrap 95% CIs, two-sided paired sign-permutation tests, exact McNemar tests) on 100% per-problem arrays across every headline comparison.
    - **Audit transparency requirement (2026-12-18):** Never edit the locked `PREREGISTERED_PREDICTIONS.json`; report the two OLMo-3 measurement post-mortems (`olmo3_7b_rlzero_to_qwen3_8b` 768-token truncation: 9.0% vs 50.4–62.0% at 4096; `olmo3_s1_to_s2_7b` 6.4% degenerate S1 teacher) alongside the locked scorecard, and explicitly document the on-policy vs. off-policy entropy confounder behind `Qwen3.5-9B`'s `-36.3 pp` Step-0 excess absorption ($T^* = 0.60$).

---

### Phase 9: Theory Proofs, Paper Rewrite & Automated Verification (§5, §6)
23. [ ] Write complete, line-by-line proofs for **Proposition 2** (Shared-Support Cross-Tokenizer Invariance & Distortion Bound) and **Proposition 3** (First-Order Logit-Space Compositional Non-Interference Bound) and integrate them into `paper/main.tex`.
24. [ ] Fix the three code-vs-paper notation items in `paper/main.tex`: (i) clarify inference-time adapter scaling $\alpha$ vs. target shift, (ii) match AllTok equation to actual unmasked target, (iii) state spectral-energy effective rank $p_i = \sigma_i^2 / \sum_j \sigma_j^2$ explicitly.
25. [ ] Write the **Offline Economics & Compute Accounting** subsection grounded in exact multi-scale wall-clock logs (`0.6B–14B`) and rewrite `paper/main.tex` around a single honest, unified story calibrated to the data.
    - **Oral/Best-Paper framing calibration (2026-12-18):** Do **not** overclaim `Δ_AF` or universal single-domain Pass@1/Pass@64 dominance of `Fork-20%` over `AllTok-raw` (Gate A proved `raw Δ_RL` beats `Δ_AF`, and `AllTok-raw` beats `Fork-20%` on 4B on both MATH-500 and AMC23 Pass@64). Instead: (i) position **absorption** as the scientific diagnostic/measurement (explaining OLMo-3 midtraining saturation and `+11–30 pp` pretraining absorption above the sharpening null), and (ii) position **Fork Localization** where it genuinely wins—causal ablation over `Random-20%`/`Routine-80%`, zero-interference multi-domain composition (Step 17 + Prop 3), and zero-projection cross-tokenizer/cross-architecture offline transfer (Steps 18–19 + Prop 2).
26. [ ] Regenerate all publication-ready vector PDF figures (`scripts/generate_paper_figures.py`) and LaTeX tables (`scripts/paper_tables.py`) directly from the raw JSON artifacts.
27. [ ] Update `scripts/verify_paper_numbers.py` for every new table/figure/prose claim, rebuild `paper/main.pdf`, and confirm **0 mismatches** and **0 double-blind leaks**.
    - **Audit fixes (2026-12-18):** Point `verify_paper_numbers.py` to `paper/main.tex` (fixing the `PAPER.md` `FileNotFoundError`), stop stripping column 0 (method name) in table checks, and verify all headline numbers in Abstract, Intro, Figure captions, and Conclusion against Step 5–21 JSONs.
28. [ ] Final pre-submission check: clean repo, push all verified results & code to GitHub / HuggingFace, and drill the 45-second live proof defense (§6.2).
