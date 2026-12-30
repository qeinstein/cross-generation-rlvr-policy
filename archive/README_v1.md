> **Archived 2026-12-22.** This is the README of the original 28-step project. The current one is [`../README.md`](../README.md).
> Its scores used a plain prompt and a 768-token limit, which we now know under-measured the teachers. Treat them as pilot evidence.

# How Much of RLVR Does Pretraining Absorb? Offline Rank-1 Policy Transfer via Decision Forks

[![Pipeline Artifacts](https://img.shields.io/badge/🤗%20Pipeline%20Artifacts-Fluxx08%2Fcross--generation--rlvr--artifacts-blue)](https://huggingface.co/Fluxx08/cross-generation-rlvr-artifacts)
[![Legacy Artifacts](https://img.shields.io/badge/🤗%20Legacy%20Artifacts-Fluxx08%2Fres--opd--artifacts-lightgrey)](https://huggingface.co/datasets/Fluxx08/res-opd-artifacts)
[![Paper](https://img.shields.io/badge/Paper-paper%2Fmain.tex-green)](../paper/main.tex)
[![Literature Review](https://img.shields.io/badge/Literature-44%20Papers-orange)](../LITERATURE_REVIEW.md)

ICML 2027 submission. The question: when a lab ships a newer base model $M_2^{\mathrm{base}}$, how much of the previous
generation's RLVR post-training shift ($\Delta_{\mathrm{RL}} = \log p_{M_1^{\mathrm{RL}}} - \log p_{M_1^{\mathrm{base}}}$)
does the new pretraining already contain, and can the unabsorbed remainder be transferred offline, without verifiers or
online RL? We measure absorption at high-entropy **decision forks**, and transfer the shift as a rank-1 LoRA adapter
compiled offline from 256 unlabeled student prefixes (**ForkCompile-Default**).

> **Status (2026-12-21):** the original 28-step plan, now archived in [`archive/plan_v1_history.md`](plan_v1_history.md) and replaced by [`plan.md`](../plan.md), has completed Steps 1–12 (including the locked
> pre-registration in [`PREREGISTERED_PREDICTIONS.json`](../PREREGISTERED_PREDICTIONS.json)) and is executing Steps 13–21
> via [`scripts/gpu_pipeline.py`](../scripts/gpu_pipeline.py): **20 / 70 GPU jobs complete**, **50 pending** (with
> pre-compiled/trained checkpoints already backed up on HuggingFace for several pending eval-only jobs including
> `13e_code_inst_v2`, `15_offline_1.7B_code_inst_v2`, `16_olmo_compile`, `17_olmo3_7b`, and `19_ct_opd_qwen35_9b`).
> Steps 22–28 (scoring pre-registered predictions, proofs, paper rewrite, figures, automated verification) follow. All
> active runs execute in **100% pure BF16** (`dtype="bfloat16"`, `kv_cache_dtype="auto"`, `quantization=None`). Numbers
> in `paper/main.tex` and the archived [Dec 5 draft results](#archived-draft-results-dec-5-draft-being-replaced) are
> being replaced as Steps 13–21 complete; see [Corrections](#corrections).

---

## Method: ForkCompile-Default (locked, Step 5)

The recipe is frozen in [`src/compiler/default_recipe.py`](../src/compiler/default_recipe.py) (`ForkCompileDefaultConfig`)
and is never tuned per model:

- **Data:** 256 unlabeled prefixes sampled from the student $M_2^{\mathrm{base}}$ (`max_new_tokens=640`, `temp=1.0`,
  `top_p=0.95`). Round 2 adds 256 disjoint prefixes sampled from $\pi_1$ (forming $B_2 = B_1 \cup P_2$) and triggers
  automatically only when the Step-0 median $|\Delta_{\mathrm{RL}}|$ on forks is below $\tau_\Delta = 0.25$
  (label-free trigger).
- **Target:** the **raw** teacher RL shift $\Delta_{\mathrm{RL}} = \mathrm{clamp}(\log p_{M_1^{\mathrm{RL}}} - \log p_{M_1^{\mathrm{base}}}, -3, 3)$
  over the student's top-32 support, applied only on the top-20% highest-entropy fork tokens; the bottom-80% routine
  tokens are anchored to $M_2^{\mathrm{base}}$ in Round 1 and to $\pi_1$ (moving anchor, fixed-point fork target anchored
  at frozen $M_2^{\mathrm{base}}$) in Round 2.
- **Adapter & Optimizer:** rank 1, $\alpha = 1.0$, attached to attention/MLP projections (plus hybrid DeltaNet
  `in_proj_qkv`/`in_proj_z`/`in_proj_qkvz`/`out_proj` projections on Qwen3.5, excluding vision towers). Round 1 runs
  6 epochs and Round 2 runs 4 epochs (warm-starting the same rank-1 adapter), batch size 16, base LR `1e-3` with
  automatic $\mu$P + $\mathrm{KL}_0$ scaling (`auto_lr=True`, clamped to `[1e-4, 1e-3]`), cosine decay to `1e-5` after
  10% warmup, gradient clip 1.0, and best-epoch restoration (`restore_best_epoch=True`).
- **Precision & Size:** pure BF16 forward/inference with fp32 trainable `lora_A`/`lora_B` factors; saved fp32 adapters
  are **2.6–16.2 MB** from 0.6B to 14B.
- **Cross-Tokenizer Extension ([`src/compiler/cross_tokenizer.py`](../src/compiler/cross_tokenizer.py)):** aligns student
  prefixes to teacher tokens on exact UTF-8 byte boundaries and renormalizes both student and teacher top-$K$
  distributions onto the byte-matched shared support $\mathcal{S}_t$ (with optional Byte-Prefix Marginalization for
  non-atomic candidates), requiring zero learned projections and zero verifiers.

The method does **not** use the absorption-filtered target $\Delta_{\mathrm{AF}}$. Gate A (Step 3, 3 seeds, full
MATH-500 `N=500`, avg@8) showed that subtracting generational drift lowers pass@1:

| Student | AllTok raw | AllTok filtered | Fork-20% raw | Fork-20% filtered | Random-20% filtered | Routine-80% filtered | Base |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-1.7B | **53.61** | 51.43 | 52.68 | 49.29 | 43.78 | 43.08 | 41.57 |
| Qwen3-4B | **48.31** | 47.07 | 45.48 | 44.94 | 42.52 | 43.35 | 42.25 |

Every compile job in Steps 13, 14, and 16 fits and evaluates the matched **AllTok-raw** comparison arm (locked Round-1
fit with all tokens shifted, 1 round) alongside `ForkCompile-Default`; Steps 17, 18–19, and 21 also evaluate `AllTok`
head-to-head on multi-domain composition, cross-tokenizer transfer, and non-domain forgetting.

Absorption is therefore what the paper *measures* (Step-0 audits and the OLMo 3 six-checkpoint trajectory), not the
transfer target. The paper text and Theorem 1 framing will be updated to match in Steps 23–25.

---

## Pre-Registered Predictions (Step 12)

[`PREREGISTERED_PREDICTIONS.json`](../PREREGISTERED_PREDICTIONS.json) was locked in commit `139c8d5` (content sha256
prefix `87ebf4fba7d6ec06`) before any of the six unseen transfer pairs were run. It records binary regime predictions
from Step-0 audits only, using the frozen threshold $\gamma_{\mathrm{CSH}}^* = 0.10$ on primary metric MATH-500 avg@8:

| Unseen Pair | Pillar | Mode (`prompt_mode`) | Locked $\gamma_{\mathrm{CSH}}$ | Locked Prediction |
| :--- | :--- | :--- | :---: | :--- |
| `Qwen2.5-7B-RL → Qwen3-8B` | Pillar 1 (Forward 8B) | Same-tok (`base`) | `5.80%` | `relex_dominant` |
| `Qwen2.5-14B-RL → Qwen3-14B` | Pillar 1 (Forward 14B) | Same-tok (`base`) | `5.00%` | `relex_dominant` |
| `OLMo-3 S1-RL → S2-7B` | Pillar 2 (Open-Data) | Same-tok (`base`) | `6.20%` | `relex_dominant` |
| `Qwen2.5-14B-RL → Llama-3.1-8B` | Pillar 3 (Cross-Lab) | Cross-tok (`math_4shot`) | `39.20%` | `migration_dominant` |
| `OLMo-3-RLZero-Math → Qwen3-8B` | Pillar 3 (Cross-Lab) | Cross-tok (`base`) | `2.00%` | `relex_dominant` |
| `Qwen2.5-14B-RL → Qwen3.5-9B` | Pillar 4 (Cross-Arch) | Cross-tok (`base`) | `12.20%` | `migration_dominant` |

The lock file is **never edited**; measurement post-mortems discovered later (e.g., OLMo-3 768-token truncation and the
degenerate 6.4% Stage-1 OLMo teacher, plus the Qwen3.5-9B on/off-policy entropy confounder) will be reported alongside
the locked scorecard in Step 22.

---

## Verified Pipeline Results (Steps 5 & 13–21 — 20 / 70 Jobs Complete)

All metrics below are computed directly from the 3-seed full-benchmark JSONs in [`results/evals/`](../results/evals/)
(except `15_compile_relex_14B_s42`, which is a 1-seed `s42` compute-curve job). Values are `%` (`avg@k` unless noted).

### Offline Compilation (`ForkCompile-Default` vs. `AllTok-raw`) & Offline Baselines
| Job / Pair | Benchmark(s) | Base | `ForkCompile-Default` | `AllTok-raw` | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `Step 5` `7B → 0.6B` Math | MATH-500 / GSM8K / AMC23 / AIME | `25.80 / 28.45 / 7.23 / 0.14` | `32.33 / 52.89 / 9.43 / 0.69` | *pending (`13g`)* | 2R; AMC23 p@64 `75.0 → 67.5` |
| `Step 5` `1.5B → 1.7B` Math | MATH-500 / GSM8K / AMC23 / AIME | `41.58 / 50.74 / 16.29 / 2.92` | `52.38 / 75.18 / 21.78 / 3.80` | *pending (`13g`)* | 1R; matched offline SFT `47.53 / 62.70 / 18.44 / 2.55`, DPO `53.18 / 73.50 / 21.59 / 2.55` (`15_offline_1.7B`) |
| `Step 5` `14B → 4B` Math | MATH-500 / GSM8K / AMC23 / AIME | `42.98 / 60.86 / 17.70 / 1.39` | `46.72 / 67.00 / 21.16 / 2.04` | *pending (`13g`)* | 2R; AMC23 p@64 `77.5 → 80.0` |
| `14b_14b` `14B → 14B` Math | MATH-500 / GSM8K / AMC23 / AIME / Olym | `56.62 / 86.87 / 27.73 / 5.00 / 29.38` | **`61.66 / 90.01 / 31.69 / 8.56 / 35.79`** | `62.18 / 90.07 / 32.03 / 7.87 / 35.79` | 2R; **exceeds 14B teacher** on AIME (`7.78`) & Olympiad (`31.82`); AIME p@8 `23.33 → 31.11` (AllTok `25.56`) |
| `13d_code_base_v2` `AceCoder → 1.7B-Base` | HE+ / MBPP+ / LCB | `15.32 / 51.55 / 10.25` | `17.23 / 53.41 / 10.14` | `17.31 / 55.27 / 10.62` | Leak-free v2 prompts; $\gamma_{\mathrm{CSH}}$ = `20.73 / 3.17 / 11.06` (`13f_code_step0_base_v2`) |
| `13e_code_inst` v1 `AceCoder → 1.7B-Inst` | HE+ / MBPP+ / LCB | `53.46 / 49.54 / 15.44` | `53.70 / 50.01 / 15.21` | `53.51 / 49.60 / 14.88` | Pre-`<think>`-mask v1; v2 adapters compiled, eval pending (`13e_code_inst_v2`) |

### Completed Online Baselines (`GRPO`, Faithful `RELEX`, `Compile → RELEX`, `Online CT-OPD`)
| Job | Benchmark(s) | Final Online | Faithful RELEX (`1..20 → 80`) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `15_grpo_8B` (3 seeds) | MATH-500 / GSM8K / AMC23 / AIME / Olym | `61.62 / 88.14 / 33.28 / 7.64 / 31.60` | `52.67 / 77.84 / 24.10 / 4.49 / 22.40` | vs. Step-0 base MATH-500 `48.73` |
| `15_compile_relex_14B_s42` (`s42`) | MATH-500 / GSM8K / AMC23 / AIME / Olym | `65.00 / 90.96 / 39.84 / 3.61 / 27.00` | `60.22 / 85.94 / 39.38 / 1.39 / 22.83` | 768-tok GRPO lifts short math (`65.00`) while degrading 4096-tok AIME/Olympiad vs. offline compile (`8.56 / 35.79`) |
| `16_grpo_olmo` (3 seeds, `4096` tok) | MATH-500 / GSM8K / AMC23 / AIME | `58.07 / 83.85 / 33.67 / 4.58` | `60.06 / 83.61 / 36.82 / 5.14` | vs. Stage-2 base `43.35 / 55.19 / 24.26 / 6.53` |
| `19_grpo_qwen35_9b` (3 seeds) | MATH-500 / AMC23 / AIME | `67.30 / 39.60 / 13.52` | `61.34 / 39.09 / 9.68` | vs. Step-0 base MATH-500 `47.80` |
| `18_ct_opd_olmo_to_qwen3_8b` (3 seeds) | MATH-500 / AMC23 / AIME | `50.77 / 21.56 / 1.90` | — | Online CT-OPD head-to-head baseline |

### Completed Non-Domain Forgetting Audits (`Step 21`)
| Model (`3 seeds`) | Benchmark | Base | `ForkCompile-Default` | `AllTok-raw` |
| :--- | :--- | :---: | :---: | :---: |
| `Qwen3-14B-Base` (`21_forgetting_14B`) | MMLU-500 / ARC-C | `84.80 / 93.69` | `84.67 / 93.71` | `84.87 / 93.71` |
| `OLMo-3-7B S1→S2` (`21_forgetting_olmo3_7b_s1s2`) | MMLU-500 / ARC-C | `65.40 / 80.38` | `65.67 / 80.06` | `65.20 / 80.46` |

---

## Corrections & Resolved Diagnostics

Each earlier issue below has been fixed in code and verified by tests in [`tests/`](../tests/):

1. **Faithful RELEX (`src/online/relex.py`).** Earlier Step 10 RELEX numbers (`45.0 / 41.7` MATH-500) and the Dec 5
   draft RELEX column came from extrapolating only steps 15 and 20 with an origin-forced fit and are **withdrawn**.
   `src/online/relex.py` now implements Wei et al. (`arXiv:2605.21468`) faithfully — observing every consecutive step
   `1..T_cut` (`T_cut = 20` of 80), uncentered per-tensor rank-1 SVD, and float64 affine OLS `c(t) = a·t + b` — verified
   against a reference port in `tests/test_online.py`.
2. **Gate B on Llama-3.1-8B.** The earlier 0-shot base prompt collapsed Llama-3.1-8B to `2.23%` on MATH-500; "Gate B
   passed" is **withdrawn** for Llama. With `math_4shot`, Llama scores `16.03%` (Step 11), and Step 18 uses
   `math_4shot`.
3. **OLMo-3 evaluation format diagnostic (completed in `diag_math_eval_format.json`).** All five `13_diag_olmo_*` jobs
   completed and proved that 768-token evaluation heavily truncated OLMo-3 models:
   - `OLMo-3-7B-RL-Zero-Math`: `9.00%` (`96.8%` truncated) at `base:768` → **`50.40%`** at `base:4096` / **`62.00%`** at `instruct:4096`.
   - `OLMo-3-1025-7B@stage2-step47684`: `23.60%` (`61.6%` trunc) at `768` → **`42.20%`** at `4096`.
   - `OLMo-3-1025-7B@main`: `17.20%` (`78.0%` trunc) at `768` → **`48.60%`** at `4096`.
   - `olmo3_s1_rl_teacher_s42.pt`: `6.20%` at `768` → **`6.40%`** at `4096` (genuinely degenerate Stage-1 teacher vs. `42.20%` Stage-2 base).
   Consequently, Step 16 (`16_olmo_compile`, `16_grpo_olmo`) and Step 17 (`17_olmo3_7b`) evaluate OLMo-3 math suites at
   `4096` tokens, and Step 16 omits Direct-OPD/S²D-OPD on the 6.4% Stage-1 teacher while keeping compile + RELEX for
   pre-registration.
4. **Code sandbox & calibration v2 fixes.**
   - **BLAS hang fix (`2026-12-11`):** On high-core pods, OpenBLAS's per-core thread pool hung `import numpy` under
     the 1 GB `RLIMIT_AS`. Fixed in [`src/eval_harness/verifiers.py`](../src/eval_harness/verifiers.py) (single-threaded
     BLAS + spawned non-daemon `os.fork()` fast sandbox + machine-wide `/dev/shm` `flock` slots). Legacy `13d/13e`
     generations were re-verified via [`scripts/rescore_code_from_generations.py`](../scripts/rescore_code_from_generations.py).
   - **Code calibration v2 (`2026-12-19`):** Fixed Qwen3 OOV `<think>`/`</think>` token handling in teacher scoring
     (attention-masked instead of clipped to `<|im_end|>`), removed 147/378 MBPP+ `task_id` leakage in
     `load_unlabeled_code_calibration_prompts`, balanced base prompts 50/50 MBPP + HumanEval docstrings, and fixed
     instruct-mode `prefix_stop_strings` (`()` so opening ```` ``` ```` fences do not truncate responses).
   - **AceCoder repo availability (`e04aaad`):** `TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Base-Rule` was removed from
     HuggingFace (HTTP 404). `scripts/gpu_pipeline.py` uses the verified `TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule`
     (served via index-only local snapshot in `models_local/` to avoid duplicate shard downloads) for `13d_code_base_v2`,
     `13e_code_inst_v2`, Step 15 matched Instruct→Instruct code (`1.7B_code_inst_v2`), and `17_qwen3_8b`.

---

## Archived Draft Results (Dec 5 draft, being replaced)

Kept for historical reference only. † = withdrawn (Correction 1). ‡ = superseded legacy code sandbox (Correction 4).

| Regime ($M_1^{\mathrm{RL}} \to M_2^{\mathrm{base}}$) | $\gamma_{\mathrm{CSH}}$ | Base | Standalone RELEX | Online Direct-OPD (25%) | Offline Rank-1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1.5B → 1.7B` Math (MATH-500) | 8.3% | 51.2% | 62.3%† | 59.5% | 58.5% (Fork α=1.5) / 59.4% (AllTok) |
| `7B → 0.6B` Math (MATH-500 / GSM8K) | 14.2% | 30.9% / 30.3% | 39.9% / 49.5%† | 35.3% / 39.0% | 43.3% / 60.8% (Fork 2R) |
| `14B → 4B` Math (MATH-500 / Hard L4–5) | 10.8% | 49.2% / 28.8% | 53.3% / 27.1%† | — | 56.6% / 31.7% (Fork 2R) |
| `AceCoder-7B → 1.7B` Code (HE+ / MBPP+) | 30.0%‡ | 11.7% / 41.9%‡ | 13.3% / 46.0%†‡ | 12.1% / 38.9%‡ | 14.0% / 45.5%‡ |

The Step-0 absorption measurements (pretraining absorbing +11.1 to +30.3 pp of legacy RLVR fork shifts above an
entropy-matched sharpening null, and the OLMo 3 six-checkpoint trajectory) are unaffected by these corrections.
Existing files under [`figures/`](../figures/) are Dec 5 drafts (`fig2_relex_phase_boundary.png` uses withdrawn RELEX
numbers) and will be regenerated from final JSONs in Step 26.

---

## Repository Layout

| Path | Contents |
| :--- | :--- |
| [`src/compiler/`](../src/compiler/) | Locked Fork compiler (`default_recipe.py`, `offline_compiler.py`, `targets.py`, `rank_adapter.py`), Step-0 absorption & $\gamma_{\mathrm{CSH}}$ audits (`step0_audit.py`), cross-tokenizer byte-aligned transfer (`cross_tokenizer.py`), matched offline Rank-1 SFT/DPO baselines (`offline_baselines.py`) |
| [`src/eval_harness/`](../src/eval_harness/) | Pure-BF16 vLLM evaluation harness (`runner.py`), GPU/VRAM profiler (`gpu_profile.py`), `/dev/shm` fast safetensors merge & in-place reload (`model_loader.py`), full benchmarks (`benchmarks.py`), forked/sandboxed code & SymPy math verifiers (`verifiers.py`), problem-level statistics (`metrics.py`, `stats.py`), compute ledger accounting (`accounting.py`) |
| [`src/online/`](../src/online/) | Online RL/OPD losses (`losses.py`: Dr. GRPO, Direct-OPD, S²D-OPD), faithful Wei et al. RELEX (`relex.py`), colocated vLLM LoRA rollout engine with sleep-mode support (`vllm_rollout.py`) |
| [`scripts/`](../scripts/) | Step drivers (`run_eval.py`, `run_step5_verify_default.py`, `run_offline_baselines.py`, `run_online_baselines.py`, `run_online_ct_opd.py`, `run_pillar34_cross_tokenizer_multiseed.py`, `run_step13_code_step0.py`, `run_step17_composition.py`, `run_step20_mechanism_sweeps.py`, `run_step21_forgetting.py`, `diag_math_eval_format.py`, `rescore_code_from_generations.py`), multi-GPU unattended orchestrator (`gpu_pipeline.py`), pod scripts (`pod_bootstrap.sh`, `pod_resume_after_job.sh`), and paper figure/table/number verifiers |
| [`modal_runner.py`](../modal_runner.py) | Serverless Modal 1.7.0 runner (`H100` / `A100-80GB`) with persistent HF, vLLM, and artifact volumes |
| [`tests/`](../tests/) | 12 CPU unit/regression/integration test suites covering compiler, cross-tokenizer, eval harness, online RL/RELEX, accounting, stats, speed optimizations, and pipeline scheduling |
| [`results/`](../results/) | Full-benchmark JSONs (`results/evals/`), compiled/online adapters (`results/adapters/`), `pipeline_state.json`, `compute_ledger.jsonl`, `step0_report.json` |
| [`paper/`](../paper/) | LaTeX submission (`main.tex`, `references.bib`, ICML 2027 style files) |
| [`plan.md`](../plan.md) / [`goal.md`](../goal.md) | Live plan (the original 28-step plan is in [`archive/`](plan_v1_history.md)) / original strategy blueprint |

---

## Running the GPU Pipeline (Steps 13–21)

```bash
# On a fresh Linux GPU pod (1x–4x H100/A100), from the repo root:
# venv + vLLM/fused kernels + pytest + HF restore + detached auto-GPU pipeline
HF_TOKEN=... bash scripts/pod_bootstrap.sh

# Inspect or drive the queue directly
python3 scripts/gpu_pipeline.py --list                   # all 70 jobs with done/pending status
python3 scripts/gpu_pipeline.py --num-gpus auto          # multi-GPU LJF scheduler + co-packing + 2-GPU eval sharding
python3 scripts/gpu_pipeline.py --retry-failed           # resume; completed jobs skip via result JSON keys
python3 scripts/gpu_pipeline.py --steps 14 15 --only 14a_8b
python3 scripts/gpu_pipeline.py --shard 1/2              # dependency-safe connected-component multi-pod shard

# Serverless Modal execution (H100 or A100-80GB)
modal run modal_runner.py --gpu H100 --cmd "python3 -u scripts/gpu_pipeline.py --only 14a_8b"
```

### Pipeline & Precision Guarantees (from actual code)
- **100% Pure BF16 default:** `VLLMEvaluator`, `load_text_causal_lm`, `ColocatedVLLMRolloutEngine`, and
  `gpu_profile.py` default to exact BF16 (`dtype="bfloat16"`, `kv_cache_dtype="auto"`, `quantization=None`). FP8
  env overrides (`RLVR_KV_CACHE_DTYPE`, `RLVR_VLLM_QUANTIZATION`) are opt-in only and automatically disabled on SM < 9
  or hybrid/VLM models (`Qwen3.5-9B`).
- **Lossless speedups baked in:** in-place vLLM `reload_weights` (`VLLM_RELOAD_MODE=direct`), lossless BF16 suffix
  speculative decoding (non-LoRA, non-hybrid suites with `max_model_len >= 1536`), `/dev/shm` fast safetensors patching
  with disk `ENOSPC` fallback, Liger-Kernel RMSNorm/RoPE/SwiGLU fusion, FlashAttention-2 (SDPA for hybrid/VLM),
  colocated vLLM LoRA rollouts (with sleep mode on 40GB/24GB cards when RAM allows), and a spawned non-daemon
  `os.fork()` code verifier.
- **Resumable & disk-managed:** Completion is verified by required JSON keys (not exit code alone), tracked in
  `results/pipeline_state.json` with per-job logs in `logs/pipeline/<job>.log`. Models are prefetched using
  index-only safetensors shard lists (with `models_local/` snapshots for duplicate-shard repos like `AceCoder`),
  evicted furthest-use-first when disk runs low, and backed up asynchronously to `Fluxx08/cross-generation-rlvr-artifacts`
  after each job (`--no-backup` disables upload).
- **Stall watchdog & CPU/GPU overlap:** Jobs silent for **120 minutes** (`--stall-minutes`, default `120.0`) are
  terminated. After generation finishes, vLLM closes and writes `RLVR_GPU_RELEASE_FILE` so the next GPU job can start
  while CPU code verification finishes. Code verification caps concurrency machine-wide via `/dev/shm/rlvr_sandbox_slots`
  at `effective_cpu_count() - 2` (`RLVR_SANDBOX_SLOTS` overrides). Raw code generations are archived to
  `RLVR_GENERATIONS_DIR` for GPU-free rescoring (math generations archive when `RLVR_SAVE_MATH_GENERATIONS=1`).

---

## Tests, Tables & Paper

```bash
# Full CPU test suite (12 test files)
PYTHONPATH=. python3 -m pytest -q tests/
# On a live GPU VM with cached models_local/, exclude pipeline eviction tests:
PYTHONPATH=. python3 -m pytest -q tests/ --ignore=tests/test_gpu_pipeline.py

# Paper figures, tables, LaTeX build, and automated verification (updated in Steps 26–27)
uv run scripts/generate_paper_figures.py
python3 scripts/paper_tables.py
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main && cd ..
python3 scripts/verify_paper_numbers.py
```
