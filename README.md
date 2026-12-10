# How Much of RLVR Does Pretraining Absorb? Offline Rank-1 Policy Transfer via Decision Forks

[![Artifacts on HuggingFace](https://img.shields.io/badge/🤗%20HF%20Artifacts-Fluxx08%2Fres--opd--artifacts-blue)](https://huggingface.co/datasets/Fluxx08/res-opd-artifacts)
[![Paper](https://img.shields.io/badge/Paper-paper%2Fmain.tex-green)](paper/main.tex)
[![Literature Review](https://img.shields.io/badge/Literature-44%20Papers-orange)](LITERATURE_REVIEW.md)

ICML 2027 submission. The question: when a lab ships a newer base model, how much of the previous generation's RLVR
post-training does the new pretraining already contain, and can the rest be moved across offline, without verifiers
or online RL? We measure absorption at high-entropy **decision forks**, and transfer the remainder as a
rank-1 LoRA adapter compiled offline from 256 unlabeled student prefixes (**ForkCompile-Default**).

> **Status (2026-12-10):** the plan in [`plan.md`](plan.md) is at Step 13 of 28. Steps 1–12 are done, including the
> locked pre-registration. Steps 13–21 run on one A100 80GB through [`scripts/gpu_pipeline.py`](scripts/gpu_pipeline.py).
> Steps 22–28 (scoring the predictions, proofs, rewriting the paper, figures, verification) follow. Numbers in the
> paper draft and in the [draft results](#draft-results-dec-5-draft-being-re-measured) below are being re-measured,
> and several are withdrawn. See [Corrections](#corrections).

---

## Method: ForkCompile-Default (locked, Step 5)

The recipe is frozen in [`src/compiler/default_recipe.py`](src/compiler/default_recipe.py) (`ForkCompileDefaultConfig`)
and is never tuned per model:

- **Data:** 256 unlabeled prefixes sampled from the student $M_2$. Round 2 adds 256 disjoint prefixes and runs only
  when the Step-0 median $|\Delta_{\mathrm{RL}}|$ on forks is below $\tau_\Delta = 0.25$, a label-free trigger.
- **Target:** the **raw** teacher RL shift $\Delta_{\mathrm{RL}} = \log p_{M_1^{\mathrm{RL}}} - \log p_{M_1^{\mathrm{base}}}$
  (top-32 support, clipped at ±3), applied only on the top-20% highest-entropy fork tokens.
- **Adapter:** rank 1, α = 1.0. Round 1 runs 6 epochs and Round 2 runs 4. Batch size 16, learning rate 1e-3 with cosine decay to 1e-5 after 10% warmup, gradient clip 1.0.
- **Size:** the adapter is 2–8 MB from 0.6B to 4B.

The method does **not** use the absorption-filtered target $\Delta_{\mathrm{AF}}$. Gate A (Step 3, 3 seeds, MATH-500 avg@8) shows
that subtracting the generational drift lowers pass@1:

| Student | AllTok raw | AllTok filtered | Fork-20% raw | Fork-20% filtered | Random-20% filtered | Routine-80% filtered | Base |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-1.7B | **53.61** | 51.43 | 52.68 | 49.29 | 43.78 | 43.08 | 41.75 |
| Qwen3-4B | **48.31** | 47.07 | 45.47 | 44.94 | 42.52 | 43.35 | 42.25 |

Every compile job (Steps 13, 14 and 16) now also fits and evaluates this AllTok-raw arm, so the
fork-versus-all-token tradeoff (pass@1 against pass@k support) is measured at every scale.

Absorption is therefore what the paper *measures* (Step-0 audits, OLMo 3 checkpoint trajectory). It is not the transfer target.
The paper text and Theorem 1 framing are being revised to match (plan Steps 23–25).

## Pre-registered predictions (Step 12)

[`PREREGISTERED_PREDICTIONS.json`](PREREGISTERED_PREDICTIONS.json) was locked in commit `139c8d5` (content sha256 prefix
`87ebf4fba7d6ec06`), before any of the six unseen transfer pairs were run. It has binary regime predictions from Step-0
audits only, a frozen threshold $\gamma_{\mathrm{CSH}}^* = 0.10$, and the primary metric MATH-500 avg@8. The file is
not edited after the lock. Measurement errors found later are reported alongside the predictions, not folded into them.
Step 22 scores it.

---

## Corrections

These are things found wrong in earlier results. Each one is fixed in code, and the affected numbers are re-measured
by the pipeline below.

1. **RELEX baseline.** Earlier RELEX numbers came from extrapolating only the step-15 and step-20 checkpoints, with the
   coefficient fit forced through the origin. This applies to the Step 10 runs (45.0 / 41.7 MATH-500) and to the RELEX
   column of the draft results table. Those runs extrapolated *below* their own GRPO checkpoints (about 53–55).
   All of these numbers are **withdrawn**. [`src/online/relex.py`](src/online/relex.py) now implements the published
   algorithm (Wei et al., arXiv 2605.21468), checked against a reference port in `tests/test_online.py`:
   - every step from 1 to T_cut is observed;
   - per-tensor rank-1 SVD of the uncentered deltas;
   - affine OLS fit c(t) = a·t + b.

   Step 15 re-runs Standalone RELEX and Compile → RELEX with T_cut = 20 of 80.
2. **Gate B on Llama-3.1-8B.** The prototype evaluated the Llama base model with a 0-shot base prompt, where it scores
   2.2% on MATH-500. That is an evaluation-format failure, so "Gate B passed" is **withdrawn** for Llama. With the
   `math_4shot` prompt the base model scores 16.0% (Step 11). Steps 18–19 use `math_4shot` for Llama.
3. **OLMo 3 teachers.** On MATH-500 at 768 tokens, the RL-Zero-Math teacher scores 8.28% and the Stage-1 RL teacher
   scores 5.55%. Both are below their students. These scores feed two pre-registered γ values. The diagnostic jobs
   `13_diag_*` ([`scripts/diag_math_eval_format.py`](scripts/diag_math_eval_format.py)) check whether truncation or
   prompt format causes this. They compare 768 vs 4096 tokens and base vs chat prompts, and record the boxed-answer
   rate.
4. **Code sandbox.** Older code results were run with a sandbox that forked the full evaluator process and allowed more
   concurrent test programs than the pod's CPU quota. Under load, that can produce spurious timeouts. Those code
   results are superseded by Steps 13 and 15, and the code γ_CSH is re-measured by job `13f_code_step0`.
5. **Chat-format code prefixes.** Prefix generation stopped at the first ` ``` `. In chat format that is the *opening*
   fence, so every instruct-mode code prefix was empty. This was caught by the Step 13e crash, before any result was
   written. It is fixed in `prefix_stop_strings`, with a regression test.

---

## Draft results (Dec 5 draft, being re-measured)

These numbers come from the Dec 5 draft and are kept here for reference only. † = withdrawn (correction 1).
‡ = code result from the old sandbox, superseded by Steps 13 and 15 (correction 4).

| Regime ($M_1^{\mathrm{RL}} \to M_2^{\mathrm{base}}$) | $\gamma_{\mathrm{CSH}}$ | Base | Standalone RELEX | Online Direct-OPD (25%) | Offline Rank-1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1.5B → 1.7B` Math (MATH-500) | 8.3% | 51.2% | 62.3%† | 59.5% | 58.5% (Fork α=1.5) / 59.4% (AllTok) |
| `7B → 0.6B` Math (MATH-500 / GSM8K) | 14.2% | 30.9% / 30.3% | 39.9% / 49.5%† | 35.3% / 39.0% | 43.3% / 60.8% (Fork 2R) |
| `14B → 4B` Math (MATH-500 / Hard L4–5) | 10.8% | 49.2% / 28.8% | 53.3% / 27.1%† | — | 56.6% / 31.7% (Fork 2R) |
| `AceCoder-7B → 1.7B` Code (HE+ / MBPP+) | 30.0%‡ | 11.7% / 41.9%‡ | 13.3% / 46.0%†‡ | 12.1% / 38.9%‡ | 14.0% / 45.5%‡ |

The Step-0 absorption measurements are not affected by these corrections. They are newer pretraining absorbing
+11.1 to +30.3 pp of legacy RLVR fork shifts above an entropy-matched sharpening null, and the OLMo 3 six-checkpoint
trajectory. Figure 2 (γ_CSH against offline minus RELEX) depends on the withdrawn RELEX numbers and will be
regenerated in Step 26.

### Figures (draft)
- [Figure 1](figures/fig1_absorption_saturation_and_anatomy.png): OLMo 3 saturation curve and fork anatomy.
- [Figure 2](figures/fig2_relex_phase_boundary.png): γ_CSH phase plane. It uses withdrawn RELEX numbers.
- [Figure 3](figures/fig3_pass64_and_diversity.png): Pass@64 support and diversity.
- [Figure 4](figures/fig4_svd_efficiency_forgetting.png): gradient SVD, wall-clock, forgetting.
- [Figure 5](figures/fig5_code_instruct_ablation_and_multiseed.png): code Instruct → Instruct control and multi-seed stability.

---

## Repository layout

| Path | Contents |
| :--- | :--- |
| [`src/compiler/`](src/compiler/) | Fork compiler (`default_recipe.py`, `targets.py`, `rank_adapter.py`), Step-0 audits (`step0_audit.py`), cross-tokenizer transfer (`cross_tokenizer.py`), offline SFT/DPO baselines |
| [`src/eval_harness/`](src/eval_harness/) | vLLM evaluation harness: full benchmarks, per-problem outcome arrays, multi-LoRA single session, code sandbox (`verifiers.py`), statistics, compute accounting |
| [`src/online/`](src/online/) | Online baselines: Dr. GRPO, Direct-OPD, S²D-OPD, CT-OPD (`losses.py`, `vllm_rollout.py`) and RELEX (`relex.py`) |
| [`scripts/`](scripts/) | One driver per plan step (`run_step5_verify_default.py`, `run_online_baselines.py`, `run_offline_baselines.py`, `run_step13_code_step0.py`, `run_step17_composition.py`, `run_pillar34_cross_tokenizer_multiseed.py`, `run_step20_mechanism_sweeps.py`, `run_step21_forgetting.py`, …), the GPU pipeline, and the paper tooling |
| [`tests/`](tests/) | Unit and integration tests (CPU; the pipeline tests run real subprocesses) |
| [`results/evals/`](results/evals/) | Result JSONs, with per-problem outcomes |
| [`paper/`](paper/) | LaTeX submission (`main.tex`, `references.bib`, ICML 2027 style files) |
| [`plan.md`](plan.md) / [`goal.md`](goal.md) | 28-step execution plan with dated correction notes / research strategy |

## Running the GPU pipeline (Steps 13–21)

```bash
# On a fresh A100 80GB pod, from the repo root: venv, vLLM, tests, adapter restore, detached pipeline launch
HF_TOKEN=... bash scripts/pod_bootstrap.sh

# Inspect or drive the queue directly
python scripts/gpu_pipeline.py --list              # every job with pending/done/failed/blocked status
python scripts/gpu_pipeline.py --retry-failed      # resume; finished jobs are skipped via their result files
python scripts/gpu_pipeline.py --steps 15 --only 15_grpo_1.7B
```

- **Resumable.** A job counts as done only when its result file has the expected keys. State is kept in
  `results/pipeline_state.json`, and each job logs to `logs/pipeline/<job>.log`.
- **Model handling.** Models are prefetched one job ahead and evicted when the disk runs low. Results are backed up
  to a private HF repo after each job (`--no-backup` turns this off).
- **Stall watchdog.** A job that writes no output for 60 minutes is killed (`--stall-minutes` changes this).
- **GPU/CPU overlap.** Once a job has generated everything, it shuts vLLM down and writes `RLVR_GPU_RELEASE_FILE`.
  The pipeline then starts the next GPU job while the first finishes code verification on the CPU. At most one job
  verifies in the background, and a job that needs its results waits for it.
- **Fair test timeouts.** Test programs use machine-wide slots (file locks in `/dev/shm`). The slot count is the
  cgroup CPU quota minus 4 (`RLVR_SANDBOX_SLOTS`), so concurrent jobs never oversubscribe the CPUs.
- **Raw generations.** Every job saves its raw generations to `results/generations/<job>/`
  (`RLVR_GENERATIONS_DIR`), so scoring can be redone without a GPU.

## Tests, tables and paper

```bash
PYTHONPATH=. python -m pytest -q tests/            # CPU test suite

uv run scripts/generate_paper_figures.py           # vector PDF + 300-DPI PNG figures from results/
python3 scripts/paper_tables.py                    # every table row and key prose value, computed from the JSONs
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main && cd ..
python3 scripts/verify_paper_numbers.py            # checks paper numbers against the JSONs (updated in Step 27)
```
