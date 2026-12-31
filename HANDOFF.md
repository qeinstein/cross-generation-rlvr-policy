# Handoff: how to pick this research up again

> **Ended on 2026-12-31. Kept as a record, not a to-do list.** Why: [`WHY_WE_STOPPED.md`](WHY_WE_STOPPED.md).

Paused 2026-12-22 for lack of compute; expected to resume in January or February 2027. On 2026-12-22/23 Colab was asked for an A100, then also an L4, for the two tests below. None was free, so nothing ran. [`plan.md`](plan.md) is the only live plan; this page only says how to restart.

## Where it stopped

- **Question:** when RL improves a model, how much of the gain is a small piece that can move to another model?
- **Done:** both teachers check out on MATH-500 (7B 76.4, 14B 80.0). All nine final adapters for Qwen2.5-7B → Qwen3-1.7B are built: our method ("port"), SFT and DPO, three seeds each.
- **Compiler audits (2026-12-23):** problems, fixes and advice are in [`COMPILER_AUDIT.md`](COMPILER_AUDIT.md). Fixes 1 to 4 are written as options of `scripts/compile_v2.py`, off by default, and have not run on a GPU. First run `scripts/gpu_queue/jobs_v3/` (RAST and the base model on held-out problems); only if RAST shows room, run `jobs_v3_tune/`. Draft rule: `PREREGISTERED_V3_DRAFT.json`.
- **Not known yet:** whether our method beats DPO. On 300 held-out problems: port 74.0, SFT 73.3, DPO 72.6. Port minus DPO is +1.4 [-0.4, +3.2], so they are not separable. The base model has no held-out score yet.
- **Lost, must be run again:** the temperature runs (job 18). The T4/float16 check on Kaggle was also stopped without results; it is optional.

## Before spending anything

- Repeat the overlap check in [`LITERATURE_REVIEW.md`](LITERATURE_REVIEW.md) (last done 2026-12-23). The field moves monthly.
- ICML 2027 closes on January 22, 2027 (abstracts January 14), so a February restart means a later venue.

## Do this first: two tests, about 6 to 11 A100 hours

**Start with `jobs_v3/` (RAST, the base model and our present adapters on held-out problems; the same runs as jobs 11, 18, 19 and 20, plus a comparison).** They cost the least and show whether a better compiler could win on this pair at all; [`COMPILER_AUDIT.md`](COMPILER_AUDIT.md) says how to read the result.

They decide whether the rest is worth paying for. Run only these, then stop and look. Job files are in [`scripts/gpu_queue/jobs_tests_a100/`](scripts/gpu_queue/README.md), in this order. Finished outputs are skipped.

| Test | Job | What it does |
|---|---|---|
| 1 | 11 | Checks that RAST works on a real GPU (never done yet) |
| 1 | 18, 19, 20 | Held-out temperature runs for the adapters, RAST and the base |
| 1 | 21, 22 | Final MATH-500 test, then the same for RAST |
| 1 | 23 | Our method against DPO, SFT and the base, then the locked Gate 1 rule in `PREREGISTERED_V2.json` for this pair |
| 2 | 24, 25, 26 | Moves the same shift into Qwen2.5-1.5B and compares it with that model's published RL version |

On a 24 GB card use `jobs_tests_l4/`: the same tests without RAST. If test 1 is a tie with DPO but test 2 looks good, try one cross-family pair against DPO before paying for the full plan.

If both look good, continue with the 14B pair: jobs 35 to 38. **Gate 1 needs both pairs.** If port does not beat DPO, Gate 1 fails: rethink before paying for the rest.

## What to rent

- One 80 GB A100 or H100 covers almost everything.
- RAST for the 14B pair needs about 89 GB for the weights alone: use two 80 GB cards.
- The hour estimates per step are in `plan.md`. The two big ones are the OLMo check and our own RL run.

## Setting up a machine

On Vast.ai, `scripts/gpu_queue/vast.sh` does all of this for the first step (`jobs_vast/`). By hand:

1. Clone the repo, branch `v2-protocol`. Put `HF_TOKEN` in `.env` (never commit it).
2. Get the adapter weights from the private Hugging Face repo `Fluxx08/cross-generation-rlvr-artifacts`, folder `adapters_v2/`, into `results/adapters_v2/`. Scores, raw answers and calibration answers are already in git.
3. Install what `scripts/gpu_queue/jobs_a100/_queue/boot.sh` installs (Python 3.12, vLLM 0.35.0).
4. The scripts assume Colab paths: repo at `/content/step1`, jobs in `/content/jobs`. Keep those paths or edit `boot.sh` and `queue.sh`.

## Still to write

- Offline DPO baselines for the cross-family pairs (jobs 32, 46, 47 and 49 only build our method).
- RL training on Qwen3-1.7B (step 20). Do a short trial first to learn the real cost.
- The permutation test (step 25) and the token analysis (step 23).

The jobs for the two tests were audited on 2026-12-23 and found correct on paper; none has run on a real GPU in its current form.

## Traps we already hit

- **Copy results off the machine as you go**, without relying on a laptop. Colab ended a session while the laptop slept and job 18 was lost. Use `--parts` so long runs save partway.
- **The prompt matters a lot.** The 7B teacher went from 57.6 to 76.4 once prompt, token limit and grader were fixed. Do not compare with scores from the old setup.
- **Choose settings only on held-out MATH train problems**, never on a test set.
- **Old code-benchmark scores are invalid**: the model mostly wrote placeholders.
- **Do not edit** `PREREGISTERED_PREDICTIONS.json` or `PREREGISTERED_V2.json`.
- Full protocol always: no fewer seeds, ranks, arms or samples to save money.
