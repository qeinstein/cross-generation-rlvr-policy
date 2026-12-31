# How much of RL is small and portable?

> **Status: ended on 2026-12-31.** This research is finished and will not be continued. No small file was found that carries RL into any model family, and inside one family the method was not clearly better than simple rivals. The full reasons: [`WHY_WE_STOPPED.md`](WHY_WE_STOPPED.md).
>
> The results below are the last ones and stay as a record.
>
> **One shared file (2026-12-25): no.** One 200,000-number file serves four families it was trained on (95% of what a file per model gives), but does harm in a fifth. Rules and results: [`PREREGISTERED_GADGET.md`](PREREGISTERED_GADGET.md), design: [`GADGET_DESIGN.md`](GADGET_DESIGN.md).
>
> **Send the workout, not the answers (2026-12-30).** A 165 KB file with 2,047 exercises and their final results (used only for marking), no worked answers and no weights. The model practises on it by itself: 100 short RL steps on a rank-1 adapter, 4.3 hours on one free T4. First host, Qwen2.5-1.5B:
>
> | Right answers, greedy | GSM8K | MATH 2-5 |
> |---|---|---|
> | plain | 56.4 | 30.6 |
> | after the practice | 76.8 | 58.9 |
> | its own normal RL (public, about 16 times as many tries) | 77.3 | 61.7 |
>
> By the rule fixed beforehand this is level with normal RL (difference -0.5 and -1.8 points after blind marks by hand; the intervals reach down to -5). It is one model and one run, and the exercises are a random draw. A run in two other families was stopped early and decided nothing. Rule and result: [`PREREGISTERED_PRACTICE.md`](PREREGISTERED_PRACTICE.md)
>
> **A file of numbers or of text (2026-12-29).** A file of numbers that works in every family was not found: matching by word names, by the model's own votes and by pages to read all failed their tests ([names](PREREGISTERED_NAMES.md), [votes](PREREGISTERED_VOTES.md), [reading](PREREGISTERED_READING.md)). What does work in two families is a file of *text*: 1,000 to 2,000 answers of an RL-trained Qwen, from which the receiving model trains its own 5 MB adapter once. That the idea works at all is known from other papers; the comparison with each family's own public RL version is ours.
>
> | Right answers, greedy | Llama-3.1-8B, easy (GSM8K) | hard (MATH 2-5) | Mistral-7B, easy | hard |
> |---|---|---|---|---|
> | plain | 48.0 | 14.1 | 25.7 | 6.1 |
> | file with 1,024 hard answers | 65.0 | 27.2 | 55.6 | 17.4 |
> | file with 1,024 easy and 1,024 hard, right ones only | 73.5 | 24.6 | 67.9 | 18.1 |
> | its own normal RL | 81.1 | about 26 | 75.8 | 13.4 |
>
> So with greedy answers the file is level with normal RL or better on hard problems and stays about 8 points behind on easy ones. With the settings of the RL models' makers (temperature 1.0, top-p 0.95; file with hard answers only) Mistral stays ahead of its normal RL on hard problems, and Llama falls about 3 to 4 points behind its own. The same file written by Qwen *before* its RL gives less: on easy maths a quarter to a third of the file's gain comes from the RL, the rest from good worked answers as such. One seed. Easy: cut-off answers marked by hand. Hard: the kinder marking, normal RL corrected by hand marks. Rules and results: [`PREREGISTERED_FAMILIES.md`](PREREGISTERED_FAMILIES.md), [`PREREGISTERED_MIX.md`](PREREGISTERED_MIX.md). [`scripts/share_adapter.py`](scripts/share_adapter.py) turns a finished adapter into a folder that the usual tools load.

[![Artifacts](https://img.shields.io/badge/🤗%20Artifacts-cross--generation--rlvr--artifacts-blue)](https://huggingface.co/Fluxx08/cross-generation-rlvr-artifacts)
[![Status](https://img.shields.io/badge/Status-ended-lightgrey)](WHY_WE_STOPPED.md)
[![Literature](https://img.shields.io/badge/Literature-47%20papers-orange)](LITERATURE_REVIEW.md)

Reinforcement learning (RL) makes language models better at reasoning, but it has to be repeated for every new base model. This project asks how much of that improvement is a small change that can be moved to a different model.

**The idea.** Take an RL-trained model and the base it came from. The difference between their next-token scores is what RL changed: the *shift*. We train a tiny adapter (rank 1 per layer, a few MB) so that a newer base model reproduces that shift. This needs 256 unlabelled problems, no answer checking and no new RL run.

> Everything from here on describes the project as it stood on 2026-12-22, before it ended. Scores from before that date used a wrong setup, see [below](#why-we-are-re-measuring).

## Why we are re-measuring

Our RL teachers scored far below their published results, so we checked the evaluation before trusting anything built on it. The problem was our setup, not the models. MATH-500, 500 problems x 4 samples:

| Model | Old setup | Fixed setup | Published |
|---|---|---|---|
| Qwen2.5-7B-SimpleRL | 57.6 | **76.4** | 78.2 |
| Qwen2.5-14B-SimpleRL | re-running | **80.0** | 78.2 to 80.2 |

The old setup used a plain prompt, a 768-token limit and a strict grader. The adapters were also built from a teacher that was given the wrong prompt, so they are being rebuilt.

**The fixed setup ("protocol v2"):** SimpleRL's chat prompt written out literally, 4,096-token limit, top-p 0.95, [grader v2](src/eval_harness/math_grader_v2.py), and every raw answer saved.

## What we compare against

| Arm | Why |
|---|---|
| Student base at its best temperature and prompt | Is the gain only more confident sampling, or the chat format? |
| [RAST](https://arxiv.org/abs/2506.15710) ([code](src/eval_harness/rast.py)) | Adds the same shift while decoding, with no adapter. This is the gain available before compiling, and the closest prior work |
| Rank-1 offline SFT and DPO | Simple alternatives with the same data and the same size |

The rule for continuing or stopping is fixed before the test results exist. See Gate 1 in [`plan.md`](plan.md).

## Run it

```bash
# Teacher check: generate on a GPU, then score on any machine
python scripts/step1_teacher_eval_audit.py gen --model teacher_7b --stage confirm
python scripts/step1_teacher_eval_audit.py score

# Decode-time RAST, 7B teacher to 1.7B student (about 35 GB of GPU memory)
python scripts/run_rast.py --student Qwen/Qwen3-1.7B-Base --teacher-rl hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo \
    --teacher-base Qwen/Qwen2.5-7B --name rast_7b_to_1.7b --stage dev --temperature 0.7

# Tests (CPU)
PYTHONPATH=. python -m pytest -q tests/
```

Settings are chosen on held-out MATH *train* problems (`--stage dev`), never on a test set.

## Where things are

| Path | Contents |
|---|---|
| [`WHY_WE_STOPPED.md`](WHY_WE_STOPPED.md) | Why the research ended, with the numbers |
| [`plan.md`](plan.md) | The last plan, not finished, kept as a record |
| [`src/compiler/`](src/compiler/) | Builds the adapters, including across different tokenizers |
| [`src/eval_harness/`](src/eval_harness/) | Benchmarks, graders, RAST, statistics and compute accounting |
| [`src/online/`](src/online/) | Online RL and distillation baselines |
| [`scripts/`](scripts/) | One script per experiment |
| [`results/step1_teacher_eval/`](results/step1_teacher_eval/) | Raw answers and scores under the fixed setup |
| [`results/evals/`](results/evals/) | Scores from the old setup, kept as pilot evidence |
| [`results/adapters/`](results/adapters/) | Adapters from the old setup. The seven files over 100 MB are only on Hugging Face |
| [`LITERATURE_REVIEW.md`](LITERATURE_REVIEW.md) | Related work |
| [`archive/`](archive/) | The old 28-step plan and [old README](archive/README_v1.md), including past corrections and withdrawn numbers |
| [`goal.md`](goal.md) | The original strategy, kept as a record |
| `paper/` | Old draft with numbers from the wrong setup. Do not cite them |

**Do not run** `scripts/pod_bootstrap.sh` or `scripts/gpu_pipeline.py`: they start the old plan's GPU jobs.

[`PREREGISTERED_PREDICTIONS.json`](PREREGISTERED_PREDICTIONS.json) holds the predictions locked for the original project. It is never edited.
