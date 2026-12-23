# Compiler audit, 2026-12-23

Done by Gemini 4 Neon (xhigh), read-only. "Checked" means Claude recomputed it from the code or saved files afterwards.

## Problems in our training (`fit_rank_adapter_kl`)

1. **Fixed batches (checked).** Answers are sorted by length once and the same 16 always train together. One step sees 738 tokens, another 32,768 (seed 42; seeds 123 and 456: ratios 28 and 17), and all steps count the same. SFT and DPO reshuffle every epoch.
2. **Cut-off answers (checked).** 21 to 28 of the 256 base answers hit the 2,048-token limit and make up 24 to 31% of all training tokens. Our adapter is also cut off more often: 1.8% against 0.4% for DPO at T=0.7.
3. **Learning rate capped at 1e-3 (checked).** `compute_auto_lr(..., max_lr=lr)` cannot go above it. SFT and DPO had their rates tuned; ours never was.
4. **The adapter's input side barely moves (true, but not a fault).** After training, `lora_A` still has cosine 0.93 with that of a DPO adapter started from the same random numbers. That is normal for LoRA: the second audit found that our adapter changes the weights more (norm 7.4) than DPO (2.5) or SFT (3.3 to 10.5). KL falls only 60%.
5. **Only the student's top 32 tokens are trained (true in the code; effect not measured).**

No bug was found in token alignment, vocabulary, padding, stop tokens or adapter export.

## Warning about our lead (checked)

Held-out problems, seed 42:

| Method | T=0.7 | T=1.0 |
|---|---|---|
| port | 73.9 | 74.0 |
| DPO | 73.8 | 71.4 |
| SFT (lr 1e-3, chosen) | 73.3 | 73.4 |
| SFT (lr 3e-4) | 74.5 | 69.9 |

The lead over DPO is +2.6 [0.3, 4.9] at T=1.0 but +0.2 [-2.3, 2.7] at T=0.7. The final test lets each method use its best temperature.

## Changes to try, in order

1. Reshuffle every epoch, handle junk and looping answers, tune learning rate and number of steps.
2. A second round on the adapted student's own answers.
3. Reverse KL or a mix, with softer weights towards tokens RL changed most.
4. Include the teacher's top tokens and the leftover probability.
5. Add teacher answers. This gives up "needs no teacher answers", so only if the rest fails.

Neon's estimate is 2 to 3 A100 hours for changes 1 to 4 on held-out problems. Rules: pick on held-out problems at each method's best temperature, the same tuning budget for SFT and DPO, and a new locked rule file before any test score of the new version is seen. `PREREGISTERED_V2.json` stays as it is.

## Ceiling

A perfect adapter would reproduce RAST. So RAST on held-out problems shows how much a better compiler could gain. If RAST is no better than DPO and SFT on this pair, tuning the compiler will not produce a clear win here. Strong-to-weak pairs also suit SFT and DPO; pairs where the student is as strong as the teacher, or from another family, are the better place to look.

## Second audit: Gemini 4 Carbon (high), 2026-12-23

It read the repaired code and the job files, and found that the jobs were not safe to run as written. Fixed since:

- Answers that loop from their first token were kept. They are now dropped.
- Tuning runs (4 samples) and final runs (2 samples) use different files, and the analysis could silently fall back to T=0. It now stops with a message. The chosen builds also get new names for the final runs.
- A second round doubled the number of training steps. It now uses half the epochs, or only the new answers.
- The control adapters can now use second-round answers, and small leftover batches are gone.
- Our method had more tuning runs than DPO and SFT. Now it is 13 each, counting the first version's builds.
- RAST does not fit a 24 GB L4, and is tight on 40 GB; the jobs now set the memory limit.

Its warning: removing looping ends may also remove the signal that teaches the model not to loop. One build therefore keeps them.

Its guesses, not measurements: 15 to 20% that the repaired compiler clearly beats both DPO and SFT on this 7B to 1.7B pair, and 30 to 40% on a pair from another model family.

**Its main advice: run RAST and the plain base model on the held-out problems before tuning anything.** RAST is what a perfect adapter would score.

| RAST, held-out | Meaning |
|---|---|
| 75.5 or less | The compiler is not the problem. Skip tuning, go to a pair from another family. |
| between | Unclear. Decide with the interval against DPO. |
| 77.5 or more | There is room. Run the tuning jobs. |

## Third audit: Opus 5.6 (high), new code only, 2026-12-23

The maths, the gradients and the unchanged defaults are correct. Six gaps in the jobs, the rule and the file handling were found and fixed:

- The "between" row above needs RAST minus DPO, but the DPO runs for it were missing. `jobs_v3/` now makes them and prints the comparison.
- The budget left out our four first-version builds. DPO and SFT got four more each.
- The sample-count check missed runs where only some seeds came from tuning.
- Clean-up could cut a genuine list of similar cases. The threshold went from 65% to 75% repeats. On the saved answers it still cuts 34 of the 35 loops. A list of some 50 or more near-identical lines can still lose its tail.
- Two caches could share one file name.
- The draft rule was unclear on the base prompt, second rounds for the other seeds, and what the 0.8 share of RAST decides.

## The RL teacher was rounded, 2026-12-23

SimpleRL-Zoo stores its models in float32. Loading them in bf16 returns 84 to 94% of the changed weights to the base value in the four large matrices checked, and the RL effect (mean KL, RL against base) falls from 0.375 to 0.242 on 533 tokens. Every adapter before `p3_*_tf32`, the SFT and DPO teacher answers and the teacher's own score used the rounded teacher. Fixes: `--teacher-dtype float32` for the port, `--teacher-answers teacher_f16` for SFT and DPO, `--dtype float16` for RAST.

## First scores of the repaired compiler, 2026-12-23

Held-out problems (300), seed 42, 4 samples (the first compiler, DPO and SFT: 2), each at its best temperature. RAST with the float16 teacher: 87.2.

| Build | Training KL closed | Score |
|---|---|---|
| Old port | 60% | 75.7 |
| DPO | | 75.5 |
| SFT | | 76.0 |
| lr 1e-3, 6 epochs | 68% | 76.7 (minus DPO: +1.2, 95% interval -1.6 to 3.9) |
| lr 2e-3, 12 epochs | 90% | 74.5 |
| lr 2e-3, 12 epochs, loops kept | | 74.6 |
| lr 1e-3, 12 epochs | 87% | 73.4 |
| lr 1e-3, 12 epochs, rounded teacher (control) | | 75.0 |

A closer fit does not score better. No build differs clearly from DPO.

## Where the signal is lost: the adapter memorises its 256 answers, 2026-12-23

| Test (jobs_vast/64 and 65) | Result |
|---|---|
| RAST as it is, best temperature | 87.2 |
| RAST limited to the training target (clip 3, top 32), T = 0 and 0.7 | 85.0 and 85.7 |
| RAST with top 32 only, T = 0 | 84.7 |

The training target keeps the signal. The adapter does not learn it in general. Share of the KL to the target that it closes:

| Build | Training answers | Unseen plain answers (seed 123) | Its own answers to the training prompts | Score |
|---|---|---|---|---|
| lr 2e-3, 12 epochs | 90% | 22% | 11% | 74.5 |
| lr 1e-3, 12 epochs | 87% | 23% | | 73.4 |
| lr 1e-3, 6 epochs | 68% | 32% | | 76.7 |

Probability outside the student's top 32 does not grow (1.13% without, 0.99% with the adapter), so that guess is out. Next: more prompts (`--n-prompts`), then the adapter's own answers. The shift is now measured with float16 teachers: 0.02% away from the float32 target and about six times faster (`scripts/gpu_queue/check_teacher_f16.py`).

## More prompts, for every method, 2026-12-23

Seed 42, 300 held-out problems, 4 samples. "Unseen" is the share of the KL closed on answers to 90 problems no build trained on. Cost per adapter with 1024 prompts on one A100: SFT 5.6 min, port 7.7, DPO 10.9 (generation, scoring and training; some model loading left out).

| Build | Prompts | Unseen | Best temperature | Mean of five temperatures |
|---|---|---|---|---|
| Port, 12 epochs | 256 | 21% | 73.4 | 72.7 |
| Port, 6 epochs | 256 | 31% | 76.7 | 74.3 |
| **Port, 3 epochs** | 1024 | 37% | **78.0** | 75.6 |
| Port, 2 epochs | 4096 | 41% | 77.3 | 75.4 |
| Port, second round on its own answers | 1024 | | 77.7 | 76.0 |
| SFT, float16 teacher | 1024 | | 76.4 | 75.0 |
| DPO, float16 teacher | 1024 | | 74.3 | 72.4 |

- Port (3 epochs) minus SFT: +1.6 [-1.6, 4.8] at the best temperatures, +0.7 [-0.7, 2.1] over all five. Second round minus SFT: +1.2 [-1.9, 4.2] and +1.0 [-0.3, 2.4]. **Not a clear win over SFT.**
- Port minus DPO: +3.7 [-0.7, 7.7] at the best temperatures, +3.2 [1.5, 4.9] over all five. DPO had one build at 1024 prompts and its loss was near zero after one epoch, so it may be over-trained.
- Not helpful on unseen answers (1024 prompts): lora_A started from the data 31%, learning rate 3e-3 34%, both 28%, rank 8 35%, against 37% for the plain rank-1 recipe.

## Analysis of the saved answers: Opus 5.6 (xhigh), 2026-12-23, before the table above was known

- RAST's successes follow the teacher's (regression weight 0.81), hardly the student's. The teacher alone scores 86.8.
- The gap is wrong reasoning, mostly on level 4 and 5 problems. Cut-off answers explain 1 to 2 points.
- Port, DPO and SFT gain on the same problems. The plain student's majority vote already scores 76.0.
- The held-out problems are MATH train, which the teacher was trained on. The teacher scores 10.1 points higher on them than on MATH-500, the plain student 6.1. Teacher and RAST scores on them may be flattered.
- Its guess at the ceiling of this pair is 78 to 80, and it expects a clearer advantage where the student is as strong as the teacher's base: gate in jobs_vast2/80 (Qwen3-8B-Base).

## Cross-family audits: Opus 5.6 (high), Gemini 4 Neon (xhigh), Gemini 4 Carbon (high), 2026-12-23

Fixed and tested on the laptop, not yet run on a GPU:

| Found | Fix |
|---|---|
| Packed digits in one tokenizer lost their shift in the other | `number_places`, `number_chain` |
| `lora_A` stays near its random start | `--init data` |
| The clip at 3 changes the direction of the shift | `--kl-cap` with a larger `--clip`; `--shift-scale` |
| `--like` ignored a typed `--clip` and four others | typed settings always win |
| Teacher answers for SFT and DPO ended in `<\|im_end\|>`, the student's own in `<\|endoftext\|>`: DPO could win by telling the two apart | `own_stop` |
| About 5% of the training tokens come after the boxed answer (another problem, nonsense) | `--cut-after-box`, for every method |
| One stray byte ended the matching of an answer (3 of 250 answers, 1.3% of tokens) | the teacher reads that byte as its own token |
| Places where the teacher has no token boundary were trained towards "no change" | they no longer count |
| `--clean` was only for the port | for every method |

Open: whether Llama's answers carry a box. The student is graded on its box, so SFT and DPO would suffer from answers without one. `rollouts` now prints the count.

Carbon's guesses about the plateau, tested above: memorising 250 answers; probability leaking outside the student's top 32, which the plain loss does not see (`--support union` does); drift on the adapter's own answers. `compile_v2.py kl` measures all three.

## Status, 2026-12-23

Changes 1 to 4 are written and tested on tiny models; change 1 has now run on a GPU (above); 2, 3 and 4 have not. All are off by default, and the default still gives the old adapters. On the saved answers, cleaning removes a few very short or purely looping answers and the looping ends of others, about 8 to 10% of the tokens. Change 5 is not written.

| Change | Option of `scripts/compile_v2.py` |
|---|---|
| 1 | `--reshuffle --clean --lr --epochs` |
| 2 | `rollouts --source after_NAME`, then `--answers` |
| 3 | `--loss reverse` or `mix`, `--weight-power` |
| 4 | `--support union` (student's top 24, up to 8 more from the teachers, and the leftover probability) |

Jobs: `scripts/gpu_queue/jobs_v3/` is the RAST and base check, then stop. `scripts/gpu_queue/jobs_v3_tune/` is the tuning.

## Llama-3.1-8B-SimpleRL to Qwen3-1.7B: the port makes the student worse (2026-12-23)

300 held-out problems, seed 42, 4 samples, the lenient grading fixed before any score (`scripts/lenient_table.py`).

| Arm | Best temperature | Mean of five | Boxed rule, best |
|---|---|---|---|
| Plain student | 67.1 | 62.5 | 65.8 |
| Port | 40.0 | 37.4 | 7.7 |

Port minus base: -27.1 [-32.4, -21.9] at the best temperature, -25.1 [-28.6, -21.7] averaged. By the rule in
`PREREGISTERED_V3_DRAFT.json` this pair stops: Llama's RL shift does not carry over with this method. At temperature 0 only (one
answer per problem) SFT scores 30.3 and DPO 12.7; their other temperatures are not scored yet. The teacher itself is right on
20.5% of its 1,024 training answers. The port also took over its habit of ending without a box (12% with a box, plain student 93%).
Do not read this as a limit of RL shifts from weak teachers. The later audit found that student and teachers read different prompts
here (one asks for a box, the other does not), and Direct-OPD (`arXiv:2607.05394`) does move a weaker teacher's shift into stronger
students. Prompt mismatch and weak teacher have not been separated.
In 14 of the answers graded wrong, about 3 were right but missed by the lenient reader, for example an answer given twice in two forms.

## Go-or-stop test 1: the gain is RL's content, not confidence (2026-12-23, passed)

Qwen2.5-7B SimpleRL to Qwen3-1.7B, 300 held-out problems, seed 42, 4 samples, boxed grading, each arm at its best temperature. All
port-type arms use the same student answers, steps and learning rate. The rule was committed before the adapters existed (`b3b9f6e`).

| Arm | Score | Port minus this arm |
|---|---|---|
| Plain student | 65.8 | +12.2 |
| Sharpened (same confidence, no teacher) | 67.6 | +10.4 [6.6, 14.2] |
| Shuffled (real shifts at wrong tokens) | 67.7 | +10.3 [5.7, 15.0] |
| Plain distillation (teacher copied, base not subtracted) | 75.3 | +2.7 [-0.3, 5.7] |
| SFT | 76.4 | +1.6 [-1.6, 4.8] |
| Port | 78.0 | |

Both controls pass the rule. Against plain distillation the port is ahead but the interval touches zero. One seed; the port, SFT and
DPO settings were chosen on these same problems.

## The held-out problems were in the teacher's RL training data (2026-12-23)

`scripts/seen_split.py`: 220 of the 300 held-out problems are in `simplelr_qwen_level3to5`, SimpleRL-Zoo's published RL data (levels 3 to 5).
MATH-500 is almost clean (1 of 500). The data holds 8,523 problems, more than MATH's whole original training split, so other MATH
problems are not safe either: fresh test problems must come from another source.

| Best temperature, boxed grading | Seen by the teacher (220) | Not seen (80) |
|---|---|---|
| Plain student | 58.1 | 86.9 |
| RL teacher | 82.5 | 98.4 |
| RAST | 83.8 | 96.9 |
| Port | 72.7 | 92.5 |
| SFT | 70.8 | 91.9 |

The unseen ones are easier (levels below 3), so this split cannot separate memory from difficulty. The port's share of RAST's gain is
the same in both parts (57% and 56%). The port, SFT and DPO never used teacher outputs on these problems; the teacher and RAST did, so
their scores may be flattered and the 57% may be too low.

## One small file for every family, output only: stopped (2026-12-23)

`scripts/universal_probe.py`, rule in `PREREGISTERED_UNIVERSAL_PROBE.md`, logs in `results/universal_probe/`. A 1.47 M parameter network sees only
what every model has (the text and the host's 32 likeliest next tokens as byte strings) and learns the Qwen2.5-7B RL shift on Qwen3-1.7B's
answers. Score: share of the KL to host + shift closed on 126 unseen problems, three seeds (RTX 3090, 37 minutes, $0.18).

| Version | KL closed, mean | Seeds |
|---|---|---|
| `full` | **13.4** | 13.5, 13.7, 13.0 (widest 95% interval 11.4 to 15.3) |
| `big`: eleven times the parameters | 12.1 | 11.3, 12.6, 12.5 |
| `nohost`: text and bare candidates | 11.3 | 11.4, 11.2, 11.3 |
| `half`: half of the problems, same updates | 10.9 | 11.2, 10.6, 10.8 |
| `nocontext`: no text | 8.0 | 7.9, 7.9, 8.0 |
| `bias`: one number per string | 7.2 | 7.2, 7.3, 7.3 |
| `temperature` | 1.1 | 1.1 |
| Count tables (research agent, same problems) | 11.5 | [9.8, 13.0] |
| Per-model rank-1 adapter, on other unseen problems | 37 | comparable to about 2 points |

- Under the 15% line, so this route stops. `full` beats `nohost` by 2.1 points, under the 3-point line: it hardly borrows what the host knows.
- Size is not the limit (`big` is no better). Data is one: doubling the problems added 2.5 points. At that pace 20% would need about six times
  more answers, an extrapolation from two points; 37% stays far out of reach.
- The learned nudge makes the other teacher's (Llama-3.1-8B) target worse (-18 to -22%), so it is not a general RL rule. Prompts differed.
- One teacher, one host, about 800 training answers. This stops the output-only module, not a file that installs itself inside each model.
