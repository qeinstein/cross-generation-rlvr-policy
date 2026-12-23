# Compiler audit, 2026-12-23

Done by Gemini 4 Neon (xhigh), read-only. "Checked" means Claude recomputed it from the code or saved files afterwards.

## Problems in our training (`fit_rank_adapter_kl`)

1. **Fixed batches (checked).** Answers are sorted by length once and the same 16 always train together. One step sees 738 tokens, another 32,768 (seed 42; seeds 123 and 456: ratios 28 and 17), and all steps count the same. SFT and DPO reshuffle every epoch.
2. **Cut-off answers (checked).** 21 to 28 of the 256 base answers hit the 2,048-token limit and make up 24 to 31% of all training tokens. Our adapter is also cut off more often: 1.8% against 0.4% for DPO at T=0.7.
3. **Learning rate capped at 1e-3 (checked).** `compute_auto_lr(..., max_lr=lr)` cannot go above it. SFT and DPO had their rates tuned; ours never was.
4. **The adapter's input side barely moves (checked).** After training, `lora_A` still has cosine 0.93 with that of a DPO adapter started from the same random numbers. KL falls only 60%.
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

## Status, 2026-12-23

Changes 1 and 2 are written and tested on tiny models only; no GPU run yet. The old behaviour is still the default and gives identical adapters. On the saved answers, cleaning removes 2 to 5 very short answers and 11 to 13 looping ends per seed, 8 to 10% of the tokens. DPO gets a second round too, and SFT and DPO get new runs with fewer epochs. Changes 3 to 5 are not started.
