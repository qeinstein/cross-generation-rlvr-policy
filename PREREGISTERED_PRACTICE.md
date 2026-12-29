# Send the workout: can a short practice run replace normal RL? (written 2026-12-29, 22:00, before any answer of this test exists)

**Why.** The owner does not want a file of worked answers: that is ordinary supervised learning. What is left to send?
- The change RL makes is personal: 6% alike between Qwen and Llama once "be more sure" is taken out (`research/gadget_dec26/2_CHECK.md`).
- The mistakes RL pushes down are just as personal: 0.042 alike, against 0.043 for the words it pushes up (tonight, `results/gadget_design/shared_mistakes/`).
- So nothing recorded from the finished model travels. What can travel is the cause of the change: **exercises and a way to mark them**. Every model then does its own RL.

The file holds questions, the final result of each one (used only for marking, the model never sees it) and the settings of the practice. It holds no worked answer, no weights and nothing about any model.

**What is known already.** RL with very few trained numbers comes close to full RL (2505.18706: Llama-3.1-8B, GSM8K 1.1 to 70.4, full RL 76.5; 2602.04118), and RL on very few problems works (2504.20571). Both used long runs on big machines.
**What this test asks:** is a *short* run enough? If it is not, the idea ends here, because "run normal RL yourself" is no gadget.
**What it cannot show:** nothing about other families yet, and nothing about which exercises to pick. The exercises here are a random draw, so a pass is not yet a discovery about the file.

## Setting
- **Host:** Qwen2.5-1.5B (base). It has its own public normal RL by the same makers as our Llama and Mistral rivals (`hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo`; published GSM8K 55.7 to 74.4, MATH-500 29.6 to 59.0). It fits on one free Kaggle T4.
- **File:** 1,024 exercises from GSM8K's training set and 1,024 from MATH's training set, drawn earlier for `PREREGISTERED_MIX.md` (none is a test problem).
- **Practice:** 100 steps. Each step: 64 exercises (32 easy, 32 hard), 8 own tries each at temperature 1, at most 1,024 tokens; a try is worth 1 if its result is right and it ended by itself, else 0;
  each try is compared with the average of the other seven; one plain policy-gradient step (Adam) on a rank-1 adapter (1.15 million numbers, 2.3 MB in half precision). No answer of any other model is used anywhere.
- **Two learning rates, 3e-4 and 1e-3,** one per card, both run to the end. Taken is the one with more right tries in steps 91 to 100 on the exercises; a tie goes to the smaller. Test problems choose nothing.
- **Size of the run:** 51,200 tries. The normal RL used 8,192 tries a step for about 100 steps, so this is about a sixteenth.

## Judged
1,319 GSM8K test problems (`number_right`) and our 1,004 MATH problems (`original` marking), one answer each, at most 2,048 tokens, first greedy, then with the makers' settings (temperature 1.0, top-p 0.95). Paired 97.5% intervals by drawing problems.
All arms on the same kind of card in float16, never compared with bf16 scores.

| Arm | |
|---|---|
| A | plain Qwen2.5-1.5B |
| R | its own normal RL |
| K | practice, step 100, taken learning rate |

Also printed, deciding nothing: K at steps 25 and 50, the other learning rate, share cut off, minutes.

## Decision (greedy; the makers' settings must agree)
1. **Practice works:** K - A at least +5 with its interval above zero on both test sets.
2. **As good as normal RL:** K - R above -3 with an interval that reaches zero, on both test sets. This is the same line as statement 3 in `PREREGISTERED_FAMILIES.md`.
- **Both:** next is the same file, unchanged, in Llama-3.1-8B and Mistral-7B against their own normal RL.
- **Only 1:** one longer run (300 steps, same settings) is allowed if the share of right tries in steps 91 to 100 is at least 2 points above steps 71 to 80. Otherwise it stops there: practice helps, but the file does not replace normal RL.
- **Neither:** the idea is dead, and I say so.

If a test set fails on cut-off answers of R alone (as Mistral's did), those answers are marked by hand before anything is said.

**My guess before the run:** A 55 / 25, K 68 / 45, R 73 / 50 (GSM8K / our MATH problems). Chance of 1: 80%. Chance of 2: 40%.
Known limits: one seed, one host of the same family as the earlier teacher (nothing of that teacher is used here).
