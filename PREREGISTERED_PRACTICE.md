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

## Changes after the code audit (2026-12-29, 22:45; the only job so far stopped before its first step, no answer exists)
An auditor (Opus 5.6) found no leak and no gradient fault, but an engine that could not start and a rule that could pass by accident. These replace the lines above where they differ.
- **Marking on MATH.** The practice is marked with the `original` marking, the normal RL was not, so that marking may favour K (in Llama it cost R up to 9 points). So statement 1 needs **both** markings (`original` and `kinder`) on MATH,
  and statement 2 is read with the kinder one (GSM8K: `number_right`), **corrected by blind marks by hand** of 150 random problems (seed 0) for K and R on each test set, plus every cut-off answer of the two that holds the right result. The corrected K - R must be above -3 and its interval must reach zero.
- **A yardstick.** R - A must be at least +5 with its interval above zero on both test sets and with every marking. Otherwise statement 2 is "no yardstick", whatever K does.
- Statement 2 is only read where statement 1 holds.
- The mark of one try stops after 3 seconds (a result such as 9^(9^9) can block the algebra for ever); such a try counts as wrong.
- The tries are drawn without a seed of their own (that can halve the speed), so a second run gives other tries.
- Known, not changed: our MATH test problems come from MATH's training set, so the normal RL may have practised on some of them. That favours R. The condition for the longer run ("at least 2 points above") is met by luck about one time in ten; it only allows a run, it decides nothing.

## Result (2026-12-30, 05:50; one run, Kaggle, two T4s, 6.8 hours, no faults)
Taken: learning rate 3e-4 (73.5% right tries in steps 91 to 100 on the exercises, against 72.3% for 1e-3). Files: `results/practice/run1/`.

| Right answers | GSM8K greedy | GSM8K makers' | MATH greedy | MATH makers' |
|---|---|---|---|---|
| A plain | 56.4 | 35.4 | 30.6 | 16.5 |
| **K practice, step 100** | **76.8** | **74.6** | **58.9** | **57.9** |
| R its own normal RL | 77.3 | 76.4 | 61.7 | 60.0 |
| K - A | +20.4 [17.2, 23.7] | +39.2 [35.7, 42.6] | +28.3 [24.6, 31.9] | +41.3 [37.6, 45.1] |
| K - A, kinder marking | | | +28.5 [24.9, 32.1] | +40.1 [36.5, 43.9] |
| K - R, corrected by hand (MATH: kinder) | -0.5 [-3.0, 2.2] | -1.2 [-4.2, 1.9] | -1.8 [-5.1, 1.5] | -2.1 [-5.2, 1.1] |
| cut off, A / K / R | 4.9 / 0.3 / 0.7 | 2.4 / 0.2 / 0.3 | 19.6 / 3.3 / 6.5 | 7.2 / 0.7 / 3.9 |

Deciding nothing: step 25 gives 71.0 / 67.2 / 44.2 / 38.5, step 50 gives 75.8 / 75.2 / 54.1 / 50.3, the other learning rate 75.2 / 75.4 / 56.0 / 54.1.

- **Yardstick:** yes, R - A is +21 to +43 everywhere.
- **1. Practice works: yes,** both test sets, both markings, both settings.
- **2. As good as normal RL: yes by the rule,** greedy and with the makers' settings.
- **Marks by hand** (blind, six markers, 1,335 answers: `scripts/practice_hand.py`; *all* 164 or so cut-off answers were read, not only those that hold the right result): 90 answers were marked by two markers, 90 alike. Hand and automatic marking differ in 2 answers. No cut-off answer of K or R had given the right result before.
- So the next step is the one written above: the same file, unchanged, in Llama-3.1-8B and Mistral-7B against their own normal RL.

What this does **not** say:
- All four differences to R are a little below zero, and the intervals reach down to -5. "Level by our line" is right; "equal" is not shown.
- One host, one seed. Nothing yet about another family.
- The exercises are a random draw. The result says that a short practice with one number per direction is enough, not that this file is special. RL with few trained numbers and with few problems is published (see above).
- No exercise is a test problem. Four MATH test problems share half of their 8-word runs with an exercise; without them the numbers move by 0.2 at most.
- The practice took 4.3 hours on one T4 (51,200 tries, 15 million written tokens); the two learning rates ran side by side.

# Run 2: the same file in two more families, small models (written 2026-12-30, 06:30, before any answer of them exists)

**Why.** The step the rule names (Llama-3.1-8B and Mistral-7B against their own normal RL) needs a card with 40 GB or more, which is not free before January. Until then the free Kaggle cards can ask the first half of the question: does the file work at all in a model that has nothing to do with Qwen?

**Hosts.** `HuggingFaceTB/SmolLM2-1.7B` (Hugging Face) and `tiiuae/Falcon3-1B-Base` (TII): other makers, other training text, other words. Picked before anything was measured, because they are open without a sign-in, fit on one T4 and run in our engine. Neither has a public normal RL version, so nothing can be said about "as good as normal RL" there.
**Everything else is unchanged:** the same `results/practice/pack.json.gz`, 100 steps, 64 exercises, 8 tries, rank 1, and the learning rate 3e-4 that was taken for Qwen. Nothing is chosen for these hosts. Same exams, same markings, float16.

**Decision, for each family alone:** statement 1 as above: K - A at least +5 with its 97.5% interval above zero on GSM8K (`number_right`) and on our MATH problems (both markings), greedy, and the makers' settings agree.
- **Both families:** "the file works unchanged in three families" may be said, for small models. Llama-3.1-8B and Mistral-7B come next in any case.
- **One:** only that one is named, and the other is reported as a failure of the file.
- **None:** the pass above is a fact about Qwen. Then the 8B runs start with Llama alone, and stop if it fails too.

**My guess:** SmolLM2 30 to 48 and 10 to 20 (GSM8K / MATH), Falcon3 30 to 50 and 8 to 18. Chance that both pass: 55%.

## A second question from the same runs: do the same exercises teach different models?
A random draw of exercises is no discovery. The file would only be special if a first model's RL could pick exercises that shorten the practice of the next one. That needs exercises to be *useful in common*. Each exercise is met about three times (8 tries each) in 100 steps, and from now on its right tries are logged (`each`). For SmolLM2 against Falcon3, over the 2,047 exercises:
- **(a) level:** correlation of the right share at the first meeting;
- **(b) mixed:** correlation of "some tries right and some wrong" (only those give a gradient), averaged over meetings 1 to 3;
- **(c) progress:** correlation of the rise from meeting 1 to meeting 3, beyond what the first and third counts together and the step let one expect.
Chance level: the same numbers with the exercises shuffled 1,000 times.
**Line, only on (b), raw:** below 0.15, choosing exercises with one model for another is dead and will not be built. At least 0.30, a chosen file is tested against a random one of the same length in a family that had no part in choosing. In between: said as it is, no build before the 8B runs. (a) and (c) are printed and decide nothing.

**Changed after the audit (2026-12-30, 06:20; the trial had not finished one step, no answer exists).** The auditor simulated the first version of this section: (c) passed its line in 12 of 12 runs *without* any shared progress, because matching on a noisy first share leaves the shared difficulty in. So (c) lost its vote.
Both models also meet the exercises in the same order, easy and hard ones mixed, and that alone makes (a) 0.37. So every value is taken relative to the mean of its kind and its group of 8 steps, and shuffled only inside its kind. Two *identical* models would reach about 0.59 on (b) with 8 tries, so 0.15 and 0.30 are about a quarter and a half of what is possible.
Even a high (b) only says that the same exercises are within reach of both models, not that they teach the rest; that needs the test it allows.
Also new: K - A is printed with every cut-off answer of the plain model counted as right (run 1 survives that: +15.6 / +36.9 on GSM8K, +9.4 / +34.4 on MATH), because without a normal RL version next to it a gain could be mostly "learned to stop". It decides nothing, but it is reported next to the gain.
Speed only: the engine gets 0.60 / 0.55 of the card and writes 64 / 96 answers side by side; both models may use the faster training code that Qwen had; the exams that decide come first. These plain models ramble, so the run may need two jobs (`--after`); the second would start when the free hours come back on January 2.

**What is published about this second question (checked 2026-12-30, 06:50; corrects what I first thought).** 2504.20571 chose 1 to 16 exercises with Qwen2.5-Math-1.5B and used the *same* ones to train Llama-3.2-3B-Instruct: 40.8 to 49.4 on MATH-500 with two exercises, against 43.2 with 1,200 exercises (one run each, tables read through a summary).
So "exercises chosen with one model work in another family" is **not** new. Not found there or in LIMR (2502.11886), SHIFT (2605.28631), LlMBO (2610.18504) or Deletion Tuning (2611.10866): (1) whether chosen exercises beat random ones in the *other* family; that paper has no random control there; (2) whether they make its RL *shorter*: those runs took 1,000 to 2,000 steps of 1,024 tries, ours takes 100 steps of 512; (3) plain base models of other families against their own normal RL.
Only (2) with the control of (1) would be a finding about the file.

## Run 2 stopped (2026-12-30, 08:35)
The owner stopped it after about 1 h 50 min, at about step 10 of 100, to go back to an adapter that is itself moved between families (`research/PROMPT_transferable_adapter.md`). No exam had started, so no score of SmolLM2 or Falcon3 exists and **nothing was decided** about the file in other families or about shared exercises. Not a failure, not a pass.
Speed for a later run: about 10 minutes a step in both models on one T4 (Qwen2.5-1.5B: 2.6 minutes).
