# One file with easy and hard problems (rule, written 2026-12-29, 01:10, before any of its answers)

**Why.** The file we have holds answers to MATH problems of levels 2 to 5 only. On such problems it is about as good as a model's own normal RL. On GSM8K, the easy kind those RL runs were trained on, it is far behind in Llama (automatic marks: plain 45.9, file S 65.0, own RL 81.0). `PREREGISTERED_FAMILIES.md` named the cure to test before any GSM8K score: a file with answers to both kinds.

**The file (M).** 2,048 questions with one answer each, all by the same RL model as before (Qwen-2.5-7B-SimpleRL-Zoo), asked in the same way (its own prompt, temperature 1.0, top-p 0.95, float16, at most 2,048 tokens). Only right answers that end by themselves and have a box.
- 1,024 from GSM8K's *training* problems (random order, seed 42), none of whose text is in GSM8K's test.
- 1,024 from MATH's training problems: first the right ones of the file S, then further problems of the same list (numbers 1024 and up; the judged ones are 4224 to 5247).

Two things change against S: the easy problems, and no wrong answers. If it works, which of the two did it is not known from this test.

**Training** as for S: rank 1, three passes, same learning rate, seed 42, nothing tuned. Only the file is longer.

**Test.** Llama first, then Mistral; greedy, 2,048 tokens, bf16, against the finished arms A, S and R: all 1,319 GSM8K test problems (marking `number_right`, R and M on 150 random problems by hand, as in `PREREGISTERED_FAMILIES.md`) and the 1,004 MATH problems (both markings). Paired 97.5% intervals over problems.
**Rule, per family.**
1. *Easy maths:* lower end of M - R on GSM8K above -3 after the marks by hand.
2. *Hard maths is kept:* lower end of M - S on MATH above -3 under both markings, **and** M against R there passes statement 3 of `PREREGISTERED_FAMILIES.md` as S had to: kinder M - R above -3 after the correction found by hand for S and R (Llama -1.3, Mistral -1.5), its interval reaching zero or more.
3. *The easy half helps at all:* M - S on GSM8K at least 5, interval above zero.

- 1 and 2 in a family: "about as good as its own normal RL on both kinds of problems" may be said for it (one seed, one source).
- 1 and 2 in both: the same file from Qwen before its RL comes next (is it the RL?), then two more seeds.
- 1 fails but 3 holds: the gap is given as it is. One more file (more easy problems, sized on GSM8K *training* problems kept apart) may be tried once.
- 3 fails: the file route does not reach normal RL on easy maths, and that is said plainly.

**My guesses:** Llama GSM8K M 76 (R 81), MATH M 27; Mistral GSM8K M 66. Chance of 1 in Llama 25%, of 2 75%, of 3 85%.

## Changes after an audit (2026-12-29, 01:27, still before any answer of this file)
Neon (high) audited the code and this rule. No judged problem and no copy with the same numbers is in the question list or in S (672 pairs share eight words in a row; the closest ones ask something else; one MATH pair of 4,328 is a rewording with other text and the same result). S's own recipe, stop rules and prompt are met. Changed:
- **Rule 2** also asks for M against R on MATH (above). M - S alone would let M drift down from R in two steps.
- **Yardstick for rule 1:** R - A and M - A on GSM8K at least 5, both with intervals above zero.
- **Marks by hand, fixed:** `scripts/gsm_hand.py`, blind, 150 problems with seed 0 for M and R and every cut-off answer of M, R and A that contains the right number. Corrected difference = automatic difference on all 1,319 (cut-off answers as marked by hand) + the mean of (hand minus automatic) on the 150; interval: 10,000 redraws of both. This is what was used for S - R in Llama.
- **The makers' settings:** if 1 and 2 hold in a family with greedy answers, M is also read with the makers' settings (temperature 1.0, top-p 0.95) on both sets there, and "about as good as its own normal RL on both kinds" is said only if 1 and 2 hold there too.
- **The one further file** is fixed now: 3,072 easy (GSM8K training problems in the same random order) and the same 1,024 hard. No choice of size, no look at other sizes.
- A third thing that changes against S is said openly: twice as many answers at the same settings means twice as many training steps.
- Kept as it was for S: the cut 32 tokens after the first box (it touches about 1% of the answers). Answers that start with a line break or hold a control word like `</s>` are left out, since they cannot be cut into tokens cleanly in every family.
- Only right answers means fewer of the hardest: of S's level-5 answers 65% stay, of level 2 98%.
- 350 instead of 900 further MATH questions are asked, since only 175 more right answers are needed. The file is the same.

## Results: Llama, GSM8K, greedy (2026-12-29, 04:12)
The file holds 2,048 answers (0.81 MB): the RL model got 1,424 of the 1,500 easy questions right and 288 of the 350 further hard ones; 849 hard ones come from S.
| Arm | `number_right` | Cut-off answers marked by hand | Cut off |
|---|---|---|---|
| R its own normal RL | 81.0 | 81.1 | 0.2% |
| **M** easy and hard, right answers only | **73.5** | 73.5 | 0.5% |
| S hard only | 65.0 | 65.0 | 2.5% |
| A plain | 45.9 | 48.0 | 20.8% |

Marked by hand, blind (Neon high, 414 answers): R 86.0%, M 72.7% on the 150 random problems. 262 answers of R and A were in both blind rounds; 261 got the same mark twice.
- **M - R, corrected: -7.7 [-10.4, -5.1]. 1 fails in Llama.**
- M - S +8.5 [5.5, 11.5]. **3 holds in Llama:** the easy half helps.
- M gives 77% of what normal RL gives on easy maths, S gave 52%.

## Results: Llama, the 1,004 MATH problems, greedy (2026-12-29, 04:41)
| Arm | Original | Kinder | Cut off |
|---|---|---|---|
| **M** easy and hard, right answers only | 24.8 | 24.6 | 17.0% |
| S hard only | 27.5 | 27.2 | 18.6% |
| R its own normal RL | 16.9 | 25.5 | 15.8% |
| A plain | 9.2 | 14.1 | 46.6% |

- M - S = -2.7 [-6.0, 0.6] and -2.6 [-5.9, 0.7]. The lower ends are below -3: **2 fails in Llama.** The loss itself is not certain, but the test cannot rule out one of up to 6 points.
- M - R (kinder) = -0.9 [-4.3, 2.4], corrected about -2.2: this half of rule 2 is met.
- So in Llama: 1 fails, 2 fails, 3 holds. The mixed file gives 77% of normal RL's gain on easy maths and is about level with it on hard maths, and it is probably a little weaker than S there.

**The one further file is not made (decided 2026-12-29, 04:42, before any answer of Mistral with M).** The rule allows it, it does not ask for it. Three times as many easy answers would have to lift GSM8K by about 7 points to pass 1, after the first 1,024 brought 8.5, and M is already weaker than S on the hard half. I put the chance of passing at under 5%. The units left (about 21) are needed for the second reading (makers' settings) and for arm B, which were promised before and on which the claims already made depend.

## Results: Mistral, GSM8K, greedy (2026-12-29, 05:52)
| Arm | `number_right` | Cut-off answers marked by hand | Cut off |
|---|---|---|---|
| R its own normal RL | 72.9 | 75.8 | 16.3% |
| **M** easy and hard, right answers only | **67.9** | 67.9 | 1.1% |
| S hard only | 55.6 | 55.6 | 1.7% |
| A plain | 22.1 | 25.7 | 44.5% |

Marked by hand, blind (Neon high, 655 answers): R 79.3%, M 66.7% on the 150 random problems. 503 answers of R and A were in both blind rounds; 501 got the same mark twice.
- **M - R, corrected: -8.0 [-11.0, -5.0]. 1 fails in Mistral too.**
- M - S +12.3 [9.0, 15.6]. **3 holds in Mistral.**
- M gives 84% of what normal RL gives on easy maths, S gave 60%.

## Results: Mistral, the 1,004 MATH problems, greedy (2026-12-29, 06:15)
| Arm | Original | Kinder | Cut off |
|---|---|---|---|
| **M** easy and hard, right answers only | 18.5 | 18.1 | 15.6% |
| S hard only | 17.9 | 17.4 | 16.0% |
| R its own normal RL | 12.3 | 11.2 (by hand 13.4) | 69.9% |
| A plain | 5.9 | 6.1 | 66.3% |

- M - S = +0.6 [-2.5, 3.7] and +0.7 [-2.4, 3.8]; M - R (kinder) = +7.0 [4.1, 9.9], corrected about +5.5. **2 holds in Mistral.**

## Verdict (2026-12-29, 06:15)
| | Llama | Mistral |
|---|---|---|
| 1. About as good as its own normal RL on easy maths | **no**, -7.7 [-10.4, -5.1] | **no**, -8.0 [-11.0, -5.0] |
| 2. Hard maths is kept | **no**: against S -2.7 [-6.0, 0.6]; against R met | **yes** |
| 3. The easy half helps | yes, +8.5 | yes, +12.3 |

"About as good as its own normal RL on both kinds of problems" may not be said for any family. What may be said: one file of 2,048 right answers (0.8 MB) gives two families 77% and 84% of what their own normal RL gives on easy maths, and on hard maths it is level with normal RL in Llama and ahead of it in Mistral, whose RL version often repeats itself without an end. One seed, one source, greedy answers.

## The ready adapters, loaded the way a stranger would (2026-12-29, 09:06)
`scripts/share_adapter.py` turns a finished adapter into a 5.3 MB folder. `scripts/share_check.py` loads it on the full model (files: `results/shared_check/`).
| | Cost of our stored answers per token: plain / folder with PEFT / our file | GSM8K, all 1,319: folder with vLLM's own LoRA / our engine | Difference |
|---|---|---|---|
| Llama | 0.551 / 0.0596 / 0.0598 | 73.46 / 73.46 | 0.0 [-1.3, 1.3] |
| Mistral | 0.496 / 0.0700 / 0.0699 | 67.70 / 67.85 | -0.2 [-1.6, 1.3] |

Both folders give the same model as our own file, in both tools.
