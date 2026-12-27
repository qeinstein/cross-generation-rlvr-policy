# Practice in small rounds, with or without the answer key (written 2026-12-27, 16:11, before any answer of round 2 or any judged answer here exists)

**Why.** A file that must work in any model family cannot hold one model's own change (`research/gadget_dec26/2_CHECK.md`). It can hold what an RL run is given from outside: problems and their answers (1,983 of them pack into 125 KB). Each new model then does the exercises itself.
That is only worth sharing if (a) short practice climbs instead of doing harm, and (b) the answers in the file give more than the model's own votes, which are free. This test asks both, at home first.
It replaces `PREREGISTERED_WORKOUT.md`, which was withdrawn before any answer: it trained on all 832 problems at once, and the vote test showed that this harms the model whatever marks the answers.

**What it cannot show.** Nothing about a new family. Nothing about "as good as normal RL": no normal RL run on this model has been judged on these problems. Problems with answers are not a new idea; a pass is a floor to build on, not a paper.

**Where.** Colab L4, after the hint test. Qwen3-1.7B-Base, float16, seed 42, `scripts/rounds.py`.

**A round.** The current model writes 8 answers (temperature 0.7, top-p 0.95, at most 2,048 tokens) to each of 128 new problems. The answers are marked. DPO goes on with the same rank-1 adapter (learning rate 3e-4, beta 0.1, 3 epochs, batches of 16; up to 2 good and 2 bad answers per problem); the model before the round is its reference. Six rounds, problems 192-959 in order, each used once.

| Arm | Marked by |
|---|---|
| **K** | the answer key: good = finished and right, bad = wrong |
| **V** | its own votes: good = in the largest group, if that has at least 4 of 8 and is alone at the top; bad = outside it. Sees no answers |
| A | nothing: the plain model |
| C | nothing: the plain model with the shift adapter (4.5 MB, made from the RL model with 1,024 problems) |

Round 1 marks the same answers in both arms: those the plain model wrote for the vote test. DPO in this short form was picked because it was the best kind of self-practice on the vote test's judged problems, so those problems are not used again.

**Judged** once, greedy, on problems 4224-5247, never used before: 1,006 of them, after leaving out 18 that nearly repeat one of problems 0-1023. Arms A, C and rounds 1, 3 and 6 of K and V. Paired 95% intervals (10,000 redraws of the problems). Round 6 is the result; no round is picked.

## Decision
1. **Practice in rounds works:** K6 at least 5 points above A, interval above zero. The same for V6.
2. **It climbs:** K6 at least 3 points above K1, interval above zero.
3. **The key is worth carrying:** K6 at least 5 above A **and** at least 3 above V6, both intervals above zero.
4. **The workout beats the muscle:** K6 above C, interval above zero.

- 1 and 3: next is the same practice in a new family, against normal RL on that same model, with tokens and time counted.
- 1 for both arms but not 3: a model practises about as well without the file. Then a file of problems and answers saves nothing, and only something the model cannot make itself (such as the hints of `PREREGISTERED_UNSTICK.md`) is worth carrying.
- 1 for neither: this cheap practice does not work here, and I stop with it.

"Not shown" is not "no": with about 1,000 problems a true gain of 3 points passes about half the time. All intervals are reported, and so are tokens written, seconds, the share of right answers and pairs per round, and answers that were cut off.

**My guess before the run:** A 60, C 67, V6 66, K6 69. Chance of 1 for K: 70%. Of 2: 45%. Of 3: 35%. Of 4: 35%.

**Limits known in advance.** One seed, one model, one subject. K learns from more and harder problems than V (one right answer is enough); that is part of what a key gives. C may gain a little on these problems, because its RL model was trained on MATH's training set, and they come from there.

## Changes after the code audit (2026-12-27, 16:20, still before any answer of round 2 or any judged answer)
An auditor (Opus 5.6) found no label leak, no wrong adapter chain and no numbering error, but a rule that could say "yes" for the wrong reason. These replace the lines above where they differ.
- **Decision 2** also needs decision 1 for K. Otherwise a round 1 that does harm, followed by a recovery, would count as climbing. **Decision 4** needs decision 1 for K too.
- **Decision 3:** K6 at least 5 above A and at least 3 above **each** of V1, V3 and V6, every interval above zero. If self-practice peaks early and then does harm, the key must beat its best round, not its damaged last one.
- **"No" to decision 3** is said only when some round of V is shown to be less than 3 points behind K6 (upper end of the interval below 3). Then a file of answers saves nothing. Anything else is **undecided**.
- **Cases the list left open:** 1 for K but not for V, with 3 undecided: the key helps here, but how much it adds is open. 1 for V but not for K: answers in the file do not help this kind of practice.
- **Judged problems: 1,004, not 1,006.** The filter missed near doubles among long texts (Python's comparison skips common letters in texts over 200 characters); 20 are left out now. The same gap was in the vote test: see its file.
- **Unequal practice.** In round 1 K gets 162 pairs (223,000 tokens) and V 114 (128,000). Decision 3 compares equal problems, not equal training; V could also practise on more problems for free. This will be said next to any "yes".
- The engine check now allows a difference of 0.01 instead of 0.05 in log-probs, because short practice moves them by only 0.026. Each step is tried twice, and the job waits until the card's memory is free.

## Result (2026-12-27, 20:33): practice in rounds breaks the model
1,004 new problems, one greedy answer each; `results/rounds/verdict.json`.

| | Right | Cut off | Against plain |
|---|---|---|---|
| A, plain | 62.4 | 6.7 | |
| **C, the shift adapter** | **69.5** | 6.8 | +7.2 [4.7, 9.7] |
| K1 / V1, one round | 65.4 / 65.5 | 5.8 / 6.0 | +3.1 [0.6, 5.6] / +3.2 [0.9, 5.6] |
| K3 / V3, three rounds | 63.0 / 66.1 | 8.2 / 6.1 | +0.7 [-2.0, 3.4] / +3.8 [1.3, 6.3] |
| K6 / V6, six rounds | 49.9 / 56.8 | 31.1 / 13.7 | -12.5 [-15.4, -9.5] / -5.6 [-8.5, -2.7] |

- **1, practice in rounds works:** not shown for K and V; both end below the plain model. By the rule I stop with this cheap practice.
- **2, it climbs:** not shown. K6 is 15.5 points below K1.
- **3, the key is worth carrying:** the rule prints "no". I do not lean on it: the training broke, so round 6 says nothing about keys. The only fair comparison is round 1, where both arms mark the same answers: K1 - V1 = -0.1 [-2.2, 2.0], so after one round a key is worth less than about 2 points.
- **4:** not shown. After the fact: the shift adapter beats every round of practice, V3 by 3.4 [1.1, 5.7]. So the RL change does hold about 3 points that this self-practice does not find.

Why it broke (Neon's analysis of the files, main numbers recounted by me): too much training. Up to about 60 steps helped (24 steps 64.5 on the earlier problems, 33 steps 65.4, 60 steps 66.1), 78 slipped (63.0), 126 to 153 fell to 50-57. In K6, 294 of 312 cut-off answers repeat themselves without reaching a box. K falls faster because it trains on more pairs (774 against 606). Steps and rounds rose together, so this is the likely cause, not a proven one.
