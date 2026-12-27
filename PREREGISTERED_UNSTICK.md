# Does a tiny hint get a stuck model unstuck? (written 2026-12-27, before any answer of this test exists)

**Why.** Three reports (`research/gadget_dec27/`) end at the same file: problems, answers and a tiny hint per problem, taken once from an RL run. A new model tries, uses the hint where it failed, and trains on its own repaired answers.
Everything there rests on one step nobody has measured here: a hint must make a model succeed on a problem it does not solve by itself. And it must do that better than a hint the model writes for itself from the answer key, because that one needs no RL run and nothing in the file but problems and answers (NuRL, 2509.25666, does this).

**Problems.** The 832 fit problems of `PREREGISTERED_VOTES.md` on which the plain host (Qwen3-1.7B-Base) got **0 of 8** (145 problems, already known; 144 of them have a printed answer). Of these, the ones Qwen2.5-7B SimpleRL-Zoo solves at least once in 16 tries (temperature 0.7, top-p 0.95): only there can its RL run have left a hint. No practice or judged problem is used. No training.

**What the host sees**, 8 new tries each (temperature 0.7, top-p 0.95, at most 2,048 tokens, a new seed, the same for all):

| Arm | Added to the problem |
|---|---|
| none | nothing |
| **numbers** | up to 4 in-between results of the 7B's shortest right answer, in order (what stands after an equals sign; if that gives fewer than two, every number) |
| **clue** | one sentence written by the 7B after reading its own right answer |
| own clue | one sentence the host writes after reading only the problem and the final answer |
| other numbers | the "numbers" of another problem (control) |
| solution | the 7B's whole right answer (ceiling, not a candidate) |

No hint may hold the final answer: in-between results equal to it are dropped, and a clue in which it appears is written again, up to 8 tries, then left out. A problem without a usable hint of one kind counts for that arm with its answers under "none", so a missing hint is a failure of the hint and not of the count.

**Score.** Share of problems with at least one right answer in 8. Beside it: share of right answers. Paired 95% intervals by drawing problems.

## Decision
1. **A carried hint works:** "numbers" or "clue" at least 15 points above "none" and at least 10 above "other numbers", both intervals above zero. Two candidates, so 97.5% intervals.
2. **Carrying it is worth it:** the same candidate at least 10 points above "own clue", 97.5% interval above zero.
- 1 fails: all three ideas stop. Tiny hints do not open the problems that matter.
- 1 passes, 2 fails: the file needs problems and answers only. Then nothing of the RL run is worth carrying as a hint.
- Both: the next test is the whole install in a new family, against training on the 7B's answers and against normal RL.

**My guess before the run:** none 20, numbers 32, clue 38, own clue 30, other numbers 18, solution 85. Chance of 1: 50%. Chance of both: 20%.
Limits known in advance: one host, and the 7B is a Qwen model as well. The clue is asked for after the RL run, not learned by it. Unsticking is not learning: a pass says nothing yet about new problems.

## Changes after the code audit (2026-12-27, about 14:00; still before any answer of this test)
An auditor (Opus 5.6) touched nothing but found a rival that was too weak, clues that could hold the answer, and claims that were too strong. These replace the lines above where they differ.
- **Own clue, as in NuRL:** the host is shown the final answer, explains it in 8 tries, and takes its clue from its own finished right explanation, just as the 7B does from its solution. Only without such an explanation does it see the bare answer.
- **The answer filter** now also knows units, degrees, thousands commas, other ways to write a root, and any number equal to the answer (9/4 and 2.25). Cut-off clues are not used. I read all clues by eye before the verdict; a clue that still gives the answer away is removed and named.
- **Numbers and clue come from the right answer of middle length,** not the shortest, which is often a lucky guess. Step labels ("Step 5:") no longer count as results, nor does a decimal less than 1 away from a whole-number answer.
- **New control "other clue":** the clue of another problem. "Clue" is measured against that, "numbers" against "other numbers".
- **16 tries instead of 8,** scored as the chance that 8 of them hold a right one. Same score, less luck.
- **Decision 1 failing is a stop only if** the upper end of the interval of "candidate - none" is below 15 points. Otherwise it is "not shown": with about 80 problems a true gain of 15 passes less than half the time.
- **A pass of 2 does not credit RL.** The 7B is also bigger, and it was picked on problems it solves. The plain Qwen2.5-7B as hint writer would have to be tested next.
- **"Solution" is a copying check,** not a ceiling for hints.
- **Reported beside the decision:** only problems the 7B solves at least 4 times in 16; numbers without problems whose answer is one step from two shown numbers; clue against own clue where both exist.

## Hints read by eye (2026-12-27, 18:03; the host was still answering, no result had been seen)
Of the 144 stuck problems the 7B solves 85 (60 of them at least 4 times in 16). 84 have a clue, 79 have numbers. I read all of them. Three give the answer away and count as missing:
- **clue of 443:** "Show that f > 1 and f < 2"; the answer is the interval (1, 2).
- **numbers of 268:** -5/2 and 5/2, the two entries of the answer.
- **numbers of 724:** 106 cents; the answer is $1.06.

Kept, because one step is still missing: numbers one subtraction, halving or turning-over from the answer (355: 256 for 255; 368: 3027 for 3028; 923: 4032 for 2016; 1018: 4/25 for 25/4). The verdict already reports "numbers" without problems whose answer is one step from two shown numbers.
Seen while reading: many clues are general advice ("consider different cases"), and some are wrong (245, 566, 774, 909). The host's own clues will be read the same way, before the scores are opened.

The host's own clues were read at 18:21, before the scores were opened. None gives the answer away; none was removed.

## Result (2026-12-27, 18:25): decision 1 fails
85 problems on which the plain host got 0 of 8 before; 16 new tries each; `results/unstick/verdict.json`.

| Shown to the host | Solved at least once in 8 | Right answers |
|---|---|---|
| nothing | 31.6 | 5.7 |
| **numbers** (from the 7B) | 31.8 | 5.9 |
| **clue** (from the 7B) | 39.3 | 10.4 |
| its own clue | 27.4 | 6.5 |
| another problem's numbers | 26.5 | 5.1 |
| another problem's clue | 18.9 | 3.3 |
| the whole solution (copying check) | 100.0 | 83.8 |

- **Numbers: stop.** 0.3 points above nothing [-8.7, 9.2] (97.5%); 15 were needed.
- **Clue: not shown.** 7.7 above nothing [-1.5, 16.8]; 15 were needed. It is clearly better than another problem's clue (20.3 [11.5, 29.5]) and better than the host's own clue (11.9 [2.3, 21.3]), and the share of right answers nearly doubles (4.8 [1.9, 7.9]). But most of the lead over the controls comes from the controls doing harm, and 9 in 10 answers stay wrong.
- **Decision 2** needs decision 1, so it is not passed either.
- Leaving out the three hints that gave the answer away changes nothing (clue 39.8 with them).

What it means: a carried one-sentence clue does something real but small, in one host of the same family, while it is shown. It does not open the problems a model is stuck on, which the three plans in `research/gadget_dec27/` need. As a file of tiny hints, this does not carry RL.
My guess was numbers 32, clue 38, own clue 30, nothing 20. The hints came out as guessed; the plain model did better on new tries than I thought.
