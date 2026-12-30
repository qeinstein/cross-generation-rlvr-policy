# WITHDRAWN before any answer existed (2026-12-27, 16:05), replaced by `PREREGISTERED_ROUNDS.md`

The vote test ended first. Its way of training (all 832 problems at once, three times over) made the model worse, and this test used the same way. It would have measured that flaw, not the key. Nothing of K or K2 was trained.

# Store the workout, not the muscle (written 2026-12-27, 13:10, before any answer of K or K2 exists; the judged scores of A and C were known)

**Why.** Every file so far stored the change RL made in one model. That change is personal (`research/gadget_dec26/2_CHECK.md`), and in the best case at home it wins 6.4 points (arm C of `PREREGISTERED_VOTES.md`, 66.8 against 60.4).
An RL run gets only two things from outside the model: its problems and its answer key. 1,983 maths problems with answers pack into 125 KB. So the file could hold exercises with a key, and each new model works through them itself.
Nothing personal is carried, so the family should not matter. This test asks, at home first, whether that is worth more than practising without a key, and whether a second round climbs further.

**What it cannot show.** Nothing about a new family. Nothing about "as good as normal RL": no normal RL run on this host has been judged on these problems. And sharing problems with answers is not new; a pass only says that this is worth building on.

**Where.** The same Colab L4, right after the vote test, same code, same engine, float16, seed 42, the same 832 fit problems and the same 8 answers per problem that arm B used.

| Arm | How it is made |
|---|---|
| A, B, C | from the vote test: plain; trained on its own votes; the shift adapter |
| **K** | arm B with one change: the answer key marks the answers. Good = up to 2 finished right answers, bad = up to 2 wrong ones. A problem with no finished right answer is left out |
| **K2** | a second round: K writes 8 new answers per fit problem, the key marks them, and a second rank-1 adapter learns beside K, which stays fixed (as in arm D) |

SFT and DPO with the settings of the vote test. Of the two ways each arm takes the one with more right answers on the 128 practice problems; a tie goes to SFT. K2 starts from the way K takes. Both ways are reported.
Judged once on the same 1,021 problems, one greedy answer, paired 95% intervals.

## Decision
1. **The key adds what votes lack:** K at least 3 points above both ways of B, each interval above zero. (The interval is about 2.7 points wide to each side.)
2. **A second round climbs:** K2 at least 2 points above K, interval above zero.
- Both: the next step is the full loop in a new family against normal RL on that same model, with time and units counted.
- Only 1: the key is worth carrying, but this cheap way of practising stops early.
- Neither: a file of exercises gives no more than self-practice in this cheap form. Only real, long RL would then use it, and a file that saves no work is not worth a paper.

K2 has had more training than B, so K2 - B is reported but decides nothing.

**My guess before the run:** B 65, K 67, K2 69. Chance of 1: 30%. Chance of 2: 35%.
Limits known in advance: one seed, one host, one easy kind of practice; the judged problems have been used by the vote test, and nothing here is chosen on them.

## Changes after the code audit (2026-12-27, still before any answer of K or K2)
An auditor (Opus 5.6) found no label leak, no wrong engine and no bug that gives a false "yes", but a rule that could say "yes" when nothing worked. These replace the lines above where they differ.
- **Decision 1** also needs K at least 3 points above the plain model A, interval above zero. A key that only does less harm than votes does not count.
- **Decision 2:** K2 at least 2 points above **both** ways of K, each interval above zero, and K2 above A with its interval above zero. Otherwise practice could pick K's worse way by luck.
- **Only 2 passes:** more practice with the key on top helps, but the key itself is not shown to beat votes. Then the next step is a second round with votes, not a file.
- **"Neither" means "too little, or not shown".** With this many problems a true gain of 2 points passes decision 1 about a quarter of the time and one of 3 about half. The intervals are reported either way.
- **Decision 2 does not single out the cause.** K2 has fresh answers, more training and a second rank.
- **K also trains on more and harder problems than B:** one right answer is enough, B needs at least 4 alike. That is part of what a key gives. The numbers of problems, answers and pairs are reported beside the scores.
- K2's greedy answers with K alone are copied from K's own judging (same adapter, same problems), not written twice.
