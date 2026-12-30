# Does the RL change hold more than the model's own votes? (written 2026-12-27, before any answer of this test exists)

**Why.** Lane C (`research/gadget_dec26/3_CHECK.md`): on 300 development problems one answer of our best adapter made from the real RL shift (75.5%) scores no better than the plain model's most common answer among 12 (77.0%).
So a host may be able to collect the same gain by training itself on its own votes, with no file at all. Nobody has measured that here. Every file made from the RL shift has to beat it.

**The most favourable case for a file.** Qwen3-1.7B-Base, the home host; and not a carried file but the adapter trained directly on the real shift of Qwen2.5-7B over 1,006 of the host's own answers (`p4_n1024_e3_s42.pt`, 4.5 MB, closes about 37%).
Our best carried rule closes 16% there. What the real shift cannot do here, a carried copy of it will not do in another family.

**Where.** Kaggle, two T4s, free; or one Colab L4 or A100 if that comes first (the whole test on one kind of card). Everything in float16, all arms in the same engine; never compared with bf16 scores.

| Arm | How it is made |
|---|---|
| A | plain host |
| C | the shift adapter |
| b | small self-training: 8 answers (temperature 0.7) to each of the first 128 fit problems (192-319), then training on the votes |
| B | full self-training: the same on all 832 fit problems (192-1023) |
| D | C first, then full self-training: the answers are written with C switched on, and training goes on from C's own numbers |
| d | C first, then small self-training |

**Votes, no labels anywhere.** Answers to a problem are grouped by the final boxed answer. The problem counts if the largest group is alone at the top and holds at least 4 of the 8. Good answers: up to 2 of that group that ended by themselves.
Bad answers: up to 2 answers outside that group.
**Training.** Rank 1, the same places as every adapter here, seed 42. Two ways with the settings that were chosen for this host earlier on the teacher's answers: SFT on the good answers (rate 1e-3, 3 epochs) and DPO on good against bad (rate 3e-4, beta 0.1, 3 epochs).
Of the two ways, each arm takes the one with more right answers on practice problems 1024-1151 (128, one greedy answer); a tie goes to SFT. Both are reported.
**Judged** once on problems 1152-2175 (1,023; number 1906 has no printed answer), one greedy answer, at most 2,048 tokens, paired 95% intervals by drawing problems. No size or temperature is chosen. These problems are also used by the home check in `PREREGISTERED_NAMES.md`; neither test chooses anything on them.

## Decision
1. **Does the file add something that votes lack?** The larger of C - B and D - B must be at least **+5 points with its 95% interval above zero**.
   - Yes: the RL shift holds something a host cannot get from itself, at the size of an adapter. The next test is the same one in a new family (SmolLM3-3B).
   - No: **files that copy the RL shift stop**, whatever their form, as a way to more right answers. The word-name rule, its second try and its home check then have no use either and are not run.
2. **Does the file save time?** C - b at least +5 with its interval above zero. If only this holds, the one honest claim left for a shift file is "what long self-training gives, installed in minutes", and a carried file must then come close to C, which today's (16%) does not.
3. If B gains less than 2 points over A, self-training is a weak rival here and C - A is reported as what a file can win, with that said.

**My guess before the run:** A 58, C 71, b 61, B 66, D 73. Chance that 1 is passed: 45%. In a new family it would be lower.
Limits known in advance: one training seed, one host, one kind of vote training. A stronger way of self-training would only make it harder for the file.

## Changes after the code audit (2026-12-27, 09:22; no practice or judged problem has an answer yet)
An auditor (Opus 5.6) found no label leak and no wrong engine, but two ways to pass by accident and two unfair spots. These replace the lines above where they differ.
- **A failed self-training must not count for the file.** If neither way of B is at least 2 points above A, decisions 1 and 2 are "not decided".
- **Practice may pick B's worse way by luck** (its error is about 3.5 points). So C or D must be at least 5 points above **both** ways of B, each interval above zero; the same for C against both ways of b. The way of D and d is still picked on practice problems.
- **"No" means "too little to carry"**, not "the shift adds nothing": with a true gain of exactly 5 points this test says no about a third of the time or more. It is still a stop, because a carried file closes less than half of what C closes, so it would add less than half as much. The interval is reported either way.
- **D keeps C as it is.** Training on from C's own numbers at a rate meant for a fresh start could wipe C out. Instead C stays fixed and a second rank-1 adapter learns the votes beside it. So D has twice the numbers of B; that favours the file.
- **Answers for training end 32 tokens after the first box** (unless a later box holds the voted answer) and endless repeats are cut, as for C and for the earlier SFT and DPO runs. Sampling uses top-p 0.95.
- Judged problems 2106 and 2139 are left out: their text (nearly) equals fit problems 421 and 365. **1,021 problems** are judged.

## Small trial (2026-12-27, 10:05-10:32, one RTX 4060 Ti, about $0.05; `results/votes/trial/`)
32 fit problems and 16 practice problems, both folders, every step. No judged problem was opened, and nothing in the test was changed because of it.
- Trainer and engine agree on every adapter: mean difference of log-probs at most 0.0014, while the adapters move them by 0.007 to 0.072.
- No overflow at loss scale 1024, no training batch out of memory, C stayed fixed under D (one fixed rank).
- The practice scores of the trial (16 problems) are too few to say anything about the question and are not used.

## Result (2026-12-27, 16:02, one Colab L4, 4 h 50 min; `results/votes/`)
1,021 judged problems, one greedy answer, 95% intervals by drawing problems.

| Arm | Judged: SFT way | Judged: DPO way | Taken on practice |
|---|---|---|---|
| A plain | 60.4 | | |
| b own votes, 128 problems | 61.8 | 64.5 | SFT |
| B own votes, 832 problems | 59.7 | 55.2 | DPO |
| C shift adapter | 66.8 | | |
| d C + votes of 128 | 66.9 | 67.6 | DPO |
| D C + votes of 832 | 67.3 | 58.8 | SFT |

**Both decisions: "not decided".** Neither way of B is 2 points above A, so self-training did not work here and cannot stand as the rival. C and D are 7.1 to 12.1 points above B, which by the rule counts for nothing.

What can be said:
- C is above A by 6.4 [3.6, 9.0]. That is half of the 13 points guessed, and less than the +12 seen earlier on 300 problems.
- **The best self-training is the short one:** 128 problems with DPO, 64.5. C is 2.3 [-0.1, 4.6] above it. This way was not taken on practice problems, so it is seen only afterwards; still, a file that is not clearly better than two minutes of self-practice is a weak claim.
- **More problems made it worse.** With 740 pairs the DPO way ran on without end (33% of its answers cut off, 7% before). SFT with 1,142 own answers lost a little. The settings were chosen for the teacher's answers and are too long for a model's own.
- Votes added nothing clear on top of C: D - C = 0.5 [-1.7, 2.6].
- My guess was A 58, C 71, b 61, B 66, D 73.

**Correction, 2026-12-27, 16:20.** The search for near doubles missed 15 judged problems with long texts (1215, 1323, 1468, 1512, 1612, 1650, 1665, 1720, 1801, 1878, 1879, 1936, 1961, 2008, 2042), each nearly equal to a fit problem. Without them (1,006 problems) nothing changes: A 60.2, C 66.5, C - A 6.3 [3.6, 8.9], C - best short self-practice 2.3 [-0.1, 4.7], long self-practice 59.2 and 55.0. The verdict stays "not decided". The numbers above are the ones with all 1,021.
