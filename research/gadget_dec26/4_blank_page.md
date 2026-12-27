# Lane D: the blank page (2026-12-27)

## Verdict

**I do not think the goal can be reached for maths under these rules, and I would not build another file before one cheap race is run.** About three quarters of what our RL shift adds in maths is something the host can already work out by voting over its own answers, so even a perfect copy of our RL shift has little room above the free rival.

## The obstacle, and the assumption I break

We always asked "how do we carry what RL taught?". The hidden assumption is that the host lacks it. On our own saved answers (300 old practice problems, Qwen3-1.7B-Base) it does not:

| | right |
|---|---|
| plain host, best temperature (0.3) | 65.8 |
| real-shift adapter, one answer, temperature 0 / 0.3 | 75.0 / 75.3 |
| **host's own majority over 12 answers, no file** | **77.0** [72.2, 81.6] |
| host right at least once in 12 | 86.3 |
| adapter minus the host's own vote, paired (0.3) | -1.7 [-4.7, 1.2] |

Where the adapter's +11.2 comes from (problems sorted by one set of host answers, gains measured on others):

| Host's own majority is | problems | adapter adds |
|---|---|---|
| right | 227 | **+8.5** |
| wrong, but some answer right | 28 | +1.2 |
| never right | 45 | +1.5 |

So about three quarters of the gain only makes the host do reliably what its vote already knows. A file can beat voting only on the other +2.7, or by being faster.

**Caution:** a vote needs 12 answers. The rival must still train that vote into the model, and we have never run this. Published work has:

- **Qwen2.5-7B, the base of our teacher, on MATH-500** (2609.18587): 45.9 to 76.7 with votes and no labels. The authors' labelled version is no better. On 4,500 other MATH problems: 46.3 to 70.9. Cost: 4.5 to 5 GPU-hours.
- **One round, no RL** (2607.10139, appendix, one run per arm): the 7B base gains +9.0 with its own votes and +10.5 with true labels. A 1.5B chat model gains only +1.5 against +5.5.
- **Very weak hosts** (2511.04902): Qwen2.5-0.5B collapses under vote training.

**This also answers the starting question.** RL through many bodies at once rewards only what every body can do. In maths that is this reliability, which each body can get without a file. Joint KL training failed on carrying. RL training might carry better, but it would carry something free.

## Ideas, and what killed them

1. **A vote amplifier.** RL in several models trains a small label-free reward. The file is the reward, not the policy. For small steps, the best such reward is simply the best guess of "right" within a problem, so it can be tested without a GPU. **Dead:** a judge trained with real labels on other models adds 0.000 [-0.003, 0.003] to the host's own vote.
2. **Axes and dials.** The file holds a few directions and the host's votes set the strength of each, so a wrong sign cannot do harm. The outer RL run rewards right answers *after* the dials are set. **Dead:** with 100 host problems, 8 carried axes reach 0.21; the host's votes with no file reach 0.24 (first run, 4,000 words, so not the same scale as the tables below).
3. **A damage recipe (does not use the word shift).** About 100 numbers say how to weaken a host. The host then trains away from its weakened self. **Dead:** WISD (2610.38681, October) does this by pruning or rounding weights, with no file.
4. **Control by named knobs (does not use the word shift).** The host builds its own directions for named concepts such as "checking". RL learns a small matrix from readings to pushes. **Dropped on argument, not tested:** steering across Qwen and Llama gave -0.4 to +0.2 on MATH (RISER, from our notes), and it meets the same ceiling.
5. **Head start.** See below. The only one with a measured plus.

## The survivor: a head start for the host's own vote

It is weak, and I do not recommend building it unless the race below leaves room.

- **File (about 10 KB):** 1,500 words and word pairs, one weight each, plus scales. No texts.
- **Made from one RL run:** take graded answers of the base and the RL model. For each answer, take log(1 + word counts) minus the average over answers to the same problem. Fit "right minus the problem's average" by ridge regression.
- **Install (about 10 minutes):**
  1. The host writes 112 problems and 8 answers to each (about 6 minutes at last night's logged speed).
  2. Vote score v = share of the other answers that agree. File score j = weights times centred word counts.
  3. On problems where the answers split, the weight of an answer is a = z(v). On those with no usable vote, a = 0.5 z(j).
  4. Train a rank-1 adapter for one pass (about 3 minutes). Loss: the sum of -a log p(word) over the 20% most uncertain places, with negative weights clipped, plus KL to the plain host elsewhere.
- **Result:** an ordinary adapter; the file is deleted. Steps 3 and 4 are untested, and the 0.5 is a guess.

## Laptop test

**Idea.** For a small change of size k (KL), the first-order gain in right answers is r x (spread of right within a problem) x sqrt(2k). Here r is the within-problem correlation between the pushed score and being right. That holds for any wiring, so r measures the direction itself.

**Data.** Host: 3,600 graded answers of Qwen3-1.7B. Sources: 8,000 graded MATH-500 answers of Qwen2.5-7B and its RL model, used only for this analysis.

| r with "right" | all answers | finished answers with one box |
|---|---|---|
| host's own vote on the same problem | 0.747 | 0.685 |
| vote + carried judge | 0.747 | 0.686 |
| carried judge alone | 0.303 | 0.137 |
| its labels shuffled | -0.011 | 0.021 |
| length, box and paragraphs only | 0.360 | 0.018 |

On **new** problems, after learning from N host problems (mean of 6 random splits):

| N | own votes | own true labels | carried judge | judge + own votes |
|---|---|---|---|---|
| 50 | 0.211 | 0.190 | 0.271 | 0.274 |
| 100 | 0.268 | 0.255 | 0.271 | **0.297** |
| 200 | 0.303 | 0.295 | 0.271 | 0.311 |

- **Votes are as good as true labels here.** Where a majority and a minority answer differ in being right, the majority is the right one 91% of the time.
- **The file is worth about 100 host problems.** At N = 100 it adds 0.029 (0.002 to 0.044 over splits), or 11%. If the rival wins 6 to 9 points, that is **about +1**. At N = 200 the lead is within the noise.
- **Much of what it carries is "finish and box the answer".**
- **Limits:** word counts only, not hidden states. All models are Qwen, so an unseen family is probably worse. The voting numbers use 300 problems and one adapter seed.

Scripts, logs and JSON: `~/.cache/rlvr_tmp/dec26_D/` (`vote`, `decomp`, `paired`, `axes`, `axes2`).

## Nearest papers

- **2609.18587:** votes train about 100,000 bias numbers. No file, no second model, hours rather than minutes.
- **2607.10139:** a jury of models gives label-free rewards. The other models must be present.
- **ReasonMaxxer 2605.06241:** 50 problems with 20 answers each, one pass, matches RL, but uses true labels. My table suggests votes could replace them. That would be a very strong rival, and it is untested.
- **WISD 2610.38681:** contrast with a weakened self, nothing carried.
- **CoVerRL 2603.17775:** a model trains its own verifier. Not portable.
- **TTRL 2504.16084:** the original vote reward.

I found no paper that carries a head start for vote training between models. The searches were few (eight wordings), and this is a small idea, not an oral.

## Kill test: the race (one L4, at most 3 hours, about 8 units)

Use 512 of the 1,023 problems already waiting, greedy, right answers counted. Times are my estimates from last night's log.

| Arm | Home: Qwen3-1.7B | Second host: SmolLM3-3B |
|---|---|---|
| plain, best temperature and cue | yes | yes |
| real-shift adapter (exists) | yes | no |
| own votes, 10 minutes, no file | yes | yes |
| own votes, 30 minutes, no file | yes | no |
| head start + own votes, 10 minutes | yes | yes |

Home takes about 1.4 hours and the second host about 1.2. Run home first and fix the training settings on other problems. The host writes its own practice problems.

- **Gate 1, room:** real shift minus own votes (10 minutes) must be **at least +5** at home. Below that, no file that imitates this shift can meet the bar at home. Stop all such lanes.
- **Gate 2, file:** head start minus own votes must be **at least +5** in the second host, with the paired interval above zero. I expect it to fail.
- With 512 problems the interval is roughly ±4 points, so a result near +5 is not settled.

**Do not pay for Gate 1.** After writing this I found `PREREGISTERED_VOTES.md` (Dec 27), which tests the same question on free Kaggle cards: its C - b is my Gate 1. Lane C had already found the vote result. I had not read its report, so the two agree independently, but on the same saved answers. Spend L4 units on Gate 2 only if C - b is at least +5.

## Odds

- **Expected gain over the best free rival:** about +1 at home, 0 to +1 in an unseen family. Over the plain model perhaps +5 to +9, nearly all of it from the votes.
- **At least +5 over the best free rival in an unseen family: 2%.**
- **Most likely failure:** the votes alone get there.
- **What would prove me wrong:** 10 minutes of vote training gives almost nothing (I put 35% on less than +4 at home). Then speed is a real job for a file, though this one is probably too weak for it.

**Smallest rule change that would make the goal reachable:** change the *skill*, not the file. Choose an RL run whose skill the host cannot find by agreeing with itself. Measure it first on 200 problems: real-shift adapter minus the host's own vote must be at least +8. On our maths data that number is about -2. The rival to beat there would be a one-page written instruction trained into the host. I have no candidate skill tested.

## Sources

- **READ (relevant parts):** 2609.18587, 2607.10139, 2511.04902, 2605.06241.
- **ABSTRACT:** 2610.38681, 2603.17775, 2504.16084, 2505.21444 (majority-vote training helps, but collapses when run too long), 2510.02172, 2603.19880, 2611.18916, 2611.11260.
- **From our own notes, not reopened:** RISER 2601.09269.
