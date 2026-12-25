# The second try: more answers (research sub-agent, 2026-12-25)

*Checked* = I measured it on the laptop. *Log* = read in the logs of the real step 1 run. *Guess* = my judgement. Scripts and JSON: `results/gadget_design/more_answers/`.

## 1. Verdict
**Buy it only after one cheap check, in the same plain form, with about 12 times the answers.** More answers do make the rule bigger, about 1.4 points per doubling so far, and no other change of form I tried comes near that.
I expect it to pass the bars on the share closed (about 55%), but I give only about 5% to more right answers in a new family at the end of it: what a new model can use is limited by its **own** reading, not by the 7B's.

**Step 1 failed** (log, 23:24, `PASS: false`). I saw these real test numbers and used them only for the discount in section 3 and the odds: 1.7B reading itself 15.6%, one 7B two-layer rule 20.3%, shuffled states 5.2%, table 10.3%, network 12.7-13.2%.

## 2. How the laptop tests were made
Pythia-70m read the cached Qwen3-1.7B answers to problems 128-1023 (831 answers, 377,361 places; 183 answers cut at the first non-ASCII sign; only places both tokenizers share). Problems 0-127 were never loaded.
Trained on problems 192-959. Stopping point and settings from 960-1023, not from the problems I report. Scored on the choice problems 128-191. The weights are a running average. Base form: 128 directions at three depths, rank 64, dropout 0.3.
Limits: a tiny reader, only 64 judged problems, and I looked at them about 35 times, so small gains are a little too rosy.

## 3. Forecast
Share closed on the choice problems, mean of two draws of problems below full size (one seed each).

| Share of the 768 fit problems | 1/16 | 1/8 | 1/4 | 1/2 | all |
|---|---|---|---|---|---|
| Rule, read by Pythia | 6.7 | 8.5 | 10.2 | 11.6 | **13.1** |
| Two-word table (fair) | 6.6 | 7.8 | 9.1 | 10.3 | **11.4** |
| Text-only stand-in (last 4 words, rank 64; one draw) | | 8.2 | 9.4 | 10.1 | 10.7 |

With all answers the rule closes 25% of what it was trained on and 13% elsewhere. That gap is why answers help, and the true limit of this form for this reader lies between the two.

**How far can one look ahead?** Back test: from the sizes 1/16 and 1/8 alone I foretold the full size (13.1 for the rule, 11.4 for the table). "Each doubling adds 0.8 of the one before" gave 11.9 and 10.3, too low.
A straight line gave 13.7 and 11.7, a little too high (on the stopping problems 14.6 against a true 12.5; the 0.8 law gave 12.2). So the truth should lie between the two, nearer the lower one; a law with 1/sqrt(size) fits badly (off by up to 1 point).

| Choice problems | now | 8x answers | 16x answers |
|---|---|---|---|
| Rule, Pythia (checked curve, carried on) | 13.1 | 16.2 to 17.5 | 16.8 to 19.0 |
| Two-word table (same) | 11.4 | 13.5 to 14.8 | 13.9 to 15.9 |
| Text-only stand-in (same) | 10.7 | 11.8 to 12.7 | 12.1 to 13.3 |
| **Rule, 7B reader** (guess: 21.2 now, best linear setting in the log, plus Pythia's gains) | 21.2 | 24 to 26 | 25 to 27 |
| **Real text-only network** (old logs: 11.4 with half, 13.6 with all; the same two laws) | 13.6 | 18 to 20 | 19 to 22 |

- Take off 1 to 2.3 points for new test problems (log: 17.1 became 15.6, table 11.4 became 10.3, the two-layer 7B rule 22.6 became 20.3). So the 7B rule should land near **22 to 25%** at 8 to 16x.
- **The network is the dangerous rival, not the table.** It gained 2.2 points in its last doubling, more than my rule (1.6). My stand-in is much weaker than the network and must not be used to judge it.
- These sizes count new problems. A second answer to an old problem should be worth less. I could not test that: the 2.2 M places of the five-family run have no saved host probabilities.
- The real 7B curve is running now. It replaces my guess row; the gate in `PREREGISTERED_NAMES.md` uses it, not mine.

## 4. The form
Same data, full size. Difference to the base form (13.13) on the choice problems, 95% interval by drawing problems.

| Change | Choice | Difference |
|---|---|---|
| **State-dependent temperature** ("gate": t becomes t + g . z, 64 more numbers), three seeds | 13.7, 13.4, 13.5 | +0.6, +0.2, +0.4 (seed for seed: +0.6, +0.5, +0.6) |
| **Three seeds side by side** (pushes averaged; still one linear map, rank 192) | 13.6 | +0.5 [0.2, 0.7] |
| **Both** | **14.1** | **+1.0 [0.6, 1.5]** |
| Rarely seen words shrunk, strength 10 / 100 | 13.3 / 13.0 | +0.2 [-0.1, 0.4] / -0.2 |
| Pushes only through the reader's word space (16,384 numbers instead of 1 M) | 12.6 | -0.6 [-1.2, 0.0] |
| Word space plus free part, rare words shrunk | 13.1 | -0.1 [-0.5, 0.4] |
| Small network on z / a fourth, early depth | 13.2 / 12.9 | 0.0 [-0.3, 0.4] / -0.3 [-0.7, 0.2] |
| Own numbers for the last two words added to z (the last four words alone, no states: 10.7) | 13.1 | 0.0 [-0.3, 0.3] |
| Rank 16 instead of 64 | 12.4 | -0.7 [-1.3, -0.3] |

- **File size is not the limit.** Rank 16 loses only 0.7 points. The word space does not help at small sizes either (1/8: 7.9 against 8.7; 1/4: 9.7 against 10.2). The other adviser's gain from it was measured on 80 answers.
- The gate also helps with half (12.2 against 11.8) and a quarter (10.5 against 10.2), not with an eighth (8.6 against 8.7). The gain of "both" is as large on the stopping problems (12.5 to 13.5).
- In the 7B log a two-layer reader reached 22.6 on the choice problems (linear 21.2). Name averages carry straight lines only, so it does **not** install as it is. Its installable cousin (small network on z) gave nothing here.

**Recommended form:** linear reader, 512 directions at three depths, three seeds of rank 64 side by side with the gate, all depths and the rest as in step 1.
File: 16,000 x 192 + 4,000 names x 192 numbers at one byte, about **3.9 MB**. Installed it is one low-rank piece plus one scale at the output, by matching word names, no training.

## 5. Several families at once
States from the earlier laptop test plus new readings of the choice problems. The rule is learned on 184 answers (40 more to stop), then carried by word names from *other* answers into the family left out.

| Left out (mean of three seeds) | one family, carried | two families, carried | two minus the mean of the single ones | two, forced to agree | names shuffled | the left-out model's own fit |
|---|---|---|---|---|---|---|
| Pythia-70m | 7.3 (SmolLM2-135M), 7.2 (GPT-2) | **7.8** | +0.6 [0.3, 0.8] | 6.7 | 3.4 | 7.2 |
| GPT-2 | 7.3 (SmolLM2-135M), 7.7 (Pythia-70m) | **8.2** | +0.7 [0.5, 0.9] | 6.9 | 3.5 | 6.3 |
| SmolLM2-135M | 7.0 (GPT-2), 7.7 (Pythia-70m) | **7.6** | +0.3 [0.1, 0.5] | 6.3 | 3.2 | 6.9 |

- Two families beat the **average** single family, but not reliably the **better** one. This is a small gain in steadiness, not a new power. The families were readers of the same places, so part of it may simply be averaging.
- Forcing the two codes to agree place by place **hurts**. Do not do it.
- What carries here is as good as the new model's own fit. So **carrying is not the bottleneck**; the reader and the answers are.
- **Use:** the 7B alone is the main version. A second strong family (Llama-3.1-8B reads the same places, about 40 minutes) is worth one arm, kept only if it carries better into a practice family. SmolLM3-3B must not be that family.

## 6. Data plan
Checked: the pool (MATH train, level 2 and up, without the dev and confirm sets) has 6,660 different problems, none in MATH-500. **So 8 times new problems do not exist there.** Qwen3-1.7B answers to the first 4,096 are already on disk.

| Problems (order of seed 42) | Use |
|---|---|
| 0-127 | old test; closed for good |
| 128-191 and 5252-5379 | choice (192 problems) |
| 192-1023, 1024-5251 | fit: 5,060 problems, 6.2 times the present 817 |
| 5380-5635 | **new test**, 256 problems, scored once |
| 5636-6659 | 1,024 problems kept for right answers in step 3, touched by nothing before |

- **Whose answers:** one by Qwen3-1.7B and one by plain Qwen2.5-7B per problem: about 10,100 fit answers, **12 times** the present number. The 7B because new hosts should be capable; its own top words and states come out of the same pass. That a second author helps is a guess.
  The new test uses Qwen3-1.7B's answers (as now); the 7B's answers are reported beside them.
- The home check of section 7 uses problems 1024-1535: the present rule never saw them, and they are fit problems afterwards.
- Not used: AIME, AMC, OlympiadBench, GSM8K test, MATH-500. I checked overlap for MATH-500 only; check the others by normalised text before the run.
**Time on one L4.** Checked from the log: the 7B reads about 3,300 tokens per second. About 10,100 new answers x 670 tokens = 6.8 M tokens.

| Job | Hours |
|---|---|
| Writing about 1,500 + 5,500 answers (guess: 2,000 to 4,000 tokens per second); hosts' top-32 words; downloads | 0.9-1.2 |
| RL model, its base, and the 7B as reader of the host's text: three passes | 1.7 |
| Fits (about 8,000 updates each; 18 settings, then seeds) | 0.7 |
| Network, three seeds, fewer rounds; table | 1.5-1.9 |
| **Sum** | **about 5-5.5 hours, 14-15 units** |

Steps 2 and 3 add perhaps 3 to 4 hours (guess), so about 25 units of the 120 in all. **Code to change first:** 6 M places x 1,536 half numbers are 18-20 GB, too much for the card beside the rest: keep states in normal memory. The table's counting needs a slimmer form for the same reason. Run both on fake data of full size before any unit is spent.

## 7. Pass bars
The file already fixes: at least 21%; 5 points above the table; 2 points above the network (intervals above zero). Keep them. My forecast clears the first two and is close on the third. Add before the data exist:
1. **Gate 0, home check, no new data (about 1 hour, 3 units).** Put the present rule read by Qwen3-1.7B itself (15.6%) into that model and grade 512 unseen problems. **Go on only if it is at least 3 points above the best temperature.** The known scale (22-23% gave +8, 37% gave +12) comes from adapters
   *inside* the model. A push at the output that closes 15.6% has never been graded. A straight line on that scale would say about +5. With 512 problems the error is about 2 points, so a miss under +1 stops the adapter; between +1 and +3 take 512 more.
2. **The host's bar.** The same rule read by Qwen3-1.7B must close at least 18% on the new test problems. The 21% of the 7B reader is not what a new model gets.
3. **Control:** the pushes "0.3 x log-probability of the plain 7B", no RL. The other adviser found that this alone closes 12.9% on the choice problems. Rule minus this control must be above zero, else much of the rule is "talk like the 7B".
4. **Step 2:** the host's own writing only; at least 14% closed and two thirds of its own fit. 14% would mean about +5 on the home scale, and that scale is probably too kind to a push at the output; below it, 3 points are unlikely.

## 8. Odds (my judgement)
- The real curve passes the gate already written: 85%. Home check passes: 50%.
- Second try clears all three written bars: **55%** (21%: 75%; table: 85%; network: 65%).
- Then step 2 with self-written text: 30%. Then step 3, +3 points: 35 to 40%. **All together about 5%** before the home check; about 10% if that passes.
- **Strongest reason it would not work:** the share that looks good belongs to the reader, not to the file. The 7B closes about 20%, the 1.7B reading itself 15.6%, Pythia 13%. A new model gets its own reader's share, less what self-written text costs (3.5 to 4.8 points in the toy), so perhaps 12 to 16%.
  That is a push on words at the output, while the change that brought +12 points sat inside the model and closed 37%. More answers do not remove that.
- Novelty (one search only): more answers and averaged seeds are not new. What may be new stays the narrow claim in `1_shared_socket.md`.
