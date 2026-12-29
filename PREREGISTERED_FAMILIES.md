# The same file in a family it has never been in (written 2026-12-28, before anything ran in Mistral)

**Why.** In Llama-3.1-8B a small text file made it: 1,024 answers of the Qwen RL model, trained in for some minutes, about as good as Llama's own normal RL (`PREREGISTERED_LLAMA.md`). "Any family" cannot rest on one family. Here the same file goes unchanged into **Mistral-7B-v0.1**: another maker, another tokenizer (SentencePiece), and it also has a public normal-RL version made with the same recipe.

**The file:** `gadget_file.json.gz`, 1.1 MB: questions and answers as plain text, both sets (Qwen after RL = S, Qwen before RL = B; one set alone is about 0.4 MB with better packing). It was made from the very answers Llama was trained on, checked to give back the same tokens. Mistral reads them in its own tokens. **Nothing is tuned for Mistral:** same prompt (its RL version was trained with it), learning rate, rounds, rank 1, cleaning, seed 42.

| Arm | What runs |
|---|---|
| A | Mistral-7B-v0.1, plain |
| **S** | A with the file made after Qwen's RL |
| B | A with the file made before Qwen's RL |
| R | Mistral after its own normal RL (`hkust-nlp/Mistral-7B-v0.1-SimpleRL-Zoo`) |
| F, G | A with four examples in the prompt: four of the file's own answers, the four published ones |

P, our shift method, is left out: it lost to S by 15 points in Llama and does not exist for this kind of tokenizer.
Same 1,004 problems, greedy, at most 2,048 tokens, bfloat16, Colab L4, both markings, paired 97.5% intervals, 10,000 redraws, as in the Llama test.

## Decision (a statement counts only if it holds under both markings)
1. Normal RL helps here: R at least 5 above A, interval above zero. Without it there is no yardstick for 3; 2, 5 and 6 are then read off the numbers and called "without a yardstick".
2. The file helps: S at least 5 above A, interval above zero.
3. **About as good as normal RL.** The automatic markings miss some of R's right answers (Llama test: 1 to 9 points), so this one is decided after marking by hand 150 random problems (seed 0) for S and R, as was done there: the kinder marking's S - R, corrected by the hand marks' error rates, must be above -3, and the interval of the kinder S - R must reach zero or more.
5. More than a page of examples: S at least 5 above F and at least 5 above G, intervals above zero.
6. Part of it comes from the RL: S at least 3 above B, interval above zero.

- **2 and 5 hold: the file works in a second family.** Then the third is DeepSeek-Math-7B, then more seeds.
- **2 or 5 fails: the file works in Llama and "any family" is not true.** I say so and stop calling it universal.

**What it cannot show.** Two families are not "any". Qwen's RL model is much better at maths than both; a model that is already better than the teacher would be pulled down (seen on 2026-12-23: Llama's RL answers in Qwen3-1.7B, about 30 against a base in the 60s). The method is training on stored answers, which is published; this test is about whether the thing works, not about novelty.

**My guess before the run:** A 6, S 19, B 15, R 17, F 13, G 12 (kinder marking: R 21). Chance of 2: 90%, of 3: 55%, of 5: 55%, of 6: 55%.

## A second reading, with the makers' own test settings (written 2026-12-28, 08:45, before any sampled answer of these arms)
**Why.** With the one likeliest word taken each time (greedy), Mistral's normal-RL version is cut off in 69.9% of its answers: it repeats a line until the end (7 read by eye). Plain Mistral does so in 66.3%, S in 16.0%. The makers of the RL versions test with temperature 1.0 and top-p 0.95, which breaks such loops. So the greedy test may be too hard on R and too kind to S.
**What.** All arms (A, S, B, R, F, G) of **both** families once more, one answer per problem, temperature 1.0, top-p 0.95, everything else as before. P is left out. R, S and A run first. Script `sampled.sh`, results in `results/families/{mistral,llama}_t1`.
**Rule.** Both readings are reported. "About as good as normal RL" is said for a family only if it holds in **both**: in the sampled reading the kinder marking's S - R, corrected by the hand marks' error rates, must be above -3 and its interval must reach zero or more. For 2, 5 and 6 the greedy reading decides, as fixed before, and the sampled one is printed beside it; if it disagrees, the claim is made only "for greedy answers".
**Known when writing this:** the greedy scores under the original marking for Mistral (A 5.9, S 17.9, B 12.7, R 12.3, F 12.7), and for Llama all arms.
**My guess (original marking):** Mistral R 15, S 14, A 3, B 9, F 8, G 8; Llama R 20, S 23, A 5, B 17, F 13, G 12.

## Result in Mistral-7B-v0.1, greedy (2026-12-28, 08:42)
Share right on the 1,004 problems. Files: `results/families/mistral/`. Engine and training code agree to 0.001 a token.

| Arm | Original marking | Kinder marking | Cut off | My guess |
|---|---|---|---|---|
| A plain Mistral | 5.9 | 6.1 | 66.3% | 6 |
| **S** file after Qwen's RL | **17.9** | **17.4** | 16.0% | 19 |
| B file before Qwen's RL | 12.7 | 12.5 | 9.6% | 15 |
| R Mistral after its own normal RL | 12.3 | 11.2 | 69.9% | 17 (21) |
| F four of the file's answers in the prompt | 12.7 | 12.1 | 23.0% | 13 |
| G the four published examples | 12.0 | 11.4 | 23.2% | 12 |

| Difference | Original | Kinder |
|---|---|---|
| S - A | +12.1 [9.3, 14.7] | +11.4 [8.6, 14.1] |
| S - F | +5.2 [2.4, 8.0] | +5.4 [2.7, 8.1] |
| S - G | +6.0 [3.0, 9.1] | +6.1 [3.2, 9.1] |
| S - B | +5.2 [2.3, 8.0] | +5.0 [2.1, 7.9] |
| S - R | +5.7 [2.8, 8.6] | +6.3 [3.4, 9.2] |
| R - A | +6.4 [4.0, 8.9] | +5.1 [2.6, 7.6] |

**Under both markings: 1 yes, 2 yes, 5 yes (just: 5.2 where 5 was needed), 6 yes.** The file works in a second family.
3 is open: it waits for the marking by hand and for the second reading. S - R must not be quoted before that, because R loses many answers to endless repeating.

### Marked by hand, greedy (2026-12-28, 08:56)
Neon (high) read R's and S's answers to 150 random problems and every one of R's, S's and A's cut-off answers in which the right result might stand (`research/gadget_dec27/10_neon_mistral_check.md`). I read all disputed ones on the 150 and agree; two decimal answers of R were counted right in its favour.
- On the 150: R 16.7%, S 23.3%, S - R = +6.7 [-1.3, 14.7] (95%).
- Right although cut off, all 1,004: R 28 of 702, S 0 of 161, A 8 of 666. R mostly gets stuck on the way or repeats a wrong result.
- Best estimate for all 1,004: **R 13.4, S 18.1, A 6.9; S - R = +4.7 [1.3, 8.4]** (97.5%).
**Statement 3 holds in the greedy reading, even with S ahead.** It is said only if the second reading, with the makers' settings, agrees.

## Second reading in Mistral, with the makers' settings (R, S and A: 2026-12-28, 10:45)
| Arm | Original | Kinder | Cut off |
|---|---|---|---|
| R its own normal RL | 12.1 | 11.4 | **64.4%** |
| **S** file | 15.4 | 15.2 | 9.8% |
| A plain | 4.4 | 6.2 | 4.8% |

S - R = +3.4 [0.5, 6.4] and +3.9 [1.0, 6.8]. Corrected by the hand marks' error rates from the greedy reading (R +2.2, S +0.7) the kinder difference is about **+2.4**, above -3.
**So the endless repeating is a habit of the published RL model and not of our settings, and statement 3 holds in both readings: in Mistral the file is about as good as normal RL.** B, F and G follow.

## RL's home ground: GSM8K (written 2026-12-28, 10:43, before any GSM8K answer)
**Why.** The makers' paper (2503.18892, appendix B.1, read) says the RL versions of Llama-3.1-8B, Mistral-7B and DeepSeek-Math-7B were trained on the *easy* set: GSM8K and MATH level 1. The judged problems here are MATH levels 2 to 5, and the file holds answers to MATH problems of those levels. So the comparison with normal RL was held on the file's home ground. That must be said wherever "as good as normal RL" is said, and tested the other way round. (The same paper reports that harder training data made Mistral's RL collapse, so the easy set was the makers' best choice for it. It also describes that model's high share of cut-off, incoherent answers.)
**What.** All 1,319 test problems of GSM8K, same prompt, arms A, S and R of both families, greedy and with the makers' settings, both markings, paired 97.5% intervals. The file is unchanged and holds no GSM8K problem. Script `gsm.sh`, results in `results/families/{mistral,llama}_gsm{,_t1}`. This runs before a third family.
**Rule.** Per family, in both readings and under both markings:
- S - A at least 5, interval above zero: the file helps with easy maths it was not made for.
- Lower end of S - R above -3: "as good as normal RL" may be said without a limit for that family.
- Otherwise it is said only with the limit "on competition problems like those in the file", and the GSM8K gap is given in the same sentence.
**My guess (original marking, greedy):** Mistral A 15, S 45, R 70; Llama A 25, S 62, R 75. Chance that the file keeps up with RL here: 10% for each family. If so, the cure to test is a file with answers to both kinds of problems.

### Changes to this rule after an audit (2026-12-28, 11:00, still before any GSM8K answer; the second reading is running, `gsm.sh` waits behind it)
Neon (high) audited the marking, the job and this rule. I checked its claims on the code: they are right. The two markings made for MATH would have treated the arms unequally here: "The answer is $18 ($9 x 2)." and `\boxed{18 eggs}` count as wrong, an invented "Answer: C" hides a right answer in the original marking, and the kinder one accepts a number from the line before the last. No GSM8K problem or near copy is in the file.
- **Marking.** One marking decides, `number_right` in `scripts/other_family.py`, made for whole-number answers: the one number the answer ends on (last box, else "####", else "answer is", else the last line with a number), the same steps for every arm. Against the 380 hand marks of R and S on MATH problems with a whole-number result it errs 5 times, each time against R. The two older markings are printed for information only.
- **Marks by hand, always.** R and S on 150 random problems per family and reading (seed 0), and every cut-off answer of R, S and A that contains the right number. The numbers are corrected the way Mistral's greedy ones were. The corrected numbers decide.
- **"As good as normal RL" without a limit** also needs a yardstick: R - A at least 5 and S - A at least 5, both with intervals above zero. Without it nothing is said about RL here.
- **Which gap is given with the limit:** S - R in both readings, corrected, never one alone.
- **Arm B is added** (the same file from Qwen before its RL). S - B at least 3 with its interval above zero in both readings: part of what the file gives on easy maths comes from the RL.
- An exact tie can fail the -3 line with 1,319 problems. That is strict against the file and stays.
- **Where it runs (11:52, still before any GSM8K answer).** Colab ended the L4 after 24 hours, at 11:08. All of GSM8K runs on a fresh Colab card, after the rest of the second reading that matters most (Llama's S and A), with `rest.sh`.

### Changes after a second audit (2026-12-28, 14:10, still before any GSM8K answer)
Colab gave an L4 at 13:29 and took it back at 13:58. Llama's S in the second reading was about half done and was lost; nothing else was, and no GSM8K answer had been asked for. Neon (high) audited the marking and the scripts once more meanwhile. I ran its examples: they are right, and most of the faults were against R and A, which rarely write a box.
- **Marking.** `number_right` now passes over Markdown headings ("#### Step 3"), side remarks in brackets, exponents of units and an empty or unclosed box; it reads "when q = 15 is 10" as 10, "he has 18 eggs left after 3 days" as 18, and "Answer:" above a whole solution as a heading. A box that holds no number still says nothing. The marks by hand still decide.
- **A third look (Neon, 14:20)** used GSM8K's own worked solutions: with their last line "#### 18" taken away, 1,313 of the 1,319 test solutions and 7,428 of the 7,473 training solutions are marked right; most of the rest do not end on their answer. Its examples that failed ("#### 18." followed by another line, "= 5 hours to read 120 pages", "Answer: Let's think step by step") are fixed and are tests now. Of the 10,319 stored MATH answers with a whole-number result (17 arms) 27 are counted right that the first version did not count and 3 no longer; one of the 27 is an S. Against the 380 hand marks it errs 5 times, as before, each time against R.
- **The lines are compared with exact numbers**, not with the rounded ones of the table (a lower end of -2.96 was printed as -3.0 and failed). Without a yardstick (R - A) nothing is said about "as good as normal RL".
- **How the answers are made.** Finished answers are saved every two minutes, in whole blocks of 32 neighbouring problems, and are not asked again on the next card. Kept one by one, the short answers would stay and the long ones would be drawn again. With the makers' settings each problem also has its own fixed random seed (its number), so an answer that is asked again is the same draw, up to rounding on another card. The arms finished before (Mistral R, S, A; Llama R) had one seed for all. GSM8K runs with 128 instead of 64 answers side by side, for speed only.

### GSM8K in Llama, greedy (2026-12-29, 01:25)
| Arm | `number_right` | Cut-off answers marked by hand | Cut off |
|---|---|---|---|
| R its own normal RL | 81.0 | 81.1 | 0.2% |
| **S** file | 65.0 | 65.0 | 2.5% |
| A plain | 45.9 | 47.9 | 20.8% |

Marked by hand, blind (Neon high; the codes hid the arm; I checked the endings of all their answers marked wrong or cut off and agree): R 86.0%, S 64.0% on the 150 random problems. Among the finished answers of R and S on the 150 the marks by hand and the automatic ones never differ.
- **S - R, corrected: -16.2 [-19.3, -13.0]** (97.5%). Statement 3 fails clearly on easy maths in the greedy reading.
- S - A +17.1 and R - A +33.2 with the cut-off answers marked by hand: the file gives about half of what normal RL gives there.

So "about as good as normal RL" may be said for Llama only "on competition problems like those in the file", with this gap in the same sentence. The reading with the makers' settings follows. The cure named above is under way: `PREREGISTERED_MIX.md`.

### GSM8K in Mistral, greedy (2026-12-29, 03:05)
| Arm | `number_right` | Cut-off answers marked by hand | Cut off |
|---|---|---|---|
| R its own normal RL | 72.9 | 75.8 | 16.3% |
| **S** file | 55.6 | 55.6 | 1.7% |
| A plain | 22.1 | 25.7 | 44.5% |

Marked by hand, blind (Neon high, 656 answers; I read 34 of R's 87 cut-off ones that hold the right number and agree with all 34 marks): R 79.3%, S 58.7% on the 150 random problems; 38 of R's cut-off answers and 47 of A's had given the right answer before they began to repeat it.
- **S - R, corrected: -20.2 [-24.2, -16.3]** (97.5%). Statement 3 fails clearly on easy maths here too.
- S - A +29.9 and R - A +50.1 with the cut-off answers marked by hand: the file gives about 60% of what normal RL gives there.

**Both families agree in the greedy reading: on competition problems the file is about as good as normal RL, on easy maths it gives half to two thirds of the gain and stays 16 to 20 points behind.**

## Second reading in Llama, with the makers' settings (R, S and A: 2026-12-29, 07:00)
| Arm | Original | Kinder | Cut off |
|---|---|---|---|
| R its own normal RL | 18.2 | 25.9 | 9.1% |
| **S** file | 23.9 | 23.6 | 7.0% |
| A plain | 6.1 | 9.6 | 2.0% |

- S - A = +17.8 [14.6, 21.0] and +14.0 [10.9, 17.2]; R - A (kinder) +16.3 [13.0, 19.6].
- S - R (kinder) = -2.3 [-5.6, 1.0]. Corrected by the hand marks' error rates from the greedy reading in Llama (the kinder marking misses 2.7% of R and gives 1.3% for nothing, S has no error, so 1.3 more for R): **-3.6, below -3. Statement 3 fails in Llama in this reading**, narrowly.

**So "about as good as normal RL" on competition problems may be said for Mistral (both readings) and not for Llama:** there the file is level with greedy answers (+0.4 corrected) and about 3 to 4 points behind with the makers' settings. The file's own gain is there in both readings and both families.

### GSM8K in Llama, with the makers' settings (2026-12-29, 07:32)
| Arm | `number_right` | Cut-off answers marked by hand | Cut off |
|---|---|---|---|
| R its own normal RL | 79.8 | 79.8 | 0.4% |
| **S** file | 64.4 | 64.4 | 0.6% |
| A plain | 24.9 | 24.9 | 0.5% |

Marked by hand, blind (Neon high, 308 answers; I read the endings of the doubtful ones): R 83.3%, S 64.7% on the 150 random problems. Two finished answers of R got a stricter mark by hand ("< 4" for 4, "-$15" for $15).
- **S - R, corrected: -14.1 [-17.9, -10.1]** (greedy: -16.2). **Statement 3 fails on easy maths in both readings in Llama.**
- S - A +39.4 [35.9, 42.9], R - A +54.8 [51.6, 58.2]: the file gives 72% of what normal RL gives here (greedy: 52%). Plain Llama loses nearly half of its score with these settings, the file loses nothing.

### GSM8K in Mistral, with the makers' settings (2026-12-29, 08:30)
| Arm | `number_right` | Cut-off answers marked by hand | Cut off |
|---|---|---|---|
| R its own normal RL | 71.3 | 75.4 | 17.8% |
| **S** file | 51.3 | 51.3 | 1.1% |
| A plain | 14.5 | 14.6 | 1.1% |

Marked by hand, blind (Neon high, 399 answers; I read 16 of R's 114 cut-off ones and agree): R 76.7%, S 51.3% on the 150 random problems.
- **S - R, corrected: -24.8 [-28.6, -21.1]** (greedy: -20.2). **Statement 3 fails on easy maths in both readings in Mistral.**
- S - A +36.7, R - A +60.8 (cut-off answers by hand): the file gives 60% of what normal RL gives here (greedy: 60%).

## Where statement 3 stands (2026-12-29, 08:30): S - R, corrected, greedy / makers' settings
| | Competition problems (MATH 2-5) | Easy maths (GSM8K) |
|---|---|---|
| Llama | +0.4 / **-3.6**: no | -16.2 / -14.1: no |
| Mistral | +4.7 / +2.4: **yes** | -20.2 / -24.8: no |

### Arm B on GSM8K, greedy (2026-12-29, 09:32): is it the RL?
B is the same file, written by Qwen before its RL. Automatic marks (`number_right`), paired 97.5% intervals.
| | A plain | B before RL | S after RL | S - B |
|---|---|---|---|---|
| Llama | 45.9 | 58.7 | 65.0 | **+6.3 [2.9, 9.9]** |
| Mistral | 22.1 | 46.9 | 55.6 | **+8.7 [5.2, 12.2]** |

At least 3 with the interval above zero in both families, as asked; the reading with the makers' settings must agree. Part of the file's gain on easy maths comes from the RL, but the smaller part: about a third in Llama and a quarter in Mistral. The rest comes already with the answers of the model before its RL.

### Arm B on GSM8K, with the makers' settings (2026-12-29, 09:56)
| | A plain | B before RL | S after RL | S - B |
|---|---|---|---|---|
| Llama | 24.9 | 51.1 | 64.4 | **+13.3 [9.6, 16.9]** |
| Mistral | 14.5 | 40.3 | 51.3 | **+10.9 [7.2, 14.3]** |

**Both readings and both families agree: part of what the file gives on easy maths comes from the RL.** It is a quarter to a third of the file's gain (greedy 33% and 26%, makers' settings 34% and 30%); the rest comes already with the answers of the model before its RL.
