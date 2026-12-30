# Universal gadget: rules written before results

Design: `GADGET_DESIGN.md`. Code: `scripts/gadget.py`. A changed rule is dated here with the reason, and says whether any score had been read.

## Step 1: can one model's nudges be written with its own reactions to shipped words? (written 2026-12-24, before any run)

One host, Qwen3-1.7B-Base, and the shift of Qwen2.5-7B SimpleRL on 1,006 of the host's own answers. Problems 0-127 test, 128-191 choice, the
rest fit (817 answers). This step cannot show that a file works in another model. It only says whether the build is strong enough to try.

| Arm | Nudges |
|---|---|
| lora | the old adapter: rank 1 on seven matrices per block (the yardstick, 1.09 million numbers) |
| free | rank 8 on the residual stream after each block, any directions |
| layer | the same, directions written with 1,024 marked words, own weights per block |
| words | the same with 12 depths shared by all blocks: what would be shipped |
| words, 2,048 | twice as many marked words in the same texts |

Score: share of KL(host + shift || nudged host) closed on the test problems, one bucket for all tokens outside the host's top 32, 95% interval
over problems. Same answers and three epochs for every arm. Learning rates are compared with seed 0 on the choice problems; the chosen one is
run again with seeds 1 and 2; the three files are scored once each on the test problems and count together.

| Arm | Learning rates |
|---|---|
| lora | 1e-3, 2e-3, 4e-3, 8e-3 |
| free | 1e-4, 3e-4, 1e-3, 3e-3 |
| layer, words, words 2,048 | 3e-4, 1e-3, 3e-3, 1e-2 |

If the best one is at an end of the grid, the grid grows by one value on that side, at most twice.

| Check | Pass | If it fails |
|---|---|---|
| place: the better of free and layer, against lora | at least 90% of lora's closed share | look at `seen` (126 answers it trained on): if the nudges match lora there, they memorise and need fewer free numbers; if not, nudges after each block are the wrong place: add the attention and MLP inputs, then repeat |
| words (the better size) against the better of free and layer | at least 80% | layer passes: more depths. Only 2,048 passes: more words. Neither: basis ridge 1e-3, other texts, or an add side from errors |
| word weights shuffled between words, add vectors kept at their real length | best of 3 shuffles at sizes 1, 1/2 and 1/4 closes at most 5% | a leak or a bug: stop and find it |

"Better" is always decided on the choice problems. A check passes on the ratio itself; its 95% interval (same resampled problems for both arms) is
reported, and if the bar lies inside it the result is called undecided as well. words against lora is reported without a bar (0.9 x 0.8 = 72%).

All three pass: go to step 2 (several families, then one never used). Rules for step 2 are written before step 2 runs.

### Changes on 2026-12-24, before any run, no score read (two audits)

- Learning rates written down. Add weights are divided by the root of their width: without that, one step moved every add vector 32 to 45 times
  too far, and on a toy (6 blocks of SmolLM2-135M) `free` diverged at the rates first planned.
- `free` was the only ceiling. On the toy it memorised and lost to `words` on new problems, so the ceiling is now the better of free and layer.
- The shuffled control now keeps the length of the add vectors. Before, shuffling made them 5 to 6 times longer, and any file would have passed.
- Three seeds instead of one for the chosen runs, and an interval on every ratio.
- Mixes of words that no training host reacts to are left out of the shipped weights.
- 13:00, trial on one RTX 3090 (`results/gadget/trial/`): 11 to 31 steps per arm to measure speed. Choice scores of these short runs were
  printed (words 31 to 32%, lora 35 to 36%, free 30%). No test problem was scored and no rule changed after it. A host without a nudge
  scores -0.09%, the size of the rounding. Blocks are compiled for speed (1.25x), in every arm.

### Result (2026-12-24, 4 x RTX 3090, 57 minutes; `results/gadget/step1/`): all three checks pass

| Arm | Learning rate | Closed on the test problems, three seeds together | Each seed | Closed on answers it trained on (seed 0) |
|---|---|---|---|---|
| lora (the old adapter's kind) | 5e-4 | 37.8% [35.6, 39.9] | 37.8, 37.6, 37.8 | 47.7% |
| free | 3e-4 | 36.6% [34.4, 38.8] | 36.7, 36.6, 36.6 | 49.8% |
| layer | 3e-4 | 36.1% [33.9, 38.3] | 36.2, 36.0, 36.1 | 45.1% |
| words | 3e-4 | 35.2% [33.0, 37.4] | 35.0, 35.1, 35.4 | 42.1% |
| words, 2,048 | 3e-4 | 35.4% [33.2, 37.7] | 35.2, 35.7, 35.4 | 45.3% |

| Check | Result | Bar | |
|---|---|---|---|
| place: free / lora | 96.9% [96.0, 97.9] | 90% | pass |
| words 2,048 / free | 96.8% [96.2, 97.5] | 80% | pass |
| words 2,048 / lora | 93.9% [92.8, 95.0] | none | |
| shuffled, best of 18 | 0.0% | at most 5% | pass |

For scale, on the same test problems a temperature closed 1%, a fixed push per word 7% and the output-only module 13% (`results/universal_probe/`).
The files hold 0.8 MB (words), 1.6 MB (2,048 words) and 4.5 MB (lora). No best rate was left at the end of its grid and no run failed.

What this does not show: that a file works in a model it was not trained in, or any gain in right answers. It is one host and one RL teacher.

## Step 2: does one file work in a model family it has never met? (written 2026-12-24, before any run with the real teachers)

Code: `scripts/gadget_data.py`, `scripts/gadget.py`, `scripts/gadget_step2.py`, job `scripts/gpu_queue/gadget/step2.sh`.

Practice hosts: Qwen3-1.7B, SmolLM2-1.7B, OLMo-2-1B, StableLM-2-1.6B (all base models). Unseen host: Granite-3.3-2B base. It was named before any
answer was drawn and plays no part in training, learning rates or stopping of the shared file. RL shift: Qwen2.5-7B SimpleRL minus Qwen2.5-7B.

Data: every host answers the same 1,024 problems once (temperature 1, top-p 0.95, at most 2,048 tokens) from the same plain prompt; Qwen3's answers
of step 1 came from a chat prompt and are not used. Problems 0-127 test, 128-191 choice, the rest fit, as in step 1. A host is good enough if at
least 700 answers are left after cleaning, at most 25% of its places have no shift, and its plain KL is at least 0.02. If one is not, the job stops
before any training, and the replacement is written here first.

The file: 16 texts with 1,024 marked words (step 1: twice as many words gave +0.2 points), rank 8, 12 depths. New since step 1: 8 more texts without
marked words, on which a host measures the size of its signals. Three epochs; every step holds one batch of 16 answers from each training host, and
hosts count by the share they have closed.

| Arm | Trained in | Learning rates | Seeds |
|---|---|---|---|
| joint | all four practice hosts | 1e-4, 3e-4, 1e-3 | 3 |
| own, unseen host | Granite alone: what there is to reach | 1e-4, 3e-4, 1e-3 | 3 |
| own, each practice host | that host alone | 3e-4, step 1's best (its neighbours lost 2 points) | 3 |

Learning rates are compared with seed 0 on the choice problems of the hosts an arm trains on; the grid grows as in step 1. Every chosen file is
scored once on the test problems, and the three seeds count together. Score as in step 1. Hosts differ in how many places have a shift, so a host is
compared only with itself.

| Check, on the test problems | Pass | If it fails |
|---|---|---|
| unseen: joint against Granite's own file, in Granite | at least 50%, and the interval of Granite's own file above zero | practice passes: the recipe does not generalise from four families: more families, or the backward scan. Practice fails too: next row |
| practice: joint against own, mean over the four practice hosts | at least 70% | one set of word weights cannot serve several families: more words or rank, or weights per kind of host |
| joint against the best of the four one-family files, in Granite | 95% interval above zero | several families add nothing; say so |
| joint against itself with every signal held at its average (always on), in Granite | 95% interval above zero | the file does not read the new host: what moved is a constant push |
| word weights shuffled, best of 3 shuffles at 3 sizes, in Granite | at most 5% | a leak or a bug: stop and find it |

The always-on version holds every signal at its average over Granite's own answers to the choice problems. The share of joint that it reaches is
reported next to the check: a pass only says that reading adds something, not that it does most of the work. The best one-family file is picked on the
test problems themselves, which can only help it; its learning rate is fixed, while joint had three to five to choose from. In joint, a host with
fewer answers starts again and so sees them more often than alone. If Granite's own best rate is left at the end of its grid, the 50% bar is called
too easy. The verdict is refused if any seed, always-on score or shuffle is missing. A check passes on the ratio or the difference itself with
the interval reported (problems drawn again, the same for both arms); a bar inside the interval of `unseen` is also called undecided.

All five pass: go on to 3B hosts and right answers. `unseen` fails: no accuracy test, and the claim "any model" is not made.

What a pass does not show, and is not claimed from it: more right answers; other unseen families than this one (one family is one sample, and the
interval covers problems only); other widths than 2,048, which all five hosts share; that another teacher's shift would travel as well; how a file
trained as a constant push would do (the always-on control only takes the reading out of a finished file).

### Changes on 2026-12-24, before any run, no score read (audit of the data code)

- A stop string shares its first token with the end of the answer in some tokenizers ("}\n\n"); the end is now kept. OLMo 2 and StableLM would have
  learnt to stop inside an open box.
- StableLM lists packed numbers that it never writes; they no longer change the shift of ordinary digits.
- All hosts read one prompt. Before, only Qwen3 had a chat prompt, and the shared file could have won because of the prompt.
- Three seeds instead of one for the practice hosts' own files, and all of these files are also scored in Granite.
- After a second audit (runner, verdict, machine jobs): Granite's own fit takes 3,000 tokens a pass instead of 6,000, because it would have run out of
  memory; `unseen` cannot pass any more when both files do harm; the `practice` interval draws the same problems for all hosts. The code was tried
  with OLMo 2 and StableLM, small stand-in teachers and 25 training steps; the choice scores of those runs say nothing about the real shift.
- 16:30, trial finished (2 x RTX 3090, `results/gadget/trial2/`): all five hosts have written their 1,024 answers and keep 951 to 1,023 of them; these
  answers are the ones step 2 uses. Granite's fit takes 14 GB. The job can be paused and started again; finished runs are kept.

### Result (2026-12-25, 2 x RTX 3090, 2 h 45 min, about $1.29; `results/gadget/step2/`): **fails**

Share of the RL shift closed on the 128 test problems, three seeds together, 95% interval over problems:

| Host | own file | joint file | joint / own | joint, always on |
|---|---|---|---|---|
| Qwen3-1.7B | 33.3 [31.4, 35.2] | 32.0 [29.9, 34.0] | 95.9% | 7.3 |
| SmolLM2-1.7B | 21.0 [19.4, 22.6] | 19.1 [17.2, 21.0] | 91.1% | 3.7 |
| OLMo-2-1B | 33.0 [31.9, 34.2] | 32.5 [31.4, 33.7] | 98.4% | 6.8 |
| StableLM-2-1.6B | 21.4 [19.9, 23.0] | 20.5 [18.9, 22.2] | 95.8% | 2.9 |
| **Granite-3.3-2B, unseen** | 30.5 [28.7, 32.2] | **-11.3 [-13.5, -9.4]** (seeds -15.8, -0.6, -17.6) | **-37%** | 1.4 [1.2, 1.6] |

| Check | Result | |
|---|---|---|
| unseen: at least 50% of Granite's own file | -37.1% [-46.6, -29.5] | **fail** |
| practice: at least 70% | 95.3% [94.4, 96.2] | pass |
| joint better than the best one-family file in Granite | -9.2 points [-11.0, -7.6] (best: Qwen3's file, -2.1) | **fail** |
| joint better than itself always on, in Granite | -12.7 points [-14.8, -10.8] | **fail** |
| shuffled words at most 5% | best -1.3 | pass |

As the rules say: no accuracy test, and the claim "any model" is not made. One file serves four families at almost the price of nothing (196,608
numbers for all four), but in a family it was not trained on it does harm. Chosen rates: joint 1e-3, Granite's own 1e-3 (neither at the end of its grid).

**After the fact, not part of the rules** (Granite's *choice* problems, `diag.py`, `diag.json`):

- Strength is not the reason. At a tenth, a quarter and half strength the three joint files close between -1.6 and +2.6; Granite's own file closes 31 there.
- Gentler training is not the reason: the joint files trained at 1e-4 and 3e-4 close +1.0 and -1.5 at full strength.
- Most of the harm of seed 0 comes from the first third of the blocks (-13.1 alone; the other two thirds +0.8 and +0.1).
- Two files trained in Granite itself with different seeds do equally well, but their nudges are only 4% alike (cosine of B'A per block). Many
  different nudges do the same job, so four families do not pin down one that a fifth would share.

- The joint file is four fits in one, not a common rule (`why.py`, on the saved scans of the four practice hosts; depths 1, 3, ..., 11). Installed in two
  families, one file should give alike signals at the shipped words and add alike vectors. Correlation, mean of the six pairs:

  | File | look for | add |
  |---|---|---|
  | joint (two seeds) | 0.70 | 0.29, 0.30 |
  | trained in one family | 0.64 to 0.68 | 0.27 to 0.32 |
  | random word weights | 0.80 | 0.60 |

  Practice on four families made a file hardly more alike across them than practice on one, and less alike than random weights are. Files trained apart in two
  families share nothing beyond chance (best match of their signals 0.07 against 0.08 for random, of their add vectors 0.23 against 0.27).
  Serving four families cost only 5%, so a few more families would probably not force a common rule either. That last step is an inference, not a test.

**What went wrong in the run:** all three first joint runs crashed at an early step (one card's thread compiled a new kind of batch while the other card's
thread ran compiled code). Fixed (commit 5eb9d9d) and audited: same numbers as uncompiled code. The job was started again after 53 minutes; the four
one-host runs finished before that were kept, no test problem had been scored.

**Found afterwards (2026-12-25): the first word of every answer has a wrong target in the step 2 data.** In 95 to 97% of answers, in all five hosts, all 32
candidates are pushed down there: the hosts open with " To" after "Assistant:", the teacher with "To" after a new line, and the two do not match. Step 1 used
another prompt and is clean. No rule or result changes: that place holds at most 1.8 to 6.1% of the target, against a gap of 42 points in Granite. It must be
repaired before this data is used again (`research/gadget_dec25/2_CHECK.md`).
