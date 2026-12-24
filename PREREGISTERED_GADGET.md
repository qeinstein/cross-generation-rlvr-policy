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
