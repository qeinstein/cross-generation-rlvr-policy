# Universal gadget: rules written before results

Design: `GADGET_DESIGN.md`. Code: `scripts/gadget.py`. A changed rule is dated here with the reason, and says whether any score had been read.

## Step 1: can one model's nudges be written with its own reactions to shipped words? (written 2026-12-24, before any run)

One host, Qwen3-1.7B-Base, and the shift of Qwen2.5-7B SimpleRL on 1,006 of the host's own answers. Problems 0-127 test, 128-191 choice, the
rest fit (817 answers). This step cannot show that a file works in another model. It only says whether the build is strong enough to try.

| Arm | Nudges |
|---|---|
| lora | the old adapter: rank 1 on seven matrices per block (the yardstick, 1.09 million numbers) |
| free | rank 8 on the residual stream after each block, any directions (the ceiling of the place) |
| layer | the same, directions written with 1,024 marked words, own weights per block |
| words | the same with 12 depths shared by all blocks: what would be shipped |
| words, 2,048 | twice as many marked words in the same texts |

Score: share of KL(host + shift || nudged host) closed on the test problems, one bucket for all tokens outside the host's top 32, 95% interval
over problems. Same answers, three epochs and seed for every arm. Each arm chooses its learning rate on the choice problems; if the best one is
at the end of the grid, the grid grows by one value. The test problems are scored once, for the chosen runs.

| Check | Pass | If it fails |
|---|---|---|
| free against lora | at least 90% of lora's closed share | nudges after each block are the wrong place: add the attention and MLP inputs, then repeat |
| words (either size) against free | at least 80% of free's | layer passes: more depths. Only 2,048 passes: more words. Neither: other texts or an add side from errors |
| word weights shuffled between words | at most 5% closed | a leak or a bug: stop and find it |

All three pass: go to step 2 (several families, then one never used). Rules for step 2 are written before step 2 runs.
