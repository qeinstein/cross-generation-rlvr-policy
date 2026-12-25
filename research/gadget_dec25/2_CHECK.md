# Check of lane 2's report (by the main thread, 2026-12-25)

- All 14 arXiv numbers exist. Read by me in part: TransLatent (`2612.09098`), Plato's Key (`2612.33762`), bias-only RL (`2505.18706`); what the report says of them is right.
- Its main measurement, redone with my own code (all 12 pairs of families, other held-out texts, a control with shuffled words; `results/gadget_design/shared_space/`):
  agreement by size of direction (1-32, 33-128, 129-384, rest). Lane 2 found 0.91, 0.75, 0.48, 0.18 at depth 7.

```
depth 7 matched words  mean [0.9, 0.75, 0.47, 0.17] lowest pair [0.86, 0.72, 0.42, 0.14]
depth 7 shuffled words mean [0.1, 0.0, -0.0, -0.0] lowest pair [0.06, -0.01, -0.01, -0.0]
depth 3 matched words  mean [0.91, 0.75, 0.48, 0.15] lowest pair [0.88, 0.71, 0.43, 0.12]
depth 3 shuffled words mean [0.1, -0.01, -0.01, -0.0] lowest pair [0.04, -0.03, -0.01, -0.01]
```

- Not rechecked: where the energy of our add vectors sits (24% in the 128 largest directions) and that our optimiser coordinates impose it. I read the code; it looks right.
- Its reason to drop constant pushes ("cannot say which word") is contradicted by `2505.18706`: one RL-trained vector per layer gives Qwen2.5-7B 74.7 on MATH-500
  (base 45.9, full RL 77.3). Sent back for a second report on pushes written in the shared space (`2b_push_in_shared_space.md`).
- Against that idea: `2509.06608` (same lineage, share of the gain kept from 0.94 down to -0.34), Master Key and RISER (across families, about nothing), and part of
  the gain may be format, since the base scores are greedy with a box rule.

## Second report (`2b_push_in_shared_space.md`)

**The first word of every answer has a wrong target in the step 2 data: confirmed, in all five hosts, and worse than "likely".** Own scripts:
`results/gadget_design/first_word/`.

| Data | Answers whose first word has all 32 candidates down by 2 or more |
|---|---|
| Step 2: Granite, Qwen3, OLMo, SmolLM2, StableLM | 94.9, 96.2, 96.3, 96.4, 97.4% (over all places 0.15 to 0.57%) |
| Old adapter and step 1, Qwen teacher on Qwen3 | 0.0% |
| Old adapter, Llama teacher on Qwen3 | 38.2% (over random places 0.17%) |

- Cause: our plain prompt ends in "Assistant:", so a host opens with " To". The teacher's prompt ends in a new line and it opens with "To". The two are matched by
  their bytes, so the teacher finds its own opening word nowhere among the 32. It came in when every host was given the same plain prompt.
- Not touched: the old adapter's result (78.0) and step 1. The Llama pair has it in part; I do not know how much of that pair's -27 points it explains.
- Step 2's verdict stands. One place with all 32 at the limit of -3 can hold at most 1.01 nats. An answer holds 57 (Granite), 53 (Qwen3), 40 (SmolLM2),
  19 (StableLM), 16.5 (OLMo): at most 1.8 to 6.1% of the target. Granite's gap is 42 points.
- It must be repaired before any answer is generated with a nudge trained on this data: the nudge learns to push down every sensible opening word.

**Other claims looked up and right:** SimpleRL-Zoo gives Qwen2.5-7B 64.6 on MATH-500; `2509.06608` table 1 (.55, .32, .74, -.34) and 66.33 for Math to Base; one
opening word gives about 75% of the last-layer vector's gain in Qwen2.5-Math-7B; `2612.11053` loses 35.2% of utility with an ungated push; the always-on
scores of our own files. Not rechecked: the energy shares in its section 3.

**Judgement.** Agree with its verdict: a constant push is not a better bet, and as an invention it is thin. Worth keeping: the question whether adding the
*full* shift in another family raises accuracy at all over the best free setting. Every adapter idea depends on it and we have never tested it.
