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
