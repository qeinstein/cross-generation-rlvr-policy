# Llama Cross-Family Result Check

## Numbers First
- **Recount (1,004 problems, original/kinder, 97.5% paired CI):** Matches `PREREGISTERED_LLAMA.md`. A 9.2%/14.1%; S 27.5%/27.2%; P 12.2%/11.7%; R 16.9%/25.5%. S-R: +10.6 [+7.2, +13.8] / +1.7 [-1.7, +5.0]; S-A: +18.3 [+14.9, +21.7] / +13.1 [+9.8, +16.4]; R-A: +7.8 [+4.9, +10.7] / +11.4 [+8.3, +14.4].
- **Hand-marked random 150 (seed 0):** R 48/150 (**32.0%**, 95% CI [24.7, 39.3]); S 42/150 (**28.0%**, [20.7, 35.3]); **S-R = -4.0 pp** (95% paired CI **[-12.0, +4.0]**). This seed-0 draw happened to be ~5.2 pp easier for R than all 1,004 (kinder 30.7% vs 25.5%; S 28.0% vs 27.2%).
- **Automatic marking errors (on 150):**
  - **S:** original 0/150 (0.0%), kinder 0/150 (0.0%). On all 1,004, original adds only 3 cut-off false positives over kinder (27.5% vs 27.2%).
  - **R:** original **10.0%** (15/150: 0 FP, 15 FN; misses unboxed fractions, pairs, matrices, equations, and answers before invented "Answer: C/D"). Kinder **4.0%** (6/150: 2 FP [1.3%] matching a prior line before a later mistake; 4 FN [2.7%] missing mixed `6 2/3`, "only 1 distinct solution i.e. x = 4", inverse in `y`, and `a = 1` before an echoed prompt + "Answer: D").
- **Corrected true scores on all 1,004:** **S ≈ 27.2%**, **R ≈ 27.0%–27.3%** (kinder post-stratified 27.3% [24.3, 30.6]; joint post-stratified 27.0%; difference estimator 26.8%). True **S-R ≈ -0.1 to +0.2 pp** (superpopulation 97.5% CI **[-5.1, +4.6]**). `PREREGISTERED_LLAMA.md`'s guess that R is "near 23" is wrong: kinder still under-marks R by 1.3 pp.

## Verdict
S and R are tied near 27%. "At least as good as normal RL" holds as a rough point estimate (~0 pp gap) but **does not stand as proven under the preregistered lower-bound > -3 rule** once R's marking errors are corrected.

## Overlap, Topics, and Levels
Overlap is modest. Hand-marked 150: **both 26 (17.3%), only S 16 (10.7%), only R 22 (14.7%), neither 86 (57.3%)** (Jaccard 0.41; all 1,004 kinder: 153/120/103/628). **R wins alone most on Prealgebra** (150: 9 vs 1; 1,004 kinder: 31 vs 19), where S overcomplicates or loops. **S wins alone most on Number Theory** (150: 5 vs 3; 1,004 kinder: 21 vs 12) and edges Geometry and Precalculus on 1,004. Across MATH Levels 2–5, both track closely (~50%, ~40%, ~19%, ~9%).

## Fairness and R's Prompt
- **Prompt and R behavior:** For running as intended: R uses its makers' `abel` prompt, finishes cleanly on 84.2% (median 169 tokens, p95 575), beats plain Llama by +11.4 pp, cuts cut-offs from 46.6% to 15.8%, and has no premature stop-word cuts. Against clean grading: `abel` never asks for boxes (R boxes 0.3% vs S's 81.5% from Qwen), and R keeps base Llama's invented `Answer: C/D` (16.7%) and stem echoes (14.6%), hurting R under automatic graders.
- **Length cap (2,048):** Tighter on verbose S (69/1,004 non-repetitive cut-offs, p95 1,493) than R (15/1,004; 144/159 cut-offs are loops).
- **Overlap:** R may have seen MATH-train problems in RL, favoring R.
