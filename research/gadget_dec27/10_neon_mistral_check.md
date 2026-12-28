# Mistral-7B Cross-Family Result Check

## Numbers First
- **Hand-marked random 150 (seed 0):** **R 25/150 (16.7%**, 95% CI [10.7, 22.7]; 20/54 finished, 5/96 cut off); **S 35/150 (23.3%**, [16.7, 30.0]; 35/133 finished, 0/17 cut off); **paired S-R = +6.7 pp** (95% CI **[-1.3, +14.7]**; both 12, only S 23, only R 13, neither 102). Seed 0 is slightly easier than all 1,004 (kinder 150 vs 1,004: R 14.0%/11.2%, S 22.7%/17.4%, A 10.0%/6.1%).
- **Automatic errors on 150 (total: FP / FN):**
  - **R original:** 6/150 (**4.0%**): **1 FP (0.7%**, cut-off equation), **5 FN (3.3%**: 3 unboxed finished answers, 2 cut-off decimals).
  - **R kinder:** 6/150 (**4.0%**): **1 FP (0.7%**, penultimate-line intermediate), **5 FN (3.3%**, all 5 right cut-offs).
  - **S original:** 2/150 (**1.3%**): **1 FP (0.7%**, cut-off denominator), **1 FN (0.7%**, inverse in `y`).
  - **S kinder:** 1/150 (**0.7%**): **0 FP (0.0%)**, **1 FN (0.7%**, inverse in `y`).
- **Right-but-cut-off across all 1,004 (screened then hand-read):** **R 28/702 (4.0%)**, **S 0/161 (0.0%)**, **A 8/666 (1.2%)**. (On R cut-offs, original catches 18/28 plus 10 FPs; kinder 0/28.)
- **Best estimates on all 1,004 (97.5% superpopulation paired CI):** **R 13.4%** [10.8, 16.1], **S 18.1%** [15.2, 21.3], **A 6.9%** [5.2, 8.7]; **S-R = +4.7 pp, 97.5% CI [+1.3, +8.4]** (finite-pop CI [+3.7, +6.8]; R-A = +6.5 pp [+3.6, +9.5]).
- **Combining Steps 1 and 2:** Cut-offs use exact Step 2 counts (R 28, S 0, A 8); finished answers are post-stratified by kinder using Step 1 finished truth rates (R 20/21, 0/33; S 34/34, 1/99; A 15/15, 0/46 on 61 finished items). CIs use 20,000 paired bootstrap draws over problems, calibration, and stratum flips. Alternatives agree (Step 1 only +4.1 pp; raw kinder finished + Step 2: +3.5 pp).

## Verdict
In this greedy reading, **S beats Mistral's normal RL (R) by +4.7 pp ([+1.3, +8.4])**, even after crediting every right cut-off answer.

## R's Endless Repeating
- **What loops:** Of R's 702 cut-offs, **640 (91.2%)** are verbatim line/block loops, 38 intra-line, 17 counting, and 7 non-looping long answers. Loops start early (median 329 pre-loop characters), mostly stuck mid-solution or repeating a wrong answer; only 28/702 (4.0%) reached the right answer first.
- **Does R stop when right?** Mostly yes: cut-off share is **20.8% among right answers** (28/134.7; 5/25 = 20.0% on 150) vs **77.5% among wrong answers** (674/869.3; 91/125 = 72.8% on 150). Finished R answers are short (median 127 tokens, 35.3% right); cut-offs climb with difficulty (53.8% Level 2 to 83.4% Level 5).
- **Published model vs settings:** Plain Mistral A loops nearly identically under greedy decoding (**66.3%**; 486 shared cut-offs with R), while S (16.0%) inherits Qwen's boxed stop habit (84% boxed vs 0% for A/R). Trainer/vLLM bfloat16 NLLs match to 0.001/token on A/S/B, and R beats A by +6.5 pp to reach 13.4%—close to its makers' 15.8% sampled score. **Not shown here:** whether sampling rescues many of R's 674 wrong cut-offs (shifting S-R), or whether bfloat16 vs float32 affects R's loops.
