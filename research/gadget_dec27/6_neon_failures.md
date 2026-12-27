# What File S Gave Llama, and Why 72.5% Still Fail

All numbers below are **MEASURED** on real files unless marked **GUESS**. Scripts in `~/.cache/rlvr_tmp/dec27_6/`:
- `analyze_S_and_loops.py`, `check_cutoffs_deep.py` (`judged_S.json.gz`, 1,004 greedy Llama+S answers)
- `build_wrong_json.py` (seed-0 samples of 80 wrong and 40 right S answers; saved in `research/gadget_dec27/6_wrong_answers.json`)
- `analyze_fit1024.py`, `deep_fit1024_stats.py` (1,024 fit-problem rollouts; RL-Llama cache is stored in Qwen3-1.7B tokens, decoded with Qwen3-1.7B and re-tokenized in Llama tokens for equal-unit counts)

Intervals are 95% Wilson intervals.

## 1. Eighty wrong answers of S (seed 0; 728 wrong total)

Overall, S gets 276/1,004 right (**27.5%** standard, **27.2%** kinder; 81.5% boxed, 18.6% cut off; Level 2: 50.5%, Level 3: 42.6%, Level 4: 20.5%, Level 5: 9.2%). Across 80 sampled wrong answers, median first-mistake position is **0.22** of answer length (IQR 0.14–0.43):

| Group | Count | Share | 95% CI | Median 1st mistake |
|---|---:|---:|---:|---:|
| Wrong plan or misread problem | 32/80 | 40.0% | 30.0–51.0% | 0.19 |
| Loops or never ends (cut off) | 23/80 | 28.8% | 20.0–39.5% | 0.16 |
| One arithmetic/algebra slip in right plan | 16/80 | 20.0% | 12.7–30.0% | 0.49 |
| An invented fact or formula | 9/80 | 11.2% | 6.0–20.0% | 0.20 |
| Right answer but marked wrong | 0/80 | 0.0% | 0.0–4.6% | — |
| Gives up | 0/80 | 0.0% | 0.0–4.6% | — |

Zero wrong answers were misgraded (**0/80**; kinder rescues 0/1,004). S never gives up: even when its own check fails (`math_train_4489`, `3583`), it still boxes a guess. Half (**51.2%**, 41/80) fail early from wrong plans or invented formulas. **20.0%** (16/80) follow a sound plan halfway before one arithmetic, sign, or counting slip (`2536_7` called 3 digits; `9984/22` as `454.36`).

## 2. Forty right answers of S (seed 0; 276 right total)

- **Sound reasoning**: **33/40** (**82.5%**, CI 68.1–91.3%).
- **Flawed or lucky**: **7/40** (**17.5%**, CI 8.7–31.9%)—5 broken proofs hitting the right number by luck (e.g., `math_train_1842` sums to `7/5` then boxes `7/15`; `3901` counts two invalid pairs as `2`), plus 2 flawed proofs saved by reading `[asy]` code (`638`) or a final check (`71`).

## 3. All 187 cut-off answers of S (18.6% of 1,004)

- **Repeat rate**: **132/187** (**70.6%**) repeat verbatim (`loop_start`); **171/187** (**91.4%**) repeat verbatim or as counter/case loops (digit-masked `loop_start`); 16/187 (8.6%) ramble without looping.
- **Loop start**: median **40.3%** of the 2,048-token cap (826 tokens; mean 44.4% / 909 tokens).
- **Right answer stated before looping**: **0/187**. Only 1/187 (`math_train_6232`) has any box or "answer is", and it boxes `12` instead of `47`. The 3 cut-offs marked right by standard `abel` grading (`4380`, `644`, `3963`) are accidental last-digit hits on unfinished formulas (`kinder` marks 0/187 right). In the 80-answer read, 22/23 cut-offs went wrong mathematically before looping.
- **Score if every loop stopped cleanly**: **27.2%** kinder (**+0.0 points**; 27.2–27.5% standard). Stopping loops rescues nothing.

## 4. Fit 1,024 problems: plain Llama vs RL Llama vs RL Qwen

All 1,024 rollouts (1,023 with gold; sampled at T=1.0, p=0.95):

| Model (prompt) | Mean/med Llama toks | Boxed | Cut off | Loop (w/ counter) | Right (own / kinder) |
|---|---:|---:|---:|---:|---:|
| Plain Llama (`abel`) | 371 / 227 | 4.5% | 3.0% | 1.3% (2.1%) | **5.3%** / **8.3%** |
| RL Llama (`abel`) | 630 / 225 | 0.0% | 21.9% | 20.1% (23.1%) | **20.5%** / **22.8%** |
| RL Qwen (`simplerl`) | 662 / 555 | 98.3% | 1.8% | 0.3% (0.9%) | **83.0%** / **83.0%** |

Reading 20 paired answers plus 20 random RL-Llama gains (`rl=1, plain=0` on `abel`):
- Normal RL did **not** add boxes (0%) or fix loops (loops jumped 1.3% to 20.1%). It stripped fake MCQ letters (`12.3%` to `7.2%`; S has `0.0%`) and forum junk (`0.7%` to `0.0%`), giving terse step-by-step algebra.
- Of 20 RL-Llama gains: **4/20** (**20.0%**, CI 8.1–41.6%) were format/stopping only (plain Llama got the right number, then wrote `"Answer: B/D"` or rambled); **13/20** (**65.0%**, CI 43.3–81.9%) were better maths (mostly Level 2–3); **3/20** (**15.0%**, CI 5.2–36.0%) were artifacts (2 cut-off last-digit hits, 1 lucky proof). Across all 1,023 problems, `kinder` rescues 31 plain Llama answers (+3.0 points; 17/190 = 8.9% of RL gains).

## 5. Key question: what S gave, what is left, what is unknown

- **Format/stopping vs better maths**: Format and clean stopping explain roughly **3–6 points** of S's apparent ~19–22 point edge over plain Llama (**GUESS**, anchored to plain Llama's +3.0 kinder rescue and RL Llama's 20% format-only gains). Most of the gain (**~13–19 points**, **GUESS**, backed by 33/40 sound proofs and Level 2/3 rates of 50.5%/42.6% vs plain Llama's 9–16%/5–9%) is **better maths**—ordered multi-step calculation on easier problems.
- **What a file could still fix**: Zero points remain in boxing (0%) or post-answer loop-stopping (+0.0 points). The cleanest fixable slice is the **20.0%** (16/80) single-slip failures—where the plan is already right—and broken self-checks. The other **~71–80%** (wrong plans, invented formulas, stuck-then-looping derivations, mostly Level 4–5) are deeper reasoning gaps.
- **What the data does NOT let us say**: Plain and RL Llama are not yet measured greedy (`T=0`) on the 1,004 judged problems (fit-1,024 used `T=1.0`), so we cannot measure S's exact greedy gain or compare S cleanly against greedy RL Llama. We also lack paired plain-vs-S answers, pre-RL Qwen SFT (`B`), and plain-Llama pass@k to separate latent from missing knowledge.
