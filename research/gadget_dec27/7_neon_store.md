# What Should the Small File Store Instead? (Agent 7, 2026-12-27)

## The idea in three sentences

Nothing survives both bars: beating 1,024 plain RL answers by 3 points in any family AND being unpublished enough for a top-venue oral. Real counts show why plain answers (`S`, 27.5% in Llama-3.1-8B) leave easy points behind—27.4% of their training tokens are wrong answers, and they force Llama into a 3.6× longer foreign essay style—but every clean fix (dropping wrong answers, pruning bloat, trimming mastered or alien tokens, contrastive failures, student-matched selection) is published in 2025–2026. The closest piece not found verbatim is a **base-cancelled multi-trace file**, where each host picks among stored verified RL answers by the ratio of its own base bits-per-byte to the source base bits-per-byte, but its unpublished step alone has poor odds of beating published rivals or passing review as original.

## The raw list and what killed each

Eight ideas from different starting places were written before searching. All eight died on real counts or 2025–2026 papers:

1. **RL-delta token-weighted SFT.** *File:* verified RL answers plus 1 byte/word of source RL shift ($\log\pi_{\text{RL}}-\log\pi_{\text{base}}$). *Host:* span-mapped weighted rank-1 SFT. *Killed:* cross-family RL token shifts agree only 6.2% beyond sharpening (`2_CHECK.md`). Qwen2.5-7B-Base already solves Level 2–3 math that Llama-3.1-8B-Base (5.6% strict, MEASURED) cannot; zeroing low-shift tokens deletes Level 2–3 math Llama needs. Host-only `TrimSFT` (2609.09707) and `SCALE` (2609.33463) are published with zero extra bytes.
2. **Matched RL failure-to-fix pairs ("Fork-DPO").** *File:* shared prefix, winning RL suffix, losing base suffix. *Host:* suffix DPO + SFT. *Killed:* Qwen and Llama fail differently—same wrong box **0 of 15** times on 1,023 fit problems (MEASURED). Pairs double backward tokens, halving steps in 9 min. `cDPO` (2411.19943) and negative-trace SFT (2601.04992) are published.
3. **Prefix-masked RL recovery traces.** *File:* failed base prefixes continued to a verified fix by the RL model, loss 0 on the bad prefix. *Host:* 9-min rank-1 SFT. *Killed:* masked-prefix backtracking SFT and `SPLICE` (2610.13996) are published; `SCOUT` (2609.38360) shows RL continuations degrade on off-policy prefixes.
4. **Stripped math skeletons.** *File:* verified answers stripped of prose (`1. **...**`, `\(...\)`) to fit 3× more problems. *Host:* rank-1 SFT. *Killed:* `LIMOPro` (2505.19187) already prunes low-importance steps (-3–41% tokens, +0.9–6.6% accuracy).
5. **Host-adaptive frontier bank (4.5 MB).** *File:* ~10,000 verified RL answers across difficulties. *Host:* 1 forward pass picks 1,024 frontier problems, then SFT. *Killed:* at 4.5 MB, plain SFT trains 1 epoch on ~3,072 verified answers in 9 min; student-matched selection is published (`ReDiST`, 2610.23831).
6. **Host-voice context distillation.** *File:* verified RL answers put in context while the host distills prompted logits onto its own rollouts. *Killed:* published as `OPCD` (2602.12275), exceeds 9 min on one 24 GB GPU, and raw base Llama-3.1-8B follows in-context traces poorly.
7. **Dataset distillation into synthetic traces.** *File:* ~500 bilevel-optimized traces. *Killed:* continuous distillation cannot cross tokenizers; discrete sets are `LIMO` (2502.03387) and `s1` (2501.19393); survey `2504.14772` notes cross-architecture transfer remains open.
8. **Cross-family RL replay buffer.** *File:* archived rollouts, rewards, aligned log-probs. *Killed:* `Mutual RL` (2605.07244) aligns cross-family RL log-probs via a Tokenizer Heterogeneity Layer; experience replay is published (`2604.08706`).

## The idea exactly (nothing survives; closest runner-up)

I recommend **stopping the search for a novel portable math-trace format**. Weights, activations, and next-token shifts fail across unseen families (`BRIEF6.md`), leaving text as the only working carrier—and text reasoning distillation is saturated.

The closest runner-up whose exact pairing was **not found** in the literature is **Base-Cancelled Multi-Trace Selection**:

- **Saved by the RL run:** For 1,024 solved problems, keep up to $K=4$ verified right rollouts $y^{(k)}$ from the rollout group plus one float each: source base bits-per-byte $b_1(y^{(k)}) = -\frac{1}{|y^{(k)}|_{\text{bytes}}}\log\pi_{M_1^{\text{base}}}(y^{(k)}\mid x)$.
- **File size:** `(problem, y^(1..K), b_1^(1..K))`, LZMA: **~1.1 MB** (GUESS, scaled from 0.278 MB MEASURED for 850 verified answers).
- **Install on one 24 GB GPU (~9 min, GUESS):**
  1. *Host scoring (~2.5 min):* One forward pass of frozen host $M_2$ over all $K$ candidates gives $b_2(y^{(k)}) = -\frac{1}{|y^{(k)}|_{\text{bytes}}}\log\pi_{M_2^{\text{base}}}(y^{(k)}\mid x)$.
  2. *Selection (~1 s):* Per problem, pick $\arg\min_k\, b_2(y^{(k)}) / b_1(y^{(k)})$. Because both terms are string NLL per UTF-8 byte, this is tokenizer-free, crosses any unseen family, and cancels prose predictable to both bases.
  3. *Adapter fit (~6.5 min):* Fit a rank-1 LoRA on all 7 linear layers of $M_2$ via `fit_rank1_offline_sft` (2 epochs on the 1,024 chosen traces). The adapter sits inside $M_2$, which then runs alone.

## Counts from real data

All counts **MEASURED** via `~/.cache/rlvr_tmp/dec27_7/` (`inspect_data.py`, `deep_analysis.py`, `measure_hypotheses.py`, `measure_nll_anatomy.py`, `check_bpb_cancel.py`):

- **File sizes:** 1,024 raw Qwen-RL prompts + answers = **0.380 MB** LZMA (answers only: 0.325 MB); 850 verified right answers = **0.278 MB**.
- **Wrong-token tax (`S`, 1,023 graded fit problems):** Qwen-RL is right on 83.1% (mean 579 tok) and wrong on 16.9% (mean 1,073 tok). Wrong answers are **185,680 / 678,134 = 27.4%** of `S`'s training tokens. Level 5 is 39.8% of all tokens (45.4% wrong).
- **Dialect overwrite (`S` on 1,004 held-out problems vs. 1,023 fit caches):**

| Metric (MEASURED) | Qwen-RL | Llama-Base | Llama-RL | `S` (test) |
|---|---:|---:|---:|---:|
| Strict / Kinder right (%) | 83.1 / 83.1 | 5.6 / 8.2 | 21.1 / 22.7 | 27.5 / 27.2 |
| `\(...\)` / `$...$` (%) | 100.0 / 1.0 | 7.5 / 65.8 | 7.8 / 61.4 | 100.0 / 1.1 |
| Numbered steps / `\boxed` (%) | 97.2 / 98.3 | 31.6 / 4.5 | 4.4 / 0.0 | 97.3 / 81.5 |
| Mean tokens (right / wrong) | 579 / 1,073 | 211 / 387 | 154 / 860 | 493 / 1,094 |
| Cut off at 2,048 tokens (%) | 0.1 | 3.0 | 21.6 | 18.6 |

- **Math crosses; prose does not (220 both-right problems):** Qwen-RL is **3.57×** longer (median) than Llama-RL (trigram Jaccard 0.073), yet **77.4%** of Llama-RL's non-prompt numbers appear in Qwen-RL.
- **Cross-family loss (60 right Qwen-RL answers, `SmolLM2-135M`):** Foreign 135M base matches **75.6%** top-1 (53.6% NLL < 0.25; Llama-8B epoch-1 NLL is 0.309, `q4_sft_s42.json`). Words take **51.4%** of loss and LaTeX **13.0%**, vs. **14.0%** on numbers. For `SmolLM2-135M-Instruct` minus base, `Corr(base_nll, shift) = +0.196`, and 35.3% of top-20% NLL tokens have shift <= 0.
- **Base-cancellation (40 both-right Q vs. LR pairs):** Raw BPB prefers wordy Qwen in `Pythia-70m` (62.5%, 0.728 vs. 0.834) and `SmolLM2-135M` (55.0%, 0.401 vs. 0.423). `Smol/Pythia` flips to concise Llama-RL on **72.5%** of pairs (0.518 vs. 0.553).

## Nearest papers

- **`LIMO` (2502.03387), `s1` (2501.19393), `LIMOPro` (2505.19187):** ~1,000 curated/pruned traces; *not found:* host/source base ratio selection.
- **`TrimSFT` (2609.09707), `SCALE` (2609.33463):** host-only logit-gap trimming and signed entropy LoRA gating; *not found:* source RL metadata.
- **`ReDiST` (2610.23831):** student-matched candidate trace ranking; *not found:* dividing out source base BPB.
- **`iw-SFT` (2507.12856), `Mutual RL` (2605.07244), `OPCD` (2602.12275), `SPLICE` (2610.13996):** density-ratio SFT, cross-family RL replay (THL), on-policy context distillation, failed-trace repair; *not found:* 9-min single-file install without online RL or generation.

## First test (<= 3 h on one 24 GB GPU; only if checking the runner-up)

With public `Qwen2.5-7B-SimpleRL-Zoo`, `Qwen2.5-7B-Base`, `NousResearch/Meta-Llama-3.1-8B`, the 1,024 fit problems, and greedy judging on the 1,004 held-out problems (`problems_llama.json`, both markings):

1. **Build file (~40 min):** Sample 8 rollouts/problem ($T=0.7$) from `Qwen2.5-7B-SimpleRL-Zoo`, keep up to 4 verified right ones, score $b_1$ with `Qwen2.5-7B-Base`.
2. **Five 9-min rank-1 installs (~45 min):** **R1** raw 1,024 answers (`S`, 27.5%); **R2** 1,024 verified right answers; **R3** shortest verified + `TrimSFT`; **R4** size-matched 1 epoch on ~3,072 verified answers; **Test** $b_2/b_1$ selection (2.5 min score + 6.5 min fit).
3. **Judge 4 new adapters (~60 min).** Total ~2.5 h.
4. **Pass mark:** Test beats **R1 by >= +3.0 pts** AND **R2, R3, R4 by >= +2.0 pts** (95% CI > 0 under both markings).

## Odds and likeliest failure

- **Beats raw 1,024 plain answers (`R1`) by >= 3 points:** **45%** (mostly from published wrong-answer filtering).
- **Beats verified + concise + `TrimSFT` (`R2`/`R3`) by >= 3 points:** **5%**.
- **Reviewers call it new:** **8%**.
- **Likeliest failure:** All $K=4$ Qwen-RL rollouts share Qwen's `\(...\)` essay style (100% in our cache), leaving $b_2/b_1$ little to separate while 2.5 min of scoring costs an epoch of training.

## Sources

`LIMO` (2502.03387), `s1` (2501.19393), `LIMOPro` (2505.19187), `DD+KD Survey` (2504.14772), `ALM` (2503.20083), `iw-SFT` (2507.12856), `cDPO` (2411.19943), `Learning from Mistakes` (2601.04992), `OPCD` (2602.12275), `Experience Replay` (2604.08706), `Mutual RL` (2605.07244), `TrimSFT` (2609.09707), `SCALE` (2609.33463), `SCOUT` (2609.38360), `SPLICE` (2610.13996), `ReDiST` (2610.23831) — all **ABSTRACT**.
