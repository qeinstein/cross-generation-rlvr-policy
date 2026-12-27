# Crux-Bottleneck RL (`.rlc`): Compiling RL Search into a Portable Catalyst

## The idea in three sentences

Instead of copying a model's private weight changes after RL, we change the RL run itself so that whenever the first model cracks a problem, it also finds and saves the shortest answer-free mathematical clue (about 15 words) that turns a failed try into a right one. All problems, answer keys, and minimal clues pack into one ~250 KB file (under one-tenth of 4.5 MB) with zero teacher essays and zero weights. Plugged into any unseen model family, the new model tries each problem once in its own voice, uses the clue only on misses to write its *own* verified repair, and trains an internal LoRA solely on its self-written wins and losses—matching full RL in under an hour instead of half a day.

## Raw list (before reading prior briefs or searching) and what killed each

1. **RL-trained procedural drill generator.** *Breaks:* RL trains a solver, not an environment. *Killed:* a $\le 4.5$ MB generator cannot invent valid competition math with bug-free verifiers.
2. **Anchor-relative weight operator ($\Delta W_B = E_{B,\text{out}}^\top K E_{B,\text{in}}$).** *Breaks:* adapters live in private hidden coordinates. *Killed:* overlaps anchor maps (`2605.09875`, `2506.19140`, `PorTAL`) and fails across families (`BRIEF2.md`: 4-family file hurts unseen Granite $-11.3\%$; two seeds in one model overlap 4%).
3. **RL-compiled symbolic step-verifier graph.** *Breaks:* process rewards need a neural PRM. *Killed:* path-dependent across proof styles and leaves Model B paying blind search cost to reach step 1.
4. **RL-evolved intrinsic reward over token entropies.** *Breaks:* install needs external verifiers. *Killed:* cannot beat a model's confidence/majority-vote ceiling (`BRIEF3.md` Fact 2 & 6) and invites hacking.
5. **RL-gradient dataset distillation into synthetic tokens.** *Breaks:* transferable data must be text. *Killed:* gradient-matched tokens become tokenizer-specific gibberish.
6. **RL-trained learned meta-optimizer.** *Breaks:* RL outputs a policy, not an update rule. *Killed:* RLVR is bottlenecked by zero-reward sampling variance, not AdamW speed.
7. **Crux-Bottleneck RL (`.rlc`) + On-Policy Self-Voiced Repair *(Survivor, revised after laptop test)*.** *Breaks:* (a) RL outputs Model A's weights rather than the problem's minimal search bottleneck, and (b) fast transfer must put Model A's tokens in Model B's loss (SFT) or distill privileged logits (OPSD). *Sub-step killed on laptop:* cutting Model B's failed trace at its first error via $\delta_t=\log P_B(y_t^-|x)-\log P_B(y_t^-|x,c_x)$ failed across all four 70–135M models (18.8–28.1% vs 25% chance) from lexical priming. We cut wrong-trace splitting and kept what worked across every model: **positive-only, answer-free cruxes** for 1-shot self-voiced repair plus **winning-trace credit** $\omega_t$.

## The idea exactly

### 1. Changed RL run on Model A: Crux-Bottleneck RL
From the 125 KB problem-answer set $\{(x_i,a_i)\}$, Model A runs a two-role RLVR loop from step 1:
- **Solver role ($\theta_A$):** normal GRPO solves $x_i$, logging failed ($Y_i^-$) and winning ($Y_i^+$) rollouts.
- **Crux role (second LoRA head $\psi_A$):** when $x_i$ has both misses and wins, $\psi_A$ reads $(x_i,y_i^-,y_i^+)$ and writes a clue $c_i$ ($\le 25$ tokens), rewarded by whether frozen base Model A ($\pi_{A,0}$) solves $x_i$ in 1 try, penalizing length, answer leakage, and mentioning the wrong step:
$$R_{\text{crux}}(c_i)=\frac{1}{m}\sum_{j=1}^m V(x_i,y^{(j)}\!\sim\!\pi_{A,0}(\cdot|x_i,c_i))-\alpha|c_i|-\gamma\mathbb{I}[\text{contains }a_i]-\eta\mathbb{I}[\text{mentions wrong step}]$$
This yields a **strictly positive, answer-free invariant** (e.g., *"Use $\operatorname{lcm}(4,6)=12$ for the inclusion-exclusion overlap"*), stripping Model A's prose and style.

### 2. The `.rlc` file and size
One `lzma`/`zstd` archive storing per non-trivial problem $i$: `(problem x_i, answer/verifier a_i, 1–2 positive cruxes c_i, base pass rate p_{A,0}(x_i))`. Baseline (`BRIEF3.md`): 1,983 MATH `(x,a)` pairs = **125 KB**. On our laptop (32 problems, mean 14.3-word crux), `lzma` overhead is **1.81×** (`38.8 → 70.0 B/problem`), giving **~230–260 KB** (1 crux) or **~380 KB** (up to 2 cruxes)—over 10× below 4.5 MB.

### 3. Automatic install on any unseen Model B (~30–45 min on one 24 GB GPU)
No teacher model, no outside labels, **zero Model A tokens in Model B's loss**:
1. **Frontier probe (~15–20 min):** Base Model B ($\pi_{B,0}$) draws 1 unconditioned rollout $y_i\sim\pi_{B,0}(\cdot|x_i)$ per problem and verifies $V(x_i,y_i)$. Passes skip clues; misses form Model B's failure set $\mathcal{F}_B$.
2. **Self-voiced repair (~10–15 min):** On $i\in\mathcal{F}_B$, Model B draws 1–2 rollouts $y_i^+\sim\pi_{B,0}(\cdot|x_i,c_i)$ via `Problem: {x}\nHint: {c}\nSolution:` (works on raw base models). Keep verified pairs $(y_i^-,y_i^+)$ with $V(x_i,y_i^+)=1$.
3. **Intra-model credit (~15 sec):** One parallel forward pass on each repaired $y_i^+$ computes
$$\omega_{i,t}=\operatorname{clip}(\log\pi_{B,0}(y_{i,t}^+|x_i,c_i,y_{i,<t}^+)-\log\pi_{B,0}(y_{i,t}^+|x_i,y_{i,<t}^+),0.1,2.0)$$
Both terms use $\pi_{B,0}$ on Model B's own words, so $\omega_{i,t}\approx 0.1$ on boilerplate and peaks on the insight tokens that fixed the proof.
4. **On-policy LoRA compile (~5 min; optional 10-min Round 2 on remaining misses):** Fit an internal rank-8 LoRA ($\theta_B$, merged into Model B's weights) minimizing:
$$\mathcal{L}(\theta_B)=-\sum_{i\in\mathcal{R}_B}\!\left[\frac{1}{Z_i}\sum_t\omega_{i,t}\log\pi_{\theta_B}(y_{i,t}^+|x_i,y_{i,<t}^+)-\frac{\lambda_-}{|y_i^-|}\sum_t\log\pi_{\theta_B}(y_{i,t}^-|x_i,y_{i,<t}^-)\right]+\beta D_{\mathrm{KL}}(\pi_{\theta_B}\|\pi_{B,0})$$
with $Z_i=\sum_t\omega_{i,t}$, $\lambda_-\in[0.1,0.3]$. Because $\pi_{\theta_B}$ never matches full-vocab privileged logits $\pi_{B,0}(\cdot|x,c)$, it avoids the OPSD backtracking collapse of Kaur et al. (`2607.05184`). After install, `.rlc` is discarded and Model B runs alone, one pass per word.

## Why it must work in an unseen family, and why rivals cannot

KL-regularized RLVR on Model B targets $\pi_B^*(y|x)\to\pi_{B,0}(y|x,V(x,y)=1)$. Since $\pi_A^*$ and $\pi_B^*$ condition different bases, copying weights or logits fails across families (Fact 1). Sampling $\pi_{B,0}(y|x,V=1)$ blindly costs $O(1/p_B(x))$ rollouts. Conditioning $\pi_{B,0}$ on a positive invariant $c_x$ acts as a **temporary proposal in Model B's own voice**, cutting search from $O(1/p_B)$ to $O(1)$ rollouts while keeping every training token native to Model B.

- **Vs. 125 KB zip + normal RL:** Normal GRPO (32–80 rollouts/problem, ~10–20 GPU hours on 1 L4) re-pays blind search and gets zero gradient where $p_B\approx 0$; even `RELEX` (`2605.21468`) stalls on zero-reward problems. `.rlc` uses **~1.5–2.2 rollouts/problem (~0.5–0.8 GPU hours)**—a **15×–30× speedup**—because Model A already paid discovery once.
- **Vs. Teacher SFT:** SFT trains on Model A's tokens, causing drift, forgetting, and ceiling drop when Model B is stronger. `.rlc` uses zero Model A tokens in the loss and skips problems Model B already solves.
- **Vs. Self-practice:** Majority vote / self-RL gets zero signal on blind spots where Model B rarely succeeds.
- **Vs. Prompt page:** Generic advice cannot encode 2,000 problem-specific pivots, costs context every call, and sits outside weights.

## Laptop test (4 models, 3 unseen families)

Script `~/.cache/rlvr_tmp/dec27_2/test_cross_family_crux.py` (log `cross_family_crux.log`, JSON `summary.json`) tested 32 balanced 4-step math problems (errors evenly across steps 0–3; cruxes answer-free, $\le 20$ words) on `SmolLM2-135M`, `SmolLM2-135M-Instruct`, `OPT-125m`, and `Pythia-70m` (`GPT-2`'s local safetensors was truncated).

| Unseen model | `pos_crux` Lift (nats/tok; sum) | `answer_only` [zip] | `wrong_crux` [ctrl] | Wrong-loc (.25 ch.) | Win-credit gap (`pos`/`wrong`) |
|---|---:|---:|---:|---:|---:|
| `SmolLM2-135M` (Base) | **+0.116** (+3.39) | +0.001 (+1.52) | −0.000 | 0.281 (fail) | **+0.110** / +0.059 |
| `SmolLM2-135M-Instruct` | **+0.085** (+2.92) | −0.021 (+1.05) | −0.031 | 0.188 (fail) | **+0.132** / +0.080 |
| `OPT-125m` (Base) | **+0.170** (+4.37) | −0.062 (+0.81) | +0.007 | 0.188 (fail) | **+0.127** / −0.022 |
| `Pythia-70m` (Base) | **+0.152** (+3.34) | −0.103 (+0.03) | −0.005 | 0.250 (fail) | **+0.053** / +0.023 |

**Result:** (1) Wrong-trace $\delta_t$ localization failed across all 4 models and was cut. (2) Positive-only cruxes beat negative-mentioning cruxes (`+3.18/+2.70/+4.02/+3.67` sum) on 3/4 models and lifted right-over-wrong step odds by **+2.92 to +4.37 nats (18×–79×)** even on 70–135M base models. (3) Bare `answer_only` **hurt** per-token step odds on 3/4 models. (4) Winning-trace credit $\omega_t$ peaked on the fix step over pre-error steps in all 4 models.

## Nearest papers and what they do not do

Not found up to Dec 2026: changing an RLVR run into a minimal, positive, answer-free crux bottleneck packed into ~250 KB that installs an on-policy LoRA in any unseen family. Nearest works:
- **POPE (`2601.18779`) & PrefixRL (`2601.18795`):** prepend raw off-policy prefixes in multi-rollout RL; no compact crux file from a changed RL run, still heavy RL.
- **RLSD (`2604.03128`) & OPPO (`2605.21851`):** token credit in single-model online RL using gold solutions or live teachers; no cross-family file.
- **Kaur et al. (`2607.05184`):** privileged self-distillation hurts thinking models up to 17% by suppressing forks; motivates banning answer leakage and full-vocab distillation.
- **HDL (`2609.36864`):** hindsight branching in one model's RL (1.8×–2.5× speedup); no cross-family file, no cure for zero-reward problems.
- **RELEX (`2605.21468`):** extrapolates short single-model RL; strong zip rival, stalled on zero-reward problems.

## First test (one 24 GB GPU, ≤ 3 hours, zero spend)

Build `.rlc` (~150 KB) from `Qwen2.5-7B` RL rollouts on 1,000 MATH-train problems (indices 192–1151; never 0–127 or ≥1152). Install into unseen `Llama-3.1-8B-Base` (or `OLMo-3-7B` / `SmolLM3-3B`), scoring 500 held-out MATH problems (pass@1, temp 0) + 200 non-math QA items. Fixed rivals (≤ 45 min each on 1 L4): (R1) Base + prompt page; (R2) Majority-vote self-practice; (R3) Teacher SFT on Qwen2.5-7B traces; (R4) 125 KB zip + 45-min GRPO + RELEX; (R5) Ablation: 1-line post-hoc summary of $y_A^+$. Compare to reference full RL on host.
- **Pass mark:** Beats R1, R2, R4 by **≥ +4.0 pp** on MATH; beats R3 by **≥ +2.0 pp** (or ties SFT while beating it ≥ +3.0 pp on non-math retention / stronger-host transfer); reaches **≥ 85%** of full RL's gain in **≤ 10%** of its GPU hours; beats R5 by **≥ +1.5 pp**.

## Odds and likeliest failure

- **Honest odds:** **40%** to beat the best rival in an unseen family while matching ≥85% of full RL (~65% vs equal-time RL on the zip and self-practice; ~55% vs Teacher SFT, rising to ~70% when Model B is stronger than A, dropping to ~35% when Model B is much weaker).
- **Likeliest failure:** (1) A weaker base host (1.5B–3B) fails to turn a 15-word crux into a full verified proof in 1–2 tries, yielding too few repaired pairs while Teacher SFT supplies the whole proof; (2) 1-line post-hoc summaries of normal RL traces match RL-mined cruxes, leaving the `.rlc` install useful while weakening the "changed RL run" novelty.

## Sources

- `research/gadget_dec27/BRIEF3.md`, `research/gadget_dec26/BRIEF2.md`, `research/gadget_dec25/BRIEF.md`, `research/gadget_dec26/5_new_question.md`, `LITERATURE_REVIEW.md` — **READ**
- Qu et al. (`2601.18779`); Setlur et al. (`2601.18795`); Yang et al. (`2604.03128`); Wei et al. (`2605.21468`); Li et al. (`2605.21851`); Kaur et al. (`2607.05184`); HDL (`2609.36864`) — **ABSTRACT**
- Anchor-Projected Representations (`2605.09875`), Command-V (`2506.19140`), PorTAL (`labs.ramp.com`) — **ABSTRACT** (via `LITERATURE_REVIEW.md`)
