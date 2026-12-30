# Lane 4: Carrying the Decisions & Late-2026 Novelty Sweep

## Part A: Carry the Decisions

### 1. Verdict
**Test it cheaply first (one ~16-hour kill-gate on 1× RTX 3090), then drop the lane if it fails.** RL's *where* is universal and predictable without the RL model (~0.95 AUROC from base entropy), but *which* token fixes an error is largely host-specific content and calibration; only a vocabulary-free, install-calibrated Sequential Monte Carlo (SMC) controller has a realistic—though slim (~20%)—path to beating free `Power-SMC + Opening-Cue` rivals at equal tokens on an unseen family.

---

### 2. The One Best Idea: `SysID-SMC` (System-Identified Learned-Potential Fork-SMC)

**Exact unsolved obstacle.** Base models already expose *where* RL intervenes (top 1–10% high-entropy forks, 0.94–0.98 AUROC without the RL model), yet *which* token or transition fixes an error depends on each host's calibration, vocabulary, and pretraining cues (cross-base gain correlation $\rho=0.25$); hence surface-string controllers fail on unseen families, fixed reflective-token rules hurt accuracy, and existing cross-family controllers require a 1–4B LLM, fail on raw base models, or lose to equal-compute sharpening.

**Would multi-host outcome-RL repeat our output-only net's failure? (Part A.3)**
- *Same failure:* Our 1.5M output-only net closed 13.4% of one teacher's shift on one host. A ≤4.5 MB net lacks math knowledge, so it cannot choose `x=3` over `x=5` at content forks (74.7% of RL replacements in `2610.24663` Table 4 are wording/content, 2.2% numbers). Training a token-string net with RL still risks memorizing training-host cues (`Alright` vs `Okay`) that fail on unseen bases like Llama-3.1 (`2610.06851`).
- *Different experiment:* Copying all-token logit shifts forces a tiny net to mimic teacher phrasing across 96% irrelevant tokens. Multi-host outcome-RL drops shift imitation entirely and optimizes *only* sparse, high-leverage control actions (when to sharpen, branch, re-check, or stop) for right answers.
- *Decision:* Outcome-RL over **token strings** repeats our failure on unseen families; outcome-RL over a **vocabulary-free dynamics controller** paired with **unsupervised install-time plant identification** (adaptive control) is genuinely different.

**Shipped file (~410K params, ~0.82 MB fp16; zero texts, zero vocabulary, zero host weights).**
1. **Trajectory Dynamics Encoder** $h_t = \mathrm{GRU}_\theta(z_t, h_{t-1})$ (2 layers, $d=128$, ~265K params) taking a 14-dim invariant vector $z_t$:
   - CDF-normalized base entropy $\tilde{H}_t=\hat{F}_H(H_t)$, top-1/top-2 margin $\tilde{m}_t=\hat{F}_m(m_t)$, chosen-token surprisal $\tilde{s}_t=\hat{F}_s(-\log p_0(y_t)) \in [0,1]$;
   - Window-$16$ rolling mean, slope $\Delta\tilde{H}_t$, variance $\sigma_{\tilde{H}}$, and exact token-ID 4-gram repetition rate $r_t$;
   - 5 character-class flags of the emitted token (newline/break, punctuation, digit, math operator `=+-*/^`, LaTeX/boxed marker) + progress $t/T_{\max}$ and steps since last fork.
2. **Control & Potential Heads** (2-layer MLPs, ~145K params):
   - Dynamic inverse temperature $\alpha_t = 0.5 + 4.5\,\sigma(w_\alpha^\top h_t) \in [0.5, 5.0]$;
   - Branch gate $g_t^{\text{fork}}=\sigma(w_f^\top h_t)$ and recheck gate $g_t^{\text{chk}}=\sigma(w_c^\top h_t)$;
   - Block SMC potential $\psi_\theta(h_t^{(i)}, \Delta z_t^{(i)}) \in \mathbb{R}$, where $\Delta z_t^{(i)}$ compares particle $i$ against siblings (mean $\tilde{H}$, entropy drop $\tilde{H}_{\text{start}}-\tilde{H}_{\text{end}}$, length ratio, repetition, premature-stop flag).

**Install step (~2 min on 1× RTX 3090; forward-pass only, ZERO gradients/labels/verifiers/teacher).**
On 32 unlabeled math prompts (16 short rollouts each from the unseen host):
1. **CDF Plant-ID:** Fit 100-bin empirical CDFs $(\hat{F}_H, \hat{F}_m, \hat{F}_s)$ mapping any host's logit calibration onto $[0,1]^3$.
2. **Native Anchor Discovery (extending `2610.06851`):**
   - *Opener* $c_{\text{open}}^*$: top-20 beam opening minimizing mean final-answer entropy $H(A \mid c)$ across rollouts.
   - *Mid-trace recheck cue* $c_{\text{check}}^*$: among top-10 tokens appearing after `=` or `\n\n` at high-entropy forks ($\tilde{H}_t>0.90$), pick the one minimizing post-fork answer entropy $H(A \mid \text{prefix}, c)$ while extending length $\ge 20\%$ (blocking premature-stop tokens). If none lowers $H(A)$ by $\ge 0.1$ bits (e.g. Llama-3.1), set $c_{\text{check}}^*=\emptyset$.

**Runtime decoding (batched $P=2$ particles, block $B=32$; ~1.5–1.8× total tokens, matching `Power-SMC`).**
Start with $c_{\text{open}}^*$ if found. At step $t$, sample from $q_t(v) \propto p_0(v\mid y_{<t})^{\alpha_t}$. If $g_t^{\text{chk}}>\tau_{\text{chk}}$ and $c_{\text{check}}^* \in \mathrm{Top}\text{-}8(p_0)$ (strictly on-manifold, avoiding hard-rule crashes in `2610.24663`), add $\delta_{\text{chk}} = 2.0\,g_t^{\text{chk}}$ to $\log p_0(c_{\text{check}}^*)$. At block boundaries where $\max_{s\in\text{block}} g_s^{\text{fork}} > \tau_{\text{fork}}$, run $P$ parallel $B$-token continuations and resample with weights:
$$\log w_t^{(i)} = (\alpha_t - 1)\,\overline{\log p_0}(b_t^{(i)}) + \psi_\theta\!\big(h_t^{(i)}, \Delta z_t^{(i)}\big)$$

**Training.** Train $\theta$ once via GRPO jointly across 4 diverse frozen base families (`Qwen3-4B-Base`, `Llama-3.2-3B`, `OLMo-3-7B`, `Gemma-2-2B`, leaving a 5th unseen) on 2,000 verifiable MATH-train problems, rewarding exact correctness minus $\lambda \cdot (\text{total\_tokens}/T_{\text{base}})$.

**Novelty check (searched learned SMC potentials, CDF-normalized controllers, unsupervised mid-trace cues).** *New in one sentence:* `SysID-SMC` is the first sub-megabyte, vocabulary-free recurrent controller pairing label-free install-time plant ID (empirical CDFs + native opener/recheck cues) with a multi-host outcome-RL neural SMC potential and adaptive sharpening schedule. *Nearest papers:* `Power-SMC` (`2602.10273`) and `EGPS` (`2606.09926`) use a fixed likelihood potential $p_0^\alpha$ with no learned cross-family policy or recheck action; `Token cues` (`2610.06851`) acts only at token 0 with no controller; `RLoT` (`2505.14140`) and `MetaCtrl` (`2609.37304`) require instruct rubric self-scoring or a 4B LLM on already-RL-trained models.

---

### 3. Closest Published Work (Part A.1, A.2, and A.4)

**A.1 Concentration & predictability across families.**
Four papers confirm extreme sparsity: `What RL Brings to Reasoning` (`2610.24663`) recovers **90.5%** of AIME pass@1 gain (10.00→18.44 vs 19.32% RL) and **106.6%** on MATH-500 (Qwen3-4B-Base; similar on Qwen3-8B, Llama-3.2-3B) by borrowing RL's greedy token at **~4.0%** of positions. `ReasonMaxxer` (`2605.06241`) finds 1–3% of tokens drive RL gains (within base top-5); `Sparse but Critical` (`2603.22446`) recovers AIME24/25 gains with 1.5–7.8% of RL tokens (Qwen2.5/Qwen3/Mistral); `Beyond the 80/20 Rule` (`2506.01939`) localizes RLVR to top-20% high-entropy forks.
*Predictable without RL?* **Where: yes**—base-only entropy/margin locate top-10% high-KL sites at **0.94–0.96 AUROC** (`2610.24663` Table 12; 0.969–0.980 with a 6-feature gate), and `2612.00364` (Qwen/Gemma/Llama) shows top-20% uncertain sites recover 67–85% of GSM8K gain (even random weight noise hits the same sites, Spearman 0.71–0.87). **Which token: no**—base top-2, base-greedy, and fixed `"Wait"`/`"Re"` rules fail (`2610.24663` Table 5: hard rules drop >5 pp below base). **Same across families: no**—`What Will Post-Training Fix?` (`2610.04978`) finds per-problem RL gains correlate at ~0.9 within one base, but only **$\rho=0.25$** across two bases.

**A.2 Cross-family controllers.**
- `RLoT` (`2505.14140`): **2,566-param** (~5 KB) Dueling MLP selecting 5 logic blocks; transfers across Qwen2.5-14B-Instruct, Llama-3.1-8B-Instruct, GPT-4o-mini (+0.34 to +5.20 pp over CoT-SC on MATH, Table 3). *Fairness catch:* instruct-only (needs 7-axis rubric self-scoring) and runs 3 self-consistency trails (~3–8× single-pass tokens, matching CoT-SC, Table 13).
- `rSIM` (`2512.08300`): **1B–3B** Llama or **1.5B** Qwen planner (2–6 GB); Qwen2.5-1.5B plug-in lifts Llama-3.3-70B MATH 77.0→83.7 (+6.7 over ZeroCoT, Table 1). *Fairness catch:* uses **3.5–4×** more tokens than ZeroCoT (780–901 vs 222–247, Table 3), with no equal-token or majority-vote control.
- `MetaCtrl` (`2609.37304`): **4B LLM** (`Qwen3-4B-Instruct`, 8 GB) trained on `DeepSeek-R1-Distill-Qwen-7B` transfers unchanged to unseen `DeepSeek-R1-Distill-Llama-8B` (MATH-500 87.6→89.0, GPQA 26.3→37.4) while cutting tokens 43–67%. *Catch:* 1,800× over budget and regulates already-RL-trained LRMs, not base models.
- `CMC` (`2410.17599`) & `IVL` (`2410.21027`): 15M–7B output nets; cross-vocabulary needs multi-host training, no RL math gains shown.

**A.4 Free rivals on 1–8B base models (MATH-500).**

| Free rival | Published MATH-500 gain (1–8B base) | Extra compute | Source |
| :--- | :--- | :--- | :--- |
| **Low-temp ($\tau=0.25$/greedy)** | Qwen2.5-Math-7B 49.6→69.0 (+19.4); Qwen2.5-7B 49.8→62.8 (+13.0); Phi-3.5-mini 40.0→47.8 (+7.8); Qwen3-4B 71.1→71.8 | **1.0×** | `2510.14901`, `2610.24663` |
| **Good prompt** | Qwen3-4B-Base RL-Zero→Boxed: 43.6→54.9 (+11.3) | **~1.0×** | `2610.06851` |
| **Opening token cue** (min-$H$) | OLMo-3-7B 42→78 (+36, beats RL 75); Qwen3-4B 54.9→71.5 (+16.6); **Llama-3.1-8B ~0** | **~1× samples** (1.4–2× tokens) + 30-prompt search | `2610.06851` |
| **Power sampling (`Power-SMC`/`EGPS`)** | Qwen2.5-Math-7B 49.6→**76.2** (+7.2 over low-temp; MH 74.8); Phi-3.5-mini →**51.6**; Qwen3-4B 71.1→73.5 (**0 on AIME**) | **1.44–3.25×** (`Power-SMC`), **~1.5–2×** (`EGPS`), 16–28× (MH) | `2510.14901`, `2602.10273`, `2606.09926`, `2610.24663` |
| **Majority vote / `BoN` / `TTRL`** | Qwen2.5-Math-7B `BoN-32` 68.4, `Maj@64` 66.4; `TTRL` (self-RL on `Maj@64`) Qwen2.5-Math-1.5B 33.0→80.0 (+47) | **8–64×** | `2601.21590`, `2504.16084`, `2610.20898` |

**Hardest free rival at equal compute:** **`Opening-Cue + Power-SMC` (or `EGPS`)** at 1.5–2× tokens—zero file, zero labels, capturing nearly all gain available from base confidence and pretraining priors (failing mainly on cueless bases like Llama-3.1 and hard AIME problems).

---

### 4. Cheapest Test That Could Kill It
Train `SysID-SMC` (~410K params) with GRPO on 3 frozen bases (`Qwen3-1.7B-Base`, `Llama-3.2-3B`, `Gemma-2-2B`) over 1,000 MATH-train prompts; hold out **`OLMo-3-7B`** (cue-rich) and **`Granite-3.3-2B` or `Llama-3.1-8B`** (cue-poor) strictly unseen. Compare at **matched total generated tokens** (~1.6× single-pass) against `Opening-Cue + Low-Temp`, `Opening-Cue + Power-SMC`, and token-matched `Maj@k`.
- **Pre-registered pass mark:** Beat the strongest equal-token free baseline by **$\ge +3.0$ pp on MATH-500** (positive on both unseen families) **and $\ge +2.5$ pp on AIME24+25**, with $\psi_\theta$ beating fixed `Power-SMC` by $\ge +2.0$ pp. Otherwise kill the lane.
- **Compute (1× RTX 3090):** ~2 min install per unseen host; ~14 GPU-h training + ~2 GPU-h eval = **~16 GPU-hours**.

---

### 5. Most Likely Way It Fails & Honest Chance
**Most likely failure:** **Information ceiling of vocabulary-free telemetry.** Because 74.7% of RL's winning edits are content/wording and constraint numbers (`2610.24663` Table 4), when an unseen host makes a *confident* arithmetic/logic slip, sibling SMC particles look dynamically identical—collapsing `SysID-SMC` to a minor +0.5–1.5 pp tweak over `Power-SMC`.
- **Honest chance it works cleanly on an unseen family:** **20%.** `RLoT`/`MetaCtrl` prove trajectory control transfers across families, and `Power-SMC` leaves a 5–10 pp gap to RL on AIME/Qwen3; yet dynamics without math semantics rarely separate confident wrong paths from confident right ones.

---

### 6. Checked and Dropped
- **Multi-Host Outcome-RL Token-Rank Reranker** (direct RL upgrade to our 13.4% net): collapses to temperature scaling on scalar features alone, or overfits training-host cues (`Alright`/`Okay`) if given string embeddings.
- **Telemetry-Scored Self-Compilation** (ship dynamics reward model $R_\phi$ + 5-min install Rank-1 contrastive LoRA): `The Density of Thought` (`2610.21286`) shows step log-prob variance flips sign across training regimes; updating weights against an unverified telemetry proxy invites Goodhart collapse, while anchoring on majority vote collapses to free `TTRL` (`2504.16084`).
- **Standalone Unsupervised Mid-Trace Cue Injection** (no learned controller): fixed `"Wait"`/`"Re"` triggers lose >5 pp (`2610.24663`), and pure unsupervised search needs no shipped file.
- **Instruct-Rubric Strategy Navigator (`RLoT` on base models):** raw 1–8B base models fail 7-axis rubric self-scoring and burn 3–8× tokens.

---

## Part B: Has Someone Already Done the Whole Thing? (Oct–Dec 2026 Sweep)

**Verdict:** Across arXiv (Oct–Dec 2026), OpenReview/ICLR 2027, Hugging Face, GitHub, and lab blogs, **nobody has shown ONE small ($\le 4.5$ MB) fixed artifact that raises generated reasoning accuracy in a genuinely unseen model family without target training, labels, or a teacher.**

### Five Nearest Hits

| Method & Source | Shipped artifact & size | Needed at install | Family really unseen? | Gain on generated answers | Left for us |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PORT** (`arXiv:2612.32946`, Dec 2026) | Fixed **0.5B** decoder (~1 GB), byte-aligned predictive-space plug-in | None; runs beside target at inference | **Yes** (4 families: Qwen2.5, Llama-3.2, Gemma-2, GPT-2) | Biomed PPL −56.7%; WildJailbreak ASR 15.2→2.8% (**no reasoning**) | Reasoning/RL gain; **200× smaller** ($\le 4.5$ MB) |
| **TFRT** (`tfrt-llm.github.io`, late 2026) | Method only (**full source RL + base pair**, multi-GB) | 16–256 prompts + source pair scoring + **1 target gradient** | **Yes** (Qwen3-4B→OLMo-3-7B) | Qwen3-4B→8B: 17.3→45.3; →OLMo-3-7B: 34.0→**43.3** (+9.3) | One ≤4.5 MB file; **no teacher pair** at install |
| **Internalizer** (`arXiv:2610.11715`, Oct 2026) | Shared Perceiver hypernet trunk (~90% params, hundreds of MB) | **Train entry/exit layers** (~10% params) per new host | Partial (5 small families → DeepSeek v4 Flash 284B) | Doc regurgitation 63.4→84.9% top-1 (**no RL/reasoning**) | Zero target layer training; reasoning/RL; ≤4.5 MB |
| **PorTAL** (`github.com/ramp-public/portallib`, 2026) | Shared task latents + canonical core (tens of MB) | **Refit alignment on 1,000 labeled examples/task** | **Yes** (Qwen3→Gemma-3-4B, Mistral-7B) | ~94% of LoRA lift on **14 MC tasks** (**no generation/RL**) | Label-free install; generated math/RL |
| **UTT** (`arXiv:2610.12114`, Oct 2026) | Natural-language **Primer** text file (KB) | Prompt insertion (zero training) | **Yes** (Pro/Opus→Flash, Qwen3.6-27B) | Omni-MATH-2 27.6→51.7%; KernelBench 9.4→48.6% | Violates **no-text-carrier** rule; frontier chat only, not 1–8B bases |

*(Also checked: `SKILL2STEER` `2611.04497`—single-model activation hypernet whose wrong-skill control shows only a behavioral prior; `Delta Steering` `2612.29747`—within-Qwen2.5 rank-1 RL transfer +2.25 pp, $p=0.298$, cross-family open; `Cross-Architecture Steering Transfer` `2608.05164`—pairwise SAE alignment on matched data, no generated math gains.)*

### Open Copies of the Five Unread OpenReview Titles

1. **CrossGMN** (`arXiv:2610.01649`, **READ**): Permutation-equivariant graph metanetwork mapping source weights + target init to refined student weights for cross-architecture distillation; tested only on small MLPs/CNNs/ViTs (INRs, MNIST, CIFAR-10), not LLMs or reasoning.
2. **Logit Grafting** (author blog `https://dapurv5.github.io/2026-11-19-logit-grafting/`, **READ**; PDF on OpenReview `tzXBBz5tmq`, ICML 2026 Workshop): Adds a small donor pair's post-training logit delta at decode time (sparse, 4–13% high-entropy tokens; Qwen-1.5B→Llama-3-8B GSM8K via vocab bridge); still runs both donor models at inference, not a small file.
3. **MetaOPD** (`arXiv:2610.11989`, **READ**): Bilevel on-policy distillation jointly training a token-weighting network via validation loss after a virtual student update (+1.99–2.25 Avg@8 on 0.6B/1.7B math); requires online teacher supervision, not a portable file.
4. **From Weights to Words**: `arXiv:2607.16232` (**ABSTRACT**, Wojtowicz et al.) translates preference-model weights to text (unrelated); the ICLR 2027 submission `kpcp40UgGj` (*Meta-Learning Skill Writers with Parameter–Text Adaptation*, MetaSkill) has **no open arXiv/PDF found** (OpenReview only, behind a human check—stopped there; snippets describe meta-learning a Writer LLM emitting natural-language skill texts, not a ≤4.5 MB weight/controller file).
5. **Training-Free Latent Memory Transfer** (`eUUqg3Cjf6`, linked to *MemHub*): **no open arXiv/PDF found** (OpenReview only, behind a human check—stopped there; snippets describe anchor-aligned Writer–Reader adapters sharing persistent latent memories across heterogeneous models, not transferring RL reasoning).

---

### 7. Sources
- **READ (full arXiv HTML/text or public page opened):** `2610.24663`, `2612.00364`, `2605.06241`, `2603.22446`, `2506.01939`, `2610.04978`, `2505.14140`, `2512.08300`, `2609.37304`, `2410.17599`, `2410.21027`, `2610.06851`, `2510.14901`, `2601.21590`, `2602.10273`, `2606.09926`, `2610.08563`, `2504.16084`, `2610.20898`, `2610.21286`, `2612.32946`, `2610.11715`, `2610.12114`, `2611.04497`, `2612.29747`, `2608.05164`, `2610.01649`, `2610.11989`, `https://tfrt-llm.github.io/`, `https://github.com/ramp-public/portallib`, `https://dapurv5.github.io/2026-11-19-logit-grafting/`.
- **ABSTRACT:** `2607.16232` (OpenReview `tzXBBz5tmq`, `kpcp40UgGj`, `eUUqg3Cjf6` not opened due to human check).
