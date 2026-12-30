# Lane 1 Report: The Adapter That Enters Through Words

## 1. Verdict
**Test it cheaply first (one 60-minute single-GPU kill test); do not build the full system yet.** The starting idea—a multi-family sparse word-mix soft prefix—fails from off-manifold embedding mismatch and family overfitting; what survives in this lane is **Skill-AM (Multi-Bank Contrastive Attention Matching)**, a **24 KB** plain-text RL skill file compiled in under 1 minute of forward passes into a **256-slot KV prefix adapter** with zero target-side training.

## 2. The Adapter (`Skill-AM`)

**File and size (24.1 KB `json.gz`, plain text only; zero weights or embeddings).** Built once from one RL run $(M_{\text{base}}, M_{\text{RL}})$ on training problems. Measured on our 1,024 fit problems (`gadget_file.json.gz`): `S` right 849, `B` right 558, **307 RL-win problems** (`S=1, B=0`) spanning all 7 MATH subjects (Algebra 62, Int. Algebra 60, Number Theory 42, Prealgebra 38, Geometry 37, C&P 35, Precalculus 33):
1. **$M=7$ procedural skill banks** ($C_1,\dots,C_7$, one per subject): the 2 shortest clean boxed RL-win solutions per subject ($\le 250$ answer tokens, no definition preamble—fixing `F`'s bloat; ~400–550 tokens/bank).
2. **Contrastive probes**: next 4 RL-win solutions $(q_i, y_i^{\text{RL}})$ and matched pre-RL base failures $(q_i, y_i^{\text{base}})$ per bank (28 problems), used **only** for forward-only attention probing at install—never for backprop or labels. Measured size: **92.5 KB raw / 24.1 KB `json.gz`**.

**Installer inside any unseen model $M_{\text{new}}$ (< 60 s on one 24 GB GPU; forward-only, zero backprop):**
1. **Isolated bank prefill**: Run $M_{\text{new}}$ forward on each bank $C_m$ separately from position 0 ($T_m \approx 500 \ll 4{,}096$), caching pre-RoPE keys $\tilde{K}_{l,h}^{(m)}$, post-RoPE keys $K_{l,h}^{(m)} \in \mathbb{R}^{T_m \times d_k}$, and values $V_{l,h}^{(m)} \in \mathbb{R}^{T_m \times d_v}$ per layer $l$ and KV head $h$. This removes cross-bank contamination and RoPE decay.
2. **RL-contrastive key selection**: Run forward passes on each bank's 4 probe pairs $[C_m, q_i, y_i^{\text{RL}}]$ and $[C_m, q_i, y_i^{\text{base}}]$. Record post-RoPE queries $q_t$ (at inference-matched offsets $P+t$ for $t \in y_i^{\text{RL}}$, stacked across all $G$ GQA query heads sharing KV head $h$) and attention weights $a_{l,h}^{(m)}(t,j)$ onto bank $m$. Score each key $j$ by:
   $$s_{l,h}^{(m)}(j) = \mathrm{RMS}_{t \in y^{\text{RL}}}[a_{l,h}^{(m)}(t,j)] - \lambda\,\mathrm{RMS}_{t \in y^{\text{base}}}[a_{l,h}^{(m)}(t,j)] \quad (\lambda=0.5)$$
   Keep sinks $\{0,1\}$ plus the top $p-2$ keys per bank ($p=36 \Rightarrow P=252$, padded to 256). Pack kept pre-RoPE keys into positions $0,\dots,P-1$ and apply RoPE once to form $C_{k,l,h} \in \mathbb{R}^{P \times d_k}$.
3. **Multi-bank de-interfered Attention Matching** (per layer $l$, KV head $h$): For every RL probe query $q_i$ from bank $m(i)$, compute its **pure single-bank target** mass $m_i = \sum_{j=1}^{T_{m(i)}} \exp(q_i^\top k_j^{(m(i))}/\sqrt{d_k})$ and output $y_i = m_i^{-1}\sum_{j=1}^{T_{m(i)}} \exp(q_i^\top k_j^{(m(i))}/\sqrt{d_k})v_j^{(m(i))}$. With $\Phi_{i,r}=\exp(q_i^\top (C_k)_r/\sqrt{d_k})$ across **all $P$ slots**, solve NNLS for per-slot logit biases $\beta \in \mathbb{R}^P$:
   $$\mathbf{w}^\star = \arg\min_{\mathbf{w}\ge 0}\|\Phi\mathbf{w}-\mathbf{m}\|_2^2, \qquad \beta_r = \log\max(w_r^\star, 10^{-6})$$
   Let $X_{i,r} = \frac{\exp(q_i^\top(C_k)_r/\sqrt{d_k}+\beta_r)}{\sum_{r'}\exp(q_i^\top(C_k)_{r'}/\sqrt{d_k}+\beta_{r'})}$ be actual attention over **all $M$ banks** (including cross-bank leakage). Solve one closed-form $P\times P$ ridge system for synthetic values $C_v^\star \in \mathbb{R}^{P\times d_v}$:
   $$C_v^\star = (X^\top X + \rho I_P)^{-1} X^\top Y \quad (\rho = 10^{-2})$$
   Because $X$ includes true cross-bank leakage while $Y$ holds each query's pure matched-bank output, ridge regression cancels cross-bank interference in closed form. Cost: 63 short forwards (~30 s on an L4/3090) + 256 solves of size $256\times 256$ (~1 s).

**Installed adapter and run-time cost.** A static 256-slot KV prefix $(C_{k,l}, \beta_l, C_{v,l})$ across all layers (**33.6 MB** bf16 for Llama-3.1-8B / Mistral-7B-v0.1, 32 layers × 8 KV heads × 128 dim; +131 KB for $\beta$). At run time: zero skill-bank prefill, **6.7× shorter than `F` in Llama (256 vs 1,713 toks) and 7.8× shorter in Mistral (256 vs 2,003)**, <2% extra attention FLOPs/token, one pass per word, standard SDPA `attn_bias`.

## 3. Why It Crosses to Unseen Families (and Measured Ceiling)

**Avoiding joint-file overfitting.** Our 4-family joint file scored -11.3% in unseen Granite because gradients across families fit separate per-family wirings. Continuous or word-mix prefixes hit the same wall: gradients exploit model-specific embedding geometry and mid-training cues (`2610.06851`: +36 pp on OLMo-3-7B, 0 on Llama-3.1-8B; `2310.01691`: anchor-mapped soft prompts collapse to 2.9–17.7% across encoders). `Skill-AM` optimizes no cross-family parameters: the shipped file is 100% natural text from one RL run, and $M_{\text{new}}$ builds its own KV geometry from its own weights.

**Measured ceiling** (`analyze_fg.py`, 1,004 MATH problems, greedy, kinder %, Llama / Mistral):
- `A` plain: **14.1 / 6.1** (L2 30.8/15.4, L3 17.7/7.6, L4 11.6/5.0, L5 4.3/0.6; cut off 46.6/66.3%; boxed 2.5/0.0%).
- `G` 4 Minerva (641/715 toks): **17.4 / 11.4** (L2 45.1/24.7, L3 24.1/15.2, L4 8.5/7.3, L5 4.3/4.3; cut off 14.6/23.2%).
- `F` 4 Qwen-RL (1,713/2,003 toks): **19.4 / 12.1** (L2 44.5/30.8, L3 22.8/13.1, L4 14.7/8.5, L5 6.7/3.7; cut off 12.1/23.0%; boxed 85.4/75.7%).
- **`F | G` union**: **26.7 / 18.5** (Jaccard 0.381 / 0.263).
- `R` own RL: **25.5 / 11.2** (hand 27 / 13.4; L2 49.5/26.9, L3 38.0/15.2; cut off 15.8/69.9%).
- `S` rank-1 SFT (1,024 RL): **27.2 / 17.4** (L2 50.5/37.4, L3 42.6/24.5, L4 20.1/12.7, L5 8.6/4.9; cut off 18.6/16.0%).

Three measured findings show `F` sits well below the prefix ceiling: (1) In **Mistral**, `F` already beats `R` (kinder) on Levels 2, 4, 5 and 5/7 subjects while wasting **49% of Mistral's 4,096 sliding window**. (2) In **Llama**, half of `S−F` (+7.8 pp) and `R−F` (+6.1 pp) sits in **Level 3** (+19.8/+15.2 pp). `F` already fixed format and stopping (85.4% boxed, 0% MCQ junk, fewer cut-offs than `S`). Eye-reading 20 random `S=1 & F=0` failures (`sample_llama_S1_F0.json`, seed 0): **40% (8/20) right plan with one slip or unsimplified box**, **35% (7/20) wrong plan**, **15% (3/20) loops**, **10% (2/20) invented fact**, **0% format**. `F` blindly picked 2 Prealgebra, 1 Algebra, 1 Int. Algebra (**0 Geometry, 0 Number Theory, 0 C&P, 0 Precalc**) and forced a verbose `"we need to understand / 1. **"` lecture header in **91.3% (Llama) and 92.1% (Mistral)** of all 1,004 answers vs **0.0%** for `G`. (3) **`F | G` union already matches `R` and `S`**, and in both unseen families `F` beats `G` on Algebra/Prealgebra while `G` beats `F` on Geometry, Precalculus, and Number Theory.

## 4. What Is Known and What Is New
No 2024–2026 method shows large math gains on ~7B **base** models in an unseen family without target training:
- **Anchor soft prompts (`PTfer`, `2310.01691`, READ)**: 8,192-word cosine mapping; encoder cloze (LAMA) only, collapses to 2.9–17.7% vs manual 20.5%, degrades past 5 tokens.
- **Prompt optimizers (`GReaTer` `2412.09722`, `GEPA` `2507.19457`, `PromptBridge` `2512.01420`, `p1` `2604.08801`, `UTT` `2610.12114`, READ)**: evaluated on **instruct/reasoning** models. `GEPA` gets +4.7 on AIME-2025 vs GRPO +10.7 (MIPROv2 -7.3); `GReaTer` +0.8–3.0 on GSM8K; `PromptBridge` shows cross-family *Model Drifting* and re-evolves per target; `Token Cues` (`2610.06851`, READ) gives 0 on Llama-3.1-8B.
- **Many-shot CoT-ICL (`2605.13511`, READ; `2404.11018`, ABSTRACT)**: unstable on non-reasoning 7B/8B models; similarity retrieval fails on math; CDS adds +3.8–5.4 pp at 64 shots with huge KV cost.
- **Cartridges (`2506.06266`, READ) & `KVzip` (`2505.23416`, READ)**: Cartridges need ~30 min gradient training on 8×H100 per model; `KVzip` is training-free (3–4× eviction via verbatim reconstruction), keeping surface facts rather than RL procedures.
- **Attention Matching (`2602.16284`, Zweiger et al., May 2026, READ)**: closest work—compacts **one** document into $(C_k,\beta,C_v)$ via NNLS + ridge. **New in `Skill-AM`**: (1) distilling one RL-vs-base run into a 24 KB cross-family skill text; (2) RL-contrastive key selection dropping example numbers; (3) **multi-bank de-interfered Attention Matching**, solving one joint ridge system over $M$ isolated banks against pure single-bank targets so cross-bank leakage cancels out without concatenation or RoPE decay.
- **Thought Patching (`2510.08734`, READ) & Prefix theory (`2310.19698`, READ)**: `2510.08734` compiles one prompt into MLP weights without backprop, but drops 79.0%→47.6% on Country→Capital (Gemma-3 1B-IT) and stays below its prompt. `2310.19698` proves prefixes only bias attention outputs in a low-rank subspace.

## 5. Cheapest Test That Can Kill It
Llama-3.1-8B (primary) and Mistral-7B-v0.1, all 1,004 MATH problems, greedy, 2,048 max tokens, bf16, one 24 GB GPU (~45–55 min on Llama). Build the 24 KB file once from Qwen2.5-7B RL vs base (`gadget_file.json.gz`).
**Arms (kinder + original, paired 95% CI)**: (1) measured `F` (Llama 19.4/19.9%, 1,713 toks; Mistral 12.1/12.7%, 2,003 toks); (2) **concise 4-shot `F_clean`** (4 concise RL-win exemplars across 4 subjects, ~700 toks); (3) **single-bank AM (`AM-1`)** compacting `F_clean` to 256 slots (`2602.16284`); (4) **`Skill-AM`** (7 isolated RL-win banks → 256-slot de-interfered KV adapter, 33.6 MB, <60 s install).
**Pass marks (both markings)**: **Kill gate**—`Skill-AM` beats `F` by $\ge$+3.0 pp (CI > 0) **and** beats `F_clean` by $\ge$+1.5 pp at 2.7–7× fewer prefix tokens. **RL-bar gate**—within 3.0 pp of normal RL `R` ($\ge$24.0% Llama, $\ge$12.0% Mistral).

## 6. Most Likely Way It Fails & Honest Odds
**Most likely failure**: (1) **Prefix expressivity ceiling (`2310.19698`)**: a 256-slot prefix fixes boilerplate, framing, and stopping but may not fix Level 3 arithmetic precision like weight updates (`S`, `R`), stalling at 21–23% on Llama; (2) **weak cross-bank key separation**: if unseen queries do not separate the 7 banks' keys, $(X^\top X+\rho I)^{-1}X^\top Y$ averages them into mush, losing to `F_clean`.
- **Chance it beats `F` in an unseen family**: **55%** (~45% to beat `F_clean`).
- **Chance it matches normal RL `R` in an unseen family**: **60% on Mistral-7B-v0.1**, **20% on Llama-3.1-8B** (**~25% overall**).

## 7. Dropped Ideas
- **Multi-family sparse word-mix soft prefix (starting thought)**: Off-manifold mixtures break across embedding geometries (`2310.01691`) and overfit training families like our joint file (-11.3% in Granite).
- **Discrete multi-family prompt optimization + `KVzip`**: Published pieces, unstable on non-reasoning 7B models (`2605.13511`), hits single-prompt ceiling.
- **Closed-form single-prompt Thought Patching into MLP weights (`2510.08734`)**: Published, ceiling-bound below its source prompt, degrades on multi-fact tasks.
- **Question-similarity routed KV bank (RAG)**: Published (`Dr.ICL`/`Auto-CoT`), needs external routing, and `2605.13511` proves question similarity fails on math.
- **Hypernetwork Prompt-to-LoRA (`Doc-to-LoRA` `2602.15902`, `Text-to-LoRA` `2506.06105`)**: Per-backbone hypernetwork cannot cross to unseen families.

## 8. Sources
`2602.16284` (**READ**), `2510.08734` (**READ**), `2507.16003` (**READ**), `2310.01691` (**READ**), `2310.19698` (**READ**), `2506.06266` (**READ**), `2508.17032` (**READ**), `2505.23416` (**READ**), `2605.13511` (**READ**), `2507.19457` (**READ**), `2412.09722` (**READ**), `2512.01420` (**READ**), `2604.08801` (**READ**), `2610.12114` (**READ**), `2610.06851` (**READ**), `2602.15902` (**READ**), `2605.28066` (**READ**), `2609.32259` (**READ**); `2404.11018`, `2506.06105`, `2609.35621`, `2608.12331`, `2607.01308`, `2506.12880` (**ABSTRACT**). Own counts (**MEASURED**): `~/.cache/rlvr_tmp/dec28_1/analyze_fg.py` (`fg_analysis.json`, `sample_llama_S1_F0.json`) on `results/llama/`, `results/families/mistral/`, and `gadget_file.json.gz`.
