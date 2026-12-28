# Lane 3: Blank Page, Impossibility Audit, and Honest Fallback (2026-12-28)

## 1. Verdict

**Drop zero-training cross-family adapters for matching RL: no published work has done it, and the key step—building a new conditional map across nonlinear layers without gradients—is blocked.** **Build Part C (a single multi-base "fat-binary" rank-1 bundle)** for real users within weeks; optionally run one 45-minute kill test on our blank-page survivor (**Routed Native ICL-Shift**, `RN-ICL`) first.

## 2. The adapter (Part B method, Part C fallback, and A/B/C ranking)

### Part B — Blank-page survivor: Routed Native ICL-Shift (`RN-ICL`)
Neither KV word mixtures (Lane 1) nor closed-form weight edits (Lane 2): `RN-ICL` uses the one shared plug (text) to extract archetype-specific RL activation shifts **natively inside the unseen model** and installs a routed, zero-KV residual hook.

- **File (~0.4 MB gzipped UTF-8 JSON):** $K=32$ math archetypes from one RL run. Each cluster $k$ holds 4 short verified RL worked examples $E_k$ (~350 words each) and $m=4$ held-out cluster questions $Q_k$, plus 16 neutral sentences $Q_0$. Zero weights.
- **Creation (~5 min):** Cluster verified RL-solved training problems into $K=32$ method clusters by problem-text embedding; per cluster, pick the 4 shortest solutions with highest RL-minus-base log-prob gain as $E_k$ and 4 other questions as $Q_k$.
- **Installer (~45 s on 1 GPU for an 8B model, forward passes only, zero backprop, any width $d$/depth $L$/tokenizer):**
  1. Set routing layer $\ell_r = \lfloor 0.40 L \rfloor$ and hook layers $\mathcal{S} = \{\lfloor 0.45 L \rfloor, \lfloor 0.60 L \rfloor, \lfloor 0.75 L \rfloor\}$.
  2. Run frozen receiver $M_2$ forward on bare $q$ and prefixed $E_k \oplus q$ for $q \in Q_k$ (and on $Q_0$ for mean $\mu_0$). At the last prompt token:
     $$u_k = \frac{\bar{h}_k}{\|\bar{h}_k\|_2},\quad \bar{h}_k = \frac{1}{m}\sum_{q\in Q_k} h^{(\ell_r)}(q) - \mu_0$$
     $$\tilde{v}_k^{(\ell)} = \frac{1}{m}\sum_{q\in Q_k}\big(h^{(\ell)}(E_k\!\oplus\!q) - h^{(\ell)}(q)\big),\quad v_k^{(\ell)} = \frac{\tilde{v}_k^{(\ell)}}{\|\tilde{v}_k^{(\ell)}\|_2+\epsilon}\cdot\mathrm{RMS}\big(h^{(\ell)}(Q_k)\big)$$
  3. Discard the file.
- **Installed object (~1.1 MB bf16 for $d=4096$):** Matrices $U \in \mathbb{R}^{K\times d}$ and $V^{(\ell)} \in \mathbb{R}^{d\times K}$ ($\ell\in\mathcal{S}$). At inference (one pass per word, zero extra KV cache): at prompt end $t_0$, route once $w = \mathrm{softmax}(10\,U\hat{h}_{t_0}^{(\ell_r)})$, set $s^{(\ell)} = \sum_k w_k v_k^{(\ell)}$, and for $t \ge t_0$ add:
  $$h_t^{(\ell)} \leftarrow h_t^{(\ell)} + \big(0.25\,\mathbf{1}[t\!=\!t_0] + 0.08\,\mathbf{1}[t\!>\!t_0]\,\sigma(4(H(p_{t-1})-0.5))\big)\,s^{(\ell)}$$

### Part C — Honest fallback: Multi-base "Fat-Binary" Rank-1 Bundle (`Fat-LoRA`)
One archive holding native rank-1 LoRAs (distilled once from the RL run) for the top open base checkpoints; the loader fingerprints `config.json` + first-layer weights and attaches the exact native adapter (using `0.5`-merge if the host is already RL-tuned).

- **Ecosystem share (MEASURED, live Hugging Face Hub API 2026-12-28, `~/.cache/rlvr_tmp/dec28_3/hf_fast.py`, top 1,000 text-generation models = 390.1M 30-day downloads, 2-hop `base_model` resolution):**
  - All-linear rank-1 LoRA on a 7B–8B model is **4.8–5.2 MB** bf16 (**2.4–2.6 MB** int8/fp8; MEASURED arithmetic). **50 MB** holds ~10 checkpoints in bf16 or ~20 in int8.
  - **Top 5 / 10 / 15 exact base checkpoints** cover **24.2% / 37.0% / 45.4%** of top-1,000 downloads (**22.4% / 35.2% / 44.1%** excl. legacy GPT-2/OPT-125m); top 25 = **57.1%**, top 50 = **71.5%**.
  - Top 5 *families* (Qwen 43.2%, Ornith 7.4%, DeepSeek 6.6%, Gemma 6.2%, Llama 4.4%) cover **67.8%**, but a LoRA binds to an **exact checkpoint**, not a family name (top 5/10/15 checkpoints cover only **7.5% / 11.4% / 14.4%** of top-1,000 most-liked repos due to size/version fragmentation).
- **Transfer to other fine-tunes and later versions (published evidence):**
  - *Same base $\to$ other fine-tunes:* **Mostly works, with an RL caveat.** `PortLLM` (`2410.10870`, READ): base Mistral-7B LoRA added zero-shot to OpenOrca continued-pretrained Mistral-7B lifts GSM8K `15.16→41.32%` (full-weight updated `20.55→41.24%`), beating fresh LoRA (`34.95%`). `Reasoning Vectors` (`2509.01363`, READ): $\theta_{\text{GRPO}}-\theta_{\text{SFT}}$ added to pre-SFT Qwen2.5-1.5B/7B adds `+2.6/+3.6 pp` GSM8K, `+2.2/+2.5` HumanEval, `+10.2` BBH. **RL caveat (`2612.17722`, READ):** adding a fixed RLVR delta to early/SFT Qwen3-0.6B adds `+5.88 pp` (`7.0→15.3%`), **but on mature RLVR recipients direct addition hurts** (Qwen3-8B `53.0→45.8%`, `58.0→45.1%`); **weighted averaging `(0.5,0.5)` or TIES restores gains** (`53.0→60.2%`, `58.0→61.3%`).
  - *Same lineage $\to$ later versions:* **Fragile on math.** `Kubota et al.` (EMNLP 2026, READ) transfer LoRA/QLoRA across `Llama-3→3.1-8B`, `Mistral v0.1→v0.3`, `Qwen2→2.5`: classification/short-gen improves (PubMedQA `76.0→86.0%`, SST-2 `86.8→96.3%`, MBPP BLEU `0.062→0.152`), **but GSM8K drops** (`81.7%` base $\to$ `75.8%` LoRA / `77.2%` QLoRA even at tuned $\lambda^*$). `Hochlehnert et al.` (ICML 2026 CATS Oral, WEB) confirm `SimpleCopy` keeps MCQA but degrades on multi-token generation as base weights drift. Major jumps (Qwen2.5→3) need a new slot.

## 3. Why `RN-ICL` works unseen — and the exact impossible step for zero-training RL

`RN-ICL` avoids our prior failures: zero cross-family rotation (no 90% transport loss, `4_CHECK.md`), zero constant-vector damage (question-routed and entropy-gated), and zero training.

**Why matching normal RL without training in a truly unseen family is likely impossible:**
1. **RL changes are coordinate- and base-bound:** Two equal rank-1 adapters in one model have $|\cos(BA)|=0.0056$ (`2_inside_change.md`; `2602.01599`). Across families, RL logit shifts correlate at `0.062` once sharpening is removed (`2_CHECK.md`), and 18 RL runs across two bases agree at `0.25` on which problems improve (`2610.04978`).
2. **What is universal is already spent by 4 examples:** Four RL examples lift Mistral to `12.7%` (matching normal RL `12.3%` / hand `13.4%`) and Llama to `19.9%`. Llama's remaining gap to RL (`26–27%`) is `40%` early wrong plans and `20%` slips (`6_CHECK.md`); stopping loops wins nothing, and sharpening captures only `18–27%` of RL (`2610.24663`).
3. **The impossible step — Jacobian inversion without gradients:** Closing that gap in one pass per word requires creating a conditional map $h_t \mapsto \Delta z_t$ inside $M_2$ that flips hard decision forks (`2612.00364`). Forward-only passes cannot invert how an intervention at layer $\ell$ propagates through $L-\ell$ nonlinear blocks. Even **one full exact gradient** (`TFRT`-style) tracks only **4%** of RL shift variance on new answers (`3_CHECK.md`), because RL edits sparse, nearly full-rank subnetworks (`2505.11711`). Forward-only installs carry strictly less Jacobian information than one gradient.

## 4. What is known and what is new (Part A search to Dec 2026)

**Plain answer to Part A: NONE.** No paper up to December 2026 adds one pre-made file to an unseen LLM family without training there and raises math, code, or hard-task accuracy.

| Paper | Reported result | Unseen model & size | Receiver work | Holds up? |
|---|---|---|---|---|
| **Cross-LoRA** (`2508.05232`, READ) | ARC-c `68.38→70.65`, OBQA `72.60→72.60`, HellaSwag `56.57→56.67` | LLaMA-3.2-3B, Gemma-2-2B, Qwen2.5-1.5/3B | SVD align using **source base weights** (20m) | **No.** MCQA only (0 math/code); PorTAL gets 14% lift; Hochlehnert et al. find generative drop. |
| **Master Key** (`2604.06377`, READ) | GSM8K `60.5` (CoT `66.6`), MATH `24.2` (`26.4`); OLMo `15.5` (`15.3`) | Gemma-2-9B, OLMo-2-7B (from Qwen1.5-14B) | Fit linear map on **paired source+target** acts | **No.** Loses to free CoT prompt on 5/6 cross-family cells; math Table 2 is same-family only. |
| **RISER** (`2601.09269`, READ) | Cross-family MATH `-0.4` to `+0.2 pp` | Llama-3-8B ↔ Qwen2.5-7/14/32B | Apply trained router + vectors | **No.** Noise; authors call cross-family transfer "mathematically invalid." |
| **Delta Steering** (`2612.29747`, READ) | MATH-500 `+2.25 pp` (`p=0.298`) | Same-family Qwen2.5-1.5B only | SVD residual steering | **No.** Insignificant even in one family. |
| **Ariadne** (`2610.32581`, READ) | GSM8K `+1.15 pp` | Same-family Qwen2.5-3B (from 1.5B) | Closed-form fit on paired acts | **No.** Same-family only. |
| **PORT** (`2612.32946`, READ) | Bio PPL `-57%`, WildJailbreak ASR `15.2→2.8%` | GPT-2, Qwen2.5, Llama-3.2, Gemma-2 | Runs **0.5B second decoder** beside host | **No.** ~1 GB extra model at decode; 0 math/code. |
| **Internalizer** (`2610.11715`, READ) / **PorTAL** (WEB) | Doc recall `63.4→84.9%` / 94% MCQA lift | DeepSeek-v4-284B / Gemma-3-4B | **Trains** per-model layers (~10%) or converter | **No.** Trains on receiver; doc recall/MCQA only. |
| **CrossGMN** (`2610.01649`, READ) | Distillation speedup (`8.9×`) | Tiny INRs, CNNs, ViTs | Graph metanetwork pass | **No.** Zero LLMs or reasoning. |
| **RLoT** (`2505.14140`) / **rSIM** (`2512.08300`, READ) | `+0.5–5.2` MATH / cross-family planning | Llama-3.2-1B/8B (Qwen planner) | **External planner** / multi-step loop | **No.** Not a single-pass adapter. |

**What is new:** `RN-ICL` extends Function/In-Context/Adaptive Task Vectors (`2310.15213`, `2311.06668`, `2506.03426`, ABSTRACT) from single-model or trained-companion vectors to a 0.4 MB archetype-clustered RL file compiled in 45 s by any unseen model into an entropy-gated, question-routed native hook.

## 5. Cheapest test that can kill `RN-ICL`

~45 min on one 24 GB GPU (**Llama-3.1-8B**, 1,004 held-out MATH problems, greedy, 2,048 tokens, original + kinder marking): compare (1) free baseline: 4 RL-Qwen examples in prompt (**19.9 / 19.4**); (2) unrouted $K=1$ folded vector; (3) `RN-ICL` ($K=32$); (4) shuffled-routing control. **Pass mark:** `RN-ICL` $\ge 22.0\%$ ($\ge +2.1$ pp over 4 examples, paired McNemar $p<0.05$) and $\ge +1.5$ pp over both $K=1$ and shuffled routing. Drop if $\le 20.5\%$.

## 6. Most likely failure, honest odds, and A/B/C ranking

- **Most likely failure:** Folding worked examples into additive vectors drops cross-attention to worked equations (typically losing 15–40% of ICL lift); archetype routing adds only ~2–3 pp, landing near **15–19% on Llama** (GUESS)—below 4 examples (19.9%) and far below normal RL (26–27%).
- **Honest odds for `RN-ICL` in an unseen family:** (a) beats 4 examples: **12%**; (b) matches normal RL: **2%** (`<1%` on Llama).
- **Ranking A, B, C (chance an ordinary person can use it within weeks):**
  1. **Part C (`Fat-LoRA` bundle): 75%.** Ships in days; 50 MB (int8) covers ~20 top checkpoints (~52% HF top-1,000 downloads), transfers to community SFT fine-tunes (`0.5`-merge for RL hosts), and gives full RL-level lift (our Llama rank-1 adapter hits `27.5%`). Misses rare/brand-new bases until a 2.5 MB slot is added.
  2. **Part B (`RN-ICL`): 10%.** Runs on any unseen model in 45 s, but likely trails 4 worked examples.
  3. **Part A (existing published zero-training cross-family methods): <2%.** None raises math/code accuracy on an unseen family without training or a second model.

## 7. Dropped ideas

- **`DiscourseHead` (finite-state logit automaton mapped to $M_2$'s tokens):** Output-only nets closed 13.4% KL and hurt another teacher (`gadget_dec25/BRIEF.md`); token cues fail on Llama (`2610.06851`).
- **`DLA-IA3` (forward-only Direct Logit Attribution scaling neurons/heads on RL forks):** Strictly weaker than 1-step full-matrix TFRT (4% shift variance, `3_CHECK.md`); oracle diagonal neuron scaling lost to rank-1 (`12.6%` vs `18.3%`, `gadget_dec26/2_CHECK.md`).
- **`SpectralHeadGate` (probe-calibrated loop vs grounding head temperatures):** Stopping loops wins nothing (`6_CHECK.md`); sharpening caps at 18–27% of RL (`2610.24663`).
- **`ContrastivePivotFork` (contrast hidden states on `prefix+RL_tok` vs `prefix+base_tok`):** Post-token states encode lexical echo, not pre-generation causal planning.

## 8. Sources

- **READ:** `2508.05232`, `2604.06377`, `2601.09269`, `2612.29747`, `2610.32581`, `2612.32946`, `2610.11715`, `2610.01649`, `2501.16559`, `2506.19140`, `2605.09875`, `2608.09521`, `2506.06609`, `2612.33762`, `2505.14140`, `2512.08300`, `2410.10870`, `2509.01363`, `2612.17722`, `2509.06608`, `https://aclanthology.org/2026.emnlp-main.1332.pdf` (Kubota et al., EMNLP 2026).
- **ABSTRACT / WEB:** `2310.15213`, `2311.06668`, `2506.03426`, `2602.01599`, `2505.11711`, `2610.04978`, `2610.24663`, `2612.00364`, `2610.06851`, `https://labs.ramp.com` (PorTAL), Hochlehnert et al. (ICML 2026 CATS Oral, OpenReview/KIT), `https://tfrt-llm.github.io` (TFRT).
- **MEASURED:** `~/.cache/rlvr_tmp/dec28_3/hf_fast.py` (HF Hub top-1,000 text-generation models, 2026-12-28); rank-1 size arithmetic; repo files `research/gadget_dec28/BRIEF7.md`, `research/gadget_dec25/{BRIEF,2_CHECK,3_CHECK,4_CHECK}.md`, `research/gadget_dec26/{2_CHECK,2_inside_change}.md`, `research/gadget_dec27/6_CHECK.md`.
