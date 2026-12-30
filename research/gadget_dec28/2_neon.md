# Lane 2: From a Text Carrier to Weights by Formula, Without Training

## 1. Verdict

**Test it cheaply first (one 45-minute run on a 24 GB GPU), with low expectations of matching Llama's normal RL.** Sequential layer-by-layer whitened ridge on `o_proj` keeps 31–38% of a 4-shot math prompt's multi-token KL on unseen solutions with zero optimizer steps (matching 4–10 AdamW steps across two families), but beating four prompt examples (`F`) requires multi-bundle pooling and an RL-minus-pre-RL contrast to overcome ~65% compression loss.

## 2. The adapter: Contrastive Multi-Bundle Sequential Gram Compilation (CM-SGC)

**File (~1.1 MB gzipped JSON, pure text):**
1. **16 post-RL 4-shot bundles** $\{I_m^{\text{RL}}\}_{m=1}^{16}$: 64 verified correct, finished, boxed answers from the RL source model across all math topics (each $\le 450$ tokens; ~220 KB).
2. **16 matched pre-RL 4-shot bundles** $\{I_m^{\text{base}}\}_{m=1}^{16}$: 64 boxed answers from the same source model *before* RL on matched problems (~220 KB), isolating the +5.4 to +5.9 pt RL-only gain (`S - B`) from clean format (`F` vs `A`).
3. **64 probe trajectories** $\{(q_i,a_i)\}_{i=1}^{64}$: RL-source problem-solution pairs truncated to 512 tokens (~650 KB), 4 probes per bundle ($m(i)=\lfloor i/4\rfloor$).

**Creation from the RL run:** Filter saved RL rollouts and one pre-RL base pass on the same problems for finished boxed answers $\le 450$ tokens; group 64 RL and 64 matched pre-RL answers into 16 topic-balanced 4-shot bundles; choose 64 disjoint probes. Zero target-model access.

**Installer (~55–85 s on one 24 GB GPU for 7B–8B; forward-only, zero optimizer, zero labels):**
1. **Target capture (reusing prefilled KV caches):** For each bundle $m$, prefill KV caches of $I_m^{\text{RL}}$ and $I_m^{\text{base}}$ once. Run its 4 probes under $I_m^{\text{RL}}$, $I_m^{\text{base}}$, and no prefix, recording at every answer token $t$ and layer $l$: `o_proj` outputs $o_l^{(\text{RL})}, o_l^{(\text{base})}$ and the host's no-context entropy $H_0(i,t)$. Weight tokens $w_{i,t}=4$ at $t=0$ (prompt-end), $w_{i,t}=2$ on the host's top-20% entropy forks ($H_0\ge H_{80\%}$), and $w_{i,t}=1$ elsewhere. Set the RL-amplified target ($\beta=0.5$; $\beta=0$ ablation):
   $$o_l^{\text{tgt}}(i,t)=o_l^{(\text{RL})}(i,t)+\beta\big(o_l^{(\text{RL})}(i,t)-o_l^{(\text{base})}(i,t)\big).$$
2. **Sequential layer-by-layer streaming ridge ($l=0\dots L-1$):** Propagate the 64 no-context probes through the **already-patched** layers $0\dots l-1$ so layer $l$ cancels upstream error. Stream `o_proj` inputs $x_l$ and current outputs $y_l$ into $d\times d$ Grams ($O(d^2)$ RAM):
   $$C_l=\frac{\sum w_{i,t}x_lx_l^\top}{\sum w_{i,t}},\quad B_l=\frac{\sum w_{i,t}(o_l^{\text{tgt}}-y_l)x_l^\top}{\sum w_{i,t}},\quad C_{l,\text{reg}}=C_l+\lambda\frac{\mathrm{tr}(C_l)}{d}I_d\;\;(\lambda=1.0).$$
   Solve $\Delta W_l^{\text{full}}=B_l C_{l,\text{reg}}^{-1}$, then project to rank $r=8$ (or $16$) in the exact $C_{l,\text{reg}}$-norm via Cholesky ($C_{l,\text{reg}}=L_lL_l^\top$):
   $$U_r\Sigma_r V_r^\top=\mathrm{SVD}_r(\Delta W_l^{\text{full}}L_l),\qquad \Delta W_l^{(r)}=U_r\Sigma_r V_r^\top L_l^{-1}.$$
3. **Trust-region cap:** If $\|\Delta W_l^{(r)}\|_F>\tau\|W_{l,o}\|_F$ ($\tau=0.05$), rescale to $\tau\|W_{l,o}\|_F$. Merge $W_{l,o}\leftarrow W_{l,o}+\Delta W_l^{(r)}$ before layer $l+1$.

**Installed artifact:** Standard rank-$r$ LoRA factors on every `o_proj` (Llama-3.1-8B, $r=8$: 4.2 MB), merged into weights. Zero prompt, zero hooks, zero extra runtime cost.

## 3. Why it should work in an unseen family, and our laptop test

Text crosses every tokenizer and architecture, and every matrix is solved natively in the **new host's own `o_proj` basis**—avoiding our failed joint adapter (-11.3% in unseen Granite), word-name rule (0 accuracy), and logit-shift transfer (`P`, 73.8% cutoffs on Llama).

**Real-data laptop test (MEASURED, two families $<150\text{ M}$):** Real 4-shot prompts (`G` on `Pythia-70m`, 6L NeoX, 16 fit / 8 dev / 20 test MATH solutions from `results/llama/judged_F.json.gz`; `F` 2,046 tokens on `SmolLM2-135M`, 30L Llama/GQA/SwiGLU, 12 fit / 16 test, zero retuning of $\lambda=1.0,\tau=0.10$; scripts in `~/.cache/rlvr_tmp/dec28_2/exp_light.py`, `exp_finish.py`, `exp_grad_only.py`, `exp_smollm_check.py`). Metric: share of `KL(with_ctx||base)` kept on held-out answers (top-256 mass $\ge 94.6\%$):

| Method (held-out MATH solutions) | Pythia-70m `G` (1st / **All** / 33+) | SmolLM2-135M `F` (1st / **All** / 33+) |
|---|---|---|
| Constant mean shift (`o_proj`, $r=1$) | -1.0 / **8.3** / 8.4% | — |
| Prompt-end ICC (Merzin 2026, $p=0.30$) | 51.5 / **-14.6** / -19.8% | 94.9 / **-0.6** / -15.2% |
| Parallel all-token ridge (`o_proj`, $r=8$ / full) | 11.5 / **14.0** / 11.8% (full **17.8%**) | — |
| **Sequential `o_proj` ($\lambda=1,\tau=0.1$, $r=1$)** | 13.1 / **22.8** / 21.7% | 19.0 / **10.7** / 5.8% |
| **Sequential `o_proj` ($\lambda=1,\tau=0.1$, $r=8$)** | 26.7 / **33.7** / 32.1% (6.4s) | 73.0 / **31.0** / 22.1% (11.7s) |
| **Sequential `o_proj` ($\lambda=1,\tau=0.1$, full)** | 36.1 / **38.2** / 36.4% (4.0s) | 72.7 / **36.8** / 28.2% (10.6s) |
| Sequential `o_proj` + prompt null-space ($\gamma=0.5,r=8$) | 20.8 / **12.3** / 9.6% | 43.1 / **24.8** / 18.9% |
| Sequential `o_proj` unregularized ($\lambda=10^{-4}$, no cap) | 75.4 / **42.9** / 37.7% | 98.9 / **35.3** / 21.5% |
| Honest gradient baseline (`o_proj` LoRA $r=8$, 4/8/12–16/24st) | **34.1/37.6/49.2/52.7%** | **7.0/21.7/37.5%** (12st, 89s) |

Lessons for long answers (500–2,000 tokens; Llama `S` median 681, `F` 449, MEASURED on `results/llama/judged_*.json.gz`):
- **Prompt-end ICC breaks past token 32** (-19.8% / -15.2% despite 51.5–94.9% on token 1); all-token alignment is mandatory.
- **Sequential solves double parallel ridge** (33.7% vs 14.0% at $r=8$) and cut greedy looping on SmolLM2 (4-gram repetition, 4×64 toks: base 0.389, `seq_o_r8` **0.336**, unreg 0.340).
- **Math-prompt null-space penalties hurt** ($\gamma=0.5$ drops `r=8` from 33.7% $\to$ 12.3% on Pythia and 31.0% $\to$ 24.8% on SmolLM2) because math reading and solving overlap in `o_proj`. Isotropic ridge + trust region is safer.
- **Zero-step sequential `o_proj` ($r=8$) matches 4–10 AdamW steps** (beating 8 steps on 30L SmolLM2: 31.0% vs 21.7% in 7.6$\times$ less time), before gradients win past ~12–16 steps.

## 4. What is known and what is new

- **Dherin et al. (`2507.16003`, READ), Goldwaser et al. (`2511.17864`, READ), Mazzawi et al. (`2510.08734`, READ):** Proved single-token context equals a rank-1 MLP patch and built sequential *Thought Patching*. Tested only on Gemma-3-1B-IT on 1-word/1-sentence tasks: 100% on 3-digit sum/multiply, -3.4 to -5.9 pts on translation/detox, **-31.4 pts on Country$\to$Capital (47.6% vs 79.0%)**, **-57.3 pts on paraphrased dicts (42.7% vs 100%)**. No 7B or multi-step math; independent test (`2611.26841`) scored 12.8% vs 89.3% ICL.
- **Merzin et al. (*In-Context Compilation*, ICC, EMNLP 2026 Findings, READ):** Closest work. Parallel ridge on top-$p$ `o_proj` rows from **prompt-end only** (10–18s, no gradients). Beats few-shot on 21/27 pairs across Mistral-7B-Instruct, Phi-3-mini, Gemma-2-2B (Mistral GSM8K 36.0 $\to$ 42.0% vs 34.0% 8-shot; Phi-3 37.3 $\to$ 50.7%). **Limits:** on MATH-500 ($n=150$, instruct models, oracle $p$), 4-shot gave +1.8 pp on Mistral (4.67 $\to$ 6.44%, ICC 6.89%) and *hurt* Phi-3/Gemma; supervised selection needs target labels; $p$ collapses sharply when misspecified (Phi-3 MRPC 76.7 $\to$ 43.4%); harms tokens 33+ in our test.
- **WSP-ICL (`2611.26841`, READ) & Abbas & Seraj (`2611.11894`, READ):** Recover a known-good prompt (Qwen2.5-1.5B GSM8K: 40.8 $\to$ 59.1%, matching "step by step" 59.0% but missing the extra +8.4 pp of 16 worked answers at 67.4%; VLA 27/128 $\to$ 106/128); fail where no prompt works.
- **FWSP (`2611.34612`, READ), TFTV (`2609.09054`, READ), SteerEdit (`2604.12359`, READ):** Formalize protected closed-form edits and prove the Frozen-Span Barrier (Prop. 2). Applied to refusal, personas, length control, or same-base merging—not cross-family base-model RL.
- **NG-LoRA (`2612.31559`, READ):** Zero-optimizer-step K-FAC LoRA (one forward-backward pass + $\tau=0.05$). Matches 1000-step LoRA on Qwen2.5-7B (56.5 vs 56.3%), +5.1 on Llama-3.1-8B, only +0.6 on Mistral-7B; removing whitening collapses GSM8K (-45.0 pp) and MATH (-42.6 pp).

**New in CM-SGC:** Multi-bundle streaming Gram pooling across 64 demos (breaking the 4-shot window), RL-minus-pre-RL contrastive target amplification ($\beta>0$), and entropy-fork-weighted sequential `o_proj` Cholesky-whitened compilation for base-model math.

## 5. Cheapest test that can kill it

**One 24 GB GPU (~45 min), greedy decoding (max 2,048 tokens) on our 1,004 held-out MATH problems on Llama-3.1-8B (building the 1.1 MB file from cached Qwen2.5-7B RL and pre-RL rollouts):**
- **Arms:** (1) Free baseline `F` (MEASURED: Llama **19.9 / 19.4**, Mistral **12.7 / 12.1**), (2) CM-SGC ($\beta=0,r=8$, ~1 min install + 18 min eval), (3) CM-SGC contrastive ($\beta=0.5,r=8$, ~1 min + 18 min).
- **Pre-set pass marks (both original and kinder markings):** *Survival:* $\ge 17.5$ both markings ($\ge +8$ pp over plain 9.2/14.1, within 2 pp of `F`), cutoffs $\le 22\%$. *Beat-free-baseline:* $\beta=0.5$ beats `F` by $\ge +2.5$ pp ($\ge 22.4$ / $\ge 21.9$) **and** beats $\beta=0$ by $\ge +1.5$ pp. Fail both $\implies$ drop Lane 2.

## 6. Most likely way it fails, and honest chances

Static `o_proj` matrices lose ~65% of RoPE attention's KL shift on late tokens (our test: 22–32% kept at $r=8$ past token 32, vs 38–50% for 12–24 gradient steps), and pooling 16 bundles may average specific math moves into a generic boxed-LaTeX style—landing near or below `F` (~16–19 Llama, ~11–13 Mistral), well below Llama's normal RL (26–27).

- **Honest chance (a) beats four examples `F` in an unseen family:** **18% (GUESS).**
- **Honest chance (b) matches that family's normal RL:** **25% on Mistral-7B** (normal RL 13.4 vs `F` 12.7), **5% on Llama-3.1-8B** (normal RL 26–27 vs `F` 19.9), **~6% across unseen families jointly (GUESS).**

## 7. Dropped ideas

- **Prompt-end sparse attention compilation (Merzin ICC):** Killed by our test—keeps 51.5–94.9% on token 1 but hurts tokens 33+ (-19.8% Pythia / -15.2% SmolLM2).
- **Constant mean-shift / TFTV / SteerEdit weight folding:** Killed by our test (8.3% KL kept, -1.0% on token 1) and `2_CHECK.md`.
- **Single-prompt MLP Thought Patching (`2510.08734`):** Killed by the 4-shot ceiling (`F` is 7 pts below Llama's RL) and failure to isolate RL from format (`S - B`).
- **Math-prompt null-space penalty ($\gamma C_{\text{prompt}}$):** Killed by our test—dropped `seq_o_r8` from 33.7% $\to$ 12.3% (Pythia) and 31.0% $\to$ 24.8% (SmolLM2) via subspace overlap.
- **One-shot K-FAC Natural Gradient (NG-LoRA `2612.31559`):** Outside forward-only lane (needs backprop on stored answers) and gained only +0.6 pts zero-step on Mistral-7B.

## 8. Sources

- Dherin et al., *Learning without training*, `arXiv:2507.16003` — **READ**.
- Goldwaser et al., *Equivalence of Context and Parameter Updates in Modern Transformer Blocks*, `arXiv:2511.17864` — **READ**.
- Mazzawi et al., *Transmuting prompts into weights*, `arXiv:2510.08734` — **READ**.
- Merzin et al., *In-Context Compilation*, EMNLP 2026 Findings, `https://aclanthology.org/2026.findings-emnlp.983/` — **READ**.
- *Weight-Space Programming Writes In-Context Learning and Matches Fine-Tuning*, `arXiv:2611.26841` — **READ**.
- Abbas & Seraj, *Distilling Instructions into Weights*, `arXiv:2611.11894` — **READ**.
- Yao, *Do We Really Need an LLM for Weight-Space Programming? (FWSP)*, `arXiv:2611.34612` — **READ**.
- Perin et al., *Training-Free Task Vectors (TFTV)*, `arXiv:2609.09054` — **READ**.
- *Compiling Activation Steering into Weights via Null-Space Constraints*, `arXiv:2604.12359` — **READ**.
- *NG-LoRA: Closed-Form Natural-Gradient Low-Rank Adaptation*, `arXiv:2612.31559` — **READ**.
- *Doc-to-LoRA* (`2602.15902`), *SHINE* (`2602.06358`), *Cache2LoRA* (`2610.24107`), *AlphaEdit Reproducibility* (`2606.26783`) — **ABSTRACT**.
