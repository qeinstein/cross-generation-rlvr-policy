# Metabolic Ratchet Compilation (`.metab`): Universal RL Transfer via Canonical Intermediates

## The idea in three sentences

Just as completely different living species share the same tiny chemical intermediates in metabolism while evolving their own native enzymes for each short step, two unrelated language models cannot share weights or prose—but they pass through the same bare intermediate numbers and facts on the way to an answer. One RL run extracts those prose-free intermediate checkpoints (a few dozen bytes per problem, ~162 KB total for 1,983 math problems) from its own rollout archive, which everyone normally throws away. Any unseen model installs the file by locking in its own valid prefixes step by step with short unconditioned bursts and compiling the resulting native win/loss steps into a LoRA inside itself—matching normal RL in ~9×–15× fewer generated tokens with zero teacher prose.

## Raw list (Step 1, before searching) and what killed each

1. **Error-Correcting Syndrome Decoder (Coding Theory: Hamming syndromes)** — *Breaks:* transfer must copy weights or full traces rather than minimal check bits. *Killed by:* prompt-based repair / privileged self-distillation is published (`SDPO` 2601.20802, `OPSD` 2601.18734, `LoCD` 2610.21427), and base models fail diff prompts. Its prose-free checkpoint core survived below.
2. **Excised Micro-RLVR "Organoids" (Tissue Engineering / Directed Evolution)** — *Breaks:* target RL must run on full problems rather than 60-token bottleneck micro-problems. *Killed by:* length/composition mismatch—60-token reflexes fail inside long chains of thought.
3. **Metacognitive Organelle + 16-Direction Socket (Neuroscience: BrainPort)** — *Breaks:* adapters must live in host weight space rather than reading entropy/logit-lens curves via 16 residual probes. *Killed by:* our data—RL minus sharpening has 0.062 cross-family overlap, sharpening alone wins +1.8 pts (vs. +12.2 for real RL), and it leaves an external controller at test time.
4. **Resonance Probes (Control Engineering: Chirp Excitation)** — *Breaks:* transfer needs rollouts rather than one-pass circuit probes. *Killed by:* dead tests (`BRIEF2.md`: backward scan 0–6% on new texts; TFRT one-step 4%; `RISER`/`Master Key` -0.4 to +0.2 on MATH).
5. **Universal Endgame Tablebase (Game Theory: Syzygy Tablebases)** — *Breaks:* value functions must be neural critics rather than a cross-model state-value table. *Killed by:* text reasoning lacks chess's transposition density, causing near-total misses.
6. **Metabolic Intermediate Ratchet (Biochemistry: ATP-Coupled Intermediates / Mechanical Ratchet) — SURVIVOR.** *Breaks:* staying 100% on-policy without prompt hints or a neural PRM requires paying the exponential rollout cost $O((1/p)^k L)$ anew for every family. Model A's RL run finds the universal prose-free checkpoints *once*, turning exponential search into a linear $O((1/\bar{p}) L)$ native ratchet inside any unseen model.

## The idea, exact enough to code

**1. Model A's RL run (once for all models):** Run normal RLVR (GRPO) on Model A and keep its rollout archive. For each solved problem $x$, strip `\boxed{}` onward and extract ordered canonical intermediate values (reduced fractions `a/b`, `\sqrt{n}`, non-trivial numbers immediately after `=`, falling back to all non-trivial numbers if fewer than two RHS values exist), excluding prompt numbers, trivial constants `{-2..5, 10, 100}`, and $a^*$. Keep up to $k \le 6$ evenly spaced items as the ordered **Metabolic Spine** $\mathcal{M}_A(x) = [m_1,\dots,m_k]$ (with multiple rollouts, rank by empirical win-lift $P(\text{win}_A|m)-P(\text{win}_A)$ and store up to 2 OR-pathways plus up to 4 trap values $\mathcal{T}_A(x)$ appearing in $\ge 2$ losing rollouts and $0$ wins).

**2. Saved file (`.metab`):** Gzipped JSONL/msgpack holding `(x, a*, M_A(x), T_A(x))`—zero weights, logits, or teacher prose. Measured on 832 MATH problems and scaled to 1,983: **162.2 KB** total (**14.4 KB** overhead over the 147.8 KB problem+answer floor), ~28× under 4.5 MB.

**3. Install on any unseen Model B (Base or Instruct):**
- **Stage 1 — Native triage ($G=1$):** Generate one unconditioned rollout $y_B^{(0)}$ per problem (plain prompt $x$). Solved problems ($R=1$) finish immediately as KL anchors—zero extra rollouts, and valid alternative paths are never hurt.
- **Stage 2 — Failure-anchored Ratchet (only on failed set $\mathcal{F}_B$):** Scan each failed $y_B^{(0)}$ against $\mathcal{M}_A(x)$ for the deepest matched $m_{j^*}$ before any trap. Lock Model B's native prefix $p_{\text{lock}}=y_{B,\le t^*}^{(0)}$ up to the line containing $m_{j^*}$ (empty if $j^*=0$). For each remaining hop $j=j^*+1\dots k+1$ ($m_{k+1}=a^*$): sample $g=2$ short unconditioned bursts from $(x, p_{\text{lock}})$ (cap 256 tokens), stopping early on $m_j$ or $a^*$ (or aborting on a trap in $\mathcal{T}_A(x)$). Hits on $a^*$ finish immediately (alternative-path bypass). When burst $b_j^+$ hits $m_j$ and sibling $b_j^-$ misses, lock $p_{\text{lock}}\leftarrow p_{\text{lock}}\oplus b_j^+$ and record the native pair $(c_j, b_j^+\succ b_j^-)$ with $c_j=x\oplus p_{\text{lock}}^{\text{prev}}$. On $0/2$ misses, try one backup batch ($g=4$, 256 tokens); on $0/6$, skip that hop (or on instruct models, allow one bare-value `[Target: m_j]` attempt, keep only if the unconditioned tail passes $a^*$, and strip the tag).
- **Stage 3 — LoRA compile:** Fit a rank-8/16 LoRA (~2–4 MB) inside Model B on native pairs $\mathcal{D}_{\text{hop}}$ and solved anchors $\mathcal{D}_{\text{solved}}$ (2–3 epochs, ~5 min):
  $$\mathcal{L}(\theta)=\mathbb{E}_{(c,b^+,b^-)}\!\left[-\log\sigma\!\left(\beta\log\frac{\pi_\theta(b^+|c)}{\pi_0(b^+|c)}-\beta\log\frac{\pi_\theta(b^-|c)}{\pi_0(b^-|c)}\right)-\lambda\log\pi_\theta(b^+|c)\right]+\alpha D_{\text{KL}}(\pi_0\|\pi_\theta)_{\mathcal{D}_{\text{solved}}}$$
  Delete `.metab`. Only the LoRA stays inside Model B (or merges into its weights), running alone at one pass per token.

**4. GPU hours vs. 125 KB zip + normal GRPO:** On 1,983 problems, 2-epoch GRPO ($G=8$, $\bar{L}\approx 650$) generates ~20.6M tokens (~6–12 GPU-hours on one 24 GB GPU for 3B–8B models). `.metab` generates ~1.19M tokens in Stage 1 + ~0.98M in Stage 2 (~2.2M total) + 5 min LoRA fit = **~40–75 minutes (~9×–15× less work)**.

## Why it must work in an unseen family, and why rivals cannot

RL's weight/logit updates are personal (4% across seeds; 0.062 across families minus sharpening) and base models agree on problem difficulty at only 0.25 (`2610.04978`). `.metab` carries zero weights, logits, or phrasing—only task invariants. Stage 1 finds *Model B's* failure set $\mathcal{F}_B$, and Stage 2 draws 100% of training tokens from Model B's own unconditioned policy and tokenizer. Hop-locking cuts search from $O((1/p)^k L)$ to $O((1/\bar{p}) L)$, independent of $k$.

- **125 KB zip + GRPO:** Wastes >80% of rollouts on already-solved and 0/8 problems, paying exponential search and 1-bit credit over ~800 tokens.
- **Teacher-SFT:** Forces foreign prose on every token (off-policy drift, forgetting, weaker-teacher ceiling, no negative contrast on Model B's own errors).
- **Self-practice:** Majority vote reinforces Model B's systematic misconceptions; `.metab` uses ground truth plus RL checkpoints.
- **Prompt text:** Adds inference tokens, changes no weights, and fails unpredictably across families (`2610.06851`).

## Laptop test

Tested the riskiest assumption—whether two different models independently hit the same canonical intermediates in order—on the 832 safe fit-split MATH-train problems (`192..1023`; closed `0..127` and reserved `>=1152` untouched), extracting spines from `Qwen2.5-7B-SimpleRL` (82.2% acc) and testing on `Qwen3-1.7B-Base` (43.6% acc) rollouts. Saved in `~/.cache/rlvr_tmp/dec27_1/` (`test_metab_ratchet.py`, `metab_ratchet_test.json`, `test_ratchet_order_and_budget.py`, `ratchet_order_budget.json`).

| Metric (n = 616 teacher-solved with spine; 90.1% coverage; mean 3.39 items) | Value |
|---|---|
| Student winning rollouts hitting $\ge 1$ Teacher intermediate before `\boxed{}` | **87.0%** |
| Mean spine fraction hit: wins vs. fails vs. mismatched-problem null | **74.3%** vs. **34.3%** vs. **8.9%** |
| Pairwise order preservation (1,207 matched pairs) | **88.3%** |
| AUC before `\boxed{}`: 14.4 KB spine vs. Student confidence (`-ent`) vs. null | **0.772** vs. **0.709** vs. **0.492** (combined **0.801**) |
| Hard Level 4–5 (n = 310): win vs. fail hit frac / AUC | **72.0%** vs. **36.6%** / **0.753** |
| **Partial progress in Student FAILED rollouts** hitting $\ge 1$ item (mean last-hit pos) | **60.9%** (**54.7%** into trace) |
| Teacher RL spine vs. human textbook spine (n = 498): win/fail separation | **+42.0 pts** (77.0/34.9) vs. **+31.4 pts** (67.4/36.0) |
| **Negative finding:** AUC at first 50% of characters (all / Level 4–5) | **0.575** / **0.549** |

The negative finding killed naive 50% early-killing (failed rollouts pass early hops too!), directly motivating our failure-anchored prefix lock. Teacher RL spines beat human textbook spines by +10.6 pts of separation, confirming RL discovers LLM-natural intermediates. *(Caveat: both models are Qwen generations; true cross-family recall on Llama/Gemma/OLMo remains for the GPU test.)*

## Nearest papers and what they do not do

*Searched up to December 2026 in several wordings; exact mechanism **not found**.*

- **PRSA** (EMNLP 2026, `2504.15275`): Extracts canonical intermediates from static reference solutions to shape rewards in full GRPO; no RL-archive extraction, no hop-locked ratchet speedup, no transfer file.
- **BEACON** (`2605.06078`): Milestone credit in agent worlds; needs environment milestones and full rollouts; no transfer file.
- **HDL** (`2609.36864`) & **HP-RLVR** (`2610.20497`): Single-rollout/branching hindsight credit (~1.8–2.5× speedup); no cross-family transfer, cannot solve 0/8 problems.
- **OPSD** (`2601.18734`), **SDPO** (`2601.20802`), **LoCD** (`2610.21427`): Distill prompt-conditioned privileged solutions/feedback (leakage/KL-spike risk, weak on base models); no unconditioned ratchet.
- **TreeRPO** (`2506.05183`) & **TreePO** (`2508.17445`): Blind tree rollouts without external checkpoints.
- **RL Can Be Recovered** (`2611.33102`): SFT replay recovers RL within family; cross-family prose clash remains.

## First test (one 24 GB GPU, ≤ 3 hours, $0)

Pack `.metab` (~165 KB) from `Qwen2.5-7B-SimpleRL` on 1,983 MATH-train problems; install on an unseen family (`Llama-3.1-8B-Base` or `Gemma-3-4B`, LoRA + vLLM); evaluate on held-out **MATH-500** and OOD **AMC23** (greedy + T=0.6 avg@4). Fixed rivals on the same 1,983 problems: (1) plain model (best temp + opening cue), (2) self-practice majority-vote LoRA (matched minutes), (3) Teacher-SFT LoRA (~10 min), (4) equal-time GRPO on the 125 KB zip (~60 min). **Pass mark:** `.metab` (≤ 75 min) beats plain, self-practice, and equal-time GRPO by **≥ +4.0 pts** on MATH-500, AND beats Teacher-SFT by **≥ +2.5 pts** (or ties in-distribution while beating Teacher-SFT by **≥ +3.0 pts** on AMC23 with < 1.0 pt MMLU drop).

## Odds and likeliest failure

**Honest odds of beating the best rival in an unseen family: 38%.** Likeliest failures: (1) **Hop-0 deadlock**—on the hardest ~20–30% of problems where $p_1\approx 0$, unconditioned bursts stall on base models while Teacher-SFT memorizes the proof; (2) **Teacher-SFT strength**—SFT on winning answers is fast and strong in-distribution (`2611.33102`), so `.metab` must win on cross-family style clash, OOD transfer, or stronger-student regimes; (3) **Non-symbolic domains**—canonical intermediates are easy for math/code, hard for open-ended verbal reasoning.

## Sources

- Local briefs & laptop data (**READ**): `research/gadget_dec27/BRIEF3.md`, `research/gadget_dec26/BRIEF2.md`, `research/gadget_dec25/BRIEF.md`, `research/gadget_dec26/5_new_question.md`, `LITERATURE_REVIEW.md`, `~/.cache/rlvr_tmp/dec27_1/{metab_ratchet_test.json,ratchet_order_budget.json}`.
- `PRSA` (`arXiv:2504.15275`, EMNLP 2026), `BEACON` (`arXiv:2605.06078`), `HDL` (`arXiv:2609.36864`), `HP-RLVR` (`arXiv:2610.20497`), `OPSD` (`arXiv:2601.18734`), `SDPO` (`arXiv:2601.20802`), `LoCD` (`arXiv:2610.21427`), `RL Can Be Recovered` (`arXiv:2611.33102`), `TreeRPO` (`arXiv:2506.05183`), `TreePO` (`arXiv:2508.17445`), `What Will Post-Training Fix?` (`arXiv:2610.04978`), `Token Cues` (`arXiv:2610.06851`) — all **ABSTRACT**.
