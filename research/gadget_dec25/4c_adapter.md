# Lane 4C: Laptop Kill-Test Results & Remaining Adapter Proposal

### 1. Verdict on the Three Ideas (Unsoftened)
All three word-free fork recognizers—and `DualFork` (4B)—are **dead**. On `SmolLM2-135M` base→instruct (`kill_tests.log`; 273 train forks, 236 test forks, 64 fate forks; 16 test positions in unseen `gpt2`, `opt`, `pythia`):

- **`DepthVote`** (logit-lens trajectory): **Dead.** Within `smol`: top-1 pick **14.0%** (chance 12.5%), share closed **−12.0%** (temp-only −6.0%). Cross-family: **−46.7%** (`gpt2`), **−11.7%** (`opt`), **−30.3%** (`pythia`).
- **`PerturbSens`** (noise sensitivity): **Dead.** Within `smol`: top-1 pick **19.9%** (chance 12.5%), share closed **−2.2%** (harmful in source).
- **`FateCompile`** (short-horizon rollout fate): **Dead.** Within `smol`: top-1 pick **20.3%** (chance 25.0%), share closed **+7.6%**, losing to temp-only (**+10.0%**).
- **`DualFork` (4B):** **Dead.** Reading host next-word probabilities into a shift net is `Inverse Value Learning`'s `Cascade` scheme (`arXiv:2410.21027`, Sec. 4.1 & 5), which transferred worse from 1.1B to 7B than text-only residual prediction; a shared-word score rule closed only **0.8%** in another agent's toy test (below a 5.9% constant push).

**Sole survivor — the linear control (`PlatoDelta`):** A linear rule $h \mapsto \Delta h$ fit at 65% depth in `smol` ($R^2=0.998$ vs $0.065$ constant; within-`smol` layer-20 patch closes **+11.7%**, vs +23.0% true $\Delta h$ and **−41.2%** constant), carried by an orthogonal rotation fitted on 128 program-made arithmetic sums. At gain 0.3 it closed **+7.4%** (`gpt2`), **+9.8%** (`opt`), and **+12.2%** (`pythia`), crushing constant shift (**−7.0%**, **−21.7%**, **−101.9%**) and random rotation (**+0.9%**, **+0.4%**, **−9.1%**).

---

### 2. Best Remaining Adapter Proposal: `PlatoDelta`
I have **nothing better than the state-dependent linear rule**. It is the only method that survived unseen architectures, and it installs directly as an internal weight change with no labels, no teacher, and no helper model at run time.

**File contents (~0.5–1.2 MB fp16, from ONE RL run $(\pi_S^{\text{RL}}, \pi_S^0)$, zero teacher texts):**
1. A deterministic 20-line seed generating $N=512$ short arithmetic/algebra probes (`Compute a + b =`, `If x = a then 2x =`; **<1 KB**).
2. At 1–3 relative depths $r^* \in \{0.50, 0.65, 0.80\}$, the source's centered, RMS-scaled probe states in its top-$r$ ($r=128$) PCA basis: $P_S^{(r^*)} \in \mathbb{R}^{512 \times 128}$ (**~393 KB**) plus RMS scale $s_S^{(r^*)}$.
3. At each $r^*$, a linear **state-to-change operator** $(G_S^{(r^*)} \in \mathbb{R}^{128 \times 128}, b_S^{(r^*)} \in \mathbb{R}^{128})$ (**~100 KB**) fit once by ridge regression on source high-entropy math forks: $\Delta h_S \approx G_S(h_S - \mu_S) + b_S$.

**Install into an unseen model $M_T$ (width $d_T$, depth $L_T$, tokenizer $V_T$):**
1. **Align (~2 s, no labels/teacher):** Run $M_T$ on the 512 procedural probes to get $H_T^{(\ell^*)}$ at $\ell^* = \lfloor r^* L_T \rfloor$. Center ($\mu_T$), RMS-scale ($s_T$), and take one SVD of $(P_S^{(r^*)})^\top \tilde{H}_T^{(\ell^*)} = U\Sigma V^\top$ to get orthogonal $Q = U V^\top \in \mathbb{R}^{128 \times d_T}$ (`Plato's Key`).
2. **Materialize as a rank-128 residual LoRA (0 min training):** Conjugate $G_S$ by $Q$ inside layer $\ell^*$:
   $$h_T' = h_T + \gamma\big((Q^\top G_S Q)(h_T - \mu_T) + s_T Q^\top b_S\big)$$
   With $A=Q$ and $B=\gamma Q^\top G_S$, this is a standard rank-128 LoRA plus bias added to layer $\ell^*$'s residual output. Discard the file; $M_T$ runs alone at 1.0× speed. *(Optional ~3 min step: run hooked $M_T$ on 256 unlabeled self-rollouts to compile its top-20% fork logits into a full-depth Rank-1 LoRA.)*

**Obstacle removed:** Static steering vectors (`RISER`, `Master Key`) failed badly in our test (−7% to −102%). Conjugating a *state-dependent operator* $Q^\top G_S Q$ adapts the push to each hidden state, while $M_T$'s own upper layers and unembedding head translate $\Delta h_T$ into $M_T$'s native tokenizer with no vocabulary map.

---

### 3. Nearest Published Work & One-Sentence Novelty
- **`Plato's Key`** (`arXiv:2612.33762`, **READ**): aligns hidden states across 12 base models / 8 families via centering, orthogonal rotation, and uniform scale (72.5% median fact-swap retention), **but** copies frozen *fact states* from a live donor on matched prompts—not a learned *change operator* installed as weights.
- **`TFRT`** (`https://tfrt-llm.github.io/`, **READ**): transfers RL into unseen-family weights (`Qwen3-4B→OLMo-3-7B`, +9.3 pp), **but** needs the full multi-GB source pair at install.
- **`Inverse Value Learning`** (`arXiv:2410.21027`, **READ**) & **`Cross-model Control`** (`arXiv:2410.17599`, **READ**): shift output logits with a live 15M–7B helper model; `IVL`'s logit-reading `Cascade` degraded on transfer.
- **`RISER`** (`arXiv:2601.09269`, **ABSTRACT**) & **`Master Key`** (`arXiv:2604.06377`, **ABSTRACT**): static steering across Qwen/Llama (−0.4 to +0.2 on MATH).

**Novelty (one sentence):** `PlatoDelta` is the first sub-megabyte, teacher-free adapter that carries a *state-dependent linear post-training change operator* $G_S$ across unseen families via an orthogonal rotation fitted on deterministic procedural probes, conjugating it directly into an internal residual LoRA $Q^\top G_S Q$.

---

### 4. Cheapest Kill Test & Honest Chance
Toy-test limits: 16 positions, no target temperature-only control, one gain ($\gamma=0.3$), chat tuning instead of math RL, and 70M–135M models.

- **Kill test (~3 GPU-hours on 1× RTX 3090):** Fit `PlatoDelta` (1.2 MB, 3 depths, $r=128$) on `Qwen2.5-7B SimpleRL-Zoo` minus its base; install into unseen `Granite-3.3-2B`, `Llama-3.2-3B`, `OLMo-3-7B` (2 s each).
  - *Gate 1 (200 MATH rollouts, $\gamma \in \{0.1, 0.3, 0.5, 1.0\}$):* Beat **target temperature-only**, **constant-shift**, and **random-rotation** controls by $\ge +10$ pp and close $\ge +15\%$ shift in $\ge 2$ unseen families.
  - *Gate 2 (MATH-500 pass@1, 1.0× inference):* Beat **`Low-Temp + Opening-Cue`** (`arXiv:2610.06851`, **READ**) by $\ge +3.0$ pp in $\ge 2$ unseen families.
- **Honest chance of a clear accuracy gain ($\ge +3$ pp) in an unseen family:** **25%.** It is the only method positive across all three unseen toy families and well above constant/random controls, yet math RLVR is subtler than chat tuning, single-depth patching captured only half of within-`smol` shift (+11.7% vs +23.0%), and a target temperature-only control remains untested.
