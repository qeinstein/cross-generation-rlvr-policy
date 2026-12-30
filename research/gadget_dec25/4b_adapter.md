# Lane 4B: Inventing the Cross-Family RL Adapter

### 1. Verdict
**Test `DualFork` cheaply first (a ~4-hour Gate-1 shift check, then a ~6-hour Gate-2 accuracy test on 1× RTX 3090).** Internal-layer weight/activation transport fails across families because hidden spaces are non-canonical (and even two seeds of one model are only 4% alike), while raw-text shift predictors fail without a 7B brain (our 13.4% failure); `DualFork` bypasses both by expressing the RL decision rule in **anchor-logit dual space**—using the unseen host's own 7B contextual logits and unembedding geometry to synthesize on-policy fork tilts, then compiling them into an internal Rank-1 LoRA adapter via ~5 minutes of label-free install-time backpropagation.

---

### 2. The Unsolved Obstacle (One Sentence)
To turn ONE RL run into an internal weight change $\Delta W_T$ for an unseen architecture without shipping a teacher or texts, a $\le 4.5$ MB file must carry *which* choice RL prefers at high-entropy forks in a coordinate-free semantic representation that borrows the unseen host's own contextual brain—neither copying incompatible internal layer coordinates nor asking a tiny standalone network to understand math from raw text.

---

### 3. Four Distinct Adapter Mechanisms — and What Killed Three of Them

| Mechanism | Core idea | Killed? Why (including `BRIEF.md` failures) |
| :--- | :--- | :--- |
| **1. `Simplex-Field LoRA`** (Probability-simplex geometry) | Ship a 0.4 MB MLP $f_\phi$ predicting fork tilts purely from CDF-normalized $(H_t, m_t, p_0(v))$, 1-step lookahead entropy $H_{t+1}(v)$, and char class; compile into Rank-1 LoRA on host rollouts. | **KILLED.** Has zero token semantics, so it compiles only confidence sharpening + formatting bias. Repeats our own control failure (`BRIEF.md`: sharpened 67.6 vs real shift 78.0—"gain is content, not confidence") and cannot beat `Power-SMC` (`2602.10273`). |
| **2. `Byte-TFRT`** (Tiny byte-level teacher proxy) | Ship a 3 MB byte-level transformer $A_\phi(y_{t-128:t}, y_t)$ predicting scalar RL advantages to replace the multi-GB teacher pair in `TFRT` (`tfrt-llm.github.io`) on host rollouts. | **KILLED.** Directly repeats our **output-only net failure** (`BRIEF.md`: 1.5M net seeing text + top-32 strings closed only **13.4%**; 11× larger dropped to **12.1%**). Without a 7B language model's representation, a tiny raw-text net injects ~87% noise into the gradient. |
| **3. `Subspace-LoRA-Transfer`** (Layerwise weight transport) | Compress source Rank-1 factors by relative depth + activation signatures; at install, align each hidden layer of $M_T$ via ridge regression on self-rollouts and write $\Delta W_T$ directly (no gradients). | **KILLED.** Repeats our **4% seed-overlap** and **Granite −11.3%** failures (`BRIEF.md`), and repeats `Cross-LoRA` (`2508.05232`, ~14% retention on MC in PorTAL) and `RISER`/`Master Key` (`2601.09269`/`2604.06377`, −0.4 to +0.2 on MATH). Internal layers have no canonical cross-family basis. |
| **4. `DualFork`** (Anchor-logit dual operator + on-policy Rank-1 compilation) | Ship a 3.9 MB operator reading the host's *own* 7B contextual state via centered log-odds over 2,048 common anchor words $\mathcal{A}$, scoring top-16 candidates via their unembedding cosine profiles, and compiling synthesized fork tilts into an internal Rank-1 LoRA on $M_T$'s own rollouts. | **SURVIVOR.** Uses $M_T$'s 7B brain (fixes 13.4%), never matches internal layers (fixes −11.3% and 4% overlap), ships zero example texts (fixes Backward Scan 0–6%), and merges into $M_T$ for 1.0× standalone decoding. |

---

### 4. The Survivor: `DualFork` (Exact Enough to Code)

**Key insight (Output-Space Duality).** Every transformer computes logits $\ell_t = U\,\mathrm{LN}(h_t^{(L)})$. Intermediate layers are rotated and incompatible across families, *but* at the output interface the language itself is a canonical basis: restricting any model's logit vector $\ell_t^{(M)}$ to a shared pool $\mathcal{A}$ of common ASCII/English/math/LaTeX strings yields a **width-, depth-, architecture-, and rotation-invariant X-ray of that model's full 7B contextual mental state**—even for words ranked outside top-32 (e.g., latent mass on `"Wait"`, `"check"`, `"case"`, `"contradiction"`, `"therefore"`, `"boxed"`).

**What is in the shipped file (~3.92 MB total in fp16; made from ONE RL run $(\pi_S^{\text{RL}}, \pi_S^0)$, zero example texts):**
1. **Anchor vocabulary list** $\mathcal{A} = \{a_1,\dots,a_M\}$ ($M=2{,}048$, **~16 KB**): single-token UTF-8 strings from $V_S$ with highest RL-shift variance $\mathrm{Var}_{t \in \mathrm{Fork}_{20\%}}[\Delta_S(v \mid c_t)]$ among standard cross-tokenizer ASCII/math/discourse words.
2. **RL-weighted canonical semantic basis** $Z_{\mathcal{A}} \in \mathbb{R}^{2048 \times 64}$ (**262 KB** in fp16): built from $M_S$ alone by concatenating the centered source unembeddings $E_S = U_S[\mathcal{A}]$ (normalized) with the top-32 right singular vectors of the source RL fork-shift matrix $\Delta_S[\cdot, \mathcal{A}]$ (weighted $1{:}1$), then taking the top $k=64$ orthonormal left singular vectors. Thus $Z_{\mathcal{A}}$ spans *both* context semantics and RL's actual push/pull contrasts.
3. **Dual-Space Fork Operator** $F_\theta$ (**~1.82M params, ~3.64 MB** in fp16):
   - A 3-layer causal Transformer ($d=192$, 4 heads, ~1.45M params) reading a 16-step window of projected context states $\tilde{h}_{t-15:t} \in \mathbb{R}^{64}$ concatenated with 4 CDF-normalized uncertainty scalars $(\tilde{H}_t, \tilde{m}_t, \tilde{s}_t, t/T_{\max})$ to emit a hidden decision state $o_t \in \mathbb{R}^{192}$ and semantic shift direction $\tilde{d}_t = W_d o_t \in \mathbb{R}^{64}$;
   - A candidate interaction head (2-layer MLP, ~370K params) scoring each of the host's top-$K$ ($K=16$) candidate tokens $v_j$ using its anchor-projected unembedding profile $\tilde{u}_{v_j} \in \mathbb{R}^{64}$:
     $$\hat{\Delta}(v_j \mid c_t) = \langle \tilde{d}_t,\, \tilde{u}_{v_j} \rangle + \mathrm{MLP}_\theta\!\big(o_t,\, \tilde{u}_{v_j},\, \log p_0(v_j),\, \tilde{H}_t,\, \tilde{m}_t\big)$$
     and zero-centering $\hat{\Delta}$ over the top-16 support.
4. **Relative-depth update profile** $\rho_S \in \mathbb{R}^{32}$ (**64 bytes**): normalized layerwise Frobenius energy $\|\Delta W_S^{(\ell)}\|_F$ binned over relative depth $\ell/L_S$ (for depth-matched compilation).

**Gauge-invariant projections (identical formula in source $M_S$ and any unseen target $M_T$):**
Let $\mathcal{A}_\cap = \mathcal{A} \cap V_M$ (typically 1,500–2,000 exact matches across modern BPE tokenizers; multi-token anchors are skipped). Let $Z_\cap = Z_{\mathcal{A}}[\mathcal{A}_\cap] \in \mathbb{R}^{|\mathcal{A}_\cap| \times 64}$ and $Z_\cap^+ = (Z_\cap^\top Z_\cap + \lambda I)^{-1} Z_\cap^\top$ ($\lambda=10^{-2}$).
- **Context state (zero hidden-layer matching):** Given centered, unit-variance anchor logits $\bar{\ell}_t = \mathrm{zscore}(\ell_t^{(M)}[\mathcal{A}_\cap])$,
  $$\tilde{h}_t^{(M)} = Z_\cap^+ \bar{\ell}_t \in \mathbb{R}^{64}$$
- **Candidate embedding (works even for target tokens $v_j \notin \mathcal{A}$):** Given $M$'s unembedding matrix $U_M$ and anchor rows $E_M = U_M[\mathcal{A}_\cap]$, compute $v_j$'s cosine-similarity profile against all matched anchors, $k_M(v_j) = \mathrm{cos}(u_{v_j}^{(M)}, E_M) \in \mathbb{R}^{|\mathcal{A}_\cap|}$, then project:
  $$\tilde{u}_{v_j}^{(M)} = Z_\cap^+ \big(\mathrm{zscore}(k_M(v_j))\big) \in \mathbb{R}^{64}$$
  Notice why this handles host-specific cues (`2610.06851`): `"Okay"`, `"Alright"`, and `"Let's"` share nearly identical anchor-cosine profiles $\tilde{u}_v$, so a deliberation direction $\tilde{d}_t$ automatically promotes whichever opener sits inside $M_T$'s own top-16 support!

**Source training (ONE RL run, ~2 GPU-hours on 1× RTX 3090):**
Collect 2,000 math rollouts from $\pi_S^0$ and score them with $(\pi_S^{\text{RL}}, \pi_S^0)$ on top-20% high-entropy forks. Train $F_\theta$ to minimize fork-localized KL divergence over the top-16 support:
$$\mathcal{L}_{\text{src}}(\theta) = \mathbb{E}_{t \in \mathrm{Fork}_{20\%}}\Big[\mathrm{KL}\!\big(\mathrm{softmax}(\ell_t^{(S)} + \Delta_S)\,\big\|\,\mathrm{softmax}(\ell_t^{(S)} + \hat{\Delta}_\theta)\big)\Big]$$
with **two single-source anti-overfitting regularizers**: (i) **30% random anchor dropout** per batch (recomputing $Z_\cap^+$ on 70% of $\mathcal{A}$, simulating unseen tokenizers) and (ii) **isotropic Gaussian jitter** ($\sigma=0.1$) on $\tilde{h}_t, \tilde{u}_{v_j}$ so $F_\theta$ relies on distributed semantic axes rather than source-exact coordinates.

**Install inside an unseen model $M_T$ (~5 minutes on 1× RTX 3090; ZERO labels, ZERO teacher, ZERO shipped texts):**
1. **Anchor match & projection setup (~0.2 s CPU):** Intersect $\mathcal{A}_\cap = \mathcal{A} \cap V_T$, precompute $Z_\cap^+$ and normalized $E_T$.
2. **On-policy host rollouts (~2 min):** $M_T$ generates $N=256$ rollouts on unlabeled math prompts (zero answer checks; or host-generated math questions if none are provided). Fit 100-bin empirical CDFs $(\hat{F}_H, \hat{F}_m, \hat{F}_s)$ on $M_T$'s rollouts.
3. **Fork shift synthesis & Rank-1 LoRA compilation (~3 min):** At $M_T$'s top-20% high-entropy forks, evaluate $F_\theta$ on $(\tilde{h}_{t-15:t}^{(T)}, \{\tilde{u}_{v_j}^{(T)}, p_0(v_j)\}_{j=1}^{16})$ to produce top-16 logit tilts $\hat{\Delta}_T$ (clipped to $[-4, 4]$). Optimize a Rank-1 LoRA adapter $\Delta W_T = \{B_\ell A_\ell\}_{\ell=1}^{L_T}$ on MLP/attention projections (~150 Adam steps, layerwise LR scaled by interpolated $\rho_S(\ell/L_T)$) minimizing:
   $$\mathcal{L}_{\text{inst}}(\Delta W_T) = \mathbb{E}_{(x,y)\sim\pi_T^0,\, t\in\mathrm{Fork}_{20\%}}\Big[\mathrm{KL}\!\big(\mathrm{softmax}(\ell_t^{(T)} + \beta \hat{\Delta}_T)\,\big\|\,\pi_{T+\Delta W_T}(\cdot \mid c_t)\big)\Big] + \mu\|\Delta W_T\|_F^2$$
4. **Merge & discard:** Merge $\Delta W_T$ into $M_T$ (or export as standard 4.5 MB PEFT Rank-1 adapter) and delete the shipped file. **$M_T$ runs alone at 1.0× speed, normal decoding.**

---

### 5. Novelty Check (Searched in Four Wordings)
Searched arXiv (2025–Dec 2026) across *(i)* anchor logits/unembeddings + cross-family LoRA/RL, *(ii)* relative representations / anchor tokens + policy shift transfer, *(iii)* small network / hypernetwork compiling logit deltas into unseen-model weights, and *(iv)* unembedding Procrustes/SVD + cross-architecture transfer.
- **What is new (one sentence):** `DualFork` is the first ≤4.5 MB artifact from a single RL run that maps a host-invariant contextual state *directly through standardized anchor logits* and scores novel-tokenizer candidates via unembedding cosine profiles, synthesizing on-policy fork tilts that compile into an internal Rank-1 adapter inside an unseen family with zero teacher or labels at install.
- **Nearest papers and what they do not do:**
  - **`TFRT`** (`tfrt-llm.github.io`): compiles a source RL shift into an unseen family's weights (`Qwen3-4B→OLMo-3-7B`, +9.3 pp) on target rollouts, **but** requires the full multi-GB source RL + base pair live at install (no compact file).
  - **`Anchor-Projected Representations`** (`arXiv:2605.09875`): projects *intermediate hidden activations* on matched anchor texts into an anchor coordinate space to average static steering directions (refusal/behavior detection; +0.46% refusal steering), **but** aligns hidden layers, needs matched texts, never trains a contextual decision operator, and never compiles RL math adapters.
  - **`Cross-LoRA`** (`arXiv:2508.05232`): projects internal LoRA weights directly via SVD (`LoRA-Align`/`LoRA-Shift`), which fails on generation (~14% lift on multiple-choice in PorTAL) because hidden layers are non-canonical.

---

### 6. Cheapest Kill Test, Free Rival, Most Likely Failure & Honest Chance
- **Two-stage kill test (1× RTX 3090, ~10 GPU-hours total):**
  - *Gate 1 (~4 GPU-h, kills fast without accuracy evals):* Extract `DualFork` (3.9 MB) from `Qwen2.5-7B SimpleRL-Zoo` and test **share of true Qwen RL shift closed** (mapped via byte/shared-token alignment) on **unseen `Granite-3.3-2B`** and **`Llama-3.2-3B`** rollouts (plus `Qwen3-1.7B` sanity check). **Pass mark:** $\ge 25\%$ shift closed in `Qwen3-1.7B` AND **$\ge +15\%$ positive shift closed in unseen Granite** (our prior joint file got **−11.3%**, output-only net **13.4%**). If Gate 1 fails, kill immediately.
  - *Gate 2 (~6 GPU-h):* Compile `DualFork` (~5 min each) into unseen `OLMo-3-7B`, `Granite-3.3-2B`, and `Llama-3.2-3B`, and score generated **MATH-500 pass@1** (avg@8) at **1.0× inference**.
- **Free rivals it must beat:**
  - *Equal-compute (1.0× inference):* **Best low-temperature (`T=0.25`/greedy) + unsupervised `Opening-Cue` (`2610.06851`)** (lifts OLMo-3-7B 42→78, Qwen3-4B 54.9→71.5, Llama-3.1-8B ~0).
  - *Harder 1.5×-compute rival:* **`Opening-Cue + Power-SMC`** (`2602.10273`, 1.44× latency).
  - **Gate-2 pass mark:** Beat `Low-Temp + Opening-Cue` by **$\ge +3.0$ pp on MATH-500** across at least two unseen families (and $\ge +3.0$ pp over `Low-Temp` alone on cue-poor Granite/Llama), and beat a **shuffled-anchor `DualFork` control** by $\ge +3.0$ pp.
- **Most likely way it fails:** Two compounding bottlenecks: *(1) Cross-family anchor-logit distribution shift*—even z-scored, a math-tuned Qwen2.5 source and a general-pretrained Granite/Llama target assign different background log-odds patterns to the 2,048 anchors, degrading $F_\theta$'s transfer; *(2) Procedure vs. arithmetic ceiling*—anchor-logit dual space captures procedural/strategic RL shifts (`So→Wait`, checking, formatting, openers), not problem-specific arithmetic corrections (`x=3` vs `x=5`), so gains may shrink below +3 pp over free `Opening-Cue + Low-Temp`.
- **Honest chance of passing Gate 1 and Gate 2 on an unseen family:** **30%.** Higher than external sampling controllers because `TFRT` already proved cross-family output shifts compile into +9.3 pp weight gains and `DualFork` avoids every known failure mode in `BRIEF.md`; capped at 30% because single-source anchor-logit transfer across unrelated pretraining distributions is genuinely hard and untested.

---

### 7. Sources
- **READ:** `arXiv:2610.24663` (Zhang et al., *What RL Brings to Reasoning*), `arXiv:2612.00364` (Sikora, *Separating Base-Model and RL Contributions*), `arXiv:2605.06241` (*ReasonMaxxer*), `arXiv:2610.06851` (Wang et al., *Token cues*), `arXiv:2602.10273` (*Power-SMC*), `https://tfrt-llm.github.io/` (*TFRT*), `https://github.com/ramp-public/portallib` (*PorTAL*).
- **ABSTRACT:** `arXiv:2605.09875` (*Anchor-Projected Representations*), `arXiv:2508.05232` (*Cross-LoRA*), `arXiv:2601.09269` (*RISER*), `arXiv:2604.06377` (*Master Key*).
