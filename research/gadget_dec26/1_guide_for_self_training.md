# Lane A: The File as a Guide for the Host's Own Learning

## 1. Verdict

**Run one cheap Colab L4 kill test (2.4 h, ~6.5 of 110 units; 35-min stop gate) on `Procrustes-Critic Self-Training` (`PC-SelfTrain`); drop style, update-geometry, depth-dynamics, and fork-jump guides.**
It clears the 16k word-shift wall and Lane 3's dead judge test—passing unpaired cross-family alignment on the laptop with no shipped text—yet honest odds of +5 pp over the best free rival in an unseen family are **15%**, because free majority-vote self-training already captures most incoherent-error RL gains (`2610.20898`).

## 2. The Obstacle and the Broken Assumption

Prior tries asked a small file to predict *which of 16,000 next words* RL prefers, hitting a rank wall (+3 pp at home vs +15 pp real shift). Guiding ≤10 minutes of host self-training hits a harder wall: **free majority-vote and confidence self-training (Rival 2) already gets most RLVR gains with no file**, because random vote errors cancel across batches (`2610.20898`, `2504.16084`, `2603.17775`: `Qwen3-1.7B-Base` 53.5→65.1% free). A ≤4.5 MB file beats Rival 2 only by carrying the one signal absent from unlabeled rollouts—source RL verifier outcomes $r^*\in\{0,1\}$—to fix **split prompts** (17.7% of `Qwen3-1.7B` MATH problems lack a majority in 3 tries yet hold a right answer) and **confident-wrong traps** (28.0% of top-25% confident boxed traces are wrong; 52.2% on Level 5). We break two assumptions: drop the 16k word table (output = 1 scalar score), and fix **both mistakes in Lane 3's dead judge test**: a 1M text net failed across families (AUC 0.53–0.59) by trying to do math from strings, whereas a 3B–8B host *already computes math in its hidden states* (`2505.12225`, `2608.17124`); and summing the 7B shift failed (AUC 0.48–0.74 vs confidence 0.80; `q_adv` 0.526; `shift_sum` $r=+0.606$ with shortness) because softmax cancels $V(s_t)$. The file only locates the host's truth axis via unpaired geometry.

## 3. Ideas Invented and What Killed Them

None of these five mechanisms uses a 16k word-shift table:

1. **`BehavDisc-TTRL` (RL-vs-Base style; no shift/labels).** Tokenizer-free discourse/structure classifier on `RL` vs `base` text. **Killed (`test_hypotheses_1.py`):** on `Qwen3-1.7B` boxed disagreements (`n=159`), picks right **51.6%** (no-format **49.1%**) vs free `box+short` **57.2%**; across families (`[128..1023]`, `ok2`), AUC is **0.442** (OLMo), **0.548** (Granite), **0.454** (StableLM), **0.481** (Qwen boxed) vs `short` (0.652/0.649/0.444/0.709). RL traces are longer (Level-5 median 660 vs right base 488).
2. **`MetaGeom-TTRL` (update geometry; no shift/judge).** Carry layer/module scales and KL budgets. **Killed (`save_qwen_diagnostics.py`):** `Qwen3-1.7B`'s +12 RL LoRA (`p4`) correlates **$r=+0.830$** in layer norms with shuffled shifts (`c4_shuffled`, +1.9 pp) and **$r=+0.850$** with sharpening (`c4_sharpen`, +1.8 pp), with matching module shares (`gate 0.66/0.62`, `up 0.51/0.52`) despite weight cosines **0.003/0.033**. Shape reflects architecture + AdamW (`2602.01599`, 4% seed overlap).
3. **`DepthDyn` (alignment-free depth critic; no words/shift).** Probe on logit-lens curves at $\{25,50,75,100\}\%$ depth + residual velocity. **Killed (`exp1_aligned_truth_probe.py`):** on `FACT`, accuracy (**87.5/82.5/77.5%**) trails `free_conf` (**90.0/90.0/82.5%**) in all three unseen families, and hits **48.9%** on `ARITH`.
4. **`ForkProto-DPO` (unpaired fork-jump preference; no labels).** Align post-fork jumps $\Delta z=\mathrm{pool}(z_{t^*:t^*+W})-z_{t^*}$ of host branches with RL-preferred jumps in 64-dim space. **Killed (`exp2_fork_proto.py`):** on unseen hosts' forks (`OPT` 35, `GPT-2` 39, `Pythia` 43), `ForkProto_Proc` averages **51.8%** (`51.4/43.6/60.5%`), losing to shuffled (**53.5%**) and `free_conf` (**57.3%**) in every family (`Rdg` 48.4%, `rival3` 44.8%, `own_ceil` 61.9%). Unlabeled jumps entangle wording.
5. **`PC-SelfTrain` (`Procrustes-Critic Self-Training`).** **Survivor**—verifier-anchored, confidence-orthogonal internal truth probe via unpaired Procrustes.

## 4. The Survivor: `PC-SelfTrain`

**File (~0.83 MB; no text, teacher weights, or vocab table):** `M=4,096` ASCII/math words + counts $n_S(w)$ (**43 KB**); unwhitened PCA-64 word averages $\bar{Z}_q^{(S)}\in\mathbb{R}^{4096\times 64}$ at $q\in\{50\%,75\%,95\%\}$ of $M_S^0$ (`int8` + 192 `fp16` scales, **787 KB**)—centered, scalar-RMS scaled (no per-dim whitening, which hurts transfer, `2611.41870`); and six probes $v_q^{\text{end}}, v_q^{\text{step}}\in\mathbb{R}^{64}$ (`fp16`, **<1 KB**).

**From one RL run ($M_S^0\to M_S^{\text{RL}}$):** Collect same-problem right/wrong boxed pairs $(y^+,y^-)$ from $M_S$'s RL rollouts (verifier $r^*$, upweighting confident-wrong pairs where $\log\pi_S^0(y^-)>\log\pi_S^0(y^+)$). On $M_S^0$'s PCA-64 states, form $d_q=\mathbb{E}[z_{q,\text{end}}(y^+)-z_{q,\text{end}}(y^-)]$ and project out the direction $\hat{c}_q$ predicting $\log\pi_S^0(y)$ (`2604.24801`):
$$v_q^{\text{end}} = \frac{d_q - \mathrm{proj}_{\hat{c}_q}(d_q)}{\|d_q - \mathrm{proj}_{\hat{c}_q}(d_q)\|_2}.$$
Form $v_q^{\text{step}}$ identically at `\n\n` step ends from the same $r^*(y)$.

**Install in any unseen host $M_T$ (~8 min on 1 L4; no labels, teacher, or text):**
1. **Self-rollouts (~3.5 min):** Sample $K=8$ answers ($T=0.7$, max 1,024 tokens) on $N=64$ unlabeled math prompts (512 rollouts).
2. **Unpaired Procrustes (~45 s):** Extract $M_T$'s scalar-RMS PCA-64 states at $\{50\%,75\%,95\%\}$, average per shared word $w\in\mathcal{W}_\cap$, weight $\omega_w=\min(5,\sqrt{n_S n_T/(n_S+n_T)})$, solve one $64\times 64$ SVD/depth:
   $$U S V^\top = \mathrm{SVD}\!\Big(\sum_{w\in\mathcal{W}_\cap}\omega_w^2\,\bar{z}_{q,w}^{(T)}(\bar{z}_{q,w}^{(S)})^\top\Big),\qquad Q_q = U V^\top \in O(64).$$
3. **Self-gated credit (<5 s):** Score $V_{\text{end}}(y_{i,k})=\sum_q \alpha_q \langle Q_q v_q^{\text{end}}, z_{q,\text{end}}^{(T)}(y_{i,k})\rangle$, z-scored per prompt ($\tilde{V}_{i,k}$). **Safety gate:** check agreement AUC of $\tilde{V}$ against $\ge 6/8$ majorities; if $<0.55$, anneal $\gamma\to 0$ (reverts to Rival 2). Veto a $\ge 5/8$ majority only if $\bar{V}_{\text{maj}}<-1.0$ and a $\ge 2/8$ rival has $\bar{V}_{\text{alt}}>+0.5$. On split prompts ($\le 4/8$), rank clusters by $S(a)=\sum_{k\in a}\sigma(\gamma\tilde{V}_{i,k}+\eta\tilde{C}_{i,k})$ and redistribute step credit via $\Delta V_{i,k,s}=V_{\text{step}}(s)-V_{\text{step}}(s-1)$ (mean-preserving, `2610.24515`).
4. **Compile adapter (~3.5 min):** Train Rank-4 LoRA $\Delta W_T$ on layers $\ge 0.30 L_T$ for 2 offline GRPO epochs (32 clipped steps, KL anchor $\beta$, top-20% fork weights + `TTRL-Guard`), merge $\Delta W_T$, delete the file. Post-install: standalone 1-pass model.

**Delta over Rival 2 & expected gain:** Rival 2 sees only majority vote + confidence; `PC-SelfTrain` adds only the verifier-anchored, confidence-orthogonal truth axis. On `Qwen3-1.7B` (`sim_guide_requirement.py`, `n=896`), `Maj@3=57.1%` vs `Pass@3=69.2%`; a $p=0.75$–$0.80$ split tie-breaker adds **+5.2–6.1 pp over `Maj@3`**, or **+2–4 pp over `Maj@3+conf` at home**. In an unseen correlated-error family (`SmolLM3-3B-Base`, `Llama-3.1-8B-Base`; `CASE` `2608.17124` adds +16.8–19 pp over MV above 0.60 AUC), expect **+3–6 pp over Rival 2** (+8–14 pp over base) *if transferred math AUC $\ge 0.65$*.

## 5. Laptop Test

Artifacts: `~/.cache/rlvr_tmp/dec26_A/` (fit `192..1023`, choice `128..191`; `0..127` and `>=1152` untouched).

**Exp 1 (`exp1_aligned_truth_probe.py`, `SmolLM2-135M`→`OPT-125m`, `GPT-2`, `Pythia-70m`):** Disjoint MATH-fit texts (`src=80`, `tgt=80`, ~212 shared words, zero shared text) on length-matched `FACT` (40 pairs) and `ARITH` (60 pairs):

| Target (`FACT`, %) | `conf` | `CCS` | `own` | `PAIR` | `UNP_64/32` | `Rdg` | Shuf | `Depth` |
|---|---|---|---|---|---|---|---|---|
| `OPT-125m` (.99) | 90.0 | 65.0 | 60.0 | 65.0 | **70.0/62.5** | 67.5 | 50.0 | 87.5 |
| `GPT-2` (.94) | 90.0 | 72.5 | 75.0 | 70.0 | **67.5/75.0** | 70.0 | 32.5 | 82.5 |
| `Pythia-70m` (.62) | 82.5 | 52.5 | 50.0 | 55.0 | **55.0/50.0** | 60.0 | 40.0 | 77.5 |
| **Mean** | **87.5** | **63.3** | **61.7** | **63.3** | **64.2/62.5** | **65.8** | **40.8** | **82.5** |

Unpaired Procrustes keeps **~100% of native `own_DoM`** (64.2 vs 61.7%), matches illegal `PAIR_bg` (63.3%), beats shuffled by **+23.3 pp**, and rescues **11/15 (73.3%)** of `free_conf`-wrong facts. **Against us:** `free_conf` (87.5%) beats all probes on 1-token facts and naive blending hurt `GPT-2` (90→80%), proving self-gating is mandatory; on `ARITH`, 125M models are near-blind (`free_conf` 51.1%, `own_DoM` 50.0%), so `UNP_Rdg` (60.6%) cannot prove math transfer.

**Exp 2 (`exp2_fork_proto.py`, `SmolLM2-135M`→`Instruct` on unseen hosts' forks):** `OPT`/`GPT-2`/`Pythia` (`n=35/39/43`): `free_conf` **62.9/46.2/62.8%** (57.3%), `rival3` **34.3/51.3/48.8%** (44.8%), `ForkProto_Proc` **51.4/43.6/60.5%** (51.8%), `Rdg` **42.9/51.3/51.2%** (48.4%), `shuf` **45.7/59.0/55.8%** (53.5%), `own_ceil` **60.0/76.8/49.0%** (61.9%). Static truth axes align unpaired; unlabeled RL jumps do not.

## 6. Nearest Papers (up to December 2026)

1. **Alpman & Altun (`2611.41870`, Nov 2026):** Procrustes + DoM keeps 94–99.5% native AUROC across Qwen, Gemma, Llama 3.1, OLMo 3 (MATH-500 ~0.78 vs 0.79); Ridge/whitening hurt. *Missing:* 600 paired sentences, no adapter, drops on disagreement.
2. **CASE (`2608.17124`, Aug 2026):** 1D hidden-state axis beats MV by +16.8–19 pp above 0.60 AUC. *Missing:* single-model labeled probe, no adapter.
3. **HSRM (`2608.30841`), ELHSR (`2505.12225`), ReProbe (`2511.06209`):** Tiny hidden-state verifiers rival PRMs on MATH. *Missing:* per-family labels, Best-of-N only.
4. **PAIR (`2605.17877`, NeurIPS 2026):** Step probes give GRPO rewards and expose prefix contamination. *Missing:* single-model labeled probe.
5. **Wrong Votes, Right Gradients (`2610.20898`), TTRL-Guard (`2605.19444`), CoVerRL (`2603.17775`):** Zero-file self-training rivals. *Missing:* cross-family verifier signal.
6. **Duan (`AACL 2026`) & TransLatent (`2612.09098`):** Cross-domain axes near-orthogonal; unpaired alignment without RL/adapters.

## 7. Kill Test (One Colab L4, 24 GB, 2.4 h, ~6.5 of 110 Units)

- **Gate 0A (35 min, 1.6 units):** Build the 0.83 MB file from `Qwen2.5-7B-SimpleRL` (`192..703` × 4 rollouts); align `Qwen3-1.7B-Base` unpaired on its rollouts; score within-problem boxed AUC on `128..191` + `1024..1151`. **Stop** if AUC $<0.62$ or lead over shuffled $<+8$ pts.
- **Gate 1 (110 min, 4.9 units — unseen `SmolLM3-3B-Base`, BF16):** Six arms (~8 min each, 64 MATH-fit prompts × 8 rollouts, Rank-4 LoRA layers $\ge 30\%$): (0) Best temp + cue (Rival 1); (1) Free `TTRL-Guard` + conf + consensus probe (Rival 2); (2) 65 KB unigram list (Rival 3); (3) **`PC-SelfTrain` (0.83 MB, unpaired)**; (4) Diagnostic `+256` unlabeled anchors (~25 KB); (5) Shuffled control. Count right answers on **500 MATH-500 test problems** (strict + lenient).
- **Pass mark (95% paired CI):** `PC-SelfTrain` beats `max(Rivals 1–3)` by **$\ge +3.5$ pp** (oral target $\ge +5.0$ pp), CI $>0$ on both graders, and beats shuffled by **$\ge +2.5$ pp** (CI $>0$).

## 8. Odds, Most Likely Failure, and Smallest Rule Change

- **Honest odds of $\ge +5$ pp over best free rival in an unseen family: 15%** (Gate 0A: 40%; $\ge +3.5$ pp on `SmolLM3-3B`: 22%; robust $\ge +5$ pp: 15%).
- **Most likely failure:** Math-error axes may be model-specific (`Duan 2026`; `2611.41870` dropped on disagreement) or hit by prefix contamination (`2605.17877`), dropping AUC below 0.60; even at 0.65 AUC, `CoVerRL`/`TTRL-Guard` may leave $<5$ pp headroom.
- **Smallest rule change:** If Gate 1 fails unpaired while Arm 4 passes, allow **300–600 unlabeled anchor sentences (~30 KB)** for paired Procrustes (`2611.41870`). If Arm 4 fails too, +5 pp over label-free self-training under zero-label rules is likely unreachable.

## 9. Sources

- **READ (repo):** `BRIEF2.md`, `BRIEF.md`, `LITERATURE_REVIEW.md`, `PREREGISTERED_NAMES.md`, `research/gadget_dec25/{1_shared_socket,1_CHECK,2_CHECK,3_carry_the_judge,3_CHECK,4b_adapter,4_CHECK,5_RECOMMENDATION,6a_more_answers,6b_attack_and_mechanism}.md`, `results/adapters_v2/7b_1.7b/{p4_n1024_e3,c4_teacher,c4_sharpen,c4_shuffled,sft,dpo}_s42.json`.
- **ABSTRACT (web search, Dec 2026):** `arXiv:2611.41870`, `2608.17124`, `2608.30841`, `2605.17877`, `2505.12225`, `2511.06209`, `2504.05419`, `2604.24801`, `2602.00986`, `2610.20898`, `2605.19444`, `2603.17775`, `2504.16084`, `2505.19590`, `2511.04902`, `2609.18587`, `2610.24515`, `2612.09098`, `2602.01599`, `2503.01307`, Duan (AACL-IJCNLP 2026).
- **Laptop artifacts (`~/.cache/rlvr_tmp/dec26_A/`):** `save_qwen_diagnostics.py` + `qwen_numpy_diagnostics.json`; `test_hypotheses_1.{py,log}`; `sim_guide_requirement.{py,log}`; `exp1_aligned_truth_probe.{py,log,json}`; `exp2_fork_proto.{py,log,json}`.
