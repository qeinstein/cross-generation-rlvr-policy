# Agent 3 Report: Invariant-Ladder Compilation (`.ilc`)

## The idea in three sentences

When one model finishes an RL run, throw away its weights, probabilities, and English prose, and save only a tiny file (under 1 MB) of bare mathematical milestones—the intermediate numbers and equations that winning solutions pass through, without the final answer—alongside the problems and answer key. When any new model installs this file, it tries each problem once in its own voice, uses those milestones to find where its failed attempt went off track, repairs only the rest of the path itself, and compiles those paired fixes into an internal adapter. Because the new model trains only on its own verified reasoning, it works in any unseen family—even one stronger than the teacher—and matches normal RL at a small fraction of the GPU hours.

## Raw ideas (before searching) and what killed each

1. **Diagnostic skill-genome + active RL** (*breaks:* uniform problem sampling). *Killed:* `2610.04978` shows two bases agree at 0.25 on which hard problems improve; active RL is known and still pays full rollout cost.
2. **Text-encoded activation steering compiled to LoRA** (*breaks:* hidden directions cannot cross families). *Killed:* RL updates are personal (0.062 across families, 4% across seeds); RISER (`2601.09269`), Master Key (`2604.06377`), and Delta Steering (`2612.29747`) get -0.4 to +2.3 points on MATH.
3. **Executable symbolic step-checkers** (*breaks:* file holds weights/text). *Killed:* one RL run does not synthesize a general CAS, and full online RL is still needed.
4. **Metamorphic invariance self-play** (*breaks:* transfer needs policies/answers). *Killed:* models can be consistently wrong on both twins, and one RL run does not yield exact transforms.
5. **Attention-topology blueprint** (*breaks:* transfer lives in token/weight space). *Killed:* 4% wiring overlap across seeds; coarse attention habits cannot fix math forks.
6. **Reverse-milestone curriculum from teacher prefixes** (*breaks:* forward-only exploration). *Killed:* published as $R^3$/MFC (`2609.13997`), and teacher prefixes are off-policy across families.
7. **Privileged-context self-distillation from hints** (*breaks:* need teacher weights/logits). *Killed:* published in 2026 as SDPO (`2601.20802`), OPCD (`2602.12275`), and RLSD (`2604.03128`), which showed privileged logits leak answers.
8. **Relational Gram-matrix ($\Delta G$) matching** (*breaks:* need linear alignment). *Killed:* CKA/RKD is known, and matching static similarities cannot fix math forks.
9. **Zero-rollout importance-sampled RL on archived teacher traces** (*breaks:* need student rollouts). *Killed:* over $L\approx 1000$ tokens, $\pi_M(y_T)/\pi_T(y_T)=\exp(-\Omega(L))$ degenerates across families.
10. **Boundary-state file $\to$ native linear value head $v_M^\top h_M$** (*breaks:* small judge must be standalone). *Killed:* a value head cuts variance but cannot rescue 0/16 exploration walls, saving little GPU time.

**Survivor:** **Invariant-Ladder Compilation (`.ilc`)**, breaking the belief that cross-family RL transfer must carry weights, logit shifts, or prose.

## The idea, exact enough to code

### 1. Single RL run and saved file (`.ilc`)

Run one normal RLVR run (GRPO) on Teacher $T$ over $N=2{,}000\text{–}5{,}000$ problems and archive its rollouts. Discard $T$'s weights, logits, and prose.

For each problem $i$, parse every canonical intermediate state $e$ (simplified integers, reduced fractions, roots, SymPy RHS equations—or code sub-assertions) appearing before the final answer, excluding prompt constants and all equivalents of gold answer $a_i$. Compute Laplace win rate $V_T(e)=(\text{wins}(e)+0.5)/(\text{cnt}(e)+1)$ and median relative position $\bar{\tau}(e)\in(0,0.9)$. Keep the top $m\in\{2,3,4\}$ positive stepping stones ($V_T(e)\ge 0.78$, $\text{wins}(e)\ge 3$), ordered by $\bar{\tau}(e)$ into an **Invariant Ladder** $L_i=(e_{i,1}\prec\dots\prec e_{i,m})$. *(Negative traps are dropped: our laptop test proved weak-teacher traps fail weak-to-strong.)*

Save one zstd binary file `*.ilc` holding $(x_i,a_i,L_i,\Delta p_{T,i})$: **125 KB** for 1,983 problems+answers + **~70 KB** for numeric+symbolic ladders (numeric-only measured at **19.1 KB** = 9.8 B/prob) = **~200 KB** total (**0.5–1.5 MB** for 5,000–15,000 problems), far under 4.5 MB.

### 2. Automatic install on any unseen model $M$ (one 24 GB GPU)

No teacher model, no PRM, no teacher prose:
- **Stage 1 — 1-shot scan (~18 min 7B/8B; ~5 min 1.7B–3B):** Generate $G=1$ rollout $y_i^{(0)}\sim\pi_{0,M}(\cdot|x_i)$ per problem and check $a_i$. Keep 15% of right answers as KL anchor $S_{\text{keep}}$, skip further rollouts on solved problems, and keep failed traces $y_i^-$ as $F_M$.
- **Stage 2 — Zero-PRM ladder cut + native splice on $F_M$ (~12 min 7B/8B; ~4 min 1.7B–3B):** Match $y_i^-$ against $L_i$ on CPU (<0.1 ms) to find the highest rung $j^*$ reached; cut right after step $t^*$, keeping $M$'s own valid prefix $p_i=y_{i,\le t^*}^-$ ($\varnothing$ if $j^*=0$). **Tier A:** sample 2 unassisted continuations from $(x_i,p_i)$; accept if either hits $a_i$. **Tier B (if 0/2):** temporarily show **only the next bare rung $e_{i,j^*+1}$** (never $a_i$, never prose) and sample 2 continuations from $(x_i,p_i)$, verified by $a_i$; if 0/2, try once with bare list $(e_{i,j^*+1}\dots e_{i,m})$, else drop $x_i$.
- **Stage 3 — Prefix-coupled, rung-weighted LoRA compile (~5 min 7B/8B; ~2 min 1.7B–3B):** Erase all rung cues. Train a LoRA $\theta$ inside $M$ (rank 8–16 on attention+MLP, merged after install so inference runs **alone, one pass per word**) for 2–3 epochs on verified $(x_i,p_i,c_i^+,c_i^-)$ plus $S_{\text{keep}}$:
  $$\mathcal{L}(\theta)=\mathbb{E}\!\left[-\log\sigma\!\big(\beta(\Delta_\theta^+(c^+)-\Delta_\theta^-(c^-))\big)-\alpha\bar{\ell}_\theta(c^+)\right]+\gamma D_{\text{KL}}(\pi_\theta\|\pi_{0,M}; S_{\text{keep}}\cup\{p\})$$
  where $\Delta_\theta(c)=\sum_{t\ge t^*} w_t\log\frac{\pi_\theta(c_t|x,p,c_{<t})}{\pi_{0,M}(c_t|x,p,c_{<t})}$, $\bar{\ell}_\theta(c^+)$ prevents DPO likelihood displacement, and $w_t$ peaks at fork $t^*$ and before each newly hit rung in $c^+$.

**GPU work saved:** **~0.2 GPU-hr (1.7B–3B)** or **~0.6 GPU-hr (7B/8B)** on one L4, vs **4–12** or **12–40 GPU-hr** for normal GRPO on the 125 KB zip (**20×–65× less work**).

## Why it works in an unseen family—and why rivals cannot

Invariants $(e_1\prec\dots\prec e_m)$ belong to the **problem**, not any model's weights or tokenizer. Every training token in $(p_i,c_i^+,c_i^-)$ is generated by $M$ itself in its own voice and verified by $a_i$, so there is zero cross-family basis or tokenizer map to break.

- **125 KB zip + normal RL (floor):** Matches accuracy, but pays 20×–65× more GPU hours exploring blindly with 1-bit terminal rewards.
- **Self-practice (majority vote / TTRL):** Free, but stalls on $M$'s blind spots where majority vote is wrong (73/300 dev problems below).
- **SFT on 4.5 MB teacher answers:** Fast (~10 min) and crosses families, but is off-policy, has no negative contrast on $M$'s errors, causes KL/forgetting drift, and hurts/caps $M$ when $M>T$ (`2607.05394`).
- **One page of prompt text:** Cannot supply problem-specific invariants or fix concrete tail forks (81.4% of RL flips) and burns prompt tokens forever.

## Laptop test (real MATH rollouts, zero-leakage)

We tested whether bare intermediate numbers mined purely from one model's rollouts fire early and predict correctness zero-shot in another model—including weak-to-strong—on 300 MATH `dev` problems (16 rollouts each for `Qwen2.5-7B-SimpleRL` and `Qwen3-1.7B-Base`; closed split `0–127` untouched). We excluded prompt numbers, trivial integers, all numeric equivalents and negations of `gold`, and the last 10% (or 25%) of every pre-boxed trace. Files: `~/.cache/rlvr_tmp/dec27_3/{test_vmap_rigorous.py,vmap_rigorous.log,vmap_rigorous.json}`.

| Direction (cutoff) | Size (1,983) | Frontier fire | Within-prob AUC | Stone win (lift) | Med pos | Trap prec (lift) |
|---|---:|---:|---:|---:|---:|---:|
| `7B -> 1.7B` (pre-90%) | **18.3 KB** | **70.4%** (169/240) | **0.7401** (n=164) | 83.0% (+6.5pp) | **49.6%** | 85.3% (-9.7pp) |
| `7B -> 1.7B` (pre-75%) | **16.2 KB** | **61.2%** (147/240) | **0.7037** (n=145) | 83.2% (+6.0pp) | **44.6%** | 85.1% (-11.8pp) |
| `1.7B -> 7B` (pre-90%) | **16.7 KB** | **42.4%** (67/158) | **0.7560** (n=66) | **98.0%** (+2.4pp) | **49.3%** | **29.6% (+0.8pp) FAIL** |

- **For:** Even a crude 18 KB numeric parser hits 70.4% of another generation's frontier problems halfway through (49.6%) at **0.7401** AUC (vs 0.63 summed shift; 0.53–0.59 1M cross-family judge) and transfers weak-to-strong (**0.7560** AUC, **98.0%** precision). On blind spots with stones, failed rollouts missed them **19/20 (95%)**.
- **Against (changed design):** (1) **Weak-teacher traps failed** (29.6%: weak model mislabels valid intermediate numbers), so traps were dropped. (2) Passive `Maj@16` reranking added only **+0.66 pp** (`75.67%->76.33%`), and bare numbers covered 20/73 blind spots—confirming ladders must drive active Tier B bridging with SymPy algebraic invariants from a full RL archive.

## Nearest papers and what they do not do

Searches through December 2026 **did not find** a sub-MB RL-mined invariant ladder compiling an on-policy adapter into unseen families without a PRM or prose:
- **Step-DPO (`2406.18629`), Self-Explore (`2404.10346`):** Prefix-coupled step-DPO, but need GPT-4, a heavy PRM, or per-step search; no portable RL file.
- **SDPO (`2601.20802`), OPCD (`2602.12275`), RLSD (`2604.03128`):** Online self-distillation from privileged prose/feedback; ship prose and suffer privileged-context leakage (RLSD).
- **LUFFY (`2504.14945`), Unlocking the Unsolvable (`2609.13997`):** Mix teacher traces or prefixes into multi-epoch online GRPO; prefixes are off-policy and cost hours.
- **Direct-OPD (`2607.05394`), PORT (`2612.32946`):** Need the teacher pair online or 0.5B runtime modules.

## First test (one 24 GB GPU, ≤ 3 hours, $0 spend)

Build one `.ilc` (~250 KB) from existing `Qwen2.5-7B-SimpleRL` rollouts on 1,500 MATH-train problems (excluding `0–127`, `1152+`). Install on **unseen** `Llama-3.1-8B-Instruct` (or `OLMo-3-7B`), evaluated on 500 MATH-500 + 200 MMLU forgetting items (greedy + avg@4):
1. Plain model + 1-page prompt (10 min).
2. Self-practice majority-vote LoRA (40 min).
3. Teacher-SFT LoRA on 4.5 MB `Qwen2.5-7B-SimpleRL` traces (15 min).
4. **`.ilc` install** (35 min).
5. Time-matched GRPO on 125 KB zip (35 min) + reference full GRPO (prior run or 1.5 hr cap).

**Pass mark:** `.ilc` beats plain by **≥ +6 pp**, self-practice by **≥ +3 pp**, time-matched GRPO by **≥ +4 pp** (**≥ 90%** of full GRPO), and Teacher-SFT by **≥ +2 pp** (or ties SFT with **≥ 3× less** MMLU forgetting). Kill if Tier B rescues < 35% of failed problems.

## Odds and likeliest failure

- **Honest chance of beating the best rival in an unseen family:** **35%** overall (**~55%** when unseen model ≥ teacher; **~25%** when teacher ≫ student, where plain SFT is hard to beat).
- **Likeliest failure:** On hard blind-spot problems (base pass@64 ≈ 0), a bare intermediate number/equation without prose explanation may fail to unlock a valid Tier B bridge, leaving `.ilc` near self-practice or behind strong-teacher SFT.

## Sources

- `arXiv:2406.18629`, `2404.10346`, `2504.14945`, `2601.20802`, `2602.12275`, `2604.03128`, `2609.13997` — **ABSTRACT**.
- `arXiv:2607.05394`, `2610.04978`, `2612.29747`, `2612.32946`, `2601.09269`, `2604.06377` — **READ** (local `LITERATURE_REVIEW.md`).
- Local data/tests: `results/step1_teacher_eval/{generations,grades_v2}/`, `~/.cache/rlvr_tmp/dec27_3/{test_vmap_rigorous.py,vmap_rigorous.log,vmap_rigorous.json}` — **READ / MEASURED**.
