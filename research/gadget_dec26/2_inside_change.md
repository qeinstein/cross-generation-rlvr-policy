# Lane B: Coordinate-Free Internal Changes (2026-12-26)

## 1. Verdict

**Drop pure coordinate-free internal transfer under the current rules, and do not spend L4 units on our remaining hybrid until a 1.5-hour Gate 0 checks whether even the full 7B RL shift beats label-free self-training (`U-OPSD`/`TTRL`) in an unseen family.** Three distinct coordinate-free internal mechanisms all died on laptop kill-tests (`SensLaw`, `TrajLaw`, `DiffOp-LoRA`), leaving only a thin hybrid (`ModeGate-SelfDistill`) with a **4%** chance of beating the best free rival by `+5 pp` in a capable unseen family.

## 2. The obstacle and the broken assumption

Prior attempts assumed a 4.5 MB file can carry internal wiring (`Delta W`, `dh`) or math-token shifts (`delta_t(w)`), and that one model's RL shift transfers across families. Three measurements break that assumption. First, internal wiring is non-identifiable even in one model: two equally good Rank-1 adapters in Qwen3-1.7B (`port_s42` vs `port_s123`) have `|cos BA| = 0.0056` (`|cos A| = 0.044`, `|cos B| = 0.155`), matching the Multiple Ticket Hypothesis (`2602.01599`). Second, the `+15.7 pp` jump (`+15.1 pp` on `655` clean-boxed English fit solutions) fixes concrete math forks (`242+44+9=295` vs `395`, quadratic setup, Vieta signs), where `81.4%` of greedy flips sit in `4,158` tail pairs no 4.5 MB file can predict or judge. Third, an RL shift mainly fixes its *own* base: across `80,000` fit tokens, Qwen2.5-7B and Llama-3.1-8B SimpleRL shifts have `p0`-weighted cosine `0.223` overall and **`0.173`** on top-20% forks; `26–27%` of shift variance is `tbase` sharpening (`+0.3*(tbase-host)` closes `12.1%` of Qwen KL and `17.6%` of Llama KL), and full Llama RL into Qwen closes at best `+0.47%` (`s=0.1`, `-119.7%` at `s=1`). We break the "carry math choices in 4.5 MB" assumption: the host's weights must supply math truth, while a coordinate-free file can only shape *how the host queries or updates itself*.

## 3. The ideas and what killed them

1. **Circuit-Sensitivity Addressing (`SensLaw`, zero shift).** Fingerprint heads and MLP neurons via intrinsic counterfactuals (prompt masking, digit edits, short-window truncation, entropy forks, depth); fit `phi(unit) -> gain` (~20 KB) on `M_S` and diagonally rescale `M_T`. *Killed:* Oracle diagonal rescaling of all `46,080` MLP neurons + `270` heads in `SmolLM2-135M -> Instruct` overfits (`65.36% -> 12.58%` choice) vs Rank-1 LoRA (`18.28%`); within-layer correlation with oracle gain `g_mlp` is noise (`r = -0.014` prompt, `+0.005` fork). RL uses off-diagonal subspaces, not per-unit gains.

2. **Internal Phase-Space Flow Matching (`TrajLaw`, zero shift).** Express RL via coordinate-free depth/time invariants—logit-lens entropy `H(u)`, depth convergence `KL(p_L || p_u)`, layer velocity, hidden recurrence `max_{s<=t-8} cos(h_t, h_s)`—and train a Rank-1 LoRA in `M_T` to match `Delta Psi` plus stay-KL. *Killed:* Goodharting without semantic symmetry-breaking. In `Pythia-70m`, LoRA matched `SmolLM2-Instruct`'s targets while drifting choice logits `0.20–0.43` nats and scoring **`-50.6%`** to **`-114.3%`** KL closed on real 7B RL.

3. **Host Self-Differential Operator (`DiffOp-LoRA`, shift weights host differentials).** Expand RL's shift in full-vocabulary counterfactual logit differentials computed by `M_T`: `D0` (sharpening), `D1` (question-grounding/CAD), `D2` (long-range minus 24-token local), `D3/D4` (deep vs `70%`/`50%` layer, DoLa), `D5` (digit-perturbed question), `D6` (step-prefix), gated by a ~20 KB telemetry net `alpha_k(u_t)` and compiled into Rank-1 LoRA. *Killed:* In native `SmolLM2 -> Instruct`, `{D1..D5}` closes `+0.40%` (`+0.72%` with `D0`); zero-shot `Pythia` (`0.12%`) and `GPT-2` (`0.25%`) lose to shuffled controls (`0.18%`, `0.35%`). On real 7B RL, `{D1..D5}` adds `+0.60 pp` in `smol`, transfers at `-1.30 pp` (`pythia`) and `+0.08 pp` (`gpt2`), and gating fails (`-0.7%` to `-46.6%`).

4. **Mode-Prior Self-Distillation (`TwinPrior`/`ModeGate`).** Let `M_T`'s consensus (`U-OPSD`) supply math truth while a compact file prevents collapse. *Attack:* Free Rival 2 (`U-OPSD` `2608.06296`; `TTRL` `2504.16084`) already wins `+8.5–17.7 pp` with zero file. Our fit-rollout audit shows `after_p4` and `teacher` do no more verification (`17.7%`/`17.2%` vs `17.3%`) and less backtracking (`10.9%` vs `12.3%`) than student; macro shifts (boxing `84.6->98.3%`, cutoffs `7.45->1.68%`, `p95_rep16 44.8->12.7%`) are 0-byte heuristics, and true 7B shift adds `+0.011` AUC over free confidence + agreement (`3_CHECK`). Survives only as a narrow raw-base bootstrap.

## 4. The survivor: `ModeGate-SelfDistill` (`MG-SD`)

**File (`~2.8 MB`, fp16, zero texts/weights):** (1) `g_mode` (`1.5 MB`): byte-level 1D-CNN+GRU (`0.75M` params) on raw UTF-8 bytes plus 6 coordinate-free scalars (mean entropy, max 16-gram recurrence, length progress, non-ASCII rate, `=` rate, boxed flag), emitting `m(y) = log P_RL(y) - log P_base(y)`; (2) `T_fork` (`1.3 MB`): `tbase`-orthogonalized top-2,048 discourse/symbol fork bias + 1-gram table (`Delta_perp = Delta_RL - beta_t log p_tbase` on top-20% forks, skipping answer token 0); (3) `rho` (`1 KB`): relative-depth/module LoRA energy profile (`p4`: `gate_proj 43%`, `up_proj 26%`, layers `>=30%`, vs sharpening's `50%` last-quartile peak).

**Creation (~25 min, 1 L4):** Sample `1,024` rollouts each from `M_S^base` and `M_S^RL`; train `g_mode` by binary CE under digit/variable masking (`[0-9]->#`, single letters `->V`); fit `T_fork` on `Delta_perp`; read `rho` from `M_S^RL - M_S^base`.

**Install in unseen `M_T` (~8 min, 1 L4, zero labels/teacher):**
1. *Rollouts (~3.5 min):* `M_T` writes `N=64` prompts and `G=8` answers each (`512` traces) with `0.3*T_fork` at top-20% forks.
2. *Mode-gated consensus (~15 s):* Weight each rollout `w_i = sigmoid(m(y_i)/tau)`; take weighted majority `a* = argmax_a sum_{ans=a} w_i`. Keep prompts with consensus `>0.40`, top-`w_i` trace `y+` matching `a*`, and disagreeing traces `y-`.
3. *Internal Rank-1 LoRA compile (~4 min):* Attach Rank-1 LoRA `Delta W_T` to layers `>=0.30*L_T` scaled by `rho`. Run ~120 AdamW steps on `y-`: `L = E_{Fork20}[KL(p_T(.|q,y+,y-_{<t}) exp(0.3*T_fork) || p_{T+dW}(.|q,y-_{<t}))] + lam E_{nonFork}[KL(p_T || p_{T+dW})]`.
4. *Merge & delete:* Merge `Delta W_T` into `M_T` and delete the file; inference is one standard pass.

**Expected right answers:** At home (`Qwen3-1.7B`), plain `56.2%` -> Free Rival 2 (`U-OPSD`/`TTRL`) `~65–68%` (`2603.17775`: `53.5->65.1%`; `2608.06296`: `+8.5–10.7 pp`) -> `MG-SD` `~66–70%` (`+1–2 pp` over Rival 2). In an unseen capable family (`SmolLM3-3B`, `OLMo-3-7B`, `Llama-3.1-8B`), expect **`+0.5–2.5 pp`** over `(cue + U-OPSD + 65 KB list)` (`+4–8 pp` only on raw bases where unguided TTRL collapses). The file adds only collapse protection; `U-OPSD` supplies the math lift.

## 5. Laptop test

All runs used fit (`192–1023`) and choice (`128–191`) splits only (`0–127`, `>=1152` untouched). Saved in `~/.cache/rlvr_tmp/dec26_B/`: `exp1_diffop.{py,log,json}`, `exp2_kill_sens_traj.{py,log,json}`, `exp2b_trajlaw.{py,log}`, `inspect_adapters.py`, `diag_*.py`.

| Test | Setting | Measured result (choice KL closed or r) | Status |
|---|---|---|---|
| `SensLaw` (`exp2` Pt 1) | `SmolLM2-135M -> Inst` (24/24) | Oracle diag `12.58%` vs LoRA `18.28%`; `r(sens,g_mlp)` = `-0.014` (prompt), `+0.005` (fork) | **Dead** |
| `TrajLaw` (`exp2b` Pt 2) | `Pythia-70m` LoRA -> `Smol-Inst` tele | Matches `H`/`KL_depth`/`Rec`; real 7B RL KL = **`-114.3%`** (`lam=.5`), **`-50.6%`** (`lam=.05`) | **Dead** |
| `DiffOp` (`exp1` Pt A) | `SmolLM2 -> Inst`, ZS `Pythia`/`GPT-2` | Own `D1..5 +0.40%` (`D0..5 +0.72%`); ZS `Pythia 0.12%` (shuf `0.18%`), `GPT-2 0.25%` (shuf `0.35%`) | **Dead** |
| `DiffOp` (`exp1` Pt B) | Real 7B RL, ZS from `Smol` | `Smol D0 4.13->4.73%`; ZS `Pythia 3.77->2.47%` (gate `-46.6%`), `GPT-2 3.72->3.80%` (gate `-11.3%`) | **Dead** |
| Family RL overlap | `Qwen2.5-7B` vs `Llama-3.1-8B` (`80k`) | `cos = 0.223` all / **`0.173`** top-20% forks; Llama->Qwen KL `+0.47%` (`s=.1`), `-119.7%` (`s=1`) | **Base-bound** |

## 6. Nearest papers (to December 2026)

1. **U-OPSD (`2608.06296`):** Majority-vote self-distillation (`+8.5%` Qwen3-4B, `+10.7%` 8B); no portable RL file, fragile on consensus-free raw bases.
2. **Does Self-Distillation Improve Reasoning? (`2610.18613`):** SDPO/OPSD mostly transfers thinking habits or overfits, with weak reward-gradient alignment; no cross-family adapter.
3. **Multiple Ticket (`2602.01599`) & Delta Steering (`2612.29747`):** 1% random masks match RLVR; same-family rank-1 steering gives insignificant `+2.25 pp` (`p=.298`); no unseen-family compilation.
4. **Steering Vectors as a Training Signal (`2610.40998`) & Steer2Edit (`2602.09870`):** Turn steering into training signals or rank-1 edits; `2610.40998` maps **cross-family layer transfer as a failure boundary**.
5. **Cross-Architecture Steering (`2608.05164`), CAST (`2510.17902`), CRT (`2612.11053`):** Move concept/LoRA/refusal directions via per-model SAEs/bridges or shared prompts; no RL math gain.
6. **What Will Post-Training Fix? (`2610.04978`):** RL runs agree at `~0.9` on one base, `0.25` across bases.

## 7. Kill test on ONE Colab L4 (<= 3 hours, right answers)

Unseen family: **`SmolLM3-3B-Base`**, 512 untouched MATH problems, strict + lenient boxed grader (1 greedy + 4 sampled). Budget: **2.7 h (~7.3 units)**.
- **Stage 0 — Upper Bound (1.5 h, ~4.0 units):** Compare (R1) best temp + opening cue (64 dev problems); (R2) `U-OPSD` Rank-1 LoRA (8 min, zero file, free non-loop/boxed filter); (R3) 65 KB word-list Rank-1 LoRA; (ORACLE) Rank-1 LoRA on the **full Qwen2.5-7B RL shift** (byte-aligned top-32). **Pass:** ORACLE beats `max(R1,R2,R3)` by **`>= +5.0 pp`** (95% CI > 0). *If ORACLE fails, stop.*
- **Stage 1 — Survivor (if Stage 0 passes; 1.2 h, ~3.3 units):** Install 2.8 MB `MG-SD` and shuffled control. **Pass:** `MG-SD` beats `max(R1,R2,R3)` by **`>= +5.0 pp`** (95% CI > 0) and shuffled control by **`>= +3.0 pp`**.

## 8. Odds, most likely failure, and smallest rule change

**Honest chance of `>= +5 pp` over the best free rival in an unseen capable family: 4%.**
**Most likely failure:** Free Rival 2 (`U-OPSD` + opening cue + 65 KB word list) already extracts `M_T`'s latent `Pass@k -> Pass@1` math gain, while breaking spurious majorities (`Pass@64 - Maj@8`) needs real math computation that fits neither in 4.5 MB nor in coordinate-free statistics.

**The goal is very likely unreachable under the current rules.** Coordinate-free internal objectives without math content are Goodharted (`TrajLaw`), orthogonal to RL (`DiffOp`, `SensLaw`), or already 0-byte Free Rivals (`U-OPSD`, cues); anything encoding problem-specific math forks exceeds 4.5 MB and is base-specific (`cos = 0.173`, `2610.04978`).

**Smallest rule change:** Raise the **installer-file cap to ~200–300 MB**—a 2–4 bit ~0.5B byte-level distilled RL-shift compiler (cf. `PORT` `2612.32946`, deleted after a 5-min install)—keeping one RL run, zero labels/verifier/texts, any unseen family, and a **4.5 MB single-pass Rank-1 LoRA** inside the host afterward. (50 labels lose to file-free `ReasonMaxxer` `2605.06241`; teacher texts collapse to SFT `2611.33102`.)

## 9. Sources

- **ABSTRACT (verified Dec 2026 via arXiv/OpenReview):** `2608.06296`, `2610.18613`, `2604.01193`, `2602.01599`, `2612.29747`, `2610.40998`, `2602.09870`, `2608.05164`, `2510.17902`, `2612.11053`, `2610.04978`, `2505.18706`, `2509.06608`, `2610.24663`, `2612.00364`, `2612.09098`, `2612.33762`, `2504.16084`, `2505.19590`, `2309.03883`, `2305.14739`.
- **READ (repo docs):** `research/gadget_dec26/BRIEF2.md`, `research/gadget_dec25/{BRIEF,1_CHECK,2_CHECK,2b_push_in_shared_space,3_CHECK,3_carry_the_judge,4_CHECK,5_RECOMMENDATION,6a_more_answers,6b_attack_and_mechanism}.md`, `LITERATURE_REVIEW.md` (`2605.06241`, `2611.33102`, `2612.32946`, `2603.17775`, `2610.06851`).
- **Own scripts/logs/JSONs:** `~/.cache/rlvr_tmp/dec26_B/` (`exp1_diffop.*`, `exp2_kill_sens_traj.*`, `exp2b_trajlaw.*`, `inspect_adapters.py`, `diag_*.py`).
