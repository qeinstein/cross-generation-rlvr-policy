# Lane 3: carry the judge (2026-12-25)

## 1. Verdict

**Drop the judge**: on our data the RL shift tells right answers from wrong no better than the model's own confidence, and tiny judges fail in other
families. One adapter idea came out of the attack and deserves **one cheap test first**. It does not fully meet the owner's bar, because its install step is TFRT's;
only what the file holds, and the measurement showing it can be tiny, are new.

## 2. The one best idea: store only the part of the RL shift that survives inside the weights

**Obstacle.** The word choices RL makes depend on context, and a file of a few MB cannot predict them word by word (ours: 13.4% closed). The ways around
this that I know keep the multi-GB source pair at install.

**Mechanism.** One weight change is a sum over 100,000 or more words. Errors of a small predictor that do not share a direction in the weights cancel
in that sum. So the file need not predict the shift; it only needs the same *sum*. We judged our small network by the wrong measure.

**Laptop test (new).** I trained a scorer on 700 answers of Qwen3-1.7B. It sees only text: the last four word pieces, hashed. It has 0.8 M numbers, 1.6 MB
at half precision. On 306 other answers I built one weight change inside two models of other families, once with the true 7B shift and once with the scorer.

| Weights for the words | Shift explained word by word | Same direction as the true change, Pythia-70m (287 answers) | Same, SmolLM2-135M (117) | Follows the true shift on *unseen* answers, Pythia / SmolLM2 |
|---|---|---|---|---|
| true 7B shift | 100% | 1 | 1 | 0.188 / 0.152 |
| **scorer, text only** | **0.6%** | **0.98** [0.96, 0.99] | **0.97** [0.90, 1.04] | **0.189 / 0.188** |
| one number per word (65 KB) | 6.2% | 0.91 | 0.84 | 0.193 / 0.170 |
| free: own confidence and entropy | not measured here | about 0.50 / 0.44 (they give 25% / 19% of the change) | | 0.031 / 0.031 |
| shift shuffled over words | none | 0.27 | 0.56 | -0.013 / 0.024 |

(Linear map on the last hidden state, average state removed, directions equalised, noise removed by using only pairs of different answers. Brackets: 10 to 90% range
over half samples. Last column: correlation; Pythia on 240 answers.)

Fitting a reduced version of that map fully, instead of one step, does not break the tie (Pythia: 0.19 against 0.18).

Three limits:
- **It is mostly wording.** One number per word does nearly as well. RL pushes down "Let", "$" and blank lines and pushes up "To", not maths knowledge.
- **In the inner layers a free rival ties.** In the last three blocks of Pythia (113 answers), gain on unseen answers relative to the true shift: scorer 1.14, one number per word 1.10,
  the host's own log-probability **0.99**, shuffled 0.34. With the free part removed the scorer keeps its lead (1.25), shuffled -0.11.
- The answers were written by Qwen, not by the tiny hosts. No accuracy was measured.

**How the file is made (one RL run).**
1. Three or four practice families write answers to maths problems. The RL model and its base score them: δ_t = log p_RL(y_t) − log p_base(y_t).
2. Train S_ψ(last four words) → one number, by plain regression on δ_t. Split words by a fixed rule on characters, so no tokenizer is shipped (my test used Qwen's pieces).
3. If the inner layers of a left-out family disagree, add the loss that counts only errors visible in the weights, over different answers b ≠ b':
   L = mean ⟨R_b, R_b'⟩, with R_b = Σ_{t in b} (S_ψ(t) − δ_t) ∇_θ log p_host(y_t), randomly projected. *I have not tested this loss.*
4. Store S_ψ (1.6 to 4 MB), 32 relative layer sizes ρ, and one strength κ.

**How it becomes a weight change in any model.**
1. The host writes 256 answers itself, to 16 to 64 short questions (a few KB, no answers).
2. S_ψ scores the text; each score is spread over the characters and summed per host word. That handles any tokenizer.
3. One backward pass: D_l = Σ_t (S_ψ(t) − mean) ∇_{W_l} log p_host(y_t). The host's own gradient supplies width, depth and wiring.
4. Keep rank 1 to 8 of D_l, scale to ρ(l/L)·‖W_l‖, then one common factor so that KL(host ‖ changed host) = κ on its own answers.
5. Delete the scorer. The model runs alone at normal speed.

Install time on a 24 GB card, 1.7B host: about 45 s of writing (from our logs) plus my estimate of 2 to 4 minutes for the rest. **3 to 5 minutes.**

**Why it should not fail as ours did.** No wiring is stored, so there is nothing to misplace (Granite, −11.3%). No example answers are stored, so there is nothing
to memorise (backward scan). The 13.4% network was judged word by word, which is not needed here.

**What is new, in one sentence:** RL transfer by one target gradient seems to use only the average of the shift that is visible in the weights, and that fits in a
few MB of text-only scorer, so the source models may not be needed at install (shown for direction in two tiny models, not for accuracy). **Nearest paper:** TFRT, which does the same install step but keeps both source models; its page does not ask how much of their signal is used.
The underlying principle is old: in policy-gradient theory a critic's error does no harm if it is orthogonal to the policy's score function (Sutton et al., MEMORY).
About eight searches found nobody applying it to a portable file; that is no proof.

## 3. Closest published work, and the five questions

- **TFRT**: Qwen3-4B to OLMo-3-7B 34.0 to 43.3; 16 prompts within 0.5 points of 256. Left open: no source pair at install, small base models, a free baseline.
- **Small Vectors, Big Effects** (2509.06608): a fixed vector at the last layer, trained by RL, closes over 50% of the gap in Qwen2.5-Math-7B and acts as a push on "To" and "Step". This supports the
  wording story. Transfer is shown only inside a family.
- **Wrong Votes, Right Gradients** (2610.20898): vote errors cancel in the gradient (cosine about 1 with the gold one); a learned 3B reward model is worse because its errors line up. Same principle, for votes.
- **TRUER** (2611.13714): a frozen Qwen3 "rectifier" helps Llama-3.1-8B (63.9 to 73.6 on MATH-500), but has 1.7 to 4 billion numbers and needs labels to train.
- **Unmasking On-Policy Distillation** (2605.10889): a teacher's word-level gradient helps on wrong answers but turns noisy on answers that are already right. A warning for this route.

1. **Can a tiny judge work?** No evidence that it can. Published reward models under 3 M numbers are near chance (2210.10760). My own 1 M judge: AUC 0.84 on Qwen, 0.70 Granite, 0.59 SmolLM2, 0.53 OLMo and StableLM.
   Likely reason: judging needs maths knowledge that MBs cannot hold.
2. **Free rival.** Without labels: Qwen2.5-Math-1.5B 32.7 to 73.0, Llama-3.2-3B-Instruct 43.9 to 61.6 (2504.16084, trained on the test questions); Qwen3-1.7B-Base 53.5 to 65.1 (2603.17775). It collapses on
   Qwen2.5-0.5B (23.4 to 0.0, 2511.04902), and a confidence reward leaves Llama-3.2-3B-Base near zero (2505.19590). Those weak bases are where a file could add something.
3. **The shift as a reward, in a small file?** Not found.
   **Our cached test** (1,006 answers, 45% right; AUC): summed shift 0.63, clipped 0.74, per word 0.48; own log-probability 0.80; agreement with *one* other answer 0.79.
   Adding all shift features to the free signals: 0.872 to 0.883. With one answer per problem this partly measures difficulty; matching on difficulty kept the order.
4. **How little training?** One gradient (TFRT). Bias-only label-free training: about 100,000 numbers, but 4.5 to 5 hours on a GH200 (2609.18587). Label-free RL at 1.7B: I estimate 6 to 12 minutes per step on a 3090.
5. **Gaming.** Small judges are gamed sooner (2210.10760); a 1.5B step judge was gamed with empty steps (2410.15115); step-judge reward above 0.9 with accuracy under 4% (2603.06621). One gradient with a KL limit leaves little room.

**Warning for all lanes.** On 1,024 MATH-train problems, one answer each, boxed and right: Qwen3-1.7B 557, Granite 53, SmolLM2 18, OLMo-2-1B 16, StableLM 3. Only 27 to 43%
of the weak four's answers are boxed at all, so a gain from boxing alone would look like reasoning. Use a lenient grader as well.

## 4. Cheapest test that could kill it

One RTX 3090, about **8 to 10 hours** (my estimate). MATH-train dev problems, 300 × 8 answers, normal and lenient grading.

- **Gate 1, Qwen3-1.7B, about 4 h.** Same one-gradient install with: (a) the true 7B pair; (b) scorer; (c) one number per word; (d) own log-probability; (e) shuffled. Also (f) the word table added directly to the output
  scores while writing, and (g) plain low temperature. Three strengths each, chosen on separate problems.
  **Pass:** (a) at least +5 over plain; (b) keeps at least 80% of (a); (b) beats the best of (d), (f), (g) by 3 points with an interval above 0.
  If (a) fails, one gradient is too weak with this teacher, and I would drop every one-gradient route. If (c) equals (b), the honest claim shrinks to "a word list".
- **Gate 2, Granite-3.3-2B and Llama-3.2-3B, left out of all training, about 5 h.** Run (a) first: if the full pair does not help, no file carrying this shift this way can.
  **Pass:** (b) at least 3 points over the best free rival in both, with the lenient grader.

## 5. Most likely way it fails

The part that survives averaging is wording and openings, which cheap prompts or low temperature already give. Then the scorer copies the true gradient
perfectly and accuracy still does not move beyond the free rival. Even the true shift's one step follows only about 4% of the shift's variance on
new answers (0.188²); our 78.0 came from an adapter trained for many steps (37% closed).

- Scorer matches the full source pair in a one-gradient install: about **65%**.
- At least 3 points over the free rivals in an unseen family: about **10%**.
- As an oral on its own: unlikely. The test is worth it because it shows whether *any* one-gradient carrier of this shift is worth building.

## 6. Checked and dropped

- **Plain judge plus self-training**: worse than free signals (above), and not new.
- **Portable correction of the majority vote** (remove only the shared error): cuts shared error by 73% on held-out problems but picks no more right answers (75.8 against 75.8); TRUER is close.
- **"Careless answers" file** (weak families mark the popular mistakes): they do not (right answer over-represented 10.6%, under-represented 8.4%).
- **Shipped update rule** (learned weighting of confidence, votes, length): only re-weights free signals.
- **Planted errors plus the host's own correctness probe**: the learned reward's errors would line up. Untested.
- **Score answers by how much they help the consensus gradient**: needs no file, so it is a free rival.
- **A few KB of labelled problems**: ReasonMaxxer (2605.06241) matches RL from 50, but this breaks the no-label rule.

## 7. Sources

READ (at least the relevant parts): 2504.16084, 2603.17775, 2511.04902, 2505.19590, 2610.20898, 2611.13714, 2609.18587, 2605.06241, 2210.10760, 2410.15115, 2603.06621, 2509.06608, tfrt-llm.github.io.
ABSTRACT: 2605.10889. MEMORY: Sutton et al., policy gradient with function approximation (seen only as cited in search results).
SpanShift was not found outside OpenReview; not rechecked.
My tests: `~/.cache/rlvr_tmp/research_lane3/` (`shift_auc`, `bag`, `stand`, `feat`, `fa`, `part`, `held`, `fit`, `gradtest3`, `inner`). One seed each.
