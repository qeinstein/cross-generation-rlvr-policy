# Check of lane 3's report (by the main thread, 2026-12-25)

Own scripts: `results/gadget_design/scorer/` (they read lane 3's saved per-answer weight changes and our cached teacher scores).

**Sources.** All arXiv numbers I looked up exist and have the titles the report implies (11 of them). TFRT's page says what the report says: one gradient of the target on its own
answers, Qwen3-4B to OLMo-3-7B 34.0 to 43.3, 16 prompts within 0.5 points of 256. It keeps both source models at install.

**The judge is dead: confirmed.** 1,006 answers of Qwen3-1.7B, 45% right, AUC with 95% interval:

| Signal | AUC |
|---|---|
| RL shift, summed / clipped / per word | 0.63 [0.59, 0.66] / 0.74 [0.71, 0.77] / 0.48 [0.45, 0.52] |
| the model's own confidence, summed | 0.80 [0.77, 0.82] |

**"Same direction as the true weight change": confirmed**, with another way to split the answers (halves instead of pairs), corrected for noise:

| Tiny model, layer | scorer | one number per word | own confidence | shuffled |
|---|---|---|---|---|
| Pythia-70m, last layer | 0.98 | 0.91 | 0.46 | 0.27 |
| SmolLM2-135M, last layer | 0.97 | 0.84 | 0.42 | 0.56 |
| Pythia-70m, last three blocks, matrices given equal size | 0.95 | 0.89 | 0.77 | 0.43 |

- In the inner layers the scorer is ahead of the free signal on direction (0.95 against 0.77). The report's tie (0.99) is on another measure, gain on new answers. Both are right.
- It depends on giving every matrix the same size. Without that, three attention matrices dominate and the scorer falls to 0.21. An install must fix sizes per layer.
- The signal is weak: the true change built on one half of the answers agrees with the other half by only 0.61 (Pythia) and 0.23 (SmolLM2).

**Warning about our hosts: confirmed, and it changes the plan.** Boxed and right out of 1,024, temperature 1: Qwen3-1.7B 557, Granite 53, SmolLM2 18, OLMo-2-1B 16, StableLM 3. With a
loose reading (last number in the text, whole-number answers only): 57, 11, 5, 6, 2.5%. I count 23 to 42% of the weak four's answers as boxed (the report says 27 to 43%).
Granite is no place to test accuracy. Use a stronger unseen family.

**Judgement.**
- The finding is real and neat: one weight change uses only the average of the shift, and that average fits in a few MB of text statistics.
- As our gadget it is not good enough. The install step is TFRT's, what survives is mostly wording ("To" up, "Let" down), and one step follows about 4% of the shift's variance
  on new answers. An adapter trained in the host follows 37%.
- Kept as a control: any file we ship must beat a 65 KB word list, installed the same way.
