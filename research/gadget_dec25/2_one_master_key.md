# Lane 2: one key for all locks (2026-12-25)

## 1. Verdict

**Test cheaply first, do not build yet.** "Train on more families" alone will not give one rule. One new training method is worth about 6 GPU-hours, but I put its chance in an unseen family at about 12%.

## 2. The one best idea: misfit training

**Obstacle.** Nothing in joint training makes four models use the *same* rule. Each family has private room where its own fit costs the others nothing.

**What our saved data show** (laptop, depths 3 and 7 of 12, four practice families, judged on held-out words):

- After a rotation, families agree on the large directions of their states and not on the small ones. At depth 7 the cosine is .91 for directions 1-32, .75 for 33-128, .48 for 129-384 and .18 for 385-768.
- Our joint file puts only 24% of its add vectors into the 128 largest directions. Random word weights put 70% there.
- We probably caused this ourselves. The optimiser coordinates (`shared_basis`) give almost the same spread *before* training: .07/.16/.36/.41 over the four bands, against .06/.16/.35/.42 after it.
- How badly a new family will fit can be predicted from three others. Agreement per band was predicted within about .09 when each family in turn was treated as new.

**The mechanism.** Write the nudge once, in a shared space. During training, install it *wrongly on purpose*, with errors the size and shape of the real errors between families. A nudge that relies on private directions then turns into noise and costs loss. What survives must work in the directions that families share.

**In the file (about 3.2 MB, 16-bit):**

- `Z_u`: 1,024 reference points × 128 shared directions at 12 depths (3.1 MB). These are numbers, not text.
- `α, β`: look-for and add, 12 depths × 8 × 128 each (24,576 numbers, 0.05 MB). This is the only part that comes from the RL run.
- Strengths, and ten common words to start the matching.

**Install (my estimate: under 5 minutes, no training of the host):**

1. The host writes about 200 short texts and records its states. Centre them and scale to unit size: `H_u` (n × d).
2. Find the map `R_u` (d × 128, orthonormal). With matched words, `R = UVᵀ` from the SVD of `HᵀZ`. Without matched words, start from the ten common words and alternate soft matching (optimal transport) with the same SVD.
3. `A = αRᵀ`, scaled to unit signal on the host's own text. `B = βRᵀ` × the host's state size.
4. In each block: `h += Σ_r clamp(A_r·(h−m), ±10) B_r`. The host then runs alone, one pass per word.

**Training** (needs the RL shift, 4-8 practice families and no RL on them):

1. For each family pair, measure on held-out words `M` (128 × 128, how shared directions mix) and `C` (covariance of what the map misses).
2. At each step pick a host and a measured pair. Rotate `M−I` and `C` at random *inside* each size band, so they cannot be memorised. Draw τ from U(0, 1.5).
3. Install with `A~ = α(I+τ(M−I))Rᵀ + √τ·αC^½Gᵀ`, and `B~` the same way from `β`. `G` holds random directions from the host's own leftover activity, so the leak is real activity and not white noise.
4. Loss: `KL(host + shift || nudged host)`, half with the clean install and half with the wrong one. Adam works on `α, β` in the shared space, without our old whitening.

**Why it would not fail the same way.** Inside the 128 shared directions a signal meant for one family also fires in the others, so four separate fits have nowhere to hide. For small errors the method equals a price on each direction: misfit × how much the output depends on it. A hard cut cannot know the second factor.

**What is new:** training one RL-derived nudge against *measured* family-to-family map errors, so that imagined families stand in for missing real ones. The shared space itself is **not** ours.

**Nearest paper:** TransLatent (2612.09098) fits one rotation per model and moves steering vectors to held-out models. It does not train an edit to survive map errors, and does not carry an RL change. Lane 4b's plain Gaussian jitter is a weaker relative at the output. Searches in about six wordings found no match; that is not proof.

**My strongest attack on it.** This may be only a fancy penalty. If simply cutting to 128 directions does as well, the invention is worthless, so the test below includes that arm.

## 3. Closest published work, and your four questions

- **TransLatent, 2612.09098:** 20 models, 10 families. A translated state recovers 89.7% of the next-token loss gap in held-out models. Between its six core models: .865 with no paired text, .888 with it. *Left:* trained edits, RL.
- **Plato's Key, 2612.33762:** centre, rotate, scale; 12 models, median 72.5% kept. *Left:* single facts at one token only, same prompts needed.
- **J-space, 2611.33304:** the directions that *change* outputs also match up to a rotation (81-92% of the best linear map). *Left:* single words, not reasoning.
- **LEMON, 2610.22723:** a rule shared by all attention heads, trained on 5 models, scores 69.4 AUC on a held-out one, against 59.8. *Left:* it detects, it does not edit.
- **Constant vectors, 2505.18706:** one RL-trained vector per layer nearly matches full RL (74.7 against 77.3, base 45.9). *Left:* one vector set per model.

**Q1. How many models?**

- No controlled study for language models was found.
- In image attacks, success grows with the *logarithm* of the number of models (1 to 64), and only when gradient conflict is handled (2411.16782).
- In robots, halving about 1,000 bodies costs 6.5 points and keeping one eighth costs 26.8 (2611.33158).
- Text triggers did not transfer reliably over 13 language models, even with ensembles (2404.16020).
- Four families is therefore far too few to expect sharing by itself.
- Public base models of 0.5-3B: about **30 independent makers**; my unverified guess is that 14-18 are strong enough at maths. Main lines: Qwen, SmolLM, OLMo, StableLM, Granite, Ministral, Falcon, Llama, Gemma, Pythia, OPT, BLOOM, TinyLlama, Phi, MiniCPM, InternLM, DeepSeek-coder, OpenELM, Danube, LFM, RedPajama, OpenLLaMA, EuroLLM, CroissantLLM, Pleias, Nanbeige, MobileLLM, Salamandra, Minerva, Hunyuan, Kanana, Motif, llm-jp, Sarashina, StarCoder2. Some may be pruned or distilled from others.

**Q2. Cheap extra locks?** Near copies mostly teach near copies: four image models of one kind gave 62.8-75.5, four different ones 77.1 (2505.12644). One vision paper claims the opposite for checkpoints of one model (CVPR 2025, abstract only). For language models I found no fair comparison.

**Q3. Forcing sharing?** Nothing reliably beats plain joint training. In DomainBed no method wins by more than one point (2007.01434), and gradient masking *loses* (37.2 and 32.1 against 40.9; 2106.02266). Weight averaging gains about 3.7 points (2205.09739). A smaller file hurts us: at 256 words even a one-family fit keeps only .50 of its look-for part and .28 of its add part.

**Q4. Is there a shared rule?** Unknown. Two seeds overlap at chance in *what they look for* (.03) but clearly above chance in *what they add* (.14-.22, chance .01). So the add side is the better place to look. In our file the place (relative depth) was shared by design. The nudge was not shared, and the whitening explains much of why.

## 4. Cheapest test that could kill it

Prices use our logs: a joint fit takes 522 s on two 3090s, about 17 GPU-minutes.

- **Gate 0 (about 1 GPU-hour).** Fit in *one* host with the nudge confined to the top 32, 128 or 256 shared directions, in two hosts. **Pass: 128 directions keep at least 75% of the own file's share closed in both.** Otherwise stop: RL needs the private directions.
- **Gate 1 (about 5 GPU-hours).** Train on four families, install in Granite. Arms: shared space only; hard cut; same-energy plain noise; misfit training. Three seeds each. **Pass: median at least +15% share closed, every seed above 0, and at least 3 points above both the hard cut and the plain noise.** Granite's own file gives 30.5%, the old joint file -11.3%.
- **Free baselines:** one temperature (1.1%) and the output-only network (13.4%).
- **Only after a pass (about 5-8 more GPU-hours):** rotate the left-out family.

At our past price (about $0.23 per GPU-hour) both gates cost under $2.

**When does a "no" mean something?** Each left-out family is one sample. Five out of five improving gives p = .03, so rotate 5-8 families, and measure with 2, 4 and 8 practice families to see a slope. Granite alone can stop spending; it cannot prove the idea false.

**First check something older:** whether the full Qwen shift raises *accuracy* in these hosts at all. If not, no file carrying it can.

**Shipped texts:** not needed in principle, thanks to matching without paired text. That was shown for general text at middle depth, not for our 12 depths. Run the gates with paired text first; the text-free install is a separate risk.

## 5. Most likely failure, and the chance

**RL's change needs the small, private directions.** Word concepts sit in *small*-variance directions in 17 models (2605.01609). The nudge would then transfer cleanly and do little. Steering between models also seems to weaken below about 1.7B (2608.05164), which is our size. Even if all goes well, the agreement of about .85 enters twice, for look-for and add, so I expect about half of the in-host effect. This is a rough reckoning, not a measurement.

- Chance of at least 15% share closed in an unseen family: **about 12%**.
- Chance of a clear accuracy gain over cheap baselines there: **about 5%**.

Both are judgement. The old file did harm, and shared states do not prove a shared *rule*.

## 6. Checked and dropped

- **Part rule (my own):** one small function from what a neuron reads and writes to how RL changes it. Dropped: in one MLP layer of three public RL runs, the rule fitted in one family predicted nothing in the others (cosine at most .003) and almost nothing in its own (.004-.045).
- **Borrowed eyes (my own):** a host works from another host's look-for signals. A special case of misfit training with fewer imagined families. Not tested.
- **Hands only (my own):** constant pushes with no look-for part. It cannot say *which* word, only a general lean. Keep as a control.
- **Chimera hosts (my own):** practice models stitched from blocks of different families. Stitching errors would swamp the lesson. Not tested.
- **Choosing directions by agreement:** look-for agreement .65 against .53 for random. Too small.
- **Averaging many files:** reaching 15% would need 5-37 files, and only if their harms are independent.
- **Rotated copies of hosts:** add nothing.
- **Tiny-model transfer test on this laptop:** abandoned as too slow, so no such result exists.

## 7. Sources

**READ (opened, relevant parts):** 2612.09098, 2612.33762, 2611.33304, 2610.22723, 2505.18706, 2411.16782, 2505.12644, 2404.16020, 2611.33158, 2007.01434, 2106.02266, 2205.09739, 2605.01609, 2608.05164.

**ABSTRACT:** CVPR 2025, "Checkpoints of a Single Model's Training" (the PDF did not open).

**Model list:** existence and size checked on the Hugging Face API; the count of makers is mine.

**Own checks:** scripts and logs in `~/.cache/rlvr_tmp/research_lane2/` (`space.py`, `flat.py`, `misfit.py`, `short.py`, `parts.py`, `seeds.py`, `express.py`, `consensus.py`, `strength.py`). Only two depths and four families; `parts.py` covers one layer per run.
