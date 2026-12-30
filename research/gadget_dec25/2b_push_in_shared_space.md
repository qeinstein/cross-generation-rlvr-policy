# Lane 2b: the RL change as one push per depth in the shared space (2026-12-25)

**Verdict.** Not dead, but not a better bet than misfit training with look-for/add. Only its first step is worth paying for now (about 3 GPU-hours, under $1). If a constant push does not raise accuracy inside its *own* host, drop it.

**Correction to report 2.** I dropped "hands only" because it "cannot say which word". That was wrong: a push enters before later blocks, so it can favour different words in different contexts.

**Look at this first (our data).** At the *first word* of the answer, all 32 candidates are pushed down by 2 or more in 95-96% of answers (Granite, Qwen3, OLMo). Over all places this happens in 0.2-0.6%. So the target says "none of these" at the opening. Likely cause, not proven: hosts start with " To" (with a space, after "Assistant:"), while the teacher's prompt ends in a new line and it starts with "To". It is one place per answer, so it hardly changes share closed, but a push trained on this data cannot learn RL's opening word.

## 1. Is it new?

Thinly. Every part is published:

| Paper | What it already does |
|---|---|
| 2505.18706, 2509.06608 | RL as one vector per layer; moved inside one lineage |
| TransLatent 2612.09098 | One rotation per model; steering vectors score .804 after the move, .826 native |
| Master Key 2604.06377 | Capability direction across families: Gemma-2-9B 24.2-26.3 on MATH against 26.4 for a plain step-by-step prompt; OLMo-2-7B 15.5 against 15.3 |
| RISER 2601.09269 | Across families "no benefit" (-0.3 to +0.2) |
| 2611.34183 | Trains a projector with answer labels for each student |

**What is new, in one sentence:** the push is *trained* in shared coordinates, through several hosts and against measured map errors, instead of being trained in one model and rotated afterwards. I found no paper doing that. A reviewer may still call it TransLatent plus 2509.06608, so it must beat that combination.

## 2. A stronger version in between

**How much is there to win?** In 2505.18706 (table 4, trained and tested on MATH) an adapter that reads the context beats the constant push by 2.3, 4.1 and 2.3 points in three models and loses 0.4 in a fourth. So inside one host the constant push is most of the gain.

**Strength follows the host's uncertainty: weak.** It is known only after the last block, so one pass must use the previous word's. A push also barely moves words the host is sure of. Keep it as a control.

**A few pushes switched by a slow shared signal: better.**

- `ȳ_t` = running mean of the last 64 words' states in the 128 shared directions.
- `π_t = softmax(α ȳ_t)` over K = 4 phases.
- `h += Σ_k π_t,k β_k Rᵀ`
- About 12,000 numbers (25 KB), plus the 3.1 MB of reference points.

TransLatent supports it: agreement between families rises from .41 for the fastest part of the states to .77 for parts lasting over 64 tokens. **Limit:** that result is about slow *changes*. A constant push is not a change in the states at all, and centring removes the constant part before the map is fitted. The better evidence is the .804 for steering vectors, and that is for concepts, not reasoning.

## 3. What our saved data say

**Your mean-push test** (own files, four families, three seeds each, depths 3, 7, 10):

| Constant part of the push, cosine | Mean | Range |
|---|---|---|
| Two families, after the rotation | .02, .00, .01 | -.17 to .15 |
| Two seeds, same family (average per family) | .06 | -.17 to .37 |
| Shuffled words, typical size | .10 | |
| Same joint file in two families | .46, .37, .43 | .16 to .58 |

No common push is visible between families. **But this test cannot settle the question.** The files measure their signals against the average of these same texts, so the constant part is only 0.1-0.2% of the push energy. Even two seeds of one family do not agree. It is noise.

**Slow parts:** only about 2% of the push energy is constant within a text, about the same as with shuffled weights (3%).

**Always-on versions** (all three seeds):

| Host | Own file | Own file, always on |
|---|---|---|
| Granite | 30.3-30.9 | 9.9-10.8 |
| Qwen3 | 33.2-33.4 | 7.7-8.5 |
| OLMo-2 | 33.0-33.1 | 6.1-6.8 |
| SmolLM2 | 20.7-21.1 | 3.9-5.1 |
| StableLM | 21.3-21.7 | 2.7-3.6 |

Granite is the best case, not the typical one. Installed in Granite, the always-on joint files give +0.9 to +1.7 and one-family files -0.8 to +0.6: little harm, little good. They were never trained as pushes, so this is not a verdict.

**At the output,** one constant per word explains 9-19% of the squared shift on unseen answers. The rest depends on context, which a push must get from the later blocks.

## What speaks against it

- **Much of the published gain is prompt and decoding.** Qwen2.5-7B on MATH-500 is 45.9 in 2505.18706, but 64.6 with greedy decoding in SimpleRL-Zoo (2503.18892). Against 74.7 for vectors, about 10 points remain, not 29. For Qwen2.5-1.5B it is 0.9 against 29.6, with vectors at 57.5, so about 28 remain. For Llama-3.1-8B it is 13.6 against 25.7, about 12. Different papers, so this is rough.
- **Moves within one lineage are weak** (2509.06608, table 1; donor to recipient, own vectors = 1). Qwen2.5-7B: Base to Instruct .55, Base to Math .32, Math to Base .74, Math to Instruct -.34. The .74 is 66.3 on MATH-500, hardly above the 64.6 that greedy decoding gives.
- **Always-on pushes can break reasoning.** A refusal direction moved across families costs 35.2% of general utility when added everywhere, and nothing when gated (2612.11053).
- **Opening word:** prefixing one word recovers about 75% of the *last-layer* vector's gain in Qwen2.5-Math-7B (2509.06608). So the cue must be a baseline.
- **Those vectors were trained by RL,** on 16 H100s for about 9 hours for the 1.5B model. We can only afford to train on the shift; I found nobody showing that this gives as much.

## 4. Cheapest GPU test, in steps

**Best free setting** below means the best of five temperatures, with and without an opening cue, chosen on separate problems. Times are my estimates from our logs.

0. **Repair the first word** (no GPU for the check). Then add the *full* shift in Granite, with the teacher pair beside it. **Pass: +5 points over the best free setting.** Otherwise Granite cannot show anything. About 1-2 GPU-hours.
1. **Constant push alone,** one free vector per block, trained on the shift in Qwen3-1.7B and in Granite. 300 held-out problems, several answers each. **Pass in both hosts: at least +4 points over the best free setting, with the interval above 0.** Report share closed too (15% would be good), but accuracy decides. About 3 GPU-hours. *This is the step to buy.*
2. **Same push, confined to the 128 shared directions,** plus the four-phase version. **Pass: keeps at least 75% of step 1's accuracy gain.** About 1.5 GPU-hours.
3. **Train through four families with misfit, install in unseen Granite.** **Pass: +3 points over the best free setting, and +2 over the published recipe (train in one host, rotate afterwards).** A randomly rotated push must give nothing. About 4 GPU-hours, three seeds.
4. **Rotate the left-out family** over at least five families. Only this supports a claim.

At +2 to +3 points, 300 problems are too few. Steps 3 and 4 need about 1,000 or more.

## 5. Honest chance

My judgement, not measurements:

| | At least 15% share closed, unseen family | Clear accuracy gain over cheap baselines, unseen family |
|---|---|---|
| Look-for/add with misfit (report 2) | 12% | 5% |
| Constant push | 3% | 6% |
| Four-phase slow push | 6% | 7% |

The accuracy differences are too small to rank them. Step 1 passes in both hosts with about 35%.

**What would kill it:** step 1 failing, or the published recipe doing as well in step 3.

## Sources

**READ (relevant parts):** 2505.18706, 2509.06608, 2503.18892, 2612.09098, 2604.06377, 2601.09269, 2612.11053. **ABSTRACT:** 2611.34183, 2612.29747 (+2.25 points, p = .298, same family).

**Own checks:** `push.py`, `where.py`, `first.py`, `first2.py`, `first3.py` in `~/.cache/rlvr_tmp/research_lane2/`; always-on scores from `results/gadget/step2/test_*.json`.
