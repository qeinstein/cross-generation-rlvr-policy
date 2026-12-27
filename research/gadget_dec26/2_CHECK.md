# Check of lane B's report (main thread, 2026-12-27)

**Its numbers match its raw files** (`results/gadget_design/inside_change/`): scaling single neurons 12.6% against 18.3% for a rank-1 adapter; matching inner "flow" numbers makes things worse (-51% and -114%); the host's own contrasts add 0.4 points and nothing in other families.
These are one small run each on 70M to 135M models with 24 answers to fit and 24 to score, so they are weak evidence for "impossible" and fair evidence for "not worth a GPU".

**The claim that matters, recounted with my own code** (`agree.py`: lined up by token id, all 462,574 fit places of 817 problems, 95% interval by drawing problems). How alike are the RL changes of Qwen2.5-7B and Llama-3.1-8B, same recipe, on the same words?

| | all places | places where the host is unsure |
|---|---|---|
| alike (1 = same) | 0.220 [0.213, 0.227] | 0.171 [0.163, 0.178] |
| **after taking out the part that only sharpens the host** | **0.062** [0.054, 0.069] | **0.057** [0.049, 0.065] |

The report said 0.223 and 0.173: it holds. My second row is new and says more: **what two RL runs in different families share is mostly "be more sure"; the rest is nearly unrelated.**
- Consistent with that, the Llama change made Qwen3-1.7B worse by 27 points (old run).
- **Caution:** the Llama RL model is weak (right on 20.5% of its own answers under our prompt), so part of the gap may be its poor quality and not its family. One pair of families only.

**Not checked:** the survivor's design (the author gives it 4%), the literature numbers, "81.4% of greedy flips in 4,158 tail pairs".

**Judgement.** Third report, third time the same end: drop files that copy the change, unless the real change beats self-training. Its way out, a 200-300 MB installer model, is close to published work (PORT 2612.32946) and is no longer the small gadget that was asked for. The vote test decides.
