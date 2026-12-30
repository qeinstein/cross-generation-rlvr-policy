# Check of lane A's report (main thread, 2026-12-27)

**The idea:** the file holds a direction meaning "this looks like a right answer", lined up with the new host by the average inner state of shared words. The host then trains itself; the file only breaks ties and vetoes wrong majorities.

**Its numbers match its raw files, but they do not support it for maths.**
- Easy facts, 3 small models x 40 pairs: 64% right, about 55 to 73 with 120 pairs. The host's own plain confidence, for free: 87.5%.
- Sums, 3 x 60 pairs: 51.7, 45.0, 51.7. **That is chance.** The report says so.

**How much could any such judge add?** (`judge_room.py`, 300 development problems, 8 plain answers of Qwen3-1.7B each, judge scores drawn at a given quality, best mixing weight in hindsight, so these are ceilings.) Vote 75.8, a perfect judge 84.7.

| Judge quality (AUC, 0.5 = coin) | adds at most, errors differ per answer | adds at most, same error for the same wrong result |
|---|---|---|
| 0.65, what the report needs | 0.8 | 0.5 |
| 0.70 | 1.5 | 0.9 |
| 0.78, best published on MATH, as the report quotes it | 3.0 | 1.9 |
| 0.85 | 4.8 | 3.3 |
| 0.90 | 6.4 | 4.8 |

The report hopes for +3 to +6 at 0.65. At home the most is +0.8, and that is for picking an answer; training it into the model can only lose. **Its kill test is not worth a GPU. The 15% odds are far too high; I say 1 to 2%.**
Limits: one host. Where the vote is much weaker, a judge has more room, but there the host's answers contain fewer right ones too.

**All four reports together.** Four agents, twelve or more ideas, no survivor for maths. The best odds after checking are about 2%. What is left to decide is `PREREGISTERED_VOTES.md`: does the real change, with nothing lost in carrying, beat a host that trains on its own votes?
