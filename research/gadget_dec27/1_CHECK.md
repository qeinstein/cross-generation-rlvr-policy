# Check of report 1, "stepping stones in order" (2026-12-27)

**The idea:** the file holds problems, answers and, per problem, up to six in-between numbers in order. The new model fails, is put back at the last number it reached, and tries short pieces until it reaches the next one. No hint is ever shown. The winning and losing pieces train its adapter.

**Verdict: the most careful of the three, and the only one whose hints never enter the prompt. Its test shows that models pass the same numbers, not that this rescues a stuck model.**

- Its finding that a small model passes the bigger model's numbers in 74% of the cases when right and 34% when wrong is on real answers of ours, against 9% for numbers of another problem. Both models are Qwen; it says so.
- **Where it is needed there is little:** the plain model got 0 of 8 on 145 of the 832 problems. The bigger model's stored answer is right on only **38** of them (my count). More tries of the bigger model will raise that; how far is not known.
- It names the main danger itself: on those problems short tries may never reach the first number.
- "Matching normal RL in 9 to 15 times fewer tokens" is arithmetic, not a measurement.
- Nearest: PRSA (in-between results as rewards inside RL). All its papers were read as abstracts only.
