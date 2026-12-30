# Check of lane D's report (main thread, 2026-12-27)

- **Its main table holds.** Same saved answers as lane C, which I had already recounted with my own code (`3_CHECK.md`): plain vote of 12 = 77.0, best shift adapter 75 to 75.5, three quarters of the adapter's gain on problems where the plain vote is already right.
  C and D worked apart, but on the same answers and the same single adapter, so this is one piece of evidence, not two.
- **Its key paper numbers are in the papers** (read in the saved texts): Qwen2.5-7B on its own votes, no labels, 45.9 to 76.7 on MATH-500 and 46.3 to 70.9 on 4,500 separate problems, 4.45 to 4.95 GPU-hours (2609.18587).
  Qwen3-1.7B-Base 53.5 to 65.1 with plain vote training and 69.0 with an extra step (2603.17775). On MATH-500 the first paper trains on the test questions themselves, so 76.7 is not a clean held-out number; 70.9 is.
- **Not rechecked:** the "carried judge" (adds 0.000 to the vote), because the idea is dead either way; the claim of about +1 point for the head start, which is the author's estimate and not a measurement.
- **Judgement.** Same direction as lane C, from the other side: in maths, RL mostly makes a model say what it would answer most often anyway. The race that decides it is `PREREGISTERED_VOTES.md`, now running for free on Kaggle.
  Worth keeping from this report: the bar for any new file is a skill that the host **cannot** find by asking itself several times.
