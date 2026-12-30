# Check of report 2, "short clues" (2026-12-27)

**The idea:** the file holds problems, answers and one clue of about 15 words per problem, found by a second part of the RL run that is paid when the clue makes a failed try succeed. The new model uses the clue only where it failed, writes its own repair and trains on that.

**Verdict: clear and buildable, but the test behind it is not evidence, and its most novel part is mostly published.**

- **The laptop test never saw a clue from an RL run.** All 32 problems, their wrong steps, their right steps and the clues were written by the agent (`test_bayes_fork.py`, `POS_CRUX`). The clues share words with the right step. A model of 70 to 135 M that finds such a step likelier shows that repeated words are likelier. No model solved anything.
- 32 problems, no intervals. One of its own two parts failed (18.8 to 28.1% against 25% by chance), which it reports.
- **A hint writer trained with RL exists:** HiLL (2604.00698, read) pays a hint writer for turning all-wrong problems into useful ones, forbids leaking the answer, and gains 2.7 to 3.1 points over plain RL. The report does not name it. HATCH (2609.34975, read) and NuRL (2509.25666, read) are close too.
- **What none of the three does, as far as they state:** save the hints as a file made once and use them in other model families, to save work.
- **A rival the report misses:** NuRL lets the model write its own hint from the answer key. That needs nothing but problems and answers. Hints from a stronger model did better than own hints, by 0.6 to 1.8 points on average.

Its 40% rests on none of this. The question that decides is the one in `PREREGISTERED_UNSTICK.md`.
