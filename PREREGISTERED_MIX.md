# One file with easy and hard problems (rule, written 2026-12-29, 01:10, before any of its answers)

**Why.** The file we have holds answers to MATH problems of levels 2 to 5 only. On such problems it is about as good as a model's own normal RL. On GSM8K, the easy kind those RL runs were trained on, it is far behind in Llama (automatic marks: plain 45.9, file S 65.0, own RL 81.0). `PREREGISTERED_FAMILIES.md` named the cure to test before any GSM8K score: a file with answers to both kinds.

**The file (M).** 2,048 questions with one answer each, all by the same RL model as before (Qwen-2.5-7B-SimpleRL-Zoo), asked in the same way (its own prompt, temperature 1.0, top-p 0.95, float16, at most 2,048 tokens). Only right answers that end by themselves and have a box.
- 1,024 from GSM8K's *training* problems (random order, seed 42), none of whose text is in GSM8K's test.
- 1,024 from MATH's training problems: first the right ones of the file S, then further problems of the same list (numbers 1024 and up; the judged ones are 4224 to 5247).

Two things change against S: the easy problems, and no wrong answers. If it works, which of the two did it is not known from this test.

**Training** as for S: rank 1, three passes, same learning rate, seed 42, nothing tuned. Only the file is longer.

**Test.** Llama first, then Mistral; greedy, 2,048 tokens, bf16, against the finished arms A, S and R: all 1,319 GSM8K test problems (marking `number_right`, R and M on 150 random problems by hand, as in `PREREGISTERED_FAMILIES.md`) and the 1,004 MATH problems (both markings). Paired 97.5% intervals over problems.
**Rule, per family.**
1. *Easy maths:* lower end of M - R on GSM8K above -3 after the marks by hand.
2. *Hard maths is kept:* lower end of M - S on MATH above -3 under both markings.
3. *The easy half helps at all:* M - S on GSM8K at least 5, interval above zero.

- 1 and 2 in a family: "about as good as its own normal RL on both kinds of problems" may be said for it (one seed, one source).
- 1 and 2 in both: the same file from Qwen before its RL comes next (is it the RL?), then two more seeds.
- 1 fails but 3 holds: the gap is given as it is. One more file (more easy problems, sized on GSM8K *training* problems kept apart) may be tried once.
- 3 fails: the file route does not reach normal RL on easy maths, and that is said plainly.

**My guesses:** Llama GSM8K M 76 (R 81), MATH M 27; Mistral GSM8K M 66. Chance of 1 in Llama 25%, of 2 75%, of 3 85%.
