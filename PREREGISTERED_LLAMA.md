# A file made from Qwen's RL, installed in Llama, against Llama's own normal RL (written 2026-12-27, before any answer of the two files was made)

**Why.** The goal is one small file that brings RL into any model family, as good as normal RL on that same model, for much less work. Every test so far stayed at home, measured something other than right answers, or used a weak teacher. Two adapters made on 2026-12-23 go straight at the goal and were never scored: Qwen2.5-7B SimpleRL-Zoo into Llama-3.1-8B (`results/adapters_v2/7b_llama8b`). And hkust-nlp published Llama-3.1-8B after normal RL, trained with the same recipe as the Qwen model. So the yardstick costs nothing.

**Known before writing this** (one sampled answer each on the 1,024 fit problems, from stored files): plain Llama 5.3% right, Llama after normal RL 20.5%, the Qwen RL model 83.1%. Nothing is known about the two files.

| Arm | What runs |
|---|---|
| A | Llama-3.1-8B, plain |
| **S** | A with the rank-1 adapter trained for 9 minutes on the Qwen RL model's 1,024 stored answers (ordinary fine-tuning) |
| **P** | A with the rank-1 adapter trained for 7 minutes to follow the Qwen pair's shift (RL minus base) on Llama's own answers. Our method |
| **R** | Llama-3.1-8B after its own normal RL (`hkust-nlp/Llama-3.1-8B-SimpleRL-Zoo`) |

Same prompt for all four, the one R was trained with; greedy, at most 2,048 tokens, bfloat16, Colab L4; the 1,004 problems of `PREREGISTERED_ROUNDS.md`, which neither file has seen (numbers 4224-5247; the files used 0-1023). Paired intervals, 10,000 redraws of the problems, 97.5% because there are two files.

## Decision
1. **Normal RL helps this model here:** R at least 5 above A, interval above zero. Otherwise there is no yardstick and nothing is decided.
2. **A file carries across families:** S (or P) at least 5 above A, interval above zero.
3. **As good as normal RL:** S (or P) minus R has its lower end above -3.
4. **Our method is what does it:** P at least 3 above S, interval above zero.

- 2 fails for both: the universal adapter for maths stops for good.
- 3 for S, not 4: a file that works exists, but it is ordinary teaching by a stronger model, which is published. It can be used and shared; by itself it is not a new method.
- 3 and 4: our method does what was asked. Then three seeds, more families, and the plain rivals.

**What it cannot show.** The Qwen model is far better than R, so S beating R would not mean that *RL* was carried; the same file from Qwen without RL would have to be tested. One seed, one family. R may have trained on some of these problems (they come from MATH's training set), which can only make R look better.
What a stranger would download is the adapter for Llama, or the 1,024 answers to train on in a few minutes; the second is what works for "any model".

**My guess before the run:** A 8, S 32, P 8, R 28. Chance of 2 for S 85%, for P 25%. Of 3 for S 60%. Of 4: 5%. A note in `scripts/compile_v2.py` from the day P was made expects it to forget how to stop, because the two prompts differ.
