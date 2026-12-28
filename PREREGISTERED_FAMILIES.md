# The same file in a family it has never been in (written 2026-12-28, before anything ran in Mistral)

**Why.** In Llama-3.1-8B a small text file made it: 1,024 answers of the Qwen RL model, trained in for some minutes, about as good as Llama's own normal RL (`PREREGISTERED_LLAMA.md`). "Any family" cannot rest on one family. Here the same file goes unchanged into **Mistral-7B-v0.1**: another maker, another tokenizer (SentencePiece), and it also has a public normal-RL version made with the same recipe.

**The file:** `gadget_file.json.gz`, 1.1 MB: questions and answers as plain text, both sets (Qwen after RL = S, Qwen before RL = B; one set alone is about 0.4 MB with better packing). It was made from the very answers Llama was trained on, checked to give back the same tokens. Mistral reads them in its own tokens. **Nothing is tuned for Mistral:** same prompt (its RL version was trained with it), learning rate, rounds, rank 1, cleaning, seed 42.

| Arm | What runs |
|---|---|
| A | Mistral-7B-v0.1, plain |
| **S** | A with the file made after Qwen's RL |
| B | A with the file made before Qwen's RL |
| R | Mistral after its own normal RL (`hkust-nlp/Mistral-7B-v0.1-SimpleRL-Zoo`) |
| F, G | A with four examples in the prompt: four of the file's own answers, the four published ones |

P, our shift method, is left out: it lost to S by 15 points in Llama and does not exist for this kind of tokenizer.
Same 1,004 problems, greedy, at most 2,048 tokens, bfloat16, Colab L4, both markings, paired 97.5% intervals, 10,000 redraws, as in the Llama test.

## Decision (a statement counts only if it holds under both markings)
1. Normal RL helps here: R at least 5 above A, interval above zero. Without it there is no yardstick for 3; 2, 5 and 6 are then read off the numbers and called "without a yardstick".
2. The file helps: S at least 5 above A, interval above zero.
3. **About as good as normal RL.** The automatic markings miss some of R's right answers (Llama test: 1 to 9 points), so this one is decided after marking by hand 150 random problems (seed 0) for S and R, as was done there: the kinder marking's S - R, corrected by the hand marks' error rates, must be above -3, and the interval of the kinder S - R must reach zero or more.
5. More than a page of examples: S at least 5 above F and at least 5 above G, intervals above zero.
6. Part of it comes from the RL: S at least 3 above B, interval above zero.

- **2 and 5 hold: the file works in a second family.** Then the third is DeepSeek-Math-7B, then more seeds.
- **2 or 5 fails: the file works in Llama and "any family" is not true.** I say so and stop calling it universal.

**What it cannot show.** Two families are not "any". Qwen's RL model is much better at maths than both; a model that is already better than the teacher would be pulled down (seen on 2026-12-23: Llama's RL answers in Qwen3-1.7B, about 30 against a base in the 60s). The method is training on stored answers, which is published; this test is about whether the thing works, not about novelty.

**My guess before the run:** A 6, S 19, B 15, R 17, F 13, G 12 (kinder marking: R 21). Chance of 2: 90%, of 3: 55%, of 5: 55%, of 6: 55%.

## A second reading, with the makers' own test settings (written 2026-12-28, 08:45, before any sampled answer of these arms)
**Why.** With the one likeliest word taken each time (greedy), Mistral's normal-RL version is cut off in 69.9% of its answers: it repeats a line until the end (7 read by eye). Plain Mistral does so in 66.3%, S in 16.0%. The makers of the RL versions test with temperature 1.0 and top-p 0.95, which breaks such loops. So the greedy test may be too hard on R and too kind to S.
**What.** All arms (A, S, B, R, F, G) of **both** families once more, one answer per problem, temperature 1.0, top-p 0.95, everything else as before. P is left out. R, S and A run first. Script `sampled.sh`, results in `results/families/{mistral,llama}_t1`.
**Rule.** Both readings are reported. "About as good as normal RL" is said for a family only if it holds in **both**: in the sampled reading the kinder marking's S - R, corrected by the hand marks' error rates, must be above -3 and its interval must reach zero or more. For 2, 5 and 6 the greedy reading decides, as fixed before, and the sampled one is printed beside it; if it disagrees, the claim is made only "for greedy answers".
**Known when writing this:** the greedy scores under the original marking for Mistral (A 5.9, S 17.9, B 12.7, R 12.3, F 12.7), and for Llama all arms.
**My guess (original marking):** Mistral R 15, S 14, A 3, B 9, F 8, G 8; Llama R 20, S 23, A 5, B 17, F 13, G 12.
