# How far does a model get that only reads? (rule, written 2026-12-28, 16:50, before any answer)

**Why.** The owner wants an adapter that is only added, with no training by the receiver. The one thing every model family takes in is text. A model can read a page once and keep what it read (its stored keys and values) as an adapter, or a formula can turn that into weights. Both only copy what the page does. So the page is the upper limit, and it has to be known before anything is built.
**Known.** Four worked examples in front of the question, nothing trained (F): 19.9 / 19.4 in Llama, 12.7 / 12.1 in Mistral. Normal RL (R): 16.9 / 25.5 in Llama, by hand 26 to 27; 12.3 / 11.2 in Mistral, by hand 13.4.
**Pages.** Made by `scripts/other_family.py reads` from the file we have (`results/families/gadget_file.json.gz`), in its order, only finished right answers of at most 400 tokens to problems without a drawing. No page was tried on any problem before.
- **J**: 14 answers of the RL model, two for each of the seven kinds of problem.
- **H**: 4 of J (algebra, counting, geometry, number theory): does it matter which four?
- **K**: 42 answers of the RL model, six of each kind. Llama only: Mistral-7B-v0.1 sees only the last 4,096 tokens, so K is pointless there and J is partly out of its sight.
- **N**: the same 14 problems as J, answered by the model before its RL.

**Test.** The 1,004 MATH problems of `PREREGISTERED_LLAMA.md`, greedy, 2,048 tokens, both markings, paired 97.5% intervals over problems, Llama first, then Mistral (H, J, N). Verdict: `scripts/other_family.py reading`.
**Rule.**
1. *Reading gets further than four examples:* J or K beats F by at least 3, interval above zero, under both markings.
2. *Reading comes near normal RL:* in Llama the best of J and K has at least 23.5 under the kinder marking (normal RL by hand 26.5, minus 3); in Mistral J beats F by at least 3 or has at least 13.4.
3. *What is carried comes from the RL:* J - N at least 3, interval above zero, under both markings.

- If 1 and 2 hold in Llama, the adapter that only reads is built next (the page is kept inside the model and squeezed), and the page is improved on other problems, never on these 1,004.
- If 1 fails in Llama, no adapter made from reading a page like these can match normal RL there. Then this route stops and that is said plainly.
- If only 2 fails, one better page may be made on MATH training problems outside the 1,004, and tested once.

**My guesses:** Llama H 20, J 21, K 22, N 19; Mistral H 12.5, J 12, N 11. Chance of 1 in Llama 25%, of 2 in Llama 12%, of 3 15%.

## After an audit of the code (17:31, still before any answer)

An agent (Neon High) checked the test on the built files: no example is among the 1,004 problems, all answers in the pages are right, J and N hold the same questions, the format is the one of F, and everything fits. It found three gaps, now closed; the rule itself is unchanged.
- The verdict now works out the three rules by itself, from exact numbers (`reading --host llama|mistral`). Two readings are fixed where the text was open: in 1 it must be the same page under both markings, and in Mistral "at least 3" or "at least 13.4" in 2 must hold under both markings.
- Answers cut short by a lost card are only continued with exactly the same page.
- A results file with a problem twice, or in another order, is no longer mistaken.
- J and K run first, because they decide. In Llama 32 answers are written side by side instead of 64, because of the long pages. Neither changes what is asked.

## On Kaggle, because Colab has had no card since 14:00 (18:53, still before any answer)

- The Llama part runs on Kaggle's two free T4s, the model split over both (`scripts/kaggle_reads.py`). T4s have no bf16, so everything there is float16, and **F is read again there**: the new pages are only compared with that F, never with the one from Colab.
- Before any answer the job checks that plain Llama gives a fixed set of stored answers the same chance as on Colab (0.555 a token, at most 0.01 away). If not, it stops.
- The rule is unchanged. The mark of 23.5 in 2 comes from bf16 runs. If the new F differs from the old one (19.9 / 19.4) by 2 points or more under either marking, normal RL (R) is run in float16 too, and the mark becomes that R under the kinder marking plus 1 (what hand marking added) minus 3.
- This run decides. The same pages come once more in bf16 at the end of the Colab queue; that is a repeat and does not replace it. Mistral stays on Colab.
- The first Kaggle job (20:30) crashed while the engine warmed up, before any answer: the engine's own way of adding numbers over two T4s fails there. The next job uses NCCL for that and the engine's own Llama code, as on Colab. If the engine does not get to the check, the job tries it without prepared graphs, then with the Transformers code. All five pages are always read by the same one.

## An L4 after all (20:35, still before any answer)

Colab gave an L4 at 20:27, before the second Kaggle job was sent. The L4 reads Llama's pages first, in bf16, and they are compared with the finished F, as first planned. **The run that first has J, K and N complete decides**; the other one is a repeat and is reported beside it. Which one that is depends on the cards, not on any score.

## Result in Llama, L4, bf16 (2026-12-28 22:51; J and K complete, N and H still running)

| page | right (original / kinder) | minus F, 97.5% interval | cut off |
|---|---|---|---|
| F, 4 known examples | 19.9 / 19.4 | | 12.1% |
| J, 14 of the RL model | 19.5 / 19.0 | -0.4 [-3.4, 2.5] / -0.4 [-3.3, 2.5] | 18.9% |
| K, 42 of the RL model | 20.3 / 19.9 | +0.4 [-2.6, 3.3] / +0.5 [-2.4, 3.4] | 17.2% |
| R, Llama's own normal RL | 16.9 / 25.5 (by hand 26 to 27) | | 15.8% |
| S, the trained file | 27.5 / 27.2 | | 18.6% |

**1 fails: neither page beats four examples. 2 fails: the best page has 19.9, the mark was 23.5.** By the rule this route stops: an adapter that only keeps what the model has read in a page like these cannot match normal RL in Llama. N can only answer 3 and changes nothing about that. The Kaggle run goes on as the repeat.

**N is in (23:36), so this run decides.** N, the same 14 problems answered by the model before its RL: 19.2 / 19.0, cut off 17.8%. J - N = +0.3 [-2.5, 3.1] / 0.0 [-2.7, 2.7]: **3 fails too.** From a page, nothing of the RL gets across that could be measured. All three parts fail; the read-only route is closed.

The L4 goes on with GSM8K first (it was last), because that now says most about the trained file. The pages for Mistral come at the end.

**H (4 of J), 2026-12-29 00:10:** 20.2 / 19.7, H - F = +0.3 [-2.6, 3.2]: it does not matter which four examples are shown. All numbers: `results/llama_reads/verdict.json`.

## The repeat on Kaggle (two T4s, float16; 2026-12-29, 08:50)
The job ran until its time limit; F, J, K and N are complete, H is not and is left out. Everything is compared with the F of the same machine. Files: `results/llama_reads_kaggle/`.
| Page | Original | Kinder | L4 (original / kinder) |
|---|---|---|---|
| F four examples | 19.7 | 19.2 | 19.9 / 19.4 |
| J 14 answers of the RL model | 19.9 | 19.3 | 19.5 / 19.0 |
| K 42 answers of the RL model | 20.8 | 20.4 | 20.3 / 19.9 |
| N the 14 before RL | 19.6 | 19.8 | 19.2 / 19.0 |

J - F = +0.2 [-2.6, 3.0] and +0.1; K - F = +1.1 [-2.1, 4.3] and +1.2; J - N = +0.3 and -0.5. **All three rules fail again, as on the L4: this route stops.**
