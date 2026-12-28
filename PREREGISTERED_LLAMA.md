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

## Changes after the code audit (2026-12-27, 20:51; no score of any arm had been opened)
Neon (high) found the adapter code, prompts, start token, stops and problem overlap in order. It found one unfairness and one gap. These replace the lines above where they differ.
- **Two markings.** Three arms mostly write no box, and then the last number counts as the answer. That misses some right answers of R and A ("so x = 2/3" without a box) and gives some for nothing (an answer that was cut off while repeating a number). S writes boxes and has neither problem, so S - R looks up to about 2 points too good. A second marking accepts, for answers without a box, any fraction, formula or number in the last two lines, ignores an invented "Answer: C", and gives nothing for the last number of a cut-off answer. **A statement counts only if it holds under both markings.** Both are reported.
- **Statements 2 to 4 need statement 1**, and all limits are tested on unrounded numbers.
- **Control B, only if S passes statement 2:** the same file made from Qwen2.5-7B **before** its RL: its own 1,024 answers to the same problems, same settings, same 9 minutes of training. S - B is what the RL in the teacher added. Without S at least 3 above B, interval above zero, nothing here shows that *RL* was carried, only that a stronger model taught a weaker one. My guess: B 5 points below S.
- **Check of the engine:** after the run the same adapters are loaded in the training code, and the cost of the Qwen model's answers must agree with the engine's to 0.02 a token for A, S and P.

## First score (S opened 2026-12-27, 22:06, while P, A and R were still being written; no rule can change from here)
**S: 27.5% right (27.2% with the kinder marking)**, 1,004 problems, 81.5% with a box, 18.6% cut off at 2,048 tokens. My guess was 32. The statements wait for the other three arms.

## A rival added before any other score was opened (2026-12-27, 22:24): a page of examples
Plain Llama's stored answers read like sloppy forum posts, so its low score may come from the bare prompt. Then S would mostly teach a manner of writing, which four solved examples in the prompt can do without any training. Two arms, both plain Llama with four examples in front of the same prompt, same settings:
- **F**: the first four answers of our own file that are right, finished and at most 400 tokens long (1,713 tokens in all).
- **G**: the four published examples everybody uses for MATH (Minerva; 641 tokens). One of them is also a judged problem (`math_train_600`), worth 0.1 points to G.

5. **More than a page of examples:** S (or P) passes 2 and is at least 5 above F **and** at least 5 above G, both intervals above zero, under both markings. Without it, nobody needs to install the file: a page of text does the job, and "the file brought better maths" may not be said.

R - F and R - G are reported too: they show whether normal RL itself beats a page of examples here. **My guess:** F 19, G 17, chance of 5 for S 65%.
The card runs this before control B.

## Main result (2026-12-28, 00:25)
Share right on the 1,004 problems, with 97.5% intervals. Files: `results/llama/`.

| Arm | Original marking | Kinder marking | Cut off at 2,048 | My guess |
|---|---|---|---|---|
| A plain Llama | 9.2 | 14.1 | 46.6% | 8 |
| **S** file with the Qwen RL model's answers, 9 minutes of training | **27.5** | **27.2** | 18.6% | 32 |
| P our shift method | 12.2 | 11.7 | 73.8% | 8 |
| R Llama after its own normal RL | 16.9 | 25.5 | 15.8% | 28 |

| Difference | Original | Kinder |
|---|---|---|
| R - A | +7.8 [4.9, 10.7] | +11.4 [8.3, 14.4] |
| S - A | +18.3 [14.9, 21.7] | +13.1 [9.8, 16.4] |
| S - R | +10.6 [7.2, 13.8] | +1.7 [-1.7, 5.0] |
| P - A | +3.0 [0.2, 5.9] | -2.5 [-5.4, 0.5] |
| P - S | -15.3 [-18.6, -12.1] | -15.5 [-18.7, -12.3] |

**Under both markings:** 1 yes; 2 for S, not for P; 3 for S; 4 not shown.
- **The simple file reaches normal RL in another family**: at least as good as Llama's own RL, from 9 minutes of training on 0.4 MB of text. First success across families measured by right answers here.
- **Our shift method fails across families.** It never learns to stop (73.8% cut off), as feared.
- **How sure "as good" is depends on the marking.** R often solves the problem and then adds an invented "Answer: C"; the original marking counts that as wrong, the kinder one as right. Of 14 such answers read by eye about 10 are really right and 4 are not, so R's true score lies between, near 23. Say "at least as good", not "10 points better". **(Corrected below: near 23 was too low.)**
- S's teacher (83% on the fit problems) is far better than R, so this is a strong model teaching a weak one. Statement 5 and control B are still running.

### Correction after marking by hand (2026-12-28, 00:36)
Neon (high) read R's and S's answers to 150 random problems (`research/gadget_dec27/8_neon_result_check.md`, marks in `8_hand_marks.json`); I read all 18 where its mark differs from an automatic one and agree with them.
- By hand on these 150: **R 32.0%, S 28.0%, S - R = -4.0 [-12.0, 4.0]** (95%). S's automatic marks have no error. R's miss 10.0% of the problems under the original marking; the kinder one misses 2.7% and gives 1.3% for nothing.
- Carried over to all 1,004: S about 27, R about 26 to 27. **They are level.** My "near 23" for R was wrong.
- The rule's statement 3 holds under both automatic markings, as written. After this correction the interval of S - R reaches about -5, below the allowed -3. So the honest sentence is **"about as good as normal RL", not "at least as good", and not "better"**.
- They win on different problems (kinder marking, 1,004): both right 153, only S 120, only R 103, neither 628.

## Statement 5: more than a page of examples (2026-12-28, 01:20)
| Arm | Original marking | Kinder marking | Cut off | My guess |
|---|---|---|---|---|
| F four of the file's own answers in the prompt | 19.9 | 19.4 | 12.1% | 19 |
| G the four published examples | 16.9 | 17.4 | 14.6% | 17 |

S - F = **+7.6 [4.2, 11.0]** (original) and **+7.8 [4.4, 11.2]** (kinder); S - G = +10.6 [7.2, 13.9] and +9.8 [6.4, 13.1]. **5 holds for S under both markings.**
- Four examples alone lift plain Llama from 9.2 / 14.1 to about 19.5. So 5 to 11 points of S's gain are manners (order, a box, stopping), and 7 to 8 points come on top of that, only by training on the file.
- Llama's own normal RL beats the page by 6.1 [2.9, 9.3] under the kinder marking and not under the original one (-3.0 [-6.2, 0.2]).
- Not tried: more than four examples, or the page and the file together.

## Control B: the same file made from Qwen before its RL (2026-12-28, 02:25)
B: **21.6** (original) and **21.8** (kinder), 13.2% cut off. My guess was 5 below S.
S - B = **+5.9 [2.7, 9.1]** and **+5.4 [2.2, 8.5]**; B - A = +12.5 [9.3, 15.6] and +7.7 [4.5, 10.9]; B - R = +4.7 [1.4, 8.1] and -3.7 [-6.9, -0.4].
- The rule's condition (S at least 3 above B, interval above zero) holds under both markings: **part of what the file carries comes from the RL.** It is the smaller part: a stronger family's answers from before RL already give about as much as a page of examples in the prompt (F 19.9 / 19.4).
- Not separated: whether RL's part is only "more of the answers are right". One seed each.
- **Time:** S was trained in 9 minutes on the card rented on 2026-12-23, B took 24 minutes on the L4. Say "9 to 24 minutes".
- Engine check: training code and engine agree to 0.001 a token for A, S and P.
