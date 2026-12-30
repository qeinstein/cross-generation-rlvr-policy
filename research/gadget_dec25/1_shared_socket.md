# Lane 1: the shared socket

## 1. Verdict

**Test one cheap gate first; do not build.** A new family's inner state can be read in shared terms with no shared text, but when the host reads only its own writing (the owner's rule) the idea loses to a plain table of pushes by the last two words, and nothing here shows a gain in right answers.

*Share closed* below is how much of the gap between the host and "host + the tuned model's word-score change" is removed. It is not accuracy. The toy source is SmolLM2-135M with its chat-tuned version, standing in for RL. Unseen hosts are Pythia-70m, GPT-2 and OPT-125m.

## 2. The one idea: match by name, not by text

**Obstacle.** The file must say *which word* to push, and that depends on the host's inner state. Two families' states can only be compared through something both have, and shared texts are not allowed.

**Mechanism.** Every model can answer "what is your average state just after reading *therefore*, or *is equal*?" from its own reading. Those averages are matched by name.

**Making the file from one RL run (base S, RL model S\*):**
1. S\* writes answers. S and S\* read them.
2. x = S's states at 45, 75 and 95% depth, each centred and whitened to 128 numbers (384 in all).
3. y = log p(S\*) − log p(S) over shared word strings, centred. Fit y ≈ R·x by ridge regression, each string weighted by the square root of its average probability. Strength and penalty are chosen on held-out source texts. Keep the 64 strongest directions: y ≈ V·z, z = U·x.
4. For each word and each pair of neighbouring words, store the average z and its count.

**The file:** about 4,000 names, 64 one-byte numbers each (0.3 MB), V for 16,000 strings (1.0 MB), a mean push and scales. That is about 1.4 MB and holds no sentences.

**Install:**
1. The host writes answers from generic openings and reads them back.
2. It averages its own whitened states per name, over the names found in the file.
3. Weighted ridge regression from its averages to the stored z gives a matrix B. The weight is √(1/(1/n₁+1/n₂)), capped at 5.
4. A weighted pseudo-inverse of its own output matrix turns V into W.
5. It adds W·B·[its three states] just before the output: one low-rank piece, one pass per word, nothing else running. My estimate is under 10 minutes on a 3090, mostly writing.

**Test.** Source and host each read 160 *different* maths answers; 4,175 names matched. Mean of three seeds (lowest to highest). The seeds change folds and random draws, not the 40 judged texts.

| | Pythia | GPT-2 | OPT |
|---|---|---|---|
| Constant push | 3.6 (3.5-3.7) | 4.4 (4.4-4.4) | 5.1 (5.1-5.1) |
| Output scores only | 8.7 (8.2-9.2) | 9.5 (9.2-10.0) | 9.9 (9.6-10.2) |
| **Table by last two words, no host state** | 12.5 (12.4-12.8) | 13.9 (13.7-14.2) | 14.1 (13.9-14.4) |
| **Matched averages** | **14.5** (14.2-14.8) | **16.9** (16.5-17.4) | **17.0** (16.5-17.3) |
| **Finished piece** (rank 64, one byte per number, written through the output matrix) | 11.8 (11.7-11.9) | 15.3 (14.8-15.7) | 15.5 (15.0-15.8) |
| Finished piece, names shuffled | 1.4 | 2.9 | 3.4 |
| **Finished piece, host reads only its own writing** | **8.3** (8.0-8.6) | **10.5** (10.3-10.6) | **11.1** (11.0-11.2) |
| Matched averages, host reads only its own writing | 10.0 (9.7-10.5) | 11.0 (10.9-11.1) | 11.8 (11.6-12.1) |
| Host's own fit (ceiling of this form) | 15.5 (15.2-15.9) | 18.4 (18.2-18.7) | 18.9 (18.5-19.3) |

Matched averages beat the table by 1.8 to 3.3 points, and every paired interval is above zero. With self-written text (80 texts) they lose to it by 1.8 to 3.3 points in all nine runs, again with intervals clear of zero. These tiny models write web junk, not maths, so a capable host may do better. That is untested.

The finished piece still beats the table in GPT-2 and OPT, but not in Pythia. It was scored on 800 shared strings from saved states; what it does to other words is not controlled, and no answers were generated with it.

**The 4% trap.** Yes, the rule must be shared, but the wiring need not be. "Which named words go up at this place in this text" has one answer; the weights that produce it have many. So the file holds the rule and each host solves its own wiring. That the rule for *RL* is a simple function of shared state is a hope, not a finding. Even the host's own fit leaves over 80% of the toy change unexplained.

**The toy is easier than the real thing.** On our real RL change (7B pair on Qwen3-1.7B, clean older cache, 201 held-out answers, three splits) the two-word table closes only 4.9, 3.6 and 4.6%.

**Why it might not fail as step 2 did.** It does not learn a universal reader from practice hosts; each host solves its own. This is an argument, not evidence.

### What must the two models share?

Rule learned on texts A, common ruler on separate texts B, judged on C. Three seeds.

| Common ruler | Pythia | GPT-2 | OPT |
|---|---|---|---|
| Real maths answers, all (1,776 words, about 10 KB) | 13.0 | 15.2 | 15.4 |
| One quarter (444 words, about 2.5 KB) | 9.8 | 12.0 | 12.1 |
| One sixteenth (111 words, about 0.6 KB) | 5.8 | 7.9 | 7.9 |
| (a) Program-written sums, 2,368 words | 5.6 (4.4-6.4) | 7.9 (7.0-8.7) | 7.5 (5.7-9.0) |
| (b) Random common words, 2,368 words | −4.7 | 0.5 | 1.1 |
| Shuffled: all real / sums | 3.6 / 2.6 | 4.4 / 3.3 | 5.2 / 3.9 |
| Constant push | 3.6 | 4.3 | 4.9 |
| Own fit | 13.4 | 16.1 | 16.5 |

- **(a) fails.** Program text gives about half the shared-text result, no better than output scores alone (8.0, 9.2, 9.4). My program had only seven sentence patterns; a richer one might do better. A seed cannot replace the texts here.
- **(c)** 10 KB of real text is nearly enough to reach the own fit. It is small, but it is shipped text.
- **Can TransLatent's unpaired start replace pairing?** Yes, for reading. Name averages with no shared text nearly reach the own fit. Adding its cloud matching gave 0.8 to 1.0 points more in a small version (12 texts each). What cannot be replaced is that both models read *similar* natural text.

### Lane 4's version on my positions

Linear rule on the state at 75% depth, carried by centring, rotation and one scale, added at every token in one pass. Strength was chosen on other texts.

| | Share closed |
|---|---|
| Rule put back into the source itself (2 folds) | 7.1, 13.0 |
| Pythia, 128 short sums (5 folds) | 0.0 |
| Pythia, matched averages / shared maths text | 0.6 / 0.4 |
| Pythia, random rotation | 0.0 |
| GPT-2, one fold only: short sums / matched averages / shared maths text | 0.0 / 2.2 / 1.8 |
| GPT-2, same fold: temperature + constant word push | 4.2 |
| Pythia, temperature only / temperature + constant word push | 1.5 / 4.7 |
| Repaired form (per-coordinate scaling, separate reading and writing fits), best ruler: Pythia, GPT-2, OPT (3, 2, 2 folds) | 1.0, 1.3, 0.8 |

Zero means every strength did harm on the choosing texts, so none was used. Lane 4's gain does not appear here. Its 16 positions were last words of short prompts much like its probes, which may explain it (my guess). **States can be read across families; I could hardly write a change into another family's middle layers.** That is why my idea writes only at the end.

### The four questions

1. **Word coordinates.** Causal, but late. A rotation fitted on shared words carries word steering at 53-87% depth; plain output-matrix coordinates are much weaker at 20-33% depth (0.44-0.48 against 0.85) (2611.33304). With no fitted map, 23-48% of answers switch across four families, for country names only (2612.24054). The first third of layers reads as noise (2607.15495).
2. **Shared feature spaces.** Causal transfer to held-out families is shown for next-word recovery and concept steering (2612.09098) and single facts (2612.33762). Neither tests RL or reasoning accuracy. Agreement scores alone are correlation.
3. **Address by function.** RL vectors move only within a lineage, sometimes harmfully (2509.06608). One vector per layer nearly equals full RL inside one model (2505.18706). Scaling RL-found heads gave MATH 56→60 but lost on AIME, Qwen only (2509.25758). I found no comparison of RL-changed heads across Qwen, Llama and OLMo.
4. **Weights only.** Weak. Matched neurons write in nearly unrelated directions (cosine 0.06), and matching by shape alone recovers 0.034 against 0.888 with pairs (2612.09098).

## 3. Closest published work

- **TransLatent (2612.09098), nearest.** Aligns 20 models; its unpaired start uses average states of ten shared strings plus cloud matching. It carries states, not a training change, and builds no adapter.
- **Schuster et al. 2019 (1902.09492).** Aligns languages through context-free averages of contextual states. **So averaging by word is not new.**
- **Plato's Key (2612.33762).** Rotation fitted on shared prompts; single facts only. Mine needs no shared prompts and carries a rule.
- **Inverse Value Learning (2410.21027).** Its Cascade reads host output scores and transferred worse than a text-reading network. My "output scores" row is close to it and also weak.
- **Speech adapter bridge (2611.36942), a warning.** A bridge fitted on words or text failed to carry a speech adapter; only one fitted on the adapter's own outputs worked.

**What is new, narrowly:** a post-training change stored as numbers per word name, which an unseen model turns into its own adapter from its own reading. About ten searches found no paper doing this. That is no proof.

## 4. Cheapest test that could kill it

One RTX 3090, stop at the first failure. Times are estimates.

1. **Source only, about 1.5 h.** Does the rule explain the *real* RL change in the 7B source on held-out answers? **Pass:** at least twice the two-word table and 5 points above it. Otherwise drop the lane.
2. **One stronger unseen family (Llama-3.2-3B, SmolLM3-3B or OLMo-3-7B), about 2 h.** The host reads only its own writing. **Pass:** two thirds of its own fit, and above the table with the paired interval clear of zero. Controls: shuffled names, constant push, output scores.
3. **Accuracy, about 3 h.** 1,024 problems, one answer each, a strict and a lenient grader. **Pass:** 3 points above the best free setting (temperature and opening cue chosen on other problems), interval above zero, and above the word-table adapter.

Our weak hosts cannot judge accuracy. The coordinator counted right answers out of 1,024: Qwen3-1.7B 557, Granite 53, SmolLM2 18, OLMo-2-1B 16, StableLM 3. If step 2 data is used, skip the first word of each answer: its target is wrong in 95-97% of answers.

## 5. Most likely failure

The carried part is what words alone already predict: style, not reasoning. The real RL change is far less predictable from words than the toy, so gate 1 is the likeliest stop. **My honest chance of a real accuracy gain over the best free setting in an unseen family: about 5%.**

## 6. Checked and dropped

- **Prediction coordinates** (a state described by the model's own forecast of nearby words; my most original idea). 11.7-15.2% when both read the same texts, but 2.1-5.4% on different texts, no better than a constant push. With 160 texts each, Pythia reaches 7.6-8.1%, no better than output scores.
- **Interview** (compare answers to eight fixed probes such as " because"). −2.0 to 1.2% on Pythia.
- **Growth over depths** (one tiny rule for every word). 0.8-1.1%, below a constant push.
- **Half table, half matched averages.** No clear gain over the better one.
- **Neuron or head addresses, weight-only matching.** See questions 3 and 4.
- **Shipping 10 KB of maths text.** Works well in the toy; breaks the owner's rule.

## 7. Sources

READ (main parts opened): 2611.33304, 2612.24054, 2607.15495, 2612.09098, 2612.33762, 2611.36942, 2410.21027, 2509.06608, 2505.18706, 2509.25758.
READ in part, for novelty: 2612.24450 (synthetic sequences align a model with its own disguised copy), 2608.13317.
ABSTRACT: 1902.09492, 2608.17829 (fixed suffix probes), 2611.39202 (random-token anchors, one model).
MEMORY: predictive state representations (Littman, Sutton).

Test code and logs: `~/.cache/rlvr_tmp/research_lane1/t/` (`nos2.py`, `full.py`, `ruler.py`, `mid.py`, `mid2.py`, `realtab.py`, `more.py`, `strict.py`; `agg.py` prints the tables). Not run: practice families with third seeds, lane 4's original form on four GPT-2 folds and on OPT (I stopped it to free the laptop), and any real-size host.
