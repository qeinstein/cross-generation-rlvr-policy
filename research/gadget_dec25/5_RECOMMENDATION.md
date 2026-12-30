# One recommendation after four lanes (2026-12-25)

**Correction, 16:45 the same day:** the word table that this rule had to beat was badly fitted. A fair one closes about 9% in the laptop test, against 8% for the carried rule (`1_CHECK.md`). The chance that step 1
passes is now about 20%, not 40%. The user will not top up; the test runs on Colab units that are already paid for.

**Dropped, with tests:** carrying the judge (3), DepthVote, PerturbSens, FateCompile and DualFork (4, 4b), the carried linear rule in the middle layers (4c), a constant push (2b).
Misfit training (2) stays a backup.

**Keep one: match models by word names (1).** File of about 1.4 MB: for some 4,000 words and word pairs, 64 numbers that say what RL's rule reads just after that word, and a table from those
numbers to word pushes. A new model averages its own states after the same words, solves one small regression, and gets one low-rank piece before its output. No training, no text
shipped, nothing else running.

**Why this one:** it is the only idea whose carrying survived the real RL change in unseen families (94 to 97% of their own fit). Its open problem is the size of the rule: 8% with tiny readers.

**The test to buy, stop at the first failure.** One RTX 4090, about $0.40 an hour.
1. *Is the rule big enough?* Qwen2.5-7B itself reads the answers. Pass: clearly above the text-only network and at least twice the word table, same data, paired intervals above zero.
2. *Does it carry under the owner's rule?* One capable unseen family (SmolLM3-3B, OLMo-3-7B or Llama-3.2-3B) that reads only its own writing. Pass: two thirds of its own fit, above the text-only network.
3. *Right answers.* Same family, against the best free setting (temperature, opening cue) and the word table. The family's own rank-1 adapter shows what there is to win. Pass: +3 points, interval above zero.

Steps 1 and 2 about 2 to 3 hours, $1 to $1.50. Step 3 about $2 to $3. Exact rules are written and committed before any run; the code is audited first.

**Honest odds (judgement):** step 1 passes 40%; a clear accuracy gain in an unseen family 10%; an oral about 3%. Novelty is narrow: averaging by word is old (1902.09492), TransLatent
(2612.09098) aligns models. New would be a training change stored this way and turned into an adapter by a model nobody has seen.

**If step 1 fails, stop the universal adapter.** Four lanes and about ten tested ideas would then have nothing left that is worth its price.
