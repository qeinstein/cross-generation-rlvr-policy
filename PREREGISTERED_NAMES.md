# Match by word names: the three-step test (written 2026-12-25, before any of its numbers exist)

Idea, reasons and odds: [`research/gadget_dec25/5_RECOMMENDATION.md`](research/gadget_dec25/5_RECOMMENDATION.md). Stop at the first step that fails. If step 1 fails, the universal adapter stops.

*Share closed*: how much of KL(host + RL shift || host) is removed, over the host's 32 likeliest next tokens, shift clipped to +-3. It is not accuracy.

## Step 1: is the rule big enough when the 7B model makes it?

**Data.** The clean cache of the old Qwen adapter (Qwen2.5-7B SimpleRL minus its base, on 1,006 answers by Qwen3-1.7B). Problems 192-1023 fit, 128-191 choose, 0-127 test.
This is the same data and split as `PREREGISTERED_UNIVERSAL_PROBE.md`.

**The rule.** Plain Qwen2.5-7B reads each answer. Its states after 45, 75 and 95% of the blocks are centred and whitened (first k directions each, measured on fit problems) and give r numbers
z = U x. Push for word w: t (its log-prob) + b_w + c_w . z, for the 16,000 words with the most probability in the fit answers. The file would hold c, b, t and the average z per word name: 1.4 MB
at r = 64 and 2.7 MB at r = 128, under the 4.5 MB limit.

**Settings**, chosen on the choice problems with seed 0 only: k 128 or 512, r 64 or 128, rate 3e-4, 1e-3 or 3e-3, dropout 0.2, 0.5 or 0.8. Each run keeps its best point on the choice problems.
The test problems are scored once, with the chosen settings, for seeds 0, 1 and 2.

**Rivals on the same test problems.** Temperature only; one push per word; the table of pushes by the last two words (with a temperature term too); the text-only network
(`scripts/universal_probe.py full`, the settings it chose on 2026-12-23: 1e-3, 0.2, 24 epochs, three seeds, trained again so that answers can be paired).

**Pass, all three (means over three seeds, 95% intervals by drawing problems):**
1. the rule closes at least twice what the two-word table closes;
2. rule minus table: interval above zero;
3. rule minus text-only network: at least 2 points, interval above zero.

**Reported, decides nothing:** the same rule read by Qwen3-1.7B itself (is the reader or the form the limit?); a two-layer reader in place of U (does a straight line lose much?); states shuffled
between places (must fall to one push per word). Known already: text-only network 13.0-13.5%, old adapter about 37% on other unseen problems.

## Step 2: does it carry to a capable new family that reads only its own writing?

Host: `HuggingFaceTB/SmolLM3-3B-Base`, never used to make anything here. The rule and the names come from step 1 (seed 0, 1, 2) and are not refitted.
**Install:** the host writes its own maths questions and answers from one fixed opening without any problem in it, reads them, averages its states per word name, and solves one weighted ridge regression to the stored
numbers. No teacher, no labels, no shipped text.
**Judged** on its own answers to problems 0-127, with the shift of the same 7B pair on those answers. The wrong target at the first word of an answer is repaired or left out.
**Pass, both:** at least two thirds of what the host's own fit of the same form closes (fitted on its answers to problems 192-1023, with the teacher pair); above the text-only network of step 1 used on this host as it is,
interval above zero. Controls: names shuffled, temperature only, one push per word, the table; and the same install with the host's answers to the fit problems instead of its free writing.

## Step 3: more right answers?

Same host, 1,024 held-out MATH train problems it was not judged on before, strict and lenient grader. Strength of the push chosen on other problems.
**Pass:** at least 3 points above the best free setting (temperature and opening cue, chosen on other problems) with the paired interval above zero, and above the word-table adapter.
The host's own rank-1 adapter is trained too and shows what there is to win.

Details of steps 2 and 3 that are still open (sizes, seeds, the opening) are added here before their data exist. Nothing above is changed after a result is seen.

## Changed after the code audit, before any GPU run (2026-12-25, 16:45)
- **The word table was too weak and is now fitted on the KL itself** (each number moves until its word gets the probability the target gives it; settings on the choice problems). The first version averaged shifts
  with weight sqrt(p), so words with almost no probability ruled it: 5.7% on the test problems. The auditor's quick version of the fair table closes **9.6%** there, one push per word 7.1%.
  These two test numbers of the *rival* were seen before the run. No test number of the rule with the 7B reader exists.
- **The pass rule stays as written**, so "twice the table" now asks for about 21% instead of about 11% (the final code closes 10.4-10.6% on the test problems, seen by the auditor). That is harder, and it is what the rule meant.
- Whitening is measured on every third answer of the fit problems.
- The same mistake was in my laptop test (`research/gadget_dec25/1_CHECK.md`). Corrected there: the rule did not beat a fair table. My chance for step 1 goes from 40% to about 20%.

## Added while step 1 runs, before any number of the rule with the 1.7B or 7B reader exists (2026-12-25, 22:44)
Seen so far: the tables of the real run (table2 10.28% on the test problems) and the network's first epochs on the choice problems.

**Reason.** `results/universal_probe/` already says that answers, not size, are the limit: the text-only network closes 10.9% (11.2, 10.6, 10.8) with half of the fit problems, 13.4% (13.5, 13.7, 13.0) with all of them,
and 12.1% with eleven times the parameters. Step 1 fits on 817 answers. The sentence "if step 1 fails, the universal adapter stops" was written without using this.

**Step 1 is judged as written above.** Whatever comes out is reported as pass or fail on those three conditions.

**What more answers would give (choice problems only, never the test problems):** the rule with the 7B's states is fitted on 1/8, 1/4, 1/2 and all of the fit problems with the same number of updates, settings chosen
for each size, two draws of problems below full size. The two-word table gets the same curve.

**If step 1 fails, exactly one second try is allowed.** (Tightened after the code audit; the first wording asked only for a gain of 1.5 points, which would have let a hopeless second try through. When this was
written, the only rule scores seen were the first few of the 1.7B reader on the choice problems, best 15.2%; none of the 7B reader.)
- *Fail* means: any of the three conditions of step 1 is missed. A crashed run is repeated unchanged and is not a second try.
- *Gain* means: choice problems, 7B reader, draw 0, mean of seeds 1 and 2, all fit problems minus half of them. The table's gain is the same difference for the two-word table.
- *Gate:* carry both curves on to the planned number of answers, each further doubling adding 0.8 times what the one before added. The second try runs only if the rule then reaches at least 22% and at least 5 points
  above the table. (Choice scores run about a point above test scores: 11.4 against 10.3 for the table.)
- *Size:* at least 8 times 817 answers, the number fixed in its own rules file before any of them is made. The same file fixes the form of the rule and the models whose answers are used; ideas for these may be compared on the choice problems only.
- *Pass, all three,* on new test problems that nothing here has seen, rivals refitted on the same new answers, three seeds, 95% intervals by drawing problems: (1) the rule closes at least 21%, the figure step 1 asks for in practice;
  (2) at least 5 points above the two-word table, interval above zero; (3) at least 2 points above the text-only network, interval above zero.
- *Said openly:* "twice the table" is replaced by the fixed 21% and the 5 points, because the table also grows with more answers and what counts for right answers is the share itself (on the home model, adapters that closed 22-23% gave about
  +8 points on held-out maths). Relative to the table this is a softer bar than step 1; step 3 still asks for more right answers than the word-table adapter.
- If the gate is not met, or the second try fails, the universal adapter stops. There is no third try.

## Idea check on the choice problems (written 2026-12-25, 23:16, before its code has run on real data; decides nothing about step 1)
From the second adviser's report (`research/gadget_dec25/6b_attack_and_mechanism.md`): a small adapter inside the host can only make changes that suit the host, so trained on the rule's noisy pushes it may come out **better than
the rule**, and it is a real adapter that runs alone. `scripts/names_compile.py`: the rule is fitted on half A of the fit problems; on half B, which it never saw, its pushes replace the RL shift; the old rank-1 adapter (rate 5e-4, three epochs)
is trained in Qwen3-1.7B on those pushes only and scored against the real shift on the choice problems.
Arms: real shift on B (ceiling), rule read by the host itself, rule read by the 7B, two-word table.
**Worth building on if** the adapter from the host's own rule closes at least 3 points more than that rule itself and at least 4 points more than the adapter from the table. If not, this idea is dropped.
- **After the code audit, before any score of the idea check exists (23:23).** The bars count the mean of adapter seeds 0 and 1 against the rule at its best size and extra temperature on the choice problems, paired 95% intervals over
  problems above zero. Added control "echo": the same kind of rule fitted again on its own pushes on half B, without an inner adapter; adapter minus echo is what working inside the host adds. Reported too: table adapter minus table (if it
  gains as much, it is a general effect of adapters). Whether the adapter filters noise or simply reads more cannot be told apart here, so it is not claimed.

## Result of step 1 (2026-12-25, one Colab L4, 41 minutes; `results/names/step1/`): FAIL, one condition of three missed

| Share closed on the 126 test problems | mean of 3 seeds, 95% interval | seeds |
|---|---|---|
| temperature / one push per word | 1.0% / 7.8% | |
| two-word table | 10.3% [7.8, 12.3] | |
| text-only network | 13.0% [11.5, 14.6] | 13.2, 13.2, 12.7 |
| same rule read by Qwen3-1.7B itself | 15.6% [12.6, 18.2] | 15.8, 15.6, 15.6 |
| **rule read by Qwen2.5-7B** | **19.7% [16.1, 22.8]** | 19.5, 20.0, 19.5 |
| two-layer reader of the 7B | 20.4% [17.3, 23.2] | 20.6, 20.4, 20.3 |
| rule with states shuffled between places | 5.2% [3.9, 6.3] | |

1. At least twice the table (20.6%): **no** (1.91 times). 2. Rule minus table above zero: yes, +9.4 [7.9, 10.8]. 3. At least 2 points above the network: yes, +6.7 [4.2, 8.8].
The shuffled control was expected to fall to one push per word (7.8%); it falls below it. Choice scores of the rule run 2.3 points above its test scores (21.9 against 19.7), more than the one point assumed in the gate above.
The 7B reader is the RL teacher's own base, so its lead over the 1.7B reader (+4.0 [3.0, 5.0]) may not carry to a new family.

## Home check: does the rule give more right answers where it was learned? (written 2026-12-25, 23:34, before any answer is written)
Proposed by the third adviser (`research/gadget_dec25/6a_more_answers.md`): a push at the output that closes 15.6% has never been graded. The known scale (22-23% closed gave about +8 points) comes from adapters inside the model.
`scripts/names_home.py`, Qwen3-1.7B-Base with step 1's prompt, in vLLM, at most 2,048 tokens. **Arms:** base; the rule read by the host itself (step 1, seed 0), added before its output; the adapters of the idea check (from the host's own rule,
from the table, from the real shift; seed 0, half of the answers).
Problems 1024-1151 choose for every arm the temperature (0, 0.3, 0.5, 0.7, 1.0; 4 samples) and for every arm but base the size of the change (1 or 2). Problems 1152-1663 (512, seen by nothing so far) are scored once at that setting, 4 samples each.
**The carrier** is the rule or the adapter made from it, whichever is better on the choosing problems.
- Carrier at least 3 points above base, paired 95% interval above zero: go on to the second try (if its gate is met too).
- Under 1 point: the universal adapter stops, whatever the shares say.
- Between, or an interval that reaches zero: 512 more problems (1664-2175) once, both halves counted together; then 3 points and an interval above zero, or stop.
- **After the code audit, before any answer is written (23:45).** If base or the carrier chooses temperature 0 (one answer per problem), all 1,024 problems are judged before deciding. The engine is stopped if its push differs from the training code's
  by more than 12% of its size, or if an adapter does not switch on and off. Simulated power of 512 problems: a true gain of 3 points goes on at once 51% of the time and gets 512 more problems 44% of the time; no gain at all goes on 1% of the time. Problem 1906 has no printed answer and is left out (511 more instead of 512).

## Learning curve (2026-12-26, 00:11; `results/names/curve/`): the gate for the second try is met
| Choice problems, share closed | 1/8 | 1/4 | 1/2 | all 817 |
|---|---|---|---|---|
| rule, 7B reader (rank 64, mean over draws and seeds) | 11.2% | 13.6% | 16.9% | 21.2% |
| two-word table | 8.3% | 9.2% | 10.2% | 11.4% |

By the definition fixed before (draw 0, seeds 1 and 2): the rule gains 4.7 points from half to all (16.2 to 20.9), the table 1.2. Carried on to 8 times the answers with the 0.8 law: rule 30.1%, table 13.8%. Asked for: 22% and 5 points apart.
**Met.** The forecast itself is probably too high: gains cannot keep growing, and test scores of the rule run about 2 points below choice scores. The second try still waits for the home check.

## Idea check, first seeds (2026-12-26, 00:11; `results/names/idea_check/`): not decided yet
| Choice problems, share closed | the rule itself (best size) | adapter trained on its pushes, seed 0 |
|---|---|---|
| rule read by the host itself | 13.9% (echo control 14.1%) | **16.1%** |
| rule read by the 7B | 16.8% | 18.0% |
| two-word table | 10.1% | 11.3% |
| real shift on the same half (ceiling) | | 37.3% |

Adapter minus its own rule +2.2 (asked: 3), adapter from the rule minus adapter from the table +4.8 (asked: 4). Seed 1 of both ran out of memory beside the curve and is repeated unchanged.

## Home check, restart (written 2026-12-26, 07:55, before any judged problem has an answer)
The card was lost at about 03:45: the laptop had no internet from 02:42 on, and Colab ends a session that hears nothing for an hour. The adapters and all answers are gone. The practice scores of 42 of 45 settings had been copied (`results/names/home/first_run/`);
none of the judged problems had been opened. Scores on the 128 practice problems, best setting of each arm: base 56.2% (temperature 0), rule 56.2% (size 2, 0.3), adapter from the rule **59.2%** (size 1, 0.5), adapter from the table 57.0% (size 1, 0), adapter from the real shift 71.9% (size 1, 0).
- These practice scores stand and are not run again. Only the three settings never scored (real shift, size 2, temperatures 0.5, 0.7, 1.0) are run. So the carrier is the adapter from the rule, and base at temperature 0 means that all 1,023 problems are judged.
- The adapters are made again with the same code, data and seeds. If one closes a share more than 1 point away from its first value (self 16.1, table 11.3, real shift 37.3), its practice scores are thrown away and run again before anything is judged.
- Base and the carrier are judged first, the other arms after them. The rules for going on or stopping do not change.
