# Check of lane 4's report (by the main thread, 2026-12-25)

- All 29 arXiv numbers exist and the titles match.
- Read against the papers and correct: the 90.5% and 4% figures, 74.7% wording changes, AUROC 0.94 to 0.98 for "where" (`2610.24663`); 67 to 85% of the
  gain at the 20% most uncertain places, random weight changes hit the same places (`2612.00364`); 0.25 agreement between two bases is quoted from
  `2610.04978`, whose finding we had already read; Power-SMC 76.2 (`2602.10273`); 54.9 to 71.5 with an opening cue, nothing on Llama-3.1-8B
  (`2610.06851`); RLoT's 2,566 numbers; MetaCtrl 89.0 and 37.4; Logit Grafting's page. The other figures were not checked one by one.
- "Nobody has done the whole thing" is one agent's search, not proof. The other lanes search too.

What matters for the other lanes: several papers agree that WHERE to act is given by the host's own uncertainty, for free, even for random changes. What RL adds is
WHICH word to pick there. A file that carries only signals about uncertainty therefore misses the part that counts.

Problem with its idea (`SysID-SMC`): it is a controller for sampling, not an adapter. It writes two answers side by side at run time, needs its own RL
training on several models (not one RL run turned into a file), and by the point above it lacks the "which word" part. Its author gives it 20%.
The 16 GPU-hours are a guess by the agent, not a measurement.

# Check of lane 4's second report, `4b_adapter.md` (DualFork), 2026-12-25

The first idea that fits the owner's definition: the file goes in, the new model writes its own answers, the file says which word RL would prefer there, the
model trains its own small adapter on that in minutes (their estimate: 5), and then runs alone. The cited arXiv numbers are real. Not ready to build:

1. **Its core has been tried.** The file reads the host's scores over shared words. Inverse Value Learning (`2410.21027`, "Cascade") trains a portable network on the
   base model's next-word probabilities and plugs it into other models. In a larger model it did worse than a network that reads only the text, and
   without the text it lacked an essential input. The report does not mention this, although the paper is in our brief. What stays new is the
   pairing with an adapter trained at install, and the 2,048-word coordinates.
2. **First small test points the wrong way** (lane 1's toy, one seed, one unseen tiny model, another skill, so weak evidence): a rule on output scores learned in one model
   closes 0.8% in an unseen one, less than a constant push (5.9%); that model's own fit closes 9.1%.
3. Asserted, not shown: that 64 numbers keep what the decision needs, and that "Okay" and "Alright" look alike in every model.
4. Slips: the hosts are 1.7 to 3B, not "7B brains"; "the hidden layers have no common basis" is too strong, see below.

**Found by me, in none of the reports so far:** Plato's Key (`2612.33762`, this month, read). Shift, rotation and one scale, fitted on the same prompts in both models, carry one
hidden state between 12 base models of eight families with 72.5% (median) of the effect a model's own state has; all 12 fit one shared space. Single facts
only; the authors leave reasoning, generation and post-training open. So the STATES of different models do line up. What we have not seen anywhere is
that an RL CHANGE, moved that way, helps. Our own step 2 (texts, whitening, joint training) says it does not come for free.

## Neon's laptop test (its own script, run again by me after its session cut it off; `results/gadget_design/neon_kill_tests/`)

| Idea, inside the source model | Right pick (chance) | Share closed | Temperature only |
|---|---|---|---|
| DepthVote | 14.0% (12.5%) | -12.0% | -6.0% |
| PerturbSens | 19.9% (12.5%) | -2.2% | -6.0% |
| FateCompile | 20.3% (25.0%) | +7.6% | +10.0% |

All three are dead: they do not beat temperature and chance even at home. DepthVote does harm in all three unseen models (-12 to -47%).

What survives is a control: a linear rule (state in, change of state out) learnt in SmolLM2-135M and carried by a rotation that was fitted on 128 program-made sums closes
+7.4, +9.8 and +12.2% in GPT-2, OPT and Pythia; a random rotation +0.9, +0.4 and -9.1%; a constant push does harm. Weak evidence: 16 positions per model, no
temperature-only number there, one strength tried, tiny models, a chat-tuning change instead of RL. Passed to lane 1, which has the better test bench.

## Third report (`4c_adapter.md`, "PlatoDelta"): dead

The proposal: a linear rule (state at 65% depth in, change of state out), carried by a rotation fitted on program-made sums. I ran the control it was missing, on ordinary
maths answers: 1,400 places in Pythia, strength chosen on other texts, rule added at every place as an adapter would. `results/gadget_design/carried_rule/`. The same tiny
models and chat-tuning change.

| Share closed | Pythia-70m | GPT-2 | OPT-125m |
|---|---|---|---|
| temperature only | 0.5 [-1.7, 2.3] | 1.6 [-0.6, 3.6] | 2.3 [0.4, 4.2] |
| one number per word | 4.7 [2.9, 6.5] | 4.1 [2.7, 5.4] | 5.0 [3.6, 6.6] |
| rule via program sums | -0.1 | -0.2 | 0.0 |
| rule via program sums, shuffled | 0.0 | -0.2 | -0.3 |
| rule via the same real texts | 0.4 [0.1, 0.7] | not run | not run |

GPT-2 and OPT stopped after these rows (30 minute limit). Is it a bug? No, by these checks (14 test texts):

| What is added | In the source model itself | Carried to Pythia, same real texts | Carried, program sums |
|---|---|---|---|
| the true change of the state | +42.6% | +4.4% at strength 0.3, -15.3% at 1 | -1.5% / -12.0% |
| the rule | +4.0% at 0.3, -45.8% at 1 | -0.8% / -20.2% | -0.5% / -5.5% |

- Adding a change of state works. **Carrying it does not: about nine tenths of the effect of even the true change is lost on the way.** A better rule would not help.
- Lane 1's own version agrees: 7 to 13% in the source, 0.0% in Pythia through program sums.
- Neon's +7 to +12% came from 16 places, one strength, and only the last word of short prompts. Its 25% chance has no support. Mine: under 2%.
