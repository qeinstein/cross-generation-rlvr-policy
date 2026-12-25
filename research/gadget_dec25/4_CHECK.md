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
