# Check of report 2, "from text to weights by formula" (2026-12-28, 17:20)

**The idea:** the file is 1.1 MB of text (64 right answers of the RL model, 64 of the same model before its RL, 64 probe answers). A small installer lets the new model read them for about a minute and works out, layer by layer and by formula, an ordinary 4 MB adapter that acts as if the examples were still in front of the model. No training, nothing left in the prompt.

- **The laptop numbers are in its saved files and match** (`~/.cache/rlvr_tmp/dec28_2/`): 31% (SmolLM2-135M) of the effect of four examples is kept at rank 8, 37% without a rank limit, against 38% after 12 gradient steps. For Pythia-70m I saw the gradient numbers (34, 38, 49, 53% after 4, 8, 16, 24 steps); its formula numbers were only printed, not saved.
- **What the report does not say: only the first 128 tokens of each answer were measured.** Real answers here are 450 to 700 tokens long. The kept share falls along the answer (47% in the first 32 tokens, 22% after that), so over a whole answer it is probably lower than the 31% in its table.
- The measure is closeness of the next-word chances in two tiny models, not right answers. Nothing was solved.
- **Paper numbers I looked up in its saved copies are right:** In-Context Compilation (Merzin et al., 2026) on Mistral GSM8K 36.0 to 42.0 and on MATH 4.7 to 6.9; 2611.26841 (40.8 to 59.1, sixteen examples in the prompt 67.4); NG-LoRA (56.5 against 56.3). The two "36.0 to 42.0" style results show the formula route works for short tasks and gives very little on MATH.
- **Newness is thin.** "Examples turned into an adapter by formula" is published (that paper, 2510.08734). What is left as new is where the examples come from (an RL run, minus the model before RL).
- Its own odds: 18% to beat four examples, about 6% to match normal RL across families. I see no reason to put them higher.

**Verdict:** a careful report with a weak result. It copies reading and loses about two thirds of it, so it can only pay off if reading itself comes far above four examples. That is what the reading test (`PREREGISTERED_READING.md`) measures first. If the test passes, keep what was read as stored keys and values (report 1, loses much less) before trying this formula.
