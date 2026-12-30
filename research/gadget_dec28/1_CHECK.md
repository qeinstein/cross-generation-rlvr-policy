# Check of report 1, "the word plug" (2026-12-28, 16:45)

**The idea:** the file is a 24 KB text made from the RL run: for each of seven kinds of problem two short right answers to problems that the source model solved only after its RL. A new model reads each part once; a formula squeezes what it read into 256 stored keys and values per layer (34 MB), which stay inside it. No training. Its own odds: 55% to beat our four examples, 25% to match normal RL.

- **Recounted, right:** all shares of right answers (plain 9.2, four examples 19.9, trained file 27.5 in Llama; 5.9, 12.7, 17.9 in Mistral), the cut-offs, and that our four examples hold no geometry, number theory or counting. The long opening it blames on them ("we need to ... 1. **") is in 75 to 78% of the answers by my stricter count, 91 to 92% by its own.
- **Its main argument for a high ceiling does not hold.** "F or G right" is 26.9 in Llama, as high as normal RL. But that is the best of two tries, picked with the answers known. Any two arms do that: the trained file and its before-RL twin together give 34.9, plain and F 24.2. It says nothing about what one better text could reach.
- **The squeezing cannot add accuracy.** It copies what the model does with the text in front of it, so the text itself is the ceiling. The nearest paper (2602.16284, opened) squeezes long documents and does not test maths reasoning of this kind.
- So the first question is not the squeezing but the text: **how far can a model that only reads get?** Nobody has measured that here with more than four examples.
- What is new, if it works: not "examples in the prompt" (known), but one text made from an RL run that gives several unseen families what their own RL gives them, kept inside the model without training. Not found by the report; I have not searched myself.

**Verdict:** test the text first, without any squeezing. If it does not come near normal RL, this route is dead and the squeezing need not be built.
