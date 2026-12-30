# "Practise inside a recorded environment": checked and dropped (2026-12-27)
Idea: the file stores what an RL run got from its environment (tool replies, game states), and a new model does its own RL inside the file. Neon (high) and I searched separately.
- **SOLO** (2612.31328, read in HTML, later parts through a summary): RL from recorded runs with no environment call; reaches online RL's Sokoban result 2.1 times faster; the runs came from other families' models and humans.
- **DreamGym** (2511.03773, same reading): RL inside a learned stand-in, zero real calls, close to RL with 80,000 real calls.
- **CacheRL** (2606.14179, same reading): RL on 40,850 stored tool replies.
- **PatchWorld** (2605.30880, same reading): Python programs of ten environments made from logs, used for planning; no model is trained inside, as far as I could read. Neon proposed exactly such a program as the file.
- Main objection: a new model takes actions the record does not hold.
Neon's odds: works 10%, new enough 15%, both 3%. Mine are no better. What is left (one small file, several families) is packaging, not a method.
