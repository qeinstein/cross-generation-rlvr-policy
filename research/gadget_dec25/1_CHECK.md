# Check of lane 1's report, and its idea on the real RL change (main thread, 2026-12-25)

**CORRECTION (2026-12-25, 16:45, found by the code audit of the next test).** The word table below was fitted badly and looked too weak. A table fitted on the KL itself, on exactly the same places and splits
(`fair_table.py`), closes **9.0%** in both unseen models (three splits: 9.3, 7.7, 10.1), and one push per word already closes 7.3%. The carried rule closes 7.8 and 8.0%. So **the claim that the
carried rule beats the table is withdrawn.** What stands: carrying keeps 94-97% of the unseen model's own fit, but most of what is carried is no more than a push per word. The rule here had no temperature
term and the fair table has one. The auditor retrained the source's own rule with one on the three GPT-2 splits: 10.5, 9.0, 11.5% against 9.3, 7.7, 10.1% for the table, a lead of 1.2-1.4 points (one
training seed, no intervals, not the carried rule). So the rule knows a little more than the table, far from twice as much. Lane 1's own tables may have the same weakness; not checked.

**Report.** Read in full. The eight arXiv numbers I looked up exist and fit what is said of them. I read the code of its main test (`nos2.py`, `more.py`) and found no leak: settings
are chosen on the source, never on the unseen model. Its own verdict is fair: on the toy change the idea loses to a word table when the host reads only its own writing.

**My test: the same idea, own code, the REAL RL change** (Qwen2.5-7B SimpleRL minus its base, on Qwen3-1.7B's saved answers, clean cache). `results/gadget_design/names_real_rl/`.
SmolLM2-135M reads 190 answers and learns the rule (384 state numbers to 64 to a push per word). Pythia-70m and GPT-2 never see the rule being made. They get it through
average states per word name, from 100 answers the source did not read. Share closed on 60 other answers, mean of three splits (lowest to highest):

| | Pythia-70m | GPT-2 |
|---|---|---|
| temperature only | 1.2 (0.7-2.1) | 1.2 (0.7-2.0) |
| one push per word | 3.1 (3.0-3.2) | 3.2 (3.0-3.3) |
| table by last two words | 5.0 (4.8-5.2) | 5.0 (4.8-5.2) |
| rule in the source itself | 8.3 (7.0-9.0) | 8.1 (7.2-8.7) |
| **rule carried by word names** | **7.8** (6.7-8.5) | **8.0** (7.0-8.5) |
| the unseen model's own fit | 8.0 (6.9-8.6) | 8.5 (7.5-9.0) |
| carried, names shuffled | 2.9 (1.8-3.7) | 3.2 (2.7-3.7) |

- **The carrying works on the real RL change**: 97% and 94% of the unseen model's own fit, above the *badly fitted* table in all six runs (+1.5 to +3.7 points); see the correction at the top.
- **The rule itself is small.** 8% of the change; the adapter trained inside Qwen3 closes 37%. In all six runs the limit is what a tiny reader can say, not the move.
- A small network that only sees text and the host's 32 likeliest words closed 13.4% on our older test bench. The two benches differ (one push per word: 7.2 there, 3.1 here), so
  the numbers cannot be compared. The next test must run both on the same data.
- Not shown: a host that reads only its own writing (here it read Qwen3's answers), a capable host, any accuracy. The readers do not write the answers themselves.
- A first run at a ten times higher learning rate overfitted within one pass and was stopped; no test number of it was used.
