# One small file for every model family: the free kill test (written 2026-12-23, before any result of the text-reading network)

Question: can a 1.45 M parameter module that sees only what every model has (the text so far, and its own 32 likeliest next tokens as
byte strings with their probabilities) learn RL's change? If it cannot on the host it was trained on, it cannot on a new family.

Data: the cached Qwen2.5-7B RL shift on 1,006 answers of Qwen3-1.7B. Fit on problems 192-1023, choose the epoch on 128-191, score once on 0-127.
Score: share of KL(softmax(host + shift clipped to +-3) || host) closed. Three seeds, mean over seeds.

Known before the run: confidence rule 1%, count tables 11.5% [9.8, 13.0] on the same test problems, the per-model rank-1 adapter 37% on
other unseen problems (adapters that closed 22-23% scored 73.4-74.5 on held-out maths; 37% scored 78.0; plain model 65.8).

Rule for `full` (mean of three seeds):
- under 15%: stop this route.
- 15 to 20%: barely better than counting; stop, no money for decoding.
- over 20%: test the same file on a second family (stop there under 10%, or under half of its Qwen figure).
- If `full` beats `nohost` by under 3 points, the module does not borrow the host's understanding; say so.

`big` (ten times the parameters) and `half` (half of the problems) say whether size or data is the limit; they do not change the rule.
