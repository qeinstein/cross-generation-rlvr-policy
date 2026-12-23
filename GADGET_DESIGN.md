# Universal gadget: build design (in progress, started 2026-12-23)

Goal: one small shared file (about 4.5 MB) that scans any host model, builds its own nudges there without labels, without the teacher and
without training, and gives the host part of an RL teacher's reasoning gain. Two ways to build it are being worked out before any GPU run.
This file is the working design, not a result.

## Forward scan (Opus agent, checked by me)

The file ships short maths texts with marked words, and one set of weights over those words. A host reads the texts once. Its own activations at
the marked words, mixed with the shipped weights, become its "look for" and "add" directions.

    phi(x) = (S + 0.1 tr(S)/d I)^(-1/2) (x - mean)        S = the host's activation covariance at that depth
    A_r    = sum_i a[u,r,i] phi(h_i)                      look for   (u = layer / number of layers)
    B_r    = unit( sum_i b[u,r,i] (h_i - mean) )          add        (centred, not whitened)
    g_r(x) = A_r . phi(x) / its SD over the shipped texts
    h      = h + rho sum_r alpha[u,r] g_r(h) B_r          rho = RMS of |h - mean|, so each host sets its own size

First sizes: 16 texts of about 512 tokens, 1,024 marked words, rank 8, 12 depths with interpolation: 196,608 numbers (0.4 MB) plus the texts.
Training: install into several host families in turn and lower KL(host + clipped RL shift on the host's own answers || installed host).

### Laptop evidence (tiny models, no RL shift; scripts and logs in `results/gadget_design/`)

| Question | Result | File |
|---|---|---|
| Do "look for" weights chosen on three families still work in a fourth, on new texts? | Correlation 0.82 to 0.89 for the best 16 directions with whitening and 1,024 words (0.80 to 0.89 in the agent's draw, reproduced by me with another); 0.23 to 0.81 without whitening | `gate_d.py`, `gate2.py` |
| Is that only word identity? | About two thirds of it. Among repeats of the same word: 0.49 to 0.66. Scaling each coordinate instead of whitening gives 0.57 to 0.80 there but a lower overall floor (0.74): test both | `gate2.log` |
| Do the same random "add" weights push the next word the same way in two families? | Built from activations 0.54 (right partner found 97%, chance 8%); built from backward errors 0.29 (50%) | `add2.py`, `addcmp2.log` |
| Does writing directions with shipped words cost anything? | Yes: 22.9% of the KL closed when free, 12 to 19% when limited to 128 vectors (one seed, 8 test texts: do not rank the limited arms) | `span.log` |

Limits: four old tiny models (GPT-2, OPT-125m, Pythia-70m, SmolLM2-135M), residual stream, "add" at one depth, random weights, no RL shift.
Agreement of directions is necessary, not sufficient: nothing here shows an RL gain moves.

### Checks in order (each separates a wrong build from a wrong idea)

| Check | Pass (proposed) | A failure means |
|---|---|---|
| Rotate the host's activation basis | same output within 0.1% | bug |
| Free rank 8 at these places in one host | at least 90% of the old 7-matrix adapter's KL gain | wrong places |
| Shipped-word weights trained on one host | at least 80% of free | too few words |
| Trained "look for" signals in an unseen host | correlation at least 0.7 | whitening or depth |
| Joint weights, hosts it practised on | at least 70% of one-host weights | wrong idea, if everything above passed |
| Joint weights, unseen family | at least 50% of that family's own one-host fit | too few families |
| Shuffled word weights | at most 5% of the KL | leak |

## Backward scan (being worked out by another agent)

The file ships texts, marked places and small pushes on next-byte-string probabilities; the host turns them into weight changes with one
backward pass, and the pushes are trained through that step on several families. The 0.29 against 0.54 above is a warning for this build.
