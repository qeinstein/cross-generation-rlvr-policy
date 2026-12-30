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

### From the code audits (2026-12-24), for the later steps

- Host loading: Gemma 2 needs `attn_implementation="eager"` in transformers 5.27.1. Ministral 3 needs `AutoModelForImageTextToText`, sizes from
  `cfg.get_text_config()`, block search inside `body.language_model` only, and the fast tokenizer. Llama, SmolLM3, OLMo 2 and Granite load as they are.
- The signal's SD on new text is 1.2 to 1.5, not 1 (toy). One host absorbs that in `b`; for transfer, measure the SD on texts left out of the covariance.
- The basis ridge of 1e-2 damps many add coordinates in early blocks. Try 1e-3 if words or layer falls short.
- Mixes of words that no training host reacts to are cut from the shipped weights: training cannot see them, a new host could.

## Backward scan (Opus agent; not the main build)

The file ships texts, marked places and small pushes on next-word probabilities; the host turns them into weight changes with one backward pass:

    dW = -size (E + lambda)^-1 G (A + lambda)^-1      G = gradient of the shipped pushes, A = input covariance, E = covariance of the
                                                      backward errors for words the host samples itself; one size for the whole model

Scripts in `results/gadget_design/backward/`. The laptop rebooted during the work: the agent rebuilt the scripts and reran the agreement test
(`cmp5.log`, table recomputed by me from its saved numbers). The logs of the two rows marked * are lost; those numbers are the agent's word.

| Question | Result |
|---|---|
| Does the same file change GPT-2, OPT-125m and Pythia-70m alike on new texts? (7 scrambled pushes, shared pull removed) | whitened on both sides 0.41 (right partner 95%, chance 14%), input side only 0.31, not whitened 0.19 |
| The same with the real RL shift (one push, three pairs) | 0.51 (0.68, 0.38, 0.47); 0.17; 0.10 |
| Place by place instead of averaged | 0.21 scrambled, 0.27 real shift |
| KL closed on Pythia-70m, 6 shipped texts, one step * | 33% on the shipped texts, 6% on 2 new ones |
| The same with 24 shipped texts * | 32% on the shipped texts, -2% to +3% on 12 new ones |

Decision (2026-12-24): the forward scan is the main build. It agrees better (0.54 against 0.41 on scrambled pushes, not the same texts), installs
with one forward pass and needs no training through an install step. The backward scan's open problem is new texts. If the forward build fails
step 1, the test that decides about this one is: files of 24, 240 and 2,400 texts in one 1.7B host, KL closed on new texts next to direct
training on the same texts; keep it if the gain grows with the file and reaches half of direct training.

**Open risk of the forward scan, found here:** the 0.54 is for an "add" that is always on. With random look-for weights switching it on and off,
agreement between families was only 0.02 place by place. Look-for weights chosen on several families agree at 0.82 to 0.89, so training on
several families should help, but the complete nudge has not been shown to agree anywhere yet. Step 2 measures it directly.
