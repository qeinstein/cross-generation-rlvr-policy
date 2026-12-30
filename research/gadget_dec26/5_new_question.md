# A different question (2026-12-27)

**Status: an idea. No test has been run. "Not found" below means a dozen web searches and five papers opened, not a full review.**

## Why change the question

Every idea so far takes the change RL made in one model and copies it into another. Our own counts say that change is personal:
two RL runs in two families are 0.220 alike, and 0.062 once the "be more sure" part is taken out (`2_CHECK.md`; one pair, weak Llama teacher).
A model can also find much of its own maths fix by voting on its own answers (`1_CHECK.md`, `3_CHECK.md`).

New question: **what does an RL run find out that is true for every model?**

## The idea

1. Models read much the same internet, so they share wrong guesses, not only right ones.
2. In a world with fixed rules (a game, a tool, a program), RL finds out which of those shared guesses are wrong *there*. That is a fact about the world, so it is the same for every model.
3. The file carries only those corrections. The new model first works out what it can by itself. The file adds what it could not have known, and at install this becomes an adapter inside it.

It also explains the maths result: every maths problem is new, so there is no fixed rule to correct. What RL fixes there is the model itself.

## What is already done (opened today)

| Work | What it has | What it does not have |
|---|---|---|
| 2506.07962 Correlated Errors | when two models are both wrong they agree about 60% of the time; chance is 1/3 (Helm, multiple choice, all pairs pooled) | no carrying of corrections, no RL |
| 2611.38906 Shared Error | accepting the same false claim: 9.8% within a family, 8.9% across families | the same |
| 2604.18131 World knowledge exploration | a text of world knowledge from one model helps models of other families (Qwen3-14B, Kimi-K2) | stays in the prompt; no adapter; does not take out what the host could find itself |
| 2601.13247 WorldMind | text notes swapped between two OpenAI models | the same; no training |
| 2606.06087 LatentSkill | skill text becomes a LoRA | one converter per model; source is not RL |
| 2610.20898 Wrong Votes, Right Gradients | votes recover much of the RL gain (abstract only) | no carrying |

Not found: one file, taken from an RL run, that holds only corrections to shared guesses and installs as an adapter in any family.

## What would kill it

- **Rival 1: training the new model on the first model's logs from the same world.** Plain SFT already crossed families in our maths tests.
- **Rival 2: a page of rules in the prompt, or trained into the weights.**
- **Rival 3: the new model practising in the world by itself for the same number of tries.**
- "Two models that learn the same rule changed in the same way" is true almost by definition. A test that only shows this proves nothing. The test has to be against the rivals.
- If the rules fit on a page, rival 2 probably wins. The world has to hold things that are hard to write down.

First test, if we go this way: one world with fixed rules, one RL run in one family, hosts from two other families, the three rivals above, and what the host forgets elsewhere. The rule must be committed before any result.
