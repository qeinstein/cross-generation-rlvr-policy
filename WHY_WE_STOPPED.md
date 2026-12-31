# Why this research ended

**Ended on 2026-12-31 by the owner's decision.** It is not paused, and no restart is planned. Nothing is running: no rented machine, no Kaggle, Colab or scheduled job.

## The question

Can the improvement that reinforcement learning (RL) gives one language model be put into a small file and moved into another model, in the end into *any* model family?

## The short answer

We did not find such a file. Inside one family the change does move, but simple rivals do about as well. Across families it did not move. What did work across families was not an RL adapter: it was training on another model's answers, which is ordinary supervised learning.

## The reasons

**1. Where our method worked, it was not clearly better than simple ones.** Qwen2.5-7B to Qwen3-1.7B, 300 held-out problems, one seed ([`COMPILER_AUDIT.md`](COMPILER_AUDIT.md)):

| | Right answers | Our method minus this |
|---|---|---|
| plain model | 65.8 | +12.2 |
| copying the teacher | 75.3 | +2.7 [-0.3, 5.7] |
| training on the teacher's answers (SFT) | 76.4 | +1.6 [-1.6, 4.8] |
| DPO | 74.3 | +3.7 [-0.7, 7.7] |
| **our method** | **78.0** | |
| the same change added while answering (RAST) | 87.2 | |

The settings of our method, SFT and DPO were chosen on these same problems. The gain is real, and it is not just "more confident" (that control reached 67.6). But our method kept about 57% of RAST's gain, and our own rule asked for 80% plus a clear win over DPO. The final test on MATH-500 with both model pairs was never run, so the rule was not formally failed. These numbers gave little reason to pay for it.

**2. Across families the RL change did harm or nothing useful.**
- Llama's change put into Qwen3-1.7B: 27 points *worse* than the plain model. The two models read different prompts and the Llama teacher was weak, so the cause is not settled ([`COMPILER_AUDIT.md`](COMPILER_AUDIT.md)).
- Qwen's change put into Llama-3.1-8B: 12% right. Plain Llama gets 9 to 14%, its own RL about 26% ([`PREREGISTERED_LLAMA.md`](PREREGISTERED_LLAMA.md)).

**3. One shared file did not generalise.** Trained on four families at once, it was about 95% as good as a separate file in those four. In a fifth family it had never seen, it did harm: -11% of the change closed, against +30% for that family's own file. It had learned four separate fits, not one rule ([`PREREGISTERED_GADGET.md`](PREREGISTERED_GADGET.md)).

**4. The likely cause: RL changes are personal.** Qwen's and Llama's changes are 0.22 alike (1 = the same). Without the part that only says "be more sure", 0.06. Even two files trained in the *same* model with different seeds were only 4% alike: many different changes do the same job, so there is no single one to carry ([check](research/gadget_dec26/2_CHECK.md)).

**5. The other ways to carry it failed their own rules or stayed undecided.**

| Idea | Outcome |
|---|---|
| match models by the meaning of words | just missed its line, tested only inside the Qwen line ([names](PREREGISTERED_NAMES.md)) |
| a network that reads only text and likely next words | 13% closed, 15% needed ([audit](COMPILER_AUDIT.md)) |
| let the model read a page of the RL model's answers | no better than four ordinary examples ([reading](PREREGISTERED_READING.md)) |
| tiny hints | not shown to help enough ([unstick](PREREGISTERED_UNSTICK.md)) |
| the model trains on its own votes | not decided, no clear gain ([votes](PREREGISTERED_VOTES.md)) |
| rounds of cheap practice | broke the model ([rounds](PREREGISTERED_ROUNDS.md)) |

**6. What did work was not the goal.**
- *A file of worked answers* from an RL-trained Qwen lifts Llama and Mistral a lot ([families](PREREGISTERED_FAMILIES.md), [mix](PREREGISTERED_MIX.md)). That is supervised learning, it is known, and the owner rejected it as the goal.
- *A 165 KB file of exercises with final results*, on which the model does its own short RL, was level with that model's normal RL by our rule: GSM8K 76.8 against 77.3, MATH 58.9 against 61.7 ([practice](PREREGISTERED_PRACTICE.md)). One model, one run. It is a recipe, not an adapter, and close work is already published.

**7. There was no compute left to go further.** The full plan needed about 200 H100 hours. What remained was free Kaggle and Colab time, too little for the full protocol, and trimming the protocol was ruled out.

## What this does not show

- **Not that it is impossible.** Most cross-family tests used one or two pairs of models and one seed.
- The run of the exercise file in SmolLM2 and Falcon3 was stopped at about step 10 of 100. It decided nothing.
- One idea was written down and never tested: train a very small adapter (512 numbers) directly on right or wrong answers in several families at once, inside directions the families are thought to share. Its author, an AI assistant, gave it 10 to 15% to come close to normal RL in a new family. Its claims about the literature were not checked here.

## Where things are

- Rules and results: the `PREREGISTERED_*.md` files. Each rule was written before its result; later changes are dated inside.
- Raw answers and scores: [`results/`](results/). Large files: the Hugging Face repo named in the [README](README.md).
- [`plan.md`](plan.md), [`HANDOFF.md`](HANDOFF.md) and [`research/PROMPT_transferable_adapter.md`](research/PROMPT_transferable_adapter.md) are kept as records. They are no longer to-do lists.
- `paper/` is an old draft. Its numbers come from an evaluation setup that we later found to be wrong. Do not cite them.
