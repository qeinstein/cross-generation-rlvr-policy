> **Ended on 2026-12-31. Kept as a record, not a to-do list.** Why: [`WHY_WE_STOPPED.md`](../WHY_WE_STOPPED.md).

Repo: /home/fluxx/Workspace/cross-generation-rlvr-policy (branch v2-protocol). This replaces the direction of the earlier thread. Where your memory notes say something else, this prompt wins.

THE QUESTION
Can one small adapter carry the effect of reinforcement learning (RL) into any language model, whatever its family (Qwen, Llama, Mistral, ...)?

The usual way is: run RL on a base model, take the change it made, use that as the adapter, move it. We tried that and it does not carry over. So turn it around: use our OWN technique to TRAIN an adapter that is made to be moved from the start. The adapter is the RL. We probably have to invent the technique. Inventing it is your main job.

WHAT COUNTS
- One small file (a few MB at most), made once, the same file for every model.
- Anyone adds it to their model and the model gains what RL would have given it. The changed model then runs alone.
- Models have different sizes and vocabularies, so an automatic install step is fine if it is far cheaper than the RL it replaces. If the install is itself a full RL run, it does not count.
- No worked answers in the file, and no text for the model to imitate. That is supervised learning and I have rejected it.
- It must work in a family that had no part in making it. That is the whole point.
- Success = more right answers there, close to that model's own normal RL. Closeness of word probabilities alone is not success.

WHAT WE ALREADY KNOW (check against the files, do not repeat these tests)
1. RL changes are personal. Qwen's and Llama's are 0.22 alike (1 = same), and 0.06 after removing "be more sure" (research/gadget_dec26/2_CHECK.md; one pair, and the Llama RL was weak).
2. One file trained on four families at once to copy an RL change: about 95% as good as separate files in those four, but harmful in an unseen fifth (-11% of the change closed, against +30% for that model's own file). It learned four separate fits, not one rule. Two files trained in the SAME model with different seeds were only 4% alike (PREREGISTERED_GADGET.md, step 2).
3. Matching models by the meaning of words: 19.7% of the change closed, needed 20.6%, tested only inside the Qwen line. In a small check on practice problems the carried rule itself gave no extra right answers (PREREGISTERED_NAMES.md).
4. Qwen's RL change trained into Llama-3.1-8B: 12% right on MATH, plain Llama 9 to 14%, its own RL about 26% (PREREGISTERED_LLAMA.md).
5. A page of the RL model's answers, read once and kept inside the model: no better than four ordinary examples (PREREGISTERED_READING.md). Hints, training on its own votes, and rounds of cheap practice did not work either (PREREGISTERED_UNSTICK.md, _VOTES.md, _ROUNDS.md).
6. A 165 KB file of exercises plus final results, with the model doing its own short RL, did reach its normal RL by our rule: GSM8K 77 against 77, MATH 59 against 62, plain 56 and 31 (Qwen2.5-1.5B, one run; PREREGISTERED_PRACTICE.md). It is not an adapter and close work is published, so it is the rival to beat, not the answer.

NOT TRIED YET
Training an adapter directly on reward (right or wrong) across several families at once, so that being portable is part of what it is trained for. Test 2 copied one finished RL change instead. This is a starting point, not an order. If you find something better, use it, but say how it avoids the failure in 2.

HOW TO WORK
1. Read README.md, GADGET_DESIGN.md, the files named above and research/gadget_dec25 to gadget_dec28 (the *_CHECK.md files first).
2. Think of the mechanism yourself before searching. What could be the same in every model, and how would training force the file to use only that? Do not just combine existing papers.
3. Then check whether it is already published, by opening the closest papers, not only their summaries. Tell me if it is.
4. Bring me ONE technique, not a menu: what the file stores, how it is trained, how it installs in a model it has never seen, why it should work where 1 to 5 failed, your honest odds, and the cheapest test that could kill it. If you think it cannot work, say so and show why.
5. Commit the pass/fail rule before any result. Always include: an unseen family, plain model, four examples in the prompt, that model's own normal RL, a file trained only for that model (the ceiling), and a scrambled file (the floor).

LIMITS
- Free compute only: Kaggle (about 8 GPU hours left, 30 new ones on January 2, and 20 TPU hours a week we have never used) and 3.8 Colab units. Modal's $30 comes back in January: ask me first. I will not top up.
- Keep at least 3 GB of RAM free on my laptop, subagents included.
- Subagents: Gemini Neon on High first; if it is signed out, Opus 5.6 on high. Check their claims yourself. Every new piece of code gets an audit.
- Never edit PREREGISTERED_PREDICTIONS.json or PREREGISTERED_V2.json, never overwrite old results, never tune on test problems, leave paper/ alone. Commit and push in small steps, no co-author line.
- Talk to me in short, plain words. Be strict and honest, no hype.

Start with steps 1 to 4 and show me the one technique before you use any GPU.
