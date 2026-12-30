# Check of report 3, "a blank page" (2026-12-28, 16:00)

**The report:** no published work adds one ready file to a language model of an unseen family, without training there, and gets more problems right. Its own idea (short examples per kind of problem, turned into pushes inside the new model) gets 12% against four plain examples and 2% against normal RL from itself. Its advice: one file with a ready adapter for each main base model.

- **The numbers of the paper that matters most (PortLLM, 2410.10870) are in the saved text:** a Mistral-7B adapter, added without training to a further-trained Mistral-7B, lifts GSM8K from 15.16 to 41.32; training a fresh one there gave 34.95. That is one model line, and the adapter came from ordinary training, not from RL.
- **The download shares are counted on real data** (1,000 most downloaded text models, 390 million downloads in 30 days): top 5 base models 24%, top 10 37%, top 15 45%.
- **What the report leaves out: that share is not the share we could help.** The most downloaded models (Qwen3, DeepSeek-V3.2, gpt-oss, Qwen3.x) have had strong RL by their makers already. Our RL comes from Qwen2.5-7B. A file can only lift models that are weaker than its source, so the useful share is far smaller.
- **"Impossible" is too strong.** What is shown: nobody has done it, and our own tries failed. The step it calls blocked (making a change that depends on the problem, from forward passes alone) is exactly what reading examples does in every model, and four examples already reach Mistral's normal RL. That is lane 1's question.
- Not opened by me: the other papers of its table.

**Verdict:** a clear and useful report. The one-file bundle would work for ordinary people and is not a new method. Its own idea is not worth a card.
