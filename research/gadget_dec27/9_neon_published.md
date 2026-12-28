# Literature Check: Cross-Family Small-LoRA Distillation vs. Native RLVR

Searched arXiv, OpenReview (incl. ICLR 2026–2027), NeurIPS/ICML, and lab blogs through Dec 2026 across 20 wordings. Tags: **A** same-target RL vs. distillation (accuracy/cost); **B** one RL run reused across families; **C** tiny data/adapter matching RL; **D** pre-RL teacher control; **E** rapid install beyond plain SFT.

## Key Hits

1. **Why Distillation can Outperform Zero-RL: The Role of Flexible Reasoning** ([arXiv:2505.21067](https://arxiv.org/abs/2505.21067), May 2025, **READ**) — **A, C**
   Same target: Qwen2.5-32B-Base. Full SFT on 920 DeepSeek-R1 (671B, cross-family) AIME traces vs. Zero-RL (DAPO/ORZ/SimpleRL-32B). Cost given: <16×A800, <3h vs. >64×A800, >48h. AIME24 Avg@32 61.2% vs. 50.6/41.9/27.3%; AIME25 50.0% vs. 32.9/33.3/10.2%; MATH500 93.8% vs. 68.0/90.7/89.2%. Gaps: 20× larger teacher, 1 family, full SFT, no pre-RL control, no ICL.

2. **DeepSeek-R1** ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948), Jan 2025, **READ**) — **A, B**
   Same target (Table 6): Qwen2.5-32B with 10k-step RL vs. full SFT on 800k R1 (671B) traces: AIME24 47.0% vs. 72.6%, MATH-500 91.6% vs. 94.3%, GPQA-D 55.0% vs. 62.1%. Reuses the 800k file on two families (Qwen2.5 1.5B–32B, Llama-3 8B/70B). No GPU-hours, frontier teacher, full SFT.

3. **Rank-1 LoRAs Encode Interpretable Reasoning Signals** ([arXiv:2511.06739](https://arxiv.org/abs/2511.06739), Nov 2025, **READ**) — **C**
   Qwen2.5-32B-Instruct on 1,000 DeepSeek-R1 traces (s1k-1.1). Base → rank-1 LoRA (all layers) → full SFT (no RL, no cost): AIME24 23.3→50.0% (60.0%), MATH500 83.4→91.0% (92.2%), GPQA-D 49.0→58.1% (59.1%); recovers 73–90% of full SFT. One model, 671B teacher, no pre-RL control.

4. **Reinforcement Learning vs. Distillation: Understanding Accuracy and Capability** ([arXiv:2505.14216](https://arxiv.org/abs/2505.14216), May 2025, **READ**) — **A, D**
   Same target: Qwen2.5-Math-1.5B (and 3B), no cost. Pre-RL vs. post-RL control via self-distillation (Sec. 5.1): Base 62.6%; Base←Base 63.4% (+0.8); RL 74.8%; Base←RL 74.2% (+11.6). Same model only, full SFT.

5. **Weak-to-Strong Generalization via Direct On-Policy Distillation (Direct-OPD)** ([arXiv:2607.05394](https://arxiv.org/abs/2607.05394), Jul 2026, **READ**) — **A, B, D, E**
   RL once on R1-Distill-1.5B (160h×32 A100), then post-RL/pre-RL log-ratio transfer (4h×8 A100) to Qwen3-1.7B/4B and R1-Distill-7B, beating 320h×32 A100 direct RL on 7B. AIME24: 48.3→58.3%, 72.5→77.6%, 56.7→63.1%. Needs live teacher checkpoints and shared Qwen tokenizer.

6. **Transfer-Stratified On-Policy Distillation (TS-OPD)** ([arXiv:2610.05974](https://arxiv.org/abs/2610.05974), Oct 2026, **READ**) — **A, D, E**
   Same targets: Qwen3-0.6B/1.7B/4B (1,728 B300 GPU-h total). Compares pre-GRPO vs. post-GRPO Qwen3-8B teacher vs. direct GRPO. Post-GRPO TS-OPD beats direct GRPO (+0.97 to +2.84 avg@K across 8 math sets); pre-GRPO teacher trails by 6–15 pts. Single family, live logits.

7. **Growing and Transferring Pathways for LLM RL (GrowRL)** ([arXiv:2610.16489](https://arxiv.org/abs/2610.16489), Oct 2026, **READ**) — **B, E**
   Transfers frozen-backbone RL pathways across same-architecture pairs (Qwen2.5-Math→Qwen2.5 1.5B/7B, FineMath-Llama→Llama-3.2-3B). Same hidden size/family only.

8. **Learning to Reason in 13 Parameters (TinyLoRA)** ([arXiv:2602.04118](https://arxiv.org/abs/2602.04118), Feb 2026, **READ**) — **C**
   Qwen2.5 (3B/7B) and Llama-3.2: GRPO vs. SFT across tiny adapters (13 params to r=128). Claims tiny adapters succeed only for RL (Qwen2.5-7B GSM8K 91% in 13 params) and fail for SFT (needing ≥1M params), though SFT used raw answers, not RL traces.

9. **s1** ([arXiv:2501.19393](https://arxiv.org/abs/2501.19393), Jan 2025, **READ**) & **LIMO** ([arXiv:2502.03387](https://arxiv.org/abs/2502.03387), Feb 2025, **READ**) — **C**
   Full SFT of Qwen2.5-32B-Instruct on 1,000 Gemini traces (s1: 26 min on 16×H100, AIME24 56.7%) or 817 R1/QwQ traces (LIMO: AIME24 63.3%, MATH500 95.6%). Frontier teachers, 1 family, no matched RL.

10. **On-Policy Distillation** ([Thinking Machines Lab](https://thinkingmachines.ai/blog/on-policy-distillation/), Oct 2025, **READ**, citing Qwen3 Table 21) — **A**
    Qwen3-8B: RL gets 67.6% AIME24 in 17,920 GPU-h vs. OPD 74.4% in 1,800 GPU-h (10× cheaper); notes r=32 LoRA trails full SFT by 13% vs. 6% under OPD. Same family, live teacher.

11. **Context:** **Rethinking "RL Generalizes, SFT Memorizes"** ([arXiv:2611.14912](https://arxiv.org/abs/2611.14912), Nov 2026, **READ**, A: rollout-matched SFT equals RL generalization on Qwen); **SimpleRL-Zoo** ([arXiv:2503.18892](https://arxiv.org/abs/2503.18892), Mar 2025, **ABSTRACT**); **SFT Memorizes, RL Generalizes** ([arXiv:2501.17161](https://arxiv.org/abs/2501.17161), Jan 2025, **ABSTRACT**); **Does RL Really Incentivize Reasoning Capacity?** ([arXiv:2504.13837](https://arxiv.org/abs/2504.13837), Apr 2025, **ABSTRACT**); **OpenThoughts** ([arXiv:2506.04178](https://arxiv.org/abs/2506.04178), Jun 2025, **ABSTRACT**, B: Qwen+Llama, 1.2M traces).

**Not found:** No paper tests a sub-MB static trace file from a peer-scale/weaker RLVR teacher installed in minutes via tiny LoRA across ≥3 unrelated families against per-family native RLVR with a pre-RL teacher control, nor an **E** method beyond plain SFT for static cross-family rapid installs.

---

## Plain-Words Verdict

1. **Already published?** **Mostly yes.** The core claim—~1,000 traces from an RL teacher cheaply fine-tuned into another family match or beat full native RL on that same target—is published by **DeepSeek-R1** (2025) and **Hu et al.** (2025, 920 traces, <3h vs. >48h). **Ward et al.** (2025) already showed rank-1 LoRA on 1,000 R1 traces recovers 73–90% of full SFT; **Kim et al.** (2025), **Chen et al.** (2026), and **Direct-OPD** (2026) already showed pre-RL vs. post-RL transfer and RL amortization. Plain LoRA SFT from a stronger teacher on 1–2 families will be rejected as known.

2. **What would still be new (one sentence)?** Running RLVR once on a peer-scale (or weaker) source model yields a sub-MB (~1k-trace), tokenizer-agnostic text file whose RL-specific gain—isolated against the same teacher's pre-RL traces—installs via a minute-scale, ultra-low-rank LoRA across multiple unrelated target families to match each target's own full RLVR run (and beat prompting) at 100×+ lower compute, without a larger frontier teacher or live teacher logits.

3. **Shortest honest reviewer checklist:**
   - **Families:** 4–5 distinct tokenizers (e.g., Qwen, Llama, Gemma, Mistral/Phi), **≥2 source families** (symmetric transfer), peer-size or weak→strong pairs.
   - **Seeds & metrics:** 3 training seeds per LoRA (≥2 for native RLVR), Avg@16/32 and Pass@k.
   - **Benchmarks:** 4–5 math sets (GSM8K, MATH-500, AMC/OlympiadBench, AIME) + 2 OOD/retention sets (GPQA-D, LiveCodeBench/MMLU-Pro).
   - **Controls:** (i) Same teacher **before RL** (verified correct traces, same N); (ii) target pre-RL self-distillation; (iii) matched-recipe native RLVR per target with GPU-hours & FLOPs; (iv) prompt-matched ICL; (v) LoRA rank (`r=1..full`) and data-size (`100..5k`) sweeps.

4. **ICML/NeurIPS odds (good results in 4–6 families):**
   - Plain LoRA SFT only (with peer-scale + pre-RL + OOD controls): **35–50% accept**, **1–3% oral** (<15% accept if teacher is much larger or pre-RL/OOD controls are missing).
   - Plus a non-trivial method beyond plain SFT (E) or sharp mechanistic proof of why RL-shifted text transfers in tiny LoRA while pre-RL text fails: **55–70% accept**, **5–10% oral**.
