# Plan: How much of RL is small and portable?

> **Ended on 2026-12-31. Kept as a record, not a to-do list.** Why: [`WHY_WE_STOPPED.md`](WHY_WE_STOPPED.md).

> This was the last plan. Updated 2026-12-22. It replaces the 28-step plan, which is kept as a record in [`archive/plan_v1_history.md`](archive/plan_v1_history.md).
>
> **Where we are:** steps 6 to 11 of 30, where the research stopped. Section 3 was the to-do list.
>
> **Do not run `scripts/pod_bootstrap.sh` or `scripts/gpu_pipeline.py`.** They launch the old plan's GPU jobs.


---

## 1. The one story

**Question:** when RL improves a model, how much of that improvement is a small change that can be moved to a different model?

**Claim we are testing, not assuming:**

> Most of what RL teaches a model is a small, portable change. You can extract it once and move it to new models in minutes.

**Rule for scope:** every experiment answers one of the five questions below, or it is cut.

| # | Question | Main evidence | If the answer is no |
|---|---|---|---|
| Q1 | Is the gain real? | Compiled adapter vs best base temperature and offline DPO | The method is not the contribution; stop and rethink |
| Q2 | How much of it moves? | Compiled adapter vs decode-time RAST and a properly trained RL run | "Most" becomes "some"; weaker paper |
| Q3 | How small is it? | Adapter rank sweep | Report the size it really needs |
| Q4 | Does it move widely? | New model families, tokenizers and code | Limit the claim to related models |
| Q5 | What is it? | Sharpening and shuffled-shift controls, token analysis | Useful paper, less insight |

Q2 gives the headline number. Q5 gives the new understanding. An oral needs both, and even then it is not guaranteed.

**Terms**
- **Teacher:** an RL-trained model and the base it was trained from.
- **Student:** the newer base model that receives the change.
- **Shift:** teacher log-probs minus teacher-base log-probs, `Δ_RL`.
- **Compile:** train a small adapter offline so the student reproduces the shift. The default is now **all tokens, raw shift, rank 1 per layer**.
- **RAST** ([arXiv 2506.15710](https://arxiv.org/abs/2506.15710)): adds the same kind of shift at every decoding step, with no training. It needs the teacher and its base loaded at inference time. It is the closest prior work we have found.

---

## 2. What we have now

All scores below used the old evaluation settings (plain prompt, 768-token limit on MATH-500, temperature 0.7). **Treat them as provisional until re-run.**

| Evidence | Result | Status |
|---|---|---|
| Qwen2.5-14B → Qwen3-14B, MATH-500, 3 seeds | 56.6 → 61.7 forks / 62.2 all tokens | Best result; re-run needed |
| Forgetting at 14B (MMLU-500, ARC-C) | No measurable loss | Re-check if the adapter is rebuilt |
| Code at 1.7B, 3 seeds, forks | HumanEval+ 15.3 → 17.2, MBPP+ 51.6 → 53.4, LiveCodeBench flat | Small gains |
| Qwen2.5-14B → Qwen3.5-9B, 1 seed | MATH-500 47.8 → 52.2 | Pilot only |
| Qwen2.5-14B → Llama-3.1-8B, 1 seed | Base scored 2.2% | Inconclusive; the prompt was failing |
| Rank-1 offline DPO at 1.7B | MATH-500 53.2 vs 52.4 for forks | **Threat:** a simple baseline ties us |

**Are we starting over?** The measurements, yes. The work, no: the compiler, the harness, the teachers and the lessons all carry over. Old scores are pilot evidence and do not go in the paper's main tables.

### Teacher check, 7B (done 2026-12-22)

SimpleRL-7B on MATH-500, 500 problems x 4 samples. Each row adds one change to the row above.

| Setup | Accuracy | Gain |
|---|---|---|
| Old setup: plain prompt, 768 tokens, T=0.7 | 57.6 (old harness run: 57.2) | |
| Limit raised to 4,096 tokens | 63.5 | +5.9 |
| SimpleRL's chat prompt and T=1.0 | 72.7 | +9.2 |
| Same answers, grader v2 | **76.4** | +3.7 |
| Same answers, SimpleRL's own grader, for reference | 75.6 (95% CI 72.4 to 78.9) | |
| Published | 78.2 | |

- **About the graders:** SimpleRL's grader is loose in places. It accepts `99990` for `99997` and `[2,\infty)` for `(2,\infty)`, so we do not adopt it.
- **Cause:** our setup, not the teacher. The prompt matters most, then the token limit, then the grader.
- **Prompt and limit interact.** With the chat prompt, a 768-token limit cuts off 26% of answers.
- **Temperature** made no clear difference with the chat prompt on held-out problems (83.5 at 0.7, 83.2 at 1.0).
- **20 random failures read by hand (old grader):** 16 real mistakes, 4 grader errors (missing degree sign or unit), none cut off.
- **Consequence:** adapters were compiled from a teacher that was given the wrong prompt. "Student beats teacher" is unsupported until everything is re-run.

### Teacher check, 14B, and Qwen3-14B-Base (done 2026-12-22)

SimpleRL-14B on MATH-500 with the fixed setup: **80.0** with grader v2, 76.1 with the old grader (95% CI 72.7 to 79.5). Published: 78.2 (RAST) and 80.2 (SimpleRL-Zoo). None of the answers were cut off. With the old prompt and temperature at the same 4,096-token limit it scores 67.0 (grader v2).

Qwen3-14B-Base: **66.5** with the fixed setup (chat prompt, T=1.0), 62.1 with the old prompt and temperature at 4,096 tokens, both grader v2. **20 failures read by hand:** 16 real mistakes, 3 answers that loop until the limit, 1 old-grader error that v2 fixes, none that v2 gets wrong.

**20 random failures read by hand (old grader):** 15 real mistakes, 3 grader errors that v2 fixes, and 2 that v2 still gets wrong ("12th grade" for `12`, and `3 \pm 2\sqrt{2}` written as two values). So v2 still under-counts a little. We keep it unchanged because the locked Gate 1 rule names it and it treats every arm the same.

Files: `results/step1_teacher_eval/`, also on Hugging Face under `pod_results/step1_teacher_eval/`.

---

## 3. The plan, in order

Do the steps from top to bottom. Do not start a step until the one before it is ticked. A **gate** is a stop sign: if it fails, we stop and rethink instead of moving on. Every step marked **GPU** needs approval before it spends money.

**You are here: steps 6 and 10. The research is on hold since 2026-12-22** until more compute is available, probably January or February 2027; nothing is running. Start with the two tests in [`HANDOFF.md`](HANDOFF.md). All nine final 1.7B adapters exist (step 9, 1.7B half). Colab ended the L4 session while the laptop slept, and the temperature run (step 10) was lost, so step 10 comes next. The job lists are in [`scripts/gpu_queue/`](scripts/gpu_queue/README.md).

### Compute still needed

Estimates in hours on one 80 GB A100, made 2026-12-22 with `scripts/gpu_queue/budget.py`. Speeds are partly measured and partly assumed, so read them as ranges.

| Part | Steps | Low | High |
|---|---|---|---|
| 1.7B main comparison with RAST | 6, 9 to 11 | 3 | 6 |
| 14B main comparison without RAST | 9, 10, 12 | 14 | 26 |
| 14B RAST (does not fit one 80 GB card) | 12 | 4 | 16 |
| 1.7B rank sweep, controls, other tests | 19, 21, 22, 24 | 4 | 8 |
| 14B rank sweep | 19 | 8 | 15 |
| Llama and Qwen3.5 pairs, with DPO baselines (DPO jobs not written yet) | 13 to 15, 17, 17b | 12 | 23 |
| OLMo to Qwen3-8B | 16 | 4 | 7 |
| OLMo base and teacher check | 13 | 37 | 160 |
| Code pair | 18 | 6 | 11 |
| Published RL references (1.5B, 7B) | 20b | 8 | 14 |
| Own RL on Qwen3-1.7B, one seed (not written yet) | 20 | 14 | 69 |
| **Total** | | **about 115** | **about 355** |

Three RL seeds instead of one add 27 to 137 hours. Crashes and repeats are not included; allow about 25% more.

### Stage 0: Trustworthy measurement

- [x] **1. Check the 7B teacher.** Done 2026-12-22: 57.6 → 76.4 with the right setup and grader v2. Published: 78.2.
- [x] **2. Check the 14B teacher and Qwen3-14B-Base.** Done 2026-12-22: teacher 80.0, base 66.5. 20 failed outputs read for each.
- [x] **3. Build grader v2.** `src/eval_harness/math_grader_v2.py`. Accepts degree signs, units, `x=5`, matrices and re-ordered solution lists; stays strict on intervals and real mistakes. Old scores keep the old grader.
- [x] **4. Build decode-time RAST.** `src/eval_harness/rast.py`, run with `scripts/run_rast.py`. Tested on tiny models only; not yet run on real ones.
- [x] **5. Check the other base models.** Done 2026-12-22 for the two we need first (MATH-500, grader v2, 4,096 tokens): Qwen3-1.7B-Base scores **48.9** with the plain prompt at T=0.7 and 42.0 with the chat prompt at T=1.0; Qwen2.5-7B scores **53.0** and 49.0. Both bases do better with the plain prompt and lower temperature, so comparing an adapter only with the chat-prompt base would flatter it. Qwen2.5-14B is optional and comes last.
- [ ] **6. Prompt check for the students.** GPU. Score each student base with the plain and the chat prompt on held-out problems. If plain wins, we always also report the base at its best prompt. Otherwise part of our gain could just be the adapter teaching the chat format.

**Gate 0:** both teachers score close to their published MATH-500 results, or we can explain the gap. **Passed 2026-12-22:** 7B 76.4 (published 78.2), 14B 80.0 (published 78.2 and 80.2).

**The fixed setup, used for every model from here on ("protocol v2"):** SimpleRL's `qwen-boxed` chat prompt written out literally, 4,096-token limit, top-p 0.95, stop on `<|im_end|>` or `<|endoftext|>`, grader v2, every raw answer saved. Models that do not use Qwen's chat tokens (Llama, OLMo) get their own prompt, chosen on held-out problems.

### Stage 1: The deciding experiment (Q1, first half of Q2)

**Pairs:** Qwen2.5-7B → Qwen3-1.7B and Qwen2.5-14B → Qwen3-14B. Three seeds.

- [x] **7. Update the compiler to the fixed setup.** Done 2026-12-22 (`scripts/compile_v2.py`). All tokens, raw shift, rank 1. Check two settings once on held-out problems: the 640-token cap on calibration answers, and clipping the shift at 3.0 over the top 32 tokens. Result for the 1.7B pair (300 held-out problems, seed 42, mean of T=0.7 and T=1.0): port 74.0 (2,048 tokens, clip 3.0; the other three settings 73.1 to 73.8), SFT 73.3 (lr 1e-3; 72.2 at 3e-4), DPO 72.6 (lr 3e-4; 72.4 at 1e-4, 67.8 at 1e-3). **Warning sign:** the three methods are not separable here: port minus DPO +1.4 [-0.4, +3.2], port minus SFT +0.6 [-1.2, +2.5]. If that holds on MATH-500, Gate 1 fails on "port beats DPO" and the method is not the contribution. The base has no held-out score yet (job 20), so these are not gains.
- [x] **8. Lock the Gate 1 rule** in [`PREREGISTERED_V2.json`](PREREGISTERED_V2.json). Done 2026-12-22, commit `8d245f4`, before any test-set result below existed.
- [ ] **9. Rebuild the adapters.** GPU. Compiled adapter, offline SFT and offline DPO, all rank 1, on the same 256 prompts.
- [ ] **10. Pick temperatures on held-out problems.** GPU. Same grid (0 to 1.0) for every arm. Never use a test set, and exclude problems used to build adapters.
- [ ] **11. Run the 1.7B pair on the test sets.** GPU (A100). All arms in the table below. Cheapest, so it goes first.
- [ ] **12. Run the 14B pair on the test sets.** GPU. RAST here needs about 89 GB for the three models' weights alone, so it does not fit one Colab A100. It needs a multi-GPU machine; get a price and approval first.

| Arm | Why it is here |
|---|---|
| Student base, best temperature and best prompt | Is the gain just more confident sampling, or the chat format? |
| Teacher and teacher base | How much RL gained in the original model |
| Decode-time RAST | The gain available without compiling |
| **Compiled adapter** | Our method |
| Rank-1 offline SFT and DPO | Simple alternatives with the same data and size |

**Main score:** mean accuracy on MATH-500, 8 samples per problem, 3 seeds. The old 14B gain had a CI of about ±1.4 points, so differences under about 1.5 points cannot be resolved. If DPO is that close, call it a tie. **Always also report:** AIME 24–26, OlympiadBench, GSM8K, AMC23.

**Retention** = (compiled − base) / (RAST − base). RAST uses strength 1.0 and no clipping, as published.

**Held-out caveat:** SimpleRL trained on MATH-type problems, so its held-out scores may be inflated. Use held-out problems to choose settings, never as evidence.

**Gate 1:** continue only if all four hold on both pairs.
1. RAST beats the base, paired 95% CI above zero. Otherwise retention means nothing.
2. Retention is at least 80%, and the lower end of its 95% CI is above 50%. Below that we could not honestly say "most". The 80% is a judgement call, which is why it is fixed in advance.
3. The compiled adapter beats the best base, paired 95% CI above zero.
4. The compiled adapter beats offline DPO, paired 95% CI above zero.

| If this happens | We do this |
|---|---|
| All pass | Go to step 13 |
| Low temperature closes the gap | Drop the porting story; consider "much of the RL gain is sharpening" |
| DPO ties | The method is not the contribution; consider a paper on portability itself |
| Compiled keeps under 80% | Check rank and prompt count once, on held-out problems, then decide |
| The two pairs disagree | Report both and find out why before scaling |

### Stage 2: The oral-level evidence

**Across model families (Q4).** This goes first because it is what sets us apart: RAST as published adds token scores directly, so it needs teacher and student to share a vocabulary. Compiling does not. RAST therefore cannot be the reference here; compare against the best base, offline DPO, and how much RL gained in the teacher.

- [ ] **13. Find a working prompt for Llama-3.1-8B and OLMo-3-7B**, and a token limit for OLMo, on held-out problems. GPU. Our old Llama pilot failed because the base scored 2.2%, and 41–45% of OLMo teacher answers were still cut off at 4,096 tokens. The OLMo half runs last: OLMo-3 needs so much memory per answer that this check alone is estimated at 37 to 160 A100 hours. Nothing else waits for it. It is saved in rounds, so it can be spread over several sessions.
- [ ] **14. Cross-family pilot, one seed each.** GPU. All three pairs below. Drop or fix a pair here, before paying for three seeds.
- [ ] **15. Qwen2.5-14B → Llama-3.1-8B, three seeds.** GPU. **New model family** and new tokenizer.
- [ ] **16. OLMo-3-7B RL-Zero-Math → Qwen3-8B, three seeds.** GPU. **The teacher is a different family**, with a different RL recipe. Code ready 2026-12-22, queued. This teacher was trained with its own prompt, which asks for `Answer: ...` and not for a box, so every model in this pair reads that prompt.
- [ ] **17. Qwen2.5-14B → Qwen3.5-9B, three seeds.** GPU. New tokenizer and a new architecture.
- [ ] **17b. Qwen2.5-7B → Llama-3.1-8B, three seeds.** GPU, queued. Added 2026-12-22. Same idea as step 15 with the smaller teacher, because SimpleRL-Zoo also published an RL version of Llama-3.1-8B itself, so we can say what share of real RL the adapter reaches. The reverse, Llama's RL shift → Qwen3-1.7B, runs with it.
- [ ] **18. One code pair, three seeds.** GPU. Tests the idea beyond maths. Code ready 2026-12-22, queued: AceCoder's RL version of Qwen2.5-Coder-7B-Instruct → Qwen3-1.7B, with SFT, DPO and RAST, on HumanEval+, MBPP+ and LiveCodeBench. **The old code numbers should not be used:** under the old plain prompt Qwen3-1.7B-Base mostly wrote placeholders (`# your code here`, `pass`), which is why it scored only 15 on HumanEval+. The new runs use the standard completion prompt and the chat prompt, chosen on held-out MBPP problems.

**How small is it? (Q3)**

- [ ] **19. Rank sweep: 1, 2, 4, 8, 16** on 1.7B and 14B. GPU. Plot retention against adapter size.

**A real RL reference (second half of Q2)**

- [ ] **20. Train proper RL on Qwen3-1.7B-Base.** GPU, the most expensive step, so get a cost estimate first. Follow the published SimpleRL recipe until held-out accuracy stops improving. The old "100% GRPO" run (80 steps of 4 prompts) does not count. Report what share of its gain the adapter reaches and what each costs, and say clearly that compiling needs an existing teacher.

- [ ] **20b. Use published RL runs as the reference.** GPU, queued. Added 2026-12-22; costs no training. SimpleRL-Zoo released RL versions of several bases, trained the same way as our teachers. Compile the 7B shift into Qwen2.5-1.5B and compare with the published Qwen2.5-1.5B-SimpleRL (their MATH-500: 29.6 → 59.0). If this works well, step 20 may not be needed. Later: the same shift back into Qwen2.5-7B itself, which shows how much a small adapter can hold when nothing is lost in the move. 2026-12-22: the 1.5B part of this step is being tried on Kaggle's free T4s (`scripts/kaggle_t4_eval.py`). T4s need float16, so its results stay in `results/step1_teacher_eval_t4/` and all arms of this comparison must come from there. Rule for using them, fixed before any float16 score was seen (`scripts/float16_check.py`): for Qwen3-1.7B on MATH-500 (2 settings) and Qwen2.5-1.5B on the held-out problems (4 settings), the float16 minus bf16 accuracy difference must have a 90% interval within ±3 points, the share of cut-off answers must not differ, and there must be no NaN output. Otherwise the 1.5B part runs on Colab. Status 2026-12-22 15:00: Qwen2.5-1.5B ran almost every answer to the token limit on the T4. Not a float16 fault: on 40 held-out problems float32 does the same (chat prompt at T=0.7: 66 of 80 answers cut off in float16, 69 in float32; simple prompt: 11 and 9). The model writes nonsense after the chat prompt. So, before any 1.5B adapter exists, this pair now gives the student SimpleRL's simple prompt, which its published RL version was trained with; the 7B teachers keep the chat prompt, as in the Llama pair. Base and RL still choose from both prompts, the adapters from the five temperatures of the simple prompt. This pair is not part of the locked Gate 1 rule. No T4 accuracy has been read or used. The T4 run was stopped on 2026-12-22 before it finished and its answers were not kept, so the float16 check is still to do.

**What is the thing that moves? (Q5)**

- [ ] **21. Sharpening control.** GPU. Compile an adapter that only makes the student more confident, matched in entropy. If it does as well, the shift carries little beyond confidence.
- [ ] **22. Shuffled control.** GPU. Compile with shifts shuffled between tokens of similar entropy. This should fail if the content of the shift matters.
- [ ] **23. Analysis.** Which tokens and behaviours change, whether they match across students and families, and pass@k next to mean accuracy.
- [ ] **24. Forgetting tests on the final adapters** (MMLU-500, ARC-Challenge). GPU.

**Gate 2:** the headline says "most" only if step 20 supports it, and "across model families" only if steps 15 and 16 do. Otherwise narrow the claim.

### Stage 3: Paper and release

- [ ] **25. Permutation test for the old absorption claim**, for the appendix. GPU (short): the per-token log-probs were not saved.
- [ ] **26. Update the related work.** RAST, proxy-tuning and ThinkLogit are in `LITERATURE_REVIEW.md` (done 2026-12-22). Still to do: the bibliography, and say exactly what is new.
- [ ] **27. Rewrite the paper** around Q1 to Q5, one main figure or table each.
- [ ] **28. Verify every number** with an updated `scripts/verify_paper_numbers.py`.
- [ ] **29. Release** a one-command tool with ready-made adapters.
- [ ] **30. Submit.** Check the official ICML 2027 deadline now. If Gate 1 is not clear by mid-January, aim for NeurIPS instead of rushing.

---

## 4. What changed from the old plan

Step numbers in the "Old item" column are from the archived plan.

| Old item | Decision | Reason |
|---|---|---|
| Absorption as the main explanation | Appendix, as a negative result | Overlap looked no better than chance in a simulation |
| Forks as the method | Appendix ablation | All-token shifting matched or beat them |
| Pre-registered predictions and the γ boundary | Appendix, scored honestly | Locked commitments must be reported, but they are not the story |
| Theorem 1 and Propositions 2–3 (step 23) | Cut from the main paper | They do not answer Q1 to Q5 |
| Remaining RELEX, OPD and small-budget GRPO runs (step 15) | Cut | Replaced by one properly trained RL reference |
| OLMo Stage 1 → Stage 2 (step 16) | Cut | The teacher scores only about 6% on MATH-500 |
| Combining math and code adapters (step 17) | Cut for this paper | A separate story |
| Cross-family tests (steps 18–19) | Keep, now steps 13–17 | Needed for Q4, and RAST as published cannot do them |
| Rank sweep (step 20) | Keep | Answers Q3 |
| Forgetting tests (step 21) | Keep, on final adapters | Supports practical use |
| Adding RAST, base temperature sweep, 14B DPO, real RL run | **New** | The comparisons reviewers will ask for first |

The chance-level absorption result came from a simulation, so it needs a permutation test on real tokens before we publish it, even in an appendix. That is step 25.

---

## 5. Rules

1. Never edit `PREREGISTERED_PREDICTIONS.json`. New commitments go in `PREREGISTERED_V2.json`.
2. Never overwrite old results; write new files.
3. Never choose prompts, temperatures, ranks or anything else on a test set.
4. Never compare numbers from the old and new evaluation protocols.
5. Use paired 95% confidence intervals on per-problem results for every headline comparison.
6. Report negative results plainly, including ones that hurt the story.
7. Ask before spending GPU money.
8. After every GPU job, push results and raw generations to the private Hugging Face repo `Fluxx08/cross-generation-rlvr-artifacts`, check the file sizes, then stop the machine.
9. Always run the full protocol. Never drop ranks, seeds, arms, baselines, samples or checks to save compute. Speed-ups must leave the results equivalent.
