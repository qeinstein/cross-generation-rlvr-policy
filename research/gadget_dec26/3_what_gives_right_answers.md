# Lane C: which part of the RL change gives the right answers (2026-12-26)

*Vote* = the most common final answer among 12 answers of the plain model to one problem. *One answer* = the average score of a single answer.

## 1. Verdict

**Do not build a file around a "part that matters".** About three quarters of what our best home adapter wins lies on problems where the plain model's own vote is already right, and a host can go after that part with no file.
What the vote cannot give is about 3 points at home with a 37% adapter. So I have no survivor that should beat self-training by 5 points; I propose one ceiling test that can close or reopen the whole goal.

## 2. The obstacle and the broken assumption

We assumed the RL change carries something the host lacks, and that closing more KL carries more of it. In the cached answers it mostly makes one answer land where the host's answers already agree.
A portable file at 16-20% closed works in the range that self-training also reaches. The rest appeared in size only when two 7B models ran beside the host.

## 3. What the cached answers say

Old 300-problem development set, not the closed 0-127 and not the reserved 1152 and up. Temperatures 0.3, 0.5, 0.7 pooled, 12 answers per problem, 95% intervals by drawing problems.
It was also used to choose among adapters, so their scores are a little rosy. One training seed.

| Qwen3-1.7B with | one answer | its vote | gain where the plain vote is right | gain where it is wrong | vote minus plain vote |
|---|---|---|---|---|---|
| nothing | 64.0 | **76.0** | | | |
| sharpened / shuffled | 65.8 / 65.8 | 76.3 / 77.3 | +2.1 / +1.6 | -0.3 / +0.3 | +0.3 / +1.3 (both include 0) |
| shift adapter, 250 answers | 73.7 | 80.7 | +8.2 [6.6, 9.9] | +1.4 [0.5, 2.5] | +4.7 [1.3, 8.0] |
| **shift adapter, 1,006 answers (about 37%)** | **75.5** | 81.0 | **+8.7 [7.1, 10.4]** | **+2.8 [1.6, 4.2]** | +5.0 [1.7, 8.3] |
| SFT on the teacher's answers | 72.9 | 82.7 | +6.4 [4.5, 8.4] | +2.5 [1.3, 3.9] | +6.7 [3.3, 10.3] |
| full shift, both 7B running (RAST) | 86.7 | 88.3 | +13.0 [11.0, 15.2] | **+9.6 [7.0, 12.5]** | +12.3 [8.3, 16.3] |

(For the two gain columns the vote uses 8 plain answers and the baseline the other 4, so no answer counts on both sides.)

- **One answer of the 37% adapter cannot be told apart from the plain vote:** -0.5 [-3.1, 2.3].
- **Four times the training answers bought little:** one answer 73.7 to 75.5.

**The candidates you listed**

| Candidate | Finding |
|---|---|
| Stopping, rambling | No. Cut-offs do not fall reliably at temperatures 0 to 0.7, and answers get longer (613 to 726 tokens at 0.7) |
| Always giving a box | At most 2.4 to 3.7 of the 10 to 14 points. Most of the gain is "boxed but wrong" becoming right (+8 to +13) |
| Outward style (18 features: opening word, layout, length, "Step", code, check words) | Plain answers reweighted to the adapter's style gain +1.8 [0.6, 3.1]; with ending features +3.7 [2.4, 5.1]; the real gain is +11.5 |
| Checking words, language | No link for check words within a problem (+0.1 [-1.5, 1.8]); Chinese is too rare to matter |
| Plain certainty | About +2 at useful temperatures. At temperature 1 it is most of the gain, so results at 1 mislead |
| First words, few decision places, certain word kinds | Not separable with our data, see below |

**Correction to the brief.** The "+15" (56.2 to 71.9) compares best settings with a single greedy answer to each of 128 problems. At equal temperatures 0.3 to 0.7 the same adapter gains 9.3 to 12.4 there.

**A causal estimate without a GPU.** The cached plain answers were sampled at temperature 1, and we know the shift at each place. So the slope of accuracy when a small amount of any *part* of the shift is added is
E[(right - b) · sum over places of (part(y) - mean of part)]. This is a true intervention effect, but only for small amounts and only at temperature 1. 880 answers, problems 128-1023:

| Part | Slope, points per full unit |
|---|---|
| whole Qwen shift | +58.6 [24, 94] |
| its sharpening part / everything else | +26.8 [12, 42] / +31.8 [0.5, 62] |
| Llama shift without its sharpening | +5.5 [-33, 43] |
| first 50 places / the rest (without sharpening) | +7.6 [-9, 23] / +24.3 [-3, 51] |
| pushes on digits (without sharpening) | +9.2 [2.7, 15.4], from 4% of the shift's size |

- The control with shuffled places also scores high (+54), because at temperature 1 it still sharpens. Only the "without sharpening" rows speak about content, and they are wide.
- The digit row is a lead, not a finding: it is one of more than 30 looks.

**Against the papers.** 2610.24663 recovers 90.5% of the AIME gain by taking the RL model's word at about 4% of places; 2605.06241 finds the same with 1-4%. Both need the RL model to say *which* word.
Fixed rules did worse than the base model (2610.24663). 2610.20898 says training on votes "mainly sharpens single-sample answers", which matches our table.

**Your three questions.** Is the part small? Few places, but the right word depends on the problem. Is it the same in every family? Not tested: we have answers to vote on for Qwen3-1.7B only. My guess is that the *principle* (move to your own majority) is shared and the *content* is each host's own.
Can it be put in a file? The principle needs no file; most of the rest showed up only with the teacher reading the problem.

## 4. Ideas and what killed them

1. **Ship only the parts of the shift that raise accuracy.** Dead for lack of evidence: no part stands out, and choosing parts even *with labels* on half the problems lost against keeping the whole shift on the other half (slope 42.8 against 56.6).
2. **The lock cuts its own key.** The file holds 24 separate parts of the change; the host keeps those that raise its *own agreement*, by the slope formula above. New as far as I found.
   **Killed on the laptop:** slope 35.6 with the parts chosen by agreement, 32.8 with as many random parts, 56.6 with all. Agreement itself is a good signal (94% right when two plain answers agree, 15% when not), but it is too noisy per part.
3. **No shift at all: a style card.** The file holds 18 numbers describing how the RL model writes, and the host strengthens its own answers that look like that. Killed by the reweighting test: +2 to +4 at most, and only if style is a cause.
4. **Ship only what the vote misses.** Killed by arithmetic: about +2.8 at home even with an adapter trained on the real shift.

## 5. The least bad candidate (not recommended yet)

- **File:** the present word-name rule, about 2 to 4 MB.
- **Install:** (a) the host writes 512 answers and trains a rank-1 adapter on the rule's pushes, as now; (b) with that adapter on, it writes 8 answers to each of 100 problems of its own;
  (c) where at least 4 of 8 agree, it trains the *same* adapter on the agreeing answers, plus a KL term that holds it still elsewhere. Result: one rank-1 adapter, the host runs alone.
- **For it:** real-shift adapters raise the vote itself by 4 to 5 points, so step (c) would learn from better votes.
- **Against it:** with today's 16% adapter I expect 0 to 2 points over self-training alone (a guess). It takes more than 10 minutes on an L4, and it is a warm start for known vote training, not a new mechanism.

## 6. Laptop tests

Scripts, logs and JSON in `~/.cache/rlvr_tmp/dec26_C/`: `outcomes`, `vote2`, `style`, `attrib`, `attrib2`, `pick`. No model was run; everything uses cached answers.
**What they cannot show:** that the adapter works *by* moving to the majority. The table is bookkeeping of outcomes. It shows where the gain lies, not the inner cause, and it does not show that self-training would really collect it.

## 7. Nearest papers

| Paper | What it does | What it does not do |
|---|---|---|
| CANON 2607.13643 | Distils a model's own consensus without labels. Qwen3-4B-Instruct on AMC 66.0 to 76.5 (trained on those questions), 1.2 GPU-hours. SmolLM3-3B is among its models | Nothing carried between models |
| CoVerRL 2603.17775 | Qwen3-1.7B-Base on MATH-500, no labels: 53.5; vote training (TTRL) 65.1; its own method 69.0 | No file. The page gives no compute |
| Wrong Votes, Right Gradients 2610.20898 | Vote training sharpens single answers; true labels still end ahead on the vote | No transfer |
| What RL Brings 2610.24663; Sparse Policy Selection 2605.06241 | RL's gain sits at few places | The RL model runs beside the base, or labels are used |
| Label-Free Steering 2609.18587 | Trains 100,352 numbers; Qwen2.5-7B 46.3 to 70.9 on 4,500 separate MATH problems | One model at a time, about 4.5 GPU-hours |

So the free rival is strong: about 10 points or more in single models with no file, though none shows it within 10 minutes.
I found no paper on idea 2 and none that splits an RL gain by whether the base vote was right, but five searches are weak evidence.

## 8. Kill test: the ceiling of any file (one L4, about 2 h 10 min, my estimate from our L4 logs)

Question: in an unseen capable family, does even the **real** shift, trained into the host, beat the host's own vote training? If not, a small file that only approximates this shift has almost no chance. (Not a strict ceiling: a bigger adapter or more answers could do somewhat better.)

- **Host:** SmolLM3-3B-Base. **Problems:** 1,024 reserved ones (for example numbers 2176-3199; needs your yes). One greedy answer each, no setting chosen afterwards.
- **A** plain. **B** 10 minutes of vote training (8 answers per problem, train on agreeing answers, rank-1). **C** rank-1 adapter on the real 7B shift over 512 of its own answers; the two 7B models score one after the other. **D** C, then B.
- **Time:** setup 15 min, B 10, C about 35, D 10, writing about 45 (guessing 1,100 tokens/s; the 1.7B made about 1,800), spare 15.
- **Go on only if** C minus B or D minus B is at least **+5** with the 95% interval above zero (expected width about ±3). Otherwise stop every file made from this shift.
- **If B gains under 2 points,** the free rival is weak at 10 minutes and my main argument fails; then C minus A decides, with the same bar.
- **If time is left:** the same four arms at home with the existing adapter. If B after C adds little and C after B adds little, they do the same job; that is the causal test this report lacks.
- **Which places matter** also needs a GPU: home adapters trained on the shift with parts removed (first 50 places, digits, the least certain places), graded on right answers. Lower priority: it does not decide whether a file can win.

## 9. Odds

- A portable file gives at least +5 over the best free rival in an unseen capable family: **2%**.
- The ceiling test passes: **12%**.
- Most likely failure: the file and self-training win the same problems, so the file adds 0 to 2 points.

**Smallest rule change that makes the goal reachable:** judge the file by *cost*, not by points over self-training. "The same gain as an hour of label-free training, installed in two minutes" is testable, and useful if true.
It still needs a better carrier than today's +3.

## 10. Sources

- READ in part, through a page reader, some numbers from its summary: 2607.13643, 2610.24663, 2605.06241, 2603.17775, 2610.20898, 2609.18587.
- From our own earlier notes, not reopened: TFRT.
- Own data: `results/step1_teacher_eval/`, `results/names/home/first_run/log`, the shared teacher folders.
