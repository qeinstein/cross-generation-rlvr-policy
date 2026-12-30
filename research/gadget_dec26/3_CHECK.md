# Check of lane C's report (main thread, 2026-12-26)

**Main table recounted with my own code** (own way of reading and grouping the final answers; `results/gadget_design/what_gives_right_answers/check_vote_own.*`): it holds.

| Qwen3-1.7B, 300 development problems | one answer | vote of 12 | gain where the plain vote is right | where it is wrong |
|---|---|---|---|---|
| plain | 64.0 | 77.0 (report: 76.0) | | |
| shift adapter, 37% closed | 75.5 | 81.3 | +8.3 [6.7, 10.0] | +3.2 [1.9, 4.6] |
| SFT on the teacher's answers | 72.9 | 82.4 | +5.8 | +3.1 |
| full shift, two 7B models running | 86.7 | 88.3 | +11.9 | +10.7 [8.0, 13.7] |

- One answer of our best adapter against the plain model's own vote: -1.5 [-3.8, 1.0]. So **the best adapter we ever made at home wins no more than the plain model already knows when it is asked 12 times.**
- The full shift does better than the vote by 9.7 [6.2, 13.3]. So RL holds more than self-agreement, but our small adapters have carried little of that part.
- What it does not show: that ten minutes of self-training on votes really turns the vote into single answers on new problems. Nobody has measured that here. It is the most important missing number.
- Not rechecked: the style reweighting, the slope estimates (their intervals are wide), the literature numbers.

**Judgement.** The finding is right and it matters more than any idea so far: every file must be compared with a host that trains on its own votes. Its proposed ceiling test (real shift against vote training in a new family) is the right next test for every idea built on the shift.
