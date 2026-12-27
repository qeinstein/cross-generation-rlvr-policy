# Check of report 3, "milestones" (2026-12-27)

**The idea:** the file holds problems, answers and, per problem, a few intermediate numbers that right solutions pass through. The new model tries, the milestones show where it went wrong, it repairs its own answer, and that is compiled into an adapter.
It is the workout idea (`PREREGISTERED_WORKOUT.md`) plus hints. It fits the owner's newest words: what is stored changes, and each model builds its own adapter.

**Verdict: the best form of a hint we have been offered, but the laptop test does not support its three main claims.** Script: `results/gadget_design/milestones/recount.py`, 300 development problems, 16 answers each.

| Claim in the report | What I find |
|---|---|
| "failed rollouts missed them 19/20 (95%)" | The code counts a problem as soon as ANY of its failed answers misses. Per failed answer it is 67.5% (277 answers) |
| Milestones find where a failed answer went off track | Only 18.6% of all failed answers touch a milestone. In the other 81% there is no place to cut and the repair starts from nothing |
| They help where the model is stuck | 35 problems are never solved by the 1.7B in 16 tries. The 7B solves 21 of them, but only **5** have a milestone. The milestones sit where the model already succeeds |
| It works for models stronger than the source (98% precision) | The 7B is right 95.6% of the time on those answers anyway. Of its 18 never-solved problems **0** have a milestone |
| AUC 0.74 | Holds, but on training problems the answer key already tells right from wrong |
| 11 minutes for a 1.7B, 20 to 65 times less than normal RL, "matches normal RL" | Nothing measured. From our own speeds today (2,100 words a second, 473 s of training for 1,142 answers) I expect 35 to 45 minutes |

Its own 35% is therefore too high as it stands. What would change that: milestones for most of the 21 problems (equations, not only numbers), and proof that one bare milestone makes a stuck model succeed.
That second point is the cheapest thing to test on the L4: the 145 fit problems the host got 0 of 8 on, eight new tries each with no hint, with the milestones, and with the final answer shown.

Its papers were read as abstracts only. The nearest ones (hint and prefix methods for RL) still have to be read before anybody says new.
