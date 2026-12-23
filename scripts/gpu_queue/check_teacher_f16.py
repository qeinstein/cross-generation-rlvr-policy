"""Is a float16 teacher as good as a float32 one? Compares the shift at the student's top tokens on the same answers.

  python scripts/gpu_queue/check_teacher_f16.py CACHE_tf32.pt CACHE_tf16.pt      exits with 1 if they differ too much
"""
import sys

import torch

a, b = (torch.load(p, weights_only=False) for p in sys.argv[1:3])
assert all(torch.equal(x["ids"], y["ids"]) and torch.equal(x["top_idx"], y["top_idx"]) for x, y in zip(a, b)) and len(a) == len(b)
lp, da, db = (torch.cat([f(q) for q in s]).float() for s, f in (
    (a, lambda q: q["lp_m2"]), (a, lambda q: q["lp_m1_rl"] - q["lp_m1_base"]), (b, lambda q: q["lp_m1_rl"] - q["lp_m1_base"])))
ta, tb = (torch.log_softmax(lp + d.clamp(-3, 3), -1) for d in (da, db))
between = float((ta.exp() * (ta - tb)).sum(-1).mean())
size = float((ta.exp() * (ta - torch.log_softmax(lp, -1))).sum(-1).mean())
print(f"KL between the two targets {between:.6f}, the shift itself {size:.4f} ({100 * between / size:.2f}%); "
      f"mean |difference of the shift| at the first choice {float((da - db)[:, 0].abs().mean()):.4f}")
sys.exit(between > 0.02 * size)
