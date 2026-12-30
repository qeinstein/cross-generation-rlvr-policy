"""Is a float16 teacher as good as a float32 one? Compares the shift at the student's top tokens on the same answers.

  python scripts/gpu_queue/check_teacher_f16.py CACHE_tf32.pt CACHE_tf16.pt      exits with 1 if they differ too much

The student's own list can differ in its last places between two runs (another batch size), so tokens are matched by id.
"""
import sys

import torch

a, b = (torch.load(p, weights_only=False) for p in sys.argv[1:3])
assert len(a) == len(b) and all(torch.equal(x["ids"], y["ids"]) for x, y in zip(a, b))
between = size = first = found = n = 0.0
for x, y in zip(a, b):
    same = x["top_idx"][:, :, None] == y["top_idx"][:, None, :]
    both, at = same.any(-1), same.int().argmax(-1)
    lp = x["lp_m2"].float()
    da = (x["lp_m1_rl"] - x["lp_m1_base"]).float()
    db = torch.where(both, (y["lp_m1_rl"] - y["lp_m1_base"]).float().gather(1, at), da)
    ta, tb = (torch.log_softmax(lp + d.clamp(-3, 3), -1) for d in (da, db))
    between += float((ta.exp() * (ta - tb)).sum())
    size += float((ta.exp() * (ta - torch.log_softmax(lp, -1))).sum())
    first, found, n = first + float((da - db)[:, 0].abs().sum()), found + float(both.float().mean(-1).sum()), n + len(lp)
print(f"KL between the two targets {between / n:.6f}, the shift itself {size / n:.4f} ({100 * between / size:.2f}%); "
      f"mean |difference of the shift| at the first choice {first / n:.4f}; tokens in both lists {100 * found / n:.2f}%")
sys.exit(between > 0.02 * size or found < 0.98 * n)
