"""Why the shared file misses on the unseen host. Choice problems only: the test problems are spent."""
import json, sys, torch
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import gadget as g
from pathlib import Path
h = g.open_hosts(["ibm-granite/granite-3.3-2b-base=d_granite"])[0]; h.nudge = None; out = {}
def go(tag, m, A, B):
    h.nudge = (m, A, B); r = h.score("choice", 6000); h.nudge = None
    out[tag] = round(g.closed(r), 2); print(tag, out[tag], g.interval(r), flush=True); Path("out/diag.json").write_text(json.dumps(out, indent=1))
def get(name):
    st = torch.load(f"out/runs/{name}.pt", weights_only=False, map_location="cpu"); h.scan(st["texts"])
    with torch.no_grad(): return g.build(h, st["a"], st["b"])
with torch.no_grad():
    for n in ("joint_lr0.001_s0", "joint_lr0.0003_s0", "joint_lr0.0001_s0", "joint_lr0.001_s1", "joint_lr0.001_s2"):
        m, A, B = get(n)
        for z in (0.1, 0.25, 0.5, 1.0) if n.endswith("s0") else (0.1, 0.25, 0.5): go(f"{n} x{z:g}", m, A, B * z)
        if n == "joint_lr0.001_s0":
            for k in range(3):
                C = torch.zeros_like(B); s = slice(k * h.L // 3, (k + 1) * h.L // 3); C[s] = B[s]; go(f"{n} only third {k + 1}", m, A, C)
    o = {n: get(n) for n in ("own_unseen_lr0.001_s0", "own_unseen_lr0.001_s1", "joint_lr0.001_s0", "joint_lr0.001_s1")}
    def same(x, y):  # how alike two whole nudges are, B^T A as one matrix per block
        d = lambda p, q: ((p[2] @ q[2].mT) * (p[1] @ q[1].mT)).sum((-1, -2))
        return (d(x, y) / (d(x, x) * d(y, y)).sqrt()).mean().item()
    ks = list(o)
    for i in range(4):
        for j in range(i): out[f"alike {ks[j]} | {ks[i]}"] = round(same(o[ks[j]], o[ks[i]]), 4)
    for k in ks: out[f"size of B {k}"] = (o[k][2].norm(dim=-1).mean(1) / h.rho).mean().item()
    print(json.dumps({k: v for k, v in out.items() if "alike" in k or "size" in k}, indent=1)); Path("out/diag.json").write_text(json.dumps(out, indent=1))
