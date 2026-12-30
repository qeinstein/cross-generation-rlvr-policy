"""My own count: how alike are the RL changes of Qwen2.5-7B and Llama-3.1-8B on the same words of Qwen3-1.7B's answers? Lined up by token id, holes left out, all fit words, 95% interval by drawing problems."""
import json, os
import numpy as np
R = os.path.expanduser("~/.cache/rlvr_tmp/shared/"); f = lambda s, k: np.load(f"{R}{s}/{k}.npy", mmap_mode="r")
Q, L = "qwen_teacher", "llama_teacher"; pr, off = f(Q, "prompt"), f(Q, "off"); assert np.array_equal(pr, f(L, "prompt")) and np.array_equal(off, f(L, "off"))
same = 0; rows = {}
for i in np.flatnonzero((pr >= 192) & (pr < 1024)):
    s = slice(int(off[i]), int(off[i + 1])); tq, tl = np.array(f(Q, "top")[s]), np.array(f(L, "top")[s]); same += (tq == tl).all(1).sum()
    oq, ol = np.argsort(tq, 1), np.argsort(tl, 1); take = np.take_along_axis; both = take(tq, oq, 1) == take(tl, ol, 1)
    g = lambda m, k, o: take(np.array(f(m, k)[s], dtype=np.float64), o, 1)
    h, qb, qr, lb, lr = g(Q, "host", oq), g(Q, "tbase", oq), g(Q, "trl", oq), g(L, "tbase", ol), g(L, "trl", ol); ent = np.array(f(Q, "ent")[s], dtype=np.float64)
    dq, dl = np.clip(qr - qb, -3, 3), np.clip(lr - lb, -3, 3); ok = both & np.isfinite(dq) & np.isfinite(dl) & np.isfinite(h)
    p = np.where(ok, np.exp(h), 0); z = p.sum(1, keepdims=True); p = p / np.maximum(z, 1e-9); c = lambda d: np.where(ok, d, 0) - (p * np.where(ok, d, 0)).sum(1, keepdims=True)
    a, b, t = c(dq), c(dl), c(h)
    for name, m in (("all", np.ones(len(p), bool)), ("unsure", ent > 0.5)):
        v = np.array([(p[m] * x[m] * y[m]).sum() for x, y in ((a, b), (a, a), (b, b), (a, t), (b, t), (t, t))] + [ok[m].sum(), ok[m].size, m.sum()]); k = (name, int(pr[i])); rows[k] = rows.get(k, 0) + v
print("places where both lists are the same in the same order:", int(same))
def cos(S):
    ab, aa, bb, at, bt, tt = (S[..., j] for j in range(6)); c = ab / np.sqrt(aa * bb)
    ab2, aa2, bb2 = ab - at * bt / tt, aa - at ** 2 / tt, bb - bt ** 2 / tt  # without the part that only sharpens the host
    return np.stack([c, ab2 / np.sqrt(aa2 * bb2), np.sqrt(bb / aa)], -1)
rng, out = np.random.default_rng(0), {}
for name in ("all", "unsure"):
    S = np.stack([v for (n, _), v in rows.items() if n == name]); w = rng.integers(len(S), size=(2000, len(S))); ci = np.quantile(cos(np.stack([S[x].sum(0) for x in w])), (0.025, 0.975), 0); m = cos(S.sum(0))
    out[name] = dict(problems=len(S), places=int(S[:, 8].sum()), filled=round(S[:, 6].sum() / S[:, 7].sum(), 3), alike=[round(m[0], 3), *ci[:, 0].round(3)], alike_without_sharpening=[round(m[1], 3), *ci[:, 1].round(3)], size_llama_over_qwen=round(m[2], 2)); print(name, out[name])
json.dump(out, open(os.path.expanduser("~/.cache/rlvr_tmp/check_b/agree.json"), "w"), indent=1, default=float)
