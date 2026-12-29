"""Are the words that RL pushes DOWN more alike in two families (Qwen2.5-7B, Llama-3.1-8B; same texts, lined up by token id) than the words it pushes UP?
Taken out first: everything that depends only on the host's own odds (word's rank x how unsure the host is), so 'be more sure' cannot count. 95% intervals by drawing problems."""
import json, os
import numpy as np
R = os.path.expanduser("~/.cache/rlvr_tmp/shared/"); f = lambda s, k: np.load(f"{R}{s}/{k}.npy", mmap_mode="r"); Q, L = "qwen_teacher", "llama_teacher"; pr, off = f(Q, "prompt"), f(Q, "off"); take = np.take_along_axis
def chunk(i):
    s = slice(int(off[i]), int(off[i + 1])); tq, tl = np.array(f(Q, "top")[s]), np.array(f(L, "top")[s]); oq, ol = np.argsort(tq, 1), np.argsort(tl, 1); both = take(tq, oq, 1) == take(tl, ol, 1)
    g = lambda m, k, o: take(np.array(f(m, k)[s], dtype=np.float64), o, 1)
    h = g(Q, "host", oq); a, b = np.clip(g(Q, "trl", oq) - g(Q, "tbase", oq), -3, 3), np.clip(g(L, "trl", ol) - g(L, "tbase", ol), -3, 3); ent = np.array(f(Q, "ent")[s], dtype=np.float64)
    ok = both & np.isfinite(a) & np.isfinite(b) & np.isfinite(h); p = np.where(ok, np.exp(h), 0); p /= np.maximum(p.sum(1, keepdims=True), 1e-9)
    c = lambda d: np.where(ok, d, 0) - (p * np.where(ok, d, 0)).sum(1, keepdims=True); rank = np.argsort(np.argsort(-np.where(ok, h, -99), 1), 1); e = np.digitize(ent, [.05, .15, .3, .5, .8, 1.2, 1.7, 2.3])
    pb = np.digitize(np.where(ok, h, -99), [-9, -7, -5.5, -4.5, -3.5, -2.8, -2.1, -1.5, -1, -.6, -.3, -.1, -.03]); return p, c(a), c(b), np.minimum(rank, 11) + 12 * (e[:, None] + 9 * pb), ok
fit = [i for i in np.flatnonzero((pr >= 192) & (pr < 1024))]; half = {i: int(pr[i]) % 2 for i in fit}; N = 12 * 9 * 14; T = np.zeros((2, 3, N))
for i in fit:  # table made on one half of the problems, used on the other
    p, a, b, k, ok = chunk(i); m = ok & (p > 0)
    for j, v in enumerate((p, p * a, p * b)): T[half[i], j] += np.bincount(k[m], v[m], N)
M = T[:, 1:] / np.maximum(T[:, :1], 1e-9); rows = {}
for i in fit:
    p, a, b, k, ok = chunk(i); t = M[1 - half[i]]; a, b = np.where(ok, a - t[0][k], 0), np.where(ok, b - t[1][k], 0); a -= (p * a).sum(1, keepdims=True); b -= (p * b).sum(1, keepdims=True); perm = np.roll(np.arange(len(p)), 7)
    v = []
    for x, y in ((a, b), (b, a)):
        for m in (x < 0, x > 0, x < -.7, x > .7): v += [(p * x * y)[m].sum(), (p * x * x)[m].sum(), (p * y * y)[m].sum(), p[m].sum(), (p * (y * x > 0))[m].sum()]
    rows[int(pr[i])] = rows.get(int(pr[i]), 0) + np.array(v)
S = np.stack(list(rows.values())); w = np.random.default_rng(0).integers(len(S), size=(1000, len(S))); B = np.stack([S[x].sum(0) for x in w]); one = S.sum(0); r = lambda Z, j: Z[..., j] / np.sqrt(Z[..., j + 1] * Z[..., j + 2]); out = {}
for d, nm in enumerate(("Qwen's moves, does Llama agree", "Llama's moves, does Qwen agree")):
    print(nm)
    for q, lab in enumerate(("pushed down", "pushed up", "pushed down hard (> 0.7)", "pushed up hard (> 0.7)")):
        j = 5 * (4 * d + q); lo, hi = np.quantile(r(B, j), (.025, .975)); print(f"  {lab:26s} alike {r(one, j):.3f} [{lo:.3f}, {hi:.3f}]   same sign {100*one[j+4]/one[j+3]:.1f}%   share of all probability {100*one[j+3]/sum(one[20*d+3:20*d+10:5]):.1f}%"); out[nm + "|" + lab] = [r(one, j), lo, hi]
    j = 20 * d; dlt = r(B, j) - r(B, j + 5); print(f"  down minus up: {r(one,j)-r(one,j+5):+.3f} [{np.quantile(dlt,.025):+.3f}, {np.quantile(dlt,.975):+.3f}]")
json.dump(out, open(os.path.expanduser("~/.cache/rlvr_tmp/updown.json"), "w"), indent=1)
