import numpy as np, json
W = "/home/fluxx/.cache/rlvr_tmp/shared/"; nm = json.load(open(W + "student_token_bytes_hex.json")); dec = lambda t: bytes.fromhex(nm[t]).decode("utf8", "replace") if nm[t] else "?"
from collections import Counter
for d in ("qwen_teacher", "llama_teacher"):
    L = lambda k: np.load(W + d + f"/{k}.npy", mmap_mode="r")
    off, top, host, tb, tr, ids, idoff, plen = (L(k) for k in ("off", "top", "host", "tbase", "trl", "ids", "idoff", "plen"))
    n = len(off) - 1; sh = lambda i: np.asarray(tr[i], np.float32) - np.asarray(tb[i], np.float32)
    first = [sh(off[a]) for a in range(n)]
    print("==", d, "answers", n)
    for k in range(6):
        s = np.stack([sh(off[a] + k) for a in range(n) if off[a] + k < off[a + 1]]); h = np.stack([np.exp(np.asarray(host[off[a] + k], np.float32)) for a in range(n) if off[a] + k < off[a + 1]])
        b = np.stack([np.exp(np.asarray(tb[off[a] + k], np.float32)) for a in range(n) if off[a] + k < off[a + 1]]); r = np.stack([np.exp(np.asarray(tr[off[a] + k], np.float32)) for a in range(n) if off[a] + k < off[a + 1]])
        print(f"word {k}: all 32 down by 2+: {100*np.mean((s <= -2).all(1)):.1f}%  host-weighted shift {np.mean((h*s).sum(1)):+.2f}  teacher base mass on the 32: {b.sum(1).mean():.3f}  teacher RL mass: {r.sum(1).mean():.4f}")
    rng = np.random.default_rng(0); j = np.sort(rng.choice(len(top), 20000, False)); s = sh(j); print(f"random places: all 32 down by 2+: {100*np.mean((s <= -2).all(1)):.2f}%  teacher base mass {np.exp(np.asarray(tb[j],np.float32)).sum(1).mean():.3f}  RL mass {np.exp(np.asarray(tr[j],np.float32)).sum(1).mean():.3f}")
    f = Counter(repr(dec(int(ids[idoff[a] + plen[a]]))) for a in range(n)); print("first word written by the host:", f.most_common(6)); print("end of prompt:", repr("".join(dec(int(t)) for t in ids[idoff[0] + plen[0] - 12: idoff[0] + plen[0]])))
    a = 5; i = off[a]; print("example:", [(dec(int(t)), round(float(np.exp(host[i][k])), 3), round(float(tb[i][k]), 1), round(float(tr[i][k]), 1)) for k, t in enumerate(top[i][:6])])
