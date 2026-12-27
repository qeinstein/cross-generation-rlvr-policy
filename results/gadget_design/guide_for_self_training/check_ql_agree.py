import os, json
import numpy as np

Q = os.path.expanduser("~/.cache/rlvr_tmp/shared/qwen_teacher")
L = os.path.expanduser("~/.cache/rlvr_tmp/shared/llama_teacher")
base = os.path.expanduser("~/.cache/rlvr_tmp/research_lane3")

st1_all = json.load(open(os.path.join(base, "g_student_s42_m2048_n1024.json")))
st1_map = {int(o["k"]): o for o in st1_all if 128 <= int(o["k"]) <= 1023}

q_pr = np.load(os.path.join(Q, "prompt.npy"))
q_off = np.load(os.path.join(Q, "off.npy"))
q_sh = np.load(os.path.join(Q, "shift.npy"), mmap_mode="r")
q_h = np.load(os.path.join(Q, "host.npy"), mmap_mode="r")
q_top = np.load(os.path.join(Q, "top.npy"), mmap_mode="r")
q_ids = np.load(os.path.join(Q, "ids.npy"), mmap_mode="r")
q_idoff = np.load(os.path.join(Q, "idoff.npy"))
q_plen = np.load(os.path.join(Q, "plen.npy"))

l_sh = np.load(os.path.join(L, "shift.npy"), mmap_mode="r")

# Strictly 128..1023 (NEVER 0..127)
rows = []
tok_q, tok_l, tok_ent = [], [], []
for j, k in enumerate(q_pr):
    k = int(k)
    if not (128 <= k <= 1023): continue
    s = slice(q_off[j], q_off[j+1])
    y = np.array(q_ids[q_idoff[j] + q_plen[j]:q_idoff[j+1]])
    T = len(y)
    top = np.array(q_top[s])
    hit = (top == y[:, None]); idx = hit.argmax(1); in_top = hit.any(1); r = np.arange(T)
    qs = np.array(q_sh[s], np.float32) / 256.0
    ls = np.array(l_sh[s], np.float32) / 256.0
    h = np.array(q_h[s], np.float32)
    pH = np.exp(h); pH /= np.clip(pH.sum(1, keepdims=True), 1e-8, None)
    H = -(pH * np.log(np.clip(pH, 1e-12, None))).sum(1)
    
    # Per-token shift on chosen token
    qd = qs[r, idx] * in_top
    ld = ls[r, idx] * in_top
    # Advantage = shift - E_{pH}[shift]
    qa = (qd - (pH * qs).sum(1)) * in_top
    la = (ld - (pH * ls).sum(1)) * in_top
    
    # KL(pH+shift || pH) for Qwen and Llama
    lq = h + qs; lq -= lq.max(1, keepdims=True); q_dist = np.exp(lq); q_dist /= q_dist.sum(1, keepdims=True)
    ll = h + ls; ll -= ll.max(1, keepdims=True); l_dist = np.exp(ll); l_dist /= l_dist.sum(1, keepdims=True)
    q_kl = (q_dist * (np.log(np.clip(q_dist, 1e-12, None)) - np.log(np.clip(pH, 1e-12, None)))).sum(1)
    l_kl = (l_dist * (np.log(np.clip(l_dist, 1e-12, None)) - np.log(np.clip(pH, 1e-12, None)))).sum(1)
    
    hl = np.where(in_top, h[r, idx], -12.0)
    rows.append(dict(
        k=k, ok=st1_map[k]["ok"], box=int(st1_map[k]["pred"] is not None), n=T,
        hl_sum=hl.sum(), hl_mean=hl.mean(), H_mean=H.mean(),
        q_sum=qd.sum(), q_mean=qd.mean(), q_adv=qa.mean(), q_kl=q_kl.mean(),
        l_sum=ld.sum(), l_mean=ld.mean(), l_adv=la.mean(), l_kl=l_kl.mean(),
    ))
    if len(tok_q) < 50000:
        tok_q.append(qs[H > 0.5].ravel())
        tok_l.append(ls[H > 0.5].ravel())

tq = np.concatenate(tok_q); tl = np.concatenate(tok_l)
print(f"Token-level top-32 shift corr at forks (H>0.5), Qwen vs Llama: r={np.corrcoef(tq, tl)[0,1]:+.3f}")

def auc(x, y):
    x, y = np.asarray(x), np.asarray(y)
    p, q = x[y == 1], x[y == 0]
    return float(((p[:, None] > q).mean() + 0.5 * (p[:, None] == q).mean()))

box_rows = [r for r in rows if r["box"] == 1]
print(f"\nBoxed [128..1023] n={len(box_rows)}: Qwen vs Llama shift features AUC for Qwen3-1.7B correctness:")
for k in ["hl_sum", "hl_mean", "H_mean", "q_sum", "q_mean", "q_adv", "q_kl", "l_sum", "l_mean", "l_adv", "l_kl"]:
    vals = [r[k] for r in box_rows]
    ys = [r["ok"] for r in box_rows]
    print(f"  {k:8s}: AUC={auc(vals, ys):.3f} | corr_with_short={np.corrcoef(vals, [-r['n'] for r in box_rows])[0,1]:+.3f}")

# Check residualized shift_mean: does q_mean add to (hl_sum, hl_mean, short) on boxed answers?
X_free = np.column_stack([
    [-r["n"] for r in box_rows],
    [r["hl_sum"] for r in box_rows],
    [r["hl_mean"] for r in box_rows],
    [-r["H_mean"] for r in box_rows],
])
X_plus_q = np.column_stack([X_free, [r["q_mean"] for r in box_rows], [r["q_adv"] for r in box_rows], [r["q_kl"] for r in box_rows]])
y = np.array([r["ok"] for r in box_rows], float)

def cv_auc(X, y):
    rng = np.random.default_rng(0)
    fold = rng.integers(0, 5, len(y))
    pred = np.zeros(len(y))
    for f in range(5):
        tr, te = fold != f, fold == f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr = np.hstack([np.ones((tr.sum(), 1)), (X[tr] - mu) / sd])
        Xte = np.hstack([np.ones((te.sum(), 1)), (X[te] - mu) / sd])
        w = np.zeros(Xtr.shape[1])
        for _ in range(30):
            p = 1 / (1 + np.exp(-np.clip(Xtr @ w, -20, 20)))
            w -= np.linalg.solve((Xtr * (p*(1-p))[:, None]).T @ Xtr + 1e-1 * np.eye(len(w)), Xtr.T @ (p - y[tr]) + 1e-1 * w)
        pred[te] = Xte @ w
    return auc(pred, y)

print(f"\n5-fold CV AUC on boxed [128..1023]: free(len,conf,H)={cv_auc(X_free, y):.4f} vs +oracle_7B_shift={cv_auc(X_plus_q, y):.4f}")
