import numpy as np, os

R = "/home/fluxx/.cache/rlvr_tmp/shared"
def load_split(sub):
    d = os.path.join(R, sub)
    pr = np.load(os.path.join(d, "prompt.npy"))
    off = np.load(os.path.join(d, "off.npy"))
    top = np.load(os.path.join(d, "top.npy"), mmap_mode="r")
    host = np.load(os.path.join(d, "host.npy"), mmap_mode="r")
    tbase = np.load(os.path.join(d, "tbase.npy"), mmap_mode="r")
    trl = np.load(os.path.join(d, "trl.npy"), mmap_mode="r")
    ent = np.load(os.path.join(d, "ent.npy"), mmap_mode="r")
    return pr, off, top, host, tbase, trl, ent

q_pr, q_off, q_top, q_h, q_tb, q_trl, q_ent = load_split("qwen_teacher")
l_pr, l_off, l_top, l_h, l_tb, l_trl, l_ent = load_split("llama_teacher")
assert np.array_equal(q_pr, l_pr) and np.array_equal(q_off, l_off)

# Strictly FIT split 192..1023 ONLY!
fit_idx = np.concatenate([np.arange(q_off[i], q_off[i+1]) for i, p in enumerate(q_pr) if 192 <= p <= 1023])
rng = np.random.default_rng(42)
sub = rng.choice(fit_idx, size=80000, replace=False)

def get_shift(tb, trl, idx):
    d = np.nan_to_num(np.array(trl[idx], dtype=np.float32) - np.array(tb[idx], dtype=np.float32))
    return np.clip(d, -3.0, 3.0)

h = np.array(q_h[sub], dtype=np.float32)
dq = get_shift(q_tb, q_trl, sub)
dl = get_shift(l_tb, l_trl, sub)
ent = np.array(q_ent[sub], dtype=np.float32)

# Probability-weighted cosine and correlation between Qwen RL shift and Llama RL shift!
p0 = np.exp(h - h.max(axis=1, keepdims=True))
p0 /= p0.sum(axis=1, keepdims=True)

# Center shifts under p0 (since additive constant cancels in softmax!)
dq_c = dq - (p0 * dq).sum(axis=1, keepdims=True)
dl_c = dl - (p0 * dl).sum(axis=1, keepdims=True)

dot = (p0 * dq_c * dl_c).sum()
nq = np.sqrt((p0 * dq_c**2).sum())
nl = np.sqrt((p0 * dl_c**2).sum())
print(f"p0-weighted cosine(Qwen_RL_shift, Llama_RL_shift) on 80k fit tokens = {dot/(nq*nl):.4f}")

# High-entropy top-20% forks only
fk = ent >= np.quantile(ent, 0.8)
dot_f = (p0[fk] * dq_c[fk] * dl_c[fk]).sum()
nq_f = np.sqrt((p0[fk] * dq_c[fk]**2).sum())
nl_f = np.sqrt((p0[fk] * dl_c[fk]**2).sum())
print(f"Top-20% entropy forks p0-weighted cosine(Qwen_RL, Llama_RL) = {dot_f/(nq_f*nl_f):.4f}")

# Compare KL(host + scale * dl || host) vs KL(host + dq || host): how much of Qwen RL shift does FULL Llama RL shift close (and vice versa)?
def kl_closed(h_in, d_true, d_pred, scale):
    lp0 = h_in - np.log(np.exp(h_in - h_in.max(1, keepdims=True)).sum(1, keepdims=True)) - h_in.max(1, keepdims=True)
    # exact log_softmax
    def lsm(x):
        m = x.max(1, keepdims=True)
        return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
    h0 = lsm(h_in)
    q = lsm(h0 + d_true)
    qp = np.exp(q)
    kl0 = (qp * (q - h0)).sum(1).sum()
    p = lsm(h0 + scale * d_pred)
    kl1 = (qp * (q - p)).sum(1).sum()
    return 100.0 * (1.0 - kl1 / kl0)

for s in [0.1, 0.2, 0.3, 0.5, 1.0]:
    print(f"  scale={s}: Llama->Qwen KL closed = {kl_closed(h, dq, dl, s):.2f}%, Qwen->Llama KL closed = {kl_closed(h, dl, dq, s):.2f}%")

# Also check: how much of dq is explained by (tbase_q - h) vs (tbase_l - h)?
tbq = np.array(q_tb[sub], dtype=np.float32)
tbl = np.array(l_tb[sub], dtype=np.float32)
print(f"  Control: +0.3*(tbase_q - h) -> Qwen RL KL closed = {kl_closed(h, dq, np.clip(tbq - h, -5, 5), 0.3):.2f}%")
print(f"  Control: +0.3*(tbase_l - h) -> Qwen RL KL closed = {kl_closed(h, dq, np.clip(tbl - h, -5, 5), 0.3):.2f}%")
print(f"  Control: +0.3*(tbase_l - h) -> Llama RL KL closed = {kl_closed(h, dl, np.clip(tbl - h, -5, 5), 0.3):.2f}%")
print(f"  Control: +0.3*(tbase_q - h) -> Llama RL KL closed = {kl_closed(h, dl, np.clip(tbq - h, -5, 5), 0.3):.2f}%")
