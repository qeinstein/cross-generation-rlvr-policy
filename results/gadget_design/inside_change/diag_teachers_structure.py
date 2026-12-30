import numpy as np, json, os

R = "/home/fluxx/.cache/rlvr_tmp"
with open(os.path.join(R, "research_lane3/g_student_s42_m2048_n1024.json")) as f:
    raw_g = json.load(f)
# STRICTLY fit split 192..1023 ONLY! NEVER load 0..127 or >=1152!
grade = {int(o["k"]): bool(o.get("ok", o.get("correct", False))) for o in raw_g if 192 <= int(o["k"]) <= 1023}
# Inspect keys of one fit record
sample_g = next(o for o in raw_g if 192 <= int(o["k"]) <= 1023)
print("g_student keys:", list(sample_g.keys()), {k: sample_g[k] for k in sample_g if k not in ("text", "problem", "answer")})
del raw_g

def analyze_teacher(sub):
    d = os.path.join(R, "shared", sub)
    pr = np.load(os.path.join(d, "prompt.npy"))
    off = np.load(os.path.join(d, "off.npy"))
    host = np.load(os.path.join(d, "host.npy"), mmap_mode="r")
    tbase = np.load(os.path.join(d, "tbase.npy"), mmap_mode="r")
    trl = np.load(os.path.join(d, "trl.npy"), mmap_mode="r")
    ent = np.load(os.path.join(d, "ent.npy"), mmap_mode="r")

    # Compute per-position stats on 50k fit positions
    fit_idx = np.concatenate([np.arange(off[i], off[i+1]) for i, p in enumerate(pr) if 192 <= int(p) <= 1023])
    rng = np.random.default_rng(7)
    s = rng.choice(fit_idx, size=50000, replace=False)
    h = np.array(host[s], dtype=np.float32)
    tb = np.array(tbase[s], dtype=np.float32)
    tr = np.array(trl[s], dtype=np.float32)
    delta = np.clip(np.nan_to_num(tr - tb), -3.0, 3.0)

    def lsm(x):
        m = x.max(1, keepdims=True)
        return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
    h0 = lsm(h)
    p0 = np.exp(h0)
    q = lsm(h0 + delta)
    qp = np.exp(q)
    H0 = -(p0 * h0).sum(1)
    Hq = -(qp * q).sum(1)
    kl = (qp * (q - h0)).sum(1)

    # Also check teacher's OWN entropy drop: H(trl) - H(tbase)
    tb0 = lsm(tb); ptb = np.exp(tb0); Htb = -(ptb * tb0).sum(1)
    tr0 = lsm(tr); ptr = np.exp(tr0); Htr = -(ptr * tr0).sum(1)
    kl_t = (ptr * (tr0 - tb0)).sum(1)

    # Fraction of shift that is parallel to host log-prob (sharpening), vs tbase log-prob, vs orthogonal!
    # Under p0-weighted inner product:
    def pnorm2(v): return (p0 * v**2).sum()
    def pdot(u, v): return (p0 * u * v).sum()
    dc = delta - (p0 * delta).sum(1, keepdims=True)
    hc = h0 - (p0 * h0).sum(1, keepdims=True)
    tbc = tb0 - (p0 * tb0).sum(1, keepdims=True)
    r2_h = (pdot(dc, hc)**2) / (pnorm2(dc) * pnorm2(hc) + 1e-12)
    r2_tb = (pdot(dc, tbc)**2) / (pnorm2(dc) * pnorm2(tbc) + 1e-12)
    r2_diff = (pdot(dc, tbc - hc)**2) / (pnorm2(dc) * pnorm2(tbc - hc) + 1e-12)
    sign_h = np.sign(pdot(dc, hc))
    sign_diff = np.sign(pdot(dc, tbc - hc))

    print(f"\n[{sub}] 50k fit pos:")
    print(f"  Host H: {H0.mean():.3f} -> Host+shift H: {Hq.mean():.3f} (dH={float((Hq-H0).mean()):+.3f}); KL(q||p0)={kl.mean():.4f}")
    print(f"  Teacher H: {Htb.mean():.3f} -> {Htr.mean():.3f} (dH={float((Htr-Htb).mean()):+.3f}); KL(trl||tbase)={kl_t.mean():.4f}")
    print(f"  Var explained in shift (p0-weighted R^2): host_logp={100*r2_h:.2f}% (sign {sign_h:+.0f}), tbase_logp={100*r2_tb:.2f}%, (tbase-host)={100*r2_diff:.2f}% (sign {sign_diff:+.0f})")

    # Check KL on RIGHT vs WRONG fit student rollouts!
    kl_ok, kl_bad = [], []
    for i, p in enumerate(pr):
        pi = int(p)
        if pi not in grade: continue
        st, en = int(off[i]), int(off[i+1])
        if en - st < 10: continue
        hi = lsm(np.array(host[st:en], dtype=np.float32))
        di = np.clip(np.nan_to_num(np.array(trl[st:en], dtype=np.float32) - np.array(tbase[st:en], dtype=np.float32)), -3.0, 3.0)
        qi = lsm(hi + di)
        kli = float((np.exp(qi) * (qi - hi)).sum(1).mean())
        if grade[pi]: kl_ok.append(kli)
        else: kl_bad.append(kli)
    print(f"  Mean per-token KL on RIGHT student rollouts (n={len(kl_ok)}): {np.mean(kl_ok):.4f} vs WRONG (n={len(kl_bad)}): {np.mean(kl_bad):.4f}")

analyze_teacher("qwen_teacher")
analyze_teacher("llama_teacher")
