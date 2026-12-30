import os, json
import numpy as np

Q = os.path.expanduser("~/.cache/rlvr_tmp/shared/qwen_teacher")
L3 = os.path.expanduser("~/.cache/rlvr_tmp/research_lane3")

st1 = {int(o["k"]): o for o in json.load(open(os.path.join(L3, "g_student_s42_m2048_n1024.json"))) if 128 <= int(o["k"]) <= 1023}
L = {k: np.load(os.path.join(Q, f"{k}.npy"), mmap_mode="r") for k in ("top", "host", "ent", "off", "ids", "idoff", "plen", "prompt")}
prompts = np.array(L["prompt"])

rows = []
for j, k in enumerate(prompts):
    k = int(k)
    if k not in st1 or st1[k]["pred"] is None: continue
    s = slice(L["off"][j], L["off"][j+1])
    y = np.array(L["ids"][L["idoff"][j] + L["plen"][j]:L["idoff"][j+1]])
    T = len(y)
    if T < 10: continue
    top = np.array(L["top"][s]); hit = (top == y[:, None]); idx = hit.argmax(1); ok = hit.any(1); r = np.arange(T)
    h = np.array(L["host"][s], np.float32)
    pH = np.exp(h); pH /= np.clip(pH.sum(1, keepdims=True), 1e-8, None)
    H = -(pH * np.log(np.clip(pH, 1e-12, None))).sum(1)
    hl = np.where(ok, h[r, idx], -12.0)
    rows.append((st1[k]["ok"], int(st1[k]["level"][-1]) if st1[k]["level"][-1].isdigit() else 3, T, hl.mean(), hl.sum(), -H.mean()))

R = np.array(rows)
print(f"Boxed Qwen3-1.7B [128..1023] n={len(R)}, acc={R[:,0].mean()*100:.2f}%")
# Top-quartile most confident answers (by host_mean, host_sum, neg_ent): what fraction are STILL WRONG?!
for name, col in [("host_mean (per-tok conf)", R[:,3]), ("neg_ent (Intuitor-like)", R[:,5]), ("host_sum (total logp)", R[:,4])]:
    for q in [50, 75, 90]:
        thr = np.percentile(col, q)
        m = col >= thr
        err = 1.0 - R[m, 0].mean()
        lvl5_share = (R[m, 1] == 5).mean()
        lvl5_err = 1.0 - R[m & (R[:,1]==5), 0].mean() if (m & (R[:,1]==5)).any() else float("nan")
        print(f"  Top {100-q:2d}% by {name:24s}: WRONG={err*100:5.1f}% | Level5_share={lvl5_share*100:4.1f}% (Level5_WRONG={lvl5_err*100:5.1f}%)")
