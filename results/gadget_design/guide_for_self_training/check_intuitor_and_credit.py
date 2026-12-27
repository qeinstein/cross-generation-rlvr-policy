import os, json
import numpy as np

Q = os.path.expanduser("~/.cache/rlvr_tmp/shared/qwen_teacher")
base = os.path.expanduser("~/.cache/rlvr_tmp/research_lane3")

st1_map = {int(o["k"]): o for o in json.load(open(os.path.join(base, "g_student_s42_m2048_n1024.json"))) if 128 <= int(o["k"]) <= 1023}
L = {k: np.load(os.path.join(Q, f"{k}.npy"), mmap_mode="r") for k in ("top", "host", "ent", "off", "ids", "idoff", "plen", "prompt", "shift")}

prompts = np.array(L["prompt"])
rows = []
kl_first30, kl_tot, tok_first30, tok_tot = 0.0, 0.0, 0, 0

for j, k in enumerate(prompts):
    k = int(k)
    if not (128 <= k <= 1023): continue
    s = slice(L["off"][j], L["off"][j+1])
    y = np.array(L["ids"][L["idoff"][j] + L["plen"][j]:L["idoff"][j+1]])
    T = len(y)
    if T < 10: continue
    top = np.array(L["top"][s]); hit = (top == y[:, None]); idx = hit.argmax(1); ok = hit.any(1); r = np.arange(T)
    h = np.array(L["host"][s], np.float32)
    sh = np.array(L["shift"][s], np.float32) / 256.0
    pH = np.exp(h); pH /= np.clip(pH.sum(1, keepdims=True), 1e-8, None)
    H = -(pH * np.log(np.clip(pH, 1e-12, None))).sum(1)
    # Intuitor self-certainty proxy on top-32: -mean_k log(p_k) (KL from uniform over top-32 is -mean(log p_k) - log 32, higher = sharper / more certain!)
    # Actually KL(Unif || p) = -1/V sum log p_v - log V; higher means tail has tiny prob = sharper peak!
    # Also compute top-1 probability (confidence) and margin (p1 - p2)
    p_sorted = np.sort(pH, axis=1)[:, ::-1]
    self_cert_top32 = -(np.log(np.clip(pH, 1e-12, None))).mean(1)
    top1_p = p_sorted[:, 0]
    margin = p_sorted[:, 0] - p_sorted[:, 1]
    hl = np.where(ok, h[r, idx], -12.0)

    lq = h + sh; lq -= lq.max(1, keepdims=True); q = np.exp(lq); q /= q.sum(1, keepdims=True)
    kl = (q * (np.log(np.clip(q, 1e-12, None)) - np.log(np.clip(pH, 1e-12, None)))).sum(1)
    kl_first30 += kl[:30].sum(); kl_tot += kl.sum()
    tok_first30 += min(30, T); tok_tot += T

    rows.append(dict(
        ok=st1_map[k]["ok"], box=int(st1_map[k]["pred"] is not None), n=T,
        lvl=int(st1_map[k]["level"][-1]) if st1_map[k]["level"][-1].isdigit() else 3,
        self_cert=self_cert_top32.mean(),
        neg_ent=-H.mean(),
        top1_p=top1_p.mean(),
        margin=margin.mean(),
        host_mean=hl.mean(),
        host_sum=hl.sum(),
        short=-T,
    ))

def auc(x, y):
    x, y = np.asarray(x), np.asarray(y)
    p, q = x[y == 1], x[y == 0]
    return float(((p[:, None] > q).mean() + 0.5 * (p[:, None] == q).mean()))

print(f"First-30 tokens share: {tok_first30/tok_tot*100:.1f}% of tokens hold {kl_first30/kl_tot*100:.1f}% of total RL KL")
box = [r for r in rows if r["box"] == 1]
print(f"\nFREE signals AUC on Qwen3-1.7B [128..1023] (all n={len(rows)}, boxed n={len(box)}):")
for k in ["host_sum", "host_mean", "neg_ent", "top1_p", "margin", "self_cert", "short"]:
    a_all = auc([r[k] for r in rows], [r["ok"] for r in rows])
    a_box = auc([r[k] for r in box], [r["ok"] for r in box])
    lv = [auc([r[k] for r in box if r["lvl"]==l], [r["ok"] for r in box if r["lvl"]==l]) for l in range(2, 6)]
    print(f"  {k:10s}: AUC_all={a_all:.3f} | AUC_boxed={a_box:.3f} | within-level_boxed={np.mean(lv):.3f}")
