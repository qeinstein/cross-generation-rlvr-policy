"""
Clean reproducible replay saving JSON + log of all Qwen3-1.7B / Qwen2.5-7B / 5-family diagnostics
on allowed splits ONLY (fit 192..1023, choice 128..191; NEVER 0..127 or >=1152).
"""
import collections, json, os, re, time
import numpy as np
import torch
from sys import path
path[:0] = ["/home/fluxx/Workspace/cross-generation-rlvr-policy"]
from src.eval_harness.math_grader_v2 import math_answers_match_v2 as same

t0 = time.time()
OUT = os.path.expanduser("~/.cache/rlvr_tmp/dec26_A")
L3 = os.path.expanduser("~/.cache/rlvr_tmp/research_lane3")
Q = os.path.expanduser("~/.cache/rlvr_tmp/shared/qwen_teacher")
AD = "results/adapters_v2/7b_1.7b"

# 1. Adapter layer-norm correlation (kills Mechanism 2: MetaGeom)
ad_files = ["p4_n1024_e3_s42.pt", "c4_teacher_s42.pt", "c4_sharpen_s42.pt", "c4_shuffled_s42.pt", "sft_s42.pt", "dpo_s42.pt"]
ad_res = {}
layer_vecs = {}
ab_all = {}
for fn in ad_files:
    sd = torch.load(os.path.join(AD, fn), map_location="cpu", weights_only=False)
    lv = np.zeros(28); by_m = collections.defaultdict(float); tot = 0.0; ab = {}
    for s, v in sd.items():
        A, B = v["lora_A"].float(), v["lora_B"].float()
        n2 = float(((B.T @ B) * (A @ A.T)).sum())
        ab[s] = (A, B)
        m = re.search(r"layers\.(\d+)\.(.+)", s)
        if m:
            lv[int(m.group(1))] += n2; by_m[m.group(2).split(".")[-1]] += n2; tot += n2
    tn = np.sqrt(tot) + 1e-12
    layer_vecs[fn] = np.sqrt(lv)
    ab_all[fn] = (ab, tn)
    ad_res[fn] = dict(norm=round(float(tn), 4), mods={k: round(float(np.sqrt(v)/tn), 4) for k, v in sorted(by_m.items())})

vp4 = layer_vecs["p4_n1024_e3_s42.pt"]
m_p4, n_p4 = ab_all["p4_n1024_e3_s42.pt"]
for fn in ad_files:
    r_lay = float(np.corrcoef(vp4, layer_vecs[fn])[0, 1])
    m2, n2 = ab_all[fn]
    dot = sum(float(((m_p4[s][1].T @ m2[s][1]) * (m_p4[s][0] @ m2[s][0].T)).sum()) for s in m_p4 if s in m2)
    ad_res[fn]["layer_r_with_p4"] = round(r_lay, 4)
    ad_res[fn]["weight_cos_with_p4"] = round(dot / (n_p4 * n2 + 1e-12), 4)

# 2. Maj@3 vs Pass@3 & confident-wrong rate on Qwen3-1.7B [128..1023]
st1 = {int(o["k"]): o for o in json.load(open(os.path.join(L3, "g_student_s42_m2048_n1024.json"))) if 128 <= int(o["k"]) <= 1023}
id_to_k = {o["id"]: k for k, o in st1.items()}
st4 = {int(o["k"]): o for o in json.load(open(os.path.join(L3, "g_student_s42_m2048_n4096.json"))) if 128 <= int(o["k"]) <= 1023}
dqw = {id_to_k[o["id"]]: o for o in json.load(open(os.path.join(L3, "g_d_qwen.json"))) if o["id"] in id_to_k}
ks = sorted(set(st1) & set(st4) & set(dqw))
N = len(ks)
pass3 = maj_ok = maj_right = maj_wrong = split_ok = wrong_maj_rmin = 0
for k in ks:
    ss = [st1[k], st4[k], dqw[k]]
    if any(s["ok"] for s in ss): pass3 += 1
    cl = []
    for s in ss:
        if s["pred"] is None: continue
        for c in cl:
            if same(s["pred"], c[0]["pred"]): c.append(s); break
        else: cl.append([s])
    cl.sort(key=lambda c: (-len(c), min(x["n"] for x in c)))
    if cl and len(cl[0]) >= 2:
        if cl[0][0]["ok"]: maj_right += 1; maj_ok += 1
        else:
            maj_wrong += 1
            if any(s["ok"] for s in ss): wrong_maj_rmin += 1
    else:
        if any(s["ok"] for s in ss): split_ok += 1
        if cl and cl[0][0]["ok"]: maj_ok += 1

consensus_res = dict(
    n=N, pass3=round(pass3/N, 4), maj3_short=round(maj_ok/N, 4),
    maj_right=round(maj_right/N, 4), maj_wrong=round(maj_wrong/N, 4),
    split_has_right=round(split_ok/N, 4), wrong_maj_with_right_min=round(wrong_maj_rmin/N, 4),
)

# 3. Oracle shift vs free confidence CV AUC & confident-wrong on boxed [128..1023]
L = {k: np.load(os.path.join(Q, f"{k}.npy"), mmap_mode="r") for k in ("top", "host", "ent", "off", "ids", "idoff", "plen", "prompt", "shift")}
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
    h = np.array(L["host"][s], np.float32); sh = np.array(L["shift"][s], np.float32) / 256.0
    pH = np.exp(h); pH /= np.clip(pH.sum(1, keepdims=True), 1e-8, None)
    H = -(pH * np.log(np.clip(pH, 1e-12, None))).sum(1)
    hl = np.where(ok, h[r, idx], -12.0)
    d = sh[r, idx] * ok; adv = (d - (pH * sh).sum(1)) * ok
    rows.append((st1[k]["ok"], int(st1[k]["level"][-1]) if st1[k]["level"][-1].isdigit() else 3, T, hl.sum(), hl.mean(), -H.mean(), d.sum(), d.mean(), adv.mean()))
R = np.array(rows)
def auc(x, y):
    p, q = x[y==1], x[y==0]; return float(((p[:, None] > q).mean() + 0.5 * (p[:, None] == q).mean()))
top25_conf = R[:, 4] >= np.percentile(R[:, 4], 75)
top25_nent = R[:, 5] >= np.percentile(R[:, 5], 75)
shift_vs_conf = dict(
    n_boxed=len(R),
    auc_host_sum=round(auc(R[:,3], R[:,0]), 4),
    auc_host_mean=round(auc(R[:,4], R[:,0]), 4),
    auc_neg_ent=round(auc(R[:,5], R[:,0]), 4),
    auc_shift_sum=round(auc(R[:,6], R[:,0]), 4),
    auc_shift_mean=round(auc(R[:,7], R[:,0]), 4),
    auc_adv_mean=round(auc(R[:,8], R[:,0]), 4),
    corr_shift_sum_short=round(float(np.corrcoef(R[:,6], -R[:,2])[0,1]), 4),
    top25_host_mean_wrong=round(float(1 - R[top25_conf, 0].mean()), 4),
    top25_neg_ent_wrong=round(float(1 - R[top25_nent, 0].mean()), 4),
    top25_lvl5_wrong=round(float(1 - R[top25_conf & (R[:,1]==5), 0].mean()), 4),
)

out = dict(adapters=ad_res, consensus=consensus_res, shift_vs_conf=shift_vs_conf, elapsed_s=round(time.time()-t0, 2))
json.dump(out, open(os.path.join(OUT, "qwen_numpy_diagnostics.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
