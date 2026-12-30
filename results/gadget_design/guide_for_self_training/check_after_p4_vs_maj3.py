import json, os
import numpy as np
from sys import path
path[:0] = ["/home/fluxx/Workspace/cross-generation-rlvr-policy"]
from src.eval_harness.math_grader_v2 import math_answers_match_v2 as same

L3 = os.path.expanduser("~/.cache/rlvr_tmp/research_lane3")
st1 = {int(o["k"]): o for o in json.load(open(os.path.join(L3, "g_student_s42_m2048_n1024.json"))) if 128 <= int(o["k"]) <= 1023}
id_to_k = {o["id"]: k for k, o in st1.items()}
st4 = {int(o["k"]): o for o in json.load(open(os.path.join(L3, "g_student_s42_m2048_n4096.json"))) if 128 <= int(o["k"]) <= 1023}
dqw = {id_to_k[o["id"]]: o for o in json.load(open(os.path.join(L3, "g_d_qwen.json"))) if o["id"] in id_to_k}
aft = {int(o["k"]): o for o in json.load(open(os.path.join(L3, "g_after_p4_n1024_e3_s42_m2048_n1024.json"))) if 128 <= int(o["k"]) <= 1023}
tch = {int(o["k"]): o for o in json.load(open(os.path.join(L3, "g_teacher_f16_s42_m2048_n1024.json"))) if 128 <= int(o["k"]) <= 1023}

ks = sorted(set(st1) & set(st4) & set(dqw) & set(aft) & set(tch))
N = len(ks)

buckets = {
    "maj_right": [],
    "maj_wrong": [],
    "split_has_right": [],
    "split_all_wrong": [],
}
for k in ks:
    ss = [st1[k], st4[k], dqw[k]]
    clusters = []
    for s in ss:
        if s["pred"] is None: continue
        for c in clusters:
            if same(s["pred"], c[0]["pred"]): c.append(s); break
        else: clusters.append([s])
    clusters.sort(key=lambda c: (-len(c), min(x["n"] for x in c)))
    if clusters and len(clusters[0]) >= 2:
        if clusters[0][0]["ok"]: buckets["maj_right"].append(k)
        else: buckets["maj_wrong"].append(k)
    else:
        if any(s["ok"] for s in ss): buckets["split_has_right"].append(k)
        else: buckets["split_all_wrong"].append(k)

print(f"=== WHERE DOES THE REAL RL-SHIFT ADAPTER (after_p4) WIN OVER FREE Maj@3? [128..1023] (n={N}) ===")
print(f"Overall: st1={np.mean([st1[k]['ok'] for k in ks])*100:.1f}%, dqw={np.mean([dqw[k]['ok'] for k in ks])*100:.1f}%, Maj@3={ (len(buckets['maj_right']) + sum(1 for k in buckets['split_has_right'] if sorted([s for s in (st1[k],st4[k],dqw[k]) if s['pred']], key=lambda s:s['n'])[0]['ok']))/N*100:.1f}%, after_p4={np.mean([aft[k]['ok'] for k in ks])*100:.1f}%, teacher={np.mean([tch[k]['ok'] for k in ks])*100:.1f}%\n")

for bname, bks in buckets.items():
    nb = len(bks)
    s_acc = np.mean([st1[k]["ok"] for k in bks]) * 100
    a_acc = np.mean([aft[k]["ok"] for k in bks]) * 100
    t_acc = np.mean([tch[k]["ok"] for k in bks]) * 100
    print(f"  {bname:18s} (n={nb:3d}, {nb/N*100:4.1f}%): st1={s_acc:5.1f}% | after_p4={a_acc:5.1f}% | teacher={t_acc:5.1f}%")
