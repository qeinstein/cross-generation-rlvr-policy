import json, os
import numpy as np
from sys import path
path[:0] = ["/home/fluxx/Workspace/cross-generation-rlvr-policy"]
from src.eval_harness.math_grader_v2 import math_answers_match_v2 as same

L3 = os.path.expanduser("~/.cache/rlvr_tmp/research_lane3")
st1 = {int(o["k"]): o for o in json.load(open(os.path.join(L3, "g_student_s42_m2048_n1024.json"))) if 128 <= int(o["k"]) <= 1023}
id_to_k = {o["id"]: k for k, o in st1.items()}
st4 = {int(o["k"]): o for o in json.load(open(os.path.join(L3, "g_student_s42_m2048_n4096.json"))) if 128 <= int(o["k"]) <= 1023}
dqw = {}
for o in json.load(open(os.path.join(L3, "g_d_qwen.json"))):
    if o["id"] in id_to_k:
        dqw[id_to_k[o["id"]]] = o

ks = sorted(set(st1) & set(st4) & set(dqw))
print(f"Problems with 3 independent Qwen3-1.7B samples [128..1023]: n={len(ks)}")
# Check if texts differ (independent samples)
diff14 = np.mean([st1[k]["text"] != st4[k]["text"] for k in ks])
diff1d = np.mean([st1[k]["text"] != dqw[k]["text"] for k in ks])
print(f"Distinct texts: st1!=st4: {diff14:.3f}, st1!=dqw: {diff1d:.3f}")
print(f"Single-sample acc: st1={np.mean([st1[k]['ok'] for k in ks])*100:.2f}%, st4={np.mean([st4[k]['ok'] for k in ks])*100:.2f}%, dqw={np.mean([dqw[k]['ok'] for k in ks])*100:.2f}%")

# Compute Pass@3, Majority@3 (strict majority >=2/3 agreeing), Wrong-Majority rate, Split (no majority) rate!
pass3 = 0; maj_right = 0; maj_wrong = 0; no_maj_pass = 0; no_maj_fail = 0
maj_tie_short = 0
for k in ks:
    ss = [st1[k], st4[k], dqw[k]]
    if any(s["ok"] for s in ss): pass3 += 1
    # cluster boxed answers
    clusters = []
    for s in ss:
        if s["pred"] is None: continue
        placed = False
        for c in clusters:
            if same(s["pred"], c[0]["pred"]):
                c.append(s); placed = True; break
        if not placed:
            clusters.append([s])
    clusters.sort(key=lambda c: (-len(c), min(x["n"] for x in c)))
    if clusters and len(clusters[0]) >= 2:
        if clusters[0][0]["ok"]:
            maj_right += 1; maj_tie_short += 1
        else:
            maj_wrong += 1
    else:
        # No majority (0 or 1 votes max)
        if any(s["ok"] for s in ss):
            no_maj_pass += 1
        else:
            no_maj_fail += 1
        if clusters and clusters[0][0]["ok"]:
            maj_tie_short += 1

N = len(ks)
print(f"\n=== 3-SAMPLE CONSENSUS BREAKDOWN ON QWEN3-1.7B [128..1023] (n={N}) ===")
print(f"  Pass@3 (ceiling of host's own 3 rollouts):       {pass3/N*100:5.2f}%")
print(f"  Maj@3 (tie-break shortest boxed, FREE RIVAL 2):  {maj_tie_short/N*100:5.2f}%")
print(f"  -- Clear majority (>=2/3) & RIGHT:               {maj_right/N*100:5.2f}% ({maj_right}/{N})")
print(f"  -- Clear majority (>=2/3) & WRONG (trap!):       {maj_wrong/N*100:5.2f}% ({maj_wrong}/{N})")
print(f"  -- Split (no majority) & RIGHT exists in 3:      {no_maj_pass/N*100:5.2f}% ({no_maj_pass}/{N})")
print(f"  -- Split (no majority) & ALL 3 WRONG:            {no_maj_fail/N*100:5.2f}% ({no_maj_fail}/{N})")
print(f"  Total room ABOVE Maj@3 inside Pass@3:            {(pass3 - maj_tie_short)/N*100:+5.2f} pp")
print(f"  -- of which: rescuing WRONG majority (if right exists in minority): {sum(1 for k in ks if True)}")
# Exact count where majority>=2 is wrong AND the 3rd sample is RIGHT!
wrong_maj_with_right_min = 0
for k in ks:
    ss = [st1[k], st4[k], dqw[k]]
    clusters = []
    for s in ss:
        if s["pred"] is None: continue
        for c in clusters:
            if same(s["pred"], c[0]["pred"]): c.append(s); break
        else: clusters.append([s])
    clusters.sort(key=lambda c: -len(c))
    if clusters and len(clusters[0]) >= 2 and (not clusters[0][0]["ok"]) and any(s["ok"] for s in ss):
        wrong_maj_with_right_min += 1
print(f"  -- Exact WRONG-majority with RIGHT-minority:     {wrong_maj_with_right_min/N*100:5.2f}% ({wrong_maj_with_right_min}/{N})")
