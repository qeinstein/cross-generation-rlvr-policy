import json, os, re
import numpy as np
from sys import path
path[:0] = ["/home/fluxx/Workspace/cross-generation-rlvr-policy"]
from src.eval_harness.math_grader_v2 import math_answers_match_v2 as same

L3 = os.path.expanduser("~/.cache/rlvr_tmp/research_lane3")
st1 = {int(o["k"]): o for o in json.load(open(os.path.join(L3, "g_student_s42_m2048_n1024.json"))) if 128 <= int(o["k"]) <= 1023}
id_to_k = {o["id"]: k for k, o in st1.items()}
st4 = {int(o["k"]): o for o in json.load(open(os.path.join(L3, "g_student_s42_m2048_n4096.json"))) if 128 <= int(o["k"]) <= 1023}
dqw = {id_to_k[o["id"]]: o for o in json.load(open(os.path.join(L3, "g_d_qwen.json"))) if o["id"] in id_to_k}

ks = sorted(set(st1) & set(st4) & set(dqw))
N = len(ks)

# Classify each problem by (n_right, has_maj, maj_ok, n_boxed_distinct)
# Simulate a guide with pairwise accuracy p on picking right over wrong among boxed answers
rng = np.random.default_rng(0)
def sim_selection(p_pair, override_wrong_maj=False):
    tot = 0.0
    for k in ks:
        ss = [st1[k], st4[k], dqw[k]]
        boxed = [s for s in ss if s["pred"] is not None]
        if not boxed: continue
        clusters = []
        for s in boxed:
            for c in clusters:
                if same(s["pred"], c[0]["pred"]): c.append(s); break
            else: clusters.append([s])
        clusters.sort(key=lambda c: -len(c))
        if len(clusters[0]) >= 2 and not override_wrong_maj:
            tot += clusters[0][0]["ok"]
        else:
            # Guide ranks the distinct boxed clusters (using pairwise acc p_pair per comparison)
            # Exact probability that the right cluster beats all (m-1) wrong clusters in a latent Gaussian model:
            # If right ~ N(mu, 1), wrong ~ N(0, 1), P(R > W) = Phi(mu/sqrt(2)) = p_pair -> mu = sqrt(2)*Phi^-1(p_pair)
            has_ok = any(c[0]["ok"] for c in clusters)
            if not has_ok: continue
            m = len(clusters)
            if m == 1:
                tot += 1.0
            else:
                # Monte Carlo exact order-stat probability (fast, 200 draws)
                # Use inverse normal approximation
                from math import erf, sqrt
                # binary search mu such that 0.5*(1+erf(mu/2)) == p_pair
                lo, hi = -5.0, 5.0
                for _ in range(30):
                    mid = 0.5 * (lo + hi)
                    if 0.5 * (1.0 + erf(mid / 2.0)) < p_pair: lo = mid
                    else: hi = mid
                mu = 0.5 * (lo + hi)
                r_scores = rng.normal(mu, 1.0, 500)
                w_scores = rng.normal(0.0, 1.0, (500, m - 1)).max(1)
                if override_wrong_maj and len(clusters[0]) >= 2 and not clusters[0][0]["ok"]:
                    # Wrong majority has 2 votes vs 1 vote -> give majority a small bonus or equal weight
                    tot += float(np.mean(r_scores > w_scores))
                else:
                    tot += float(np.mean(r_scores > w_scores))
    return tot / N

print("=== Exact Selection Accuracy on Qwen3-1.7B [128..1023] (n=896, 3 samples) ===")
print("  Baseline Maj@3 + shortest boxed (FREE Rival 2): 57.14%")
print("  Baseline Pass@3 ceiling:                        69.20%")
for p in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
    a_tie = sim_selection(p, override_wrong_maj=False)
    a_ovr = sim_selection(p, override_wrong_maj=True)
    print(f"  Guide pairwise acc p={p:.2f}: tie-break_only={a_tie*100:5.2f}% ({(a_tie-0.5714)*100:+5.2f} pp) | can_override_maj={a_ovr*100:5.2f}% ({(a_ovr-0.5714)*100:+5.2f} pp)")

# Also check error anatomy of all 5 families in g_d_*.json [128..1023]
print("\n=== Error anatomy across 5 families [128..1023] (n=896 each) ===")
for fam in ["qwen", "granite", "olmo", "smol", "stable"]:
    arr = [o for o in json.load(open(os.path.join(L3, f"g_d_{fam}.json"))) if o["id"] in id_to_k]
    n = len(arr)
    ok1 = sum(o["ok"] for o in arr)
    ok2 = sum(o.get("ok2", o["ok"]) for o in arr)
    unbox = sum(o["pred"] is None for o in arr)
    trunc = sum(o["n"] >= 2040 for o in arr)
    # repetition loop: uniq5 < 0.5
    loops = 0
    for o in arr:
        ws = re.findall(r"\w+", o["text"].lower())
        if len(ws) >= 20:
            ng = [tuple(ws[i:i+5]) for i in range(len(ws)-4)]
            if len(set(ng)) / len(ng) < 0.5: loops += 1
    print(f"  {fam:8s}: ok={ok1/n*100:5.1f}% ok2={ok2/n*100:5.1f}% | unboxed={unbox/n*100:5.1f}% trunc={trunc/n*100:4.1f}% loops={loops/n*100:4.1f}%")
