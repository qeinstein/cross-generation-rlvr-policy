import torch, numpy as np, os
from collections import Counter

base_dir = "/home/fluxx/Workspace/cross-generation-rlvr-policy/results/adapters_v2/7b_1.7b"

# 1. Detailed A/B cosine analysis of port_s42 vs port_s123 vs port_s456 and p4 vs c4_teacher
def load_ab(name):
    sd = torch.load(os.path.join(base_dir, name), map_location="cpu", weights_only=False)
    out = {}
    for k, v in sd.items():
        A, B = v["lora_A"].float().squeeze(), v["lora_B"].float().squeeze()
        out[k] = (A, B)
    return out

p42 = load_ab("port_s42.pt")
p123 = load_ab("port_s123.pt")
p456 = load_ab("port_s456.pt")
p4 = load_ab("p4_n1024_e3_s42.pt")
c4t = load_ab("c4_teacher_s42.pt")
c4sh = load_ab("c4_sharpen_s42.pt")

def ab_stats(d1, d2, label):
    abs_cos_A, abs_cos_B, abs_cos_BA = [], [], []
    signed_BA = []
    for k in d1:
        A1, B1 = d1[k]
        A2, B2 = d2[k]
        cA = float(torch.dot(A1, A2) / (A1.norm() * A2.norm() + 1e-12))
        cB = float(torch.dot(B1, B2) / (B1.norm() * B2.norm() + 1e-12))
        abs_cos_A.append(abs(cA))
        abs_cos_B.append(abs(cB))
        abs_cos_BA.append(abs(cA * cB))
        signed_BA.append(cA * cB)
    print(f"[{label}] mean |cos A|={np.mean(abs_cos_A):.4f}, mean |cos B|={np.mean(abs_cos_B):.4f}, mean |cos BA|={np.mean(abs_cos_BA):.4f}, mean cos BA={np.mean(signed_BA):.4f}, max |cos A|={np.max(abs_cos_A):.4f}, max |cos B|={np.max(abs_cos_B):.4f}")
    # Also by module type
    by_mod = {}
    for k in d1:
        mod = k.split(".")[-1]
        A1, B1 = d1[k]; A2, B2 = d2[k]
        cA = abs(float(torch.dot(A1, A2) / (A1.norm() * A2.norm() + 1e-12)))
        cB = abs(float(torch.dot(B1, B2) / (B1.norm() * B2.norm() + 1e-12)))
        by_mod.setdefault(mod, []).append((cA, cB))
    print("  By mod (|cosA|, |cosB|):", {m: (round(np.mean([x[0] for x in v]), 3), round(np.mean([x[1] for x in v]), 3)) for m, v in sorted(by_mod.items())})

ab_stats(p42, p123, "port_s42 vs port_s123 (same task, diff seed)")
ab_stats(p42, p456, "port_s42 vs port_s456 (same task, diff seed)")
ab_stats(p4, c4t, "p4_rl vs c4_teacher (same seed 42)")
ab_stats(p4, c4sh, "p4_rl vs c4_sharpen (same seed 42)")
ab_stats(p4, p42, "p4_n1024 vs port_s42 (same seed 42, diff n)")

# 2. Compare rollout structure: student vs after_p4 vs teacher on FIT indices 192..1023 ONLY
def rollout_metrics(fname):
    d = torch.load(os.path.join(base_dir, fname), map_location="cpu", weights_only=False)
    seqs = d["seqs"]
    lens, uniq_ratio, rep4, rep16, hits_max = [], [], [], [], 0
    first_toks = Counter()
    for i in range(192, len(seqs)):
        s = seqs[i]
        ids = s["ids"][s["p_len"]:].tolist()
        L = len(ids)
        lens.append(L)
        if L >= 2040:
            hits_max += 1
        if L > 0:
            first_toks[ids[0]] += 1
            uniq_ratio.append(len(set(ids)) / L)
        if L >= 16:
            ng4 = [tuple(ids[j:j+4]) for j in range(L-3)]
            rep4.append(1.0 - len(set(ng4)) / len(ng4))
            ng16 = [tuple(ids[j:j+16]) for j in range(L-15)]
            rep16.append(1.0 - len(set(ng16)) / len(ng16))
    print(f"\n[{fname}] fit n={len(lens)}: mean_len={np.mean(lens):.1f}, med_len={np.median(lens):.0f}, hit2048={100*hits_max/len(lens):.2f}%, mean_rep4={np.mean(rep4):.3f}, mean_rep16={np.mean(rep16):.3f}, p95_rep16={np.percentile(rep16,95):.3f}, top5_first_tok={first_toks.most_common(5)}")
    del d

for f in [
    "cache_rollouts_student_s42_m2048_n1024.pt",
    "cache_rollouts_after_p4_n1024_e3_s42_m2048_n1024.pt",
    "cache_rollouts_teacher_f16_s42_m2048_n1024.pt",
]:
    rollout_metrics(f)
