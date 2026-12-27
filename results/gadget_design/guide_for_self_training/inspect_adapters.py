import os, re, collections, torch, numpy as np

ad_dir = "results/adapters_v2/7b_1.7b"
files = ["p4_n1024_e3_s42.pt", "c4_teacher_s42.pt", "c4_sharpen_s42.pt", "c4_shuffled_s42.pt", "sft_s42.pt", "dpo_s42.pt"]
ads = {}
for name in files:
    fp = os.path.join(ad_dir, name)
    if not os.path.exists(fp): continue
    sd = torch.load(fp, map_location="cpu", weights_only=False)
    by_mod = collections.defaultdict(float)
    by_layer = collections.defaultdict(float)
    ab_map = {}
    tot = 0.0
    for stem, v in sd.items():
        A = v["lora_A"].float()  # (r, in)
        B = v["lora_B"].float()  # (out, r)
        # ||B @ A||_F^2 = tr(A^T B^T B A) = tr((B^T B)(A A^T)) in O(r^2 (in+out))!
        nrm2 = float(((B.T @ B) * (A @ A.T)).sum())
        ab_map[stem] = (A, B)
        m = re.search(r"layers\.(\d+)\.(.+)", stem)
        if m:
            lay, mod = int(m.group(1)), m.group(2)
            by_layer[lay] += nrm2
            by_mod[mod] += nrm2
            tot += nrm2
    tot_n = np.sqrt(tot) + 1e-12
    e = np.sqrt(sum(by_layer[l] for l in range(0, 9))) / tot_n
    md = np.sqrt(sum(by_layer[l] for l in range(9, 19))) / tot_n
    lt = np.sqrt(sum(by_layer[l] for l in range(19, 28))) / tot_n
    mod_str = " ".join(f"{k.split('.')[-1]}={np.sqrt(v)/tot_n:.2f}" for k, v in sorted(by_mod.items()))
    print(f"  {name:20s}: ||dW||={tot_n:6.3f} | E/M/L={e:.2f}/{md:.2f}/{lt:.2f} | {mod_str}")
    ads[name] = (ab_map, tot_n)

names = list(ads.keys())
print("\nPairwise Frobenius cosine between adapters (exact O(r^2 d)):")
for n1 in names:
    row = []
    m1, norm1 = ads[n1]
    for n2 in names:
        m2, norm2 = ads[n2]
        dot = 0.0
        for s in m1:
            if s in m2:
                A1, B1 = m1[s]; A2, B2 = m2[s]
                dot += float(((B1.T @ B2) * (A1 @ A2.T)).sum())
        row.append(f"{dot/(norm1*norm2+1e-12):+.3f}")
    print(f"  {n1:20s}: " + " ".join(row))

# Also check layer-by-layer profile correlation between p4 (real RL shift) and controls
print("\nLayer-norm profile correlation (28 layers) with p4_n1024_e3_s42:")
def layer_vec(m):
    v = np.zeros(28)
    for s, (A, B) in m.items():
        mt = re.search(r"layers\.(\d+)\.", s)
        if mt:
            v[int(mt.group(1))] += float(((B.T @ B) * (A @ A.T)).sum())
    return np.sqrt(v)
vp4 = layer_vec(ads["p4_n1024_e3_s42.pt"][0])
for n in names:
    vn = layer_vec(ads[n][0])
    c = np.corrcoef(vp4, vn)[0, 1]
    print(f"  {n:20s}: r={c:+.3f}")
