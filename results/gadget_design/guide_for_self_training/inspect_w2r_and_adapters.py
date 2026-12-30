import json, os, collections, re
import numpy as np
import torch

base = os.path.expanduser("~/.cache/rlvr_tmp/research_lane3")

def load_fit(fn):
    d = json.load(open(os.path.join(base, fn)))
    return {int(o["k"]): o for o in d if 192 <= int(o.get("k", -1)) <= 1023}

st1 = load_fit("g_student_s42_m2048_n1024.json")
st4 = load_fit("g_student_s42_m2048_n4096.json")
aft = load_fit("g_after_p4_n1024_e3_s42_m2048_n1024.json")
tch = load_fit("g_teacher_f16_s42_m2048_n1024.json")

# 1. Inspect paired W->R problems (where st1 was boxed-WRONG and aft was RIGHT)
w2r_boxed = [k for k in sorted(st1) if (not st1[k]["ok"]) and (st1[k]["pred"] is not None) and aft[k]["ok"]]
print(f"FIT [192..1023] boxed-wrong -> right by after_p4: {len(w2r_boxed)} problems")
for k in w2r_boxed[:5]:
    print(f"\n--- Problem k={k} ({st1[k]['level']}, {st1[k]['type']}) gold={st1[k]['gold']} ---")
    print(f"  ST1 (pred={st1[k]['pred']}, len={st1[k]['n']}): {st1[k]['text'][:320].replace(chr(10), ' / ')}")
    print(f"  AFT (pred={aft[k]['pred']}, len={aft[k]['n']}): {aft[k]['text'][:320].replace(chr(10), ' / ')}")

# 2. Check adapter layer/module weight norms across c4_teacher, c4_sharpen, c4_shuffled, sft, dpo
print("\n=== Adapter weight-norm profiles (layer/module) ===")
ad_dir = "results/adapters_v2/7b_1.7b"
ads = {}
for name in ["p4_n1024_e3_s42.pt", "c4_teacher_s42.pt", "c4_sharpen_s42.pt", "c4_shuffled_s42.pt", "sft_s42.pt", "dpo_s42.pt"]:
    fp = os.path.join(ad_dir, name)
    if not os.path.exists(fp):
        continue
    sd = torch.load(fp, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    elif isinstance(sd, dict) and "adapter" in sd:
        sd = sd["adapter"]
    # compute per-module effective Delta W norm = ||B|| * ||A|| for rank-1
    by_mod = collections.defaultdict(float)
    by_layer = collections.defaultdict(float)
    pairs = {}
    for kk, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        if ".lora_A" in kk or ".A" in kk:
            stem = kk.split(".lora_A")[0]
            pairs.setdefault(stem, {})["A"] = v.float()
        elif ".lora_B" in kk or ".B" in kk:
            stem = kk.split(".lora_B")[0]
            pairs.setdefault(stem, {})["B"] = v.float()
    if not pairs:
        print(f"  {name}: keys sample = {list(sd.keys())[:5]}")
        continue
    tot = 0.0
    for stem, ab in pairs.items():
        if "A" in ab and "B" in ab:
            # For rank-1, ||B @ A||_F = ||B||_F * ||A||_F
            nrm = float(torch.linalg.norm(ab["B"] @ ab["A"]))
            m = re.search(r"layers\.(\d+)\.(.+)", stem)
            if m:
                lay, mod = int(m.group(1)), m.group(2)
                by_layer[lay] += nrm ** 2
                by_mod[mod] += nrm ** 2
                tot += nrm ** 2
    tot_n = np.sqrt(tot)
    mod_str = " ".join(f"{k.split('.')[-1]}={np.sqrt(v)/tot_n:.2f}" for k, v in sorted(by_mod.items()))
    # early (0-8), mid (9-18), late (19-27)
    e = np.sqrt(sum(by_layer[l] for l in range(0, 9))) / tot_n
    md = np.sqrt(sum(by_layer[l] for l in range(9, 19))) / tot_n
    lt = np.sqrt(sum(by_layer[l] for l in range(19, 28))) / tot_n
    print(f"  {name:22s}: ||dW||={tot_n:6.2f} | E/M/L={e:.2f}/{md:.2f}/{lt:.2f} | {mod_str}")
    ads[name] = pairs

# Cosine similarity between adapters' Delta W
names = list(ads.keys())
print("\nPairwise Frobenius cosine between adapters' Delta W:")
for i, n1 in enumerate(names):
    row = []
    for n2 in names:
        dot = sum(float(((ads[n1][s]["B"] @ ads[n1][s]["A"]) * (ads[n2][s]["B"] @ ads[n2][s]["A"])).sum()) for s in ads[n1] if s in ads[n2])
        n1_n = np.sqrt(sum(float(((ads[n1][s]["B"] @ ads[n1][s]["A"])**2).sum()) for s in ads[n1]))
        n2_n = np.sqrt(sum(float(((ads[n2][s]["B"] @ ads[n2][s]["A"])**2).sum()) for s in ads[n2]))
        row.append(f"{dot/(n1_n*n2_n + 1e-12):+.2f}")
    print(f"  {n1:22s}: " + " ".join(row))
