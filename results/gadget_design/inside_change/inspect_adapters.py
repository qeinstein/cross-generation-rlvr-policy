import torch, numpy as np, json, os, sys
from collections import Counter

base_dir = "/home/fluxx/Workspace/cross-generation-rlvr-policy/results/adapters_v2/7b_1.7b"
sd0 = torch.load(os.path.join(base_dir, "p4_n1024_e3_s42.pt"), map_location="cpu", weights_only=False)
k0 = next(iter(sd0.keys()))
print("Entry type:", type(sd0[k0]), "value keys/len:", sd0[k0].keys() if isinstance(sd0[k0], dict) else (len(sd0[k0]), [x.shape for x in sd0[k0]]))

adapters = {}
for name in ["p4_n1024_e3_s42.pt", "c4_teacher_s42.pt", "c4_sharpen_s42.pt", "c4_shuffled_s42.pt", "d4_n1024_e3_s42.pt", "s4_n1024_e3_s42.pt", "port_s42.pt", "port_s123.pt"]:
    path = os.path.join(base_dir, name)
    adapters[name] = torch.load(path, map_location="cpu", weights_only=False)

def get_AB(entry):
    if isinstance(entry, dict):
        if "A" in entry and "B" in entry:
            return entry["A"].float(), entry["B"].float()
        ks = list(entry.keys())
        return entry[ks[0]].float(), entry[ks[1]].float()
    return entry[0].float(), entry[1].float()

def analyze_adapter(sd, label):
    layer_norms = {}
    mod_norms = Counter()
    pairs = {}
    total_sq = 0.0
    for base, entry in sd.items():
        if not isinstance(entry, (dict, tuple, list)):
            continue
        A, B = get_AB(entry)
        # Ensure B @ A is valid; usually A is (r, in), B is (out, r)
        if B.shape[1] != A.shape[0]:
            A, B = B, A
        M = (B.T @ B) @ (A @ A.T)
        fnorm_sq = float(torch.trace(M).clamp(min=0))
        pairs[base] = (A, B)
        total_sq += fnorm_sq
        parts = base.split(".")
        lidx = -1
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts):
                lidx = int(parts[i+1])
        mod = parts[-1]
        layer_norms[lidx] = layer_norms.get(lidx, 0.0) + fnorm_sq
        mod_norms[mod] += fnorm_sq
    total = total_sq ** 0.5
    print(f"\n[{label}] total ||dW||_F = {total:.4f}")
    print("  By module (% of energy):", {m: round(100*v/total_sq, 1) for m, v in sorted(mod_norms.items())})
    max_l = max(layer_norms.keys())
    qs = [0, 0, 0, 0]
    for l, v in layer_norms.items():
        q = min(3, int(4 * l / (max_l + 1)))
        qs[q] += v
    print("  By depth quartile (% of energy):", [round(100*q/total_sq, 1) for q in qs])
    return pairs

p_dict = {name: analyze_adapter(sd, name) for name, sd in adapters.items()}

def adapter_cos(p1, p2):
    dot = n1 = n2 = 0.0
    for k in p1:
        if k in p2:
            A1, B1 = p1[k]
            A2, B2 = p2[k]
            dot += float(torch.trace((B1.T @ B2) @ (A2 @ A1.T)))
            n1 += float(torch.trace((B1.T @ B1) @ (A1 @ A1.T)))
            n2 += float(torch.trace((B2.T @ B2) @ (A2 @ A2.T)))
    return dot / ((n1 * n2)**0.5 + 1e-12)

print("\n=== Adapter weight-delta cosines ===")
names = list(p_dict.keys())
for i in range(len(names)):
    for j in range(i+1, len(names)):
        c = adapter_cos(p_dict[names[i]], p_dict[names[j]])
        if abs(c) > 0.02 or (names[i].startswith("p4") or names[j].startswith("p4")) or ("port_s" in names[i] and "port_s" in names[j]):
            print(f"  cos({names[i]}, {names[j]}) = {c:.4f}")
