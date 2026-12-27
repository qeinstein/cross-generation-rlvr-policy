import torch, numpy as np, os, re
from collections import Counter

base_dir = "/home/fluxx/Workspace/cross-generation-rlvr-policy/results/adapters_v2/7b_1.7b"
qdir = "/home/fluxx/.cache/rlvr_tmp/shared/qwen_teacher"

prompt_idx = np.load(os.path.join(qdir, "prompt.npy"))
print("qwen_teacher prompt_idx min/max/len:", prompt_idx.min(), prompt_idx.max(), len(prompt_idx))

# Strictly fit split ONLY: 192 <= idx <= 1023
def load_stats(fname):
    d = torch.load(os.path.join(base_dir, fname), map_location="cpu", weights_only=False)
    seqs = d["seqs"]
    pids = d["problem_ids"]
    print(f"\n=== {fname} ===")
    print("seq[200] keys:", list(seqs[200].keys()))
    for k, v in seqs[200].items():
        if isinstance(v, (list, tuple, str)):
            print(f"  {k}: {type(v).__name__} len={len(v)}")
        else:
            print(f"  {k}: {type(v).__name__} val={v}")
    # Compute stats over fit indices 192..1023 ONLY
    lens = []
    hits_2048 = 0
    has_box = 0
    correct = 0
    has_correct_field = False
    for i in range(192, len(seqs)):
        s = seqs[i]
        gen_len = s.get("gen_len", len(s.get("ids", [])) - s.get("prompt_len", 0))
        lens.append(gen_len)
        if gen_len >= 2040:
            hits_2048 += 1
        txt = s.get("text", "")
        if "\\boxed{" in txt:
            has_box += 1
        if "correct" in s:
            has_correct_field = True
            if s["correct"]:
                correct += 1
    n = len(lens)
    print(f"  fit n={n}: median_len={np.median(lens):.0f}, mean_len={np.mean(lens):.0f}, p90={np.percentile(lens,90):.0f}, hit2048={100*hits_2048/n:.1f}%, boxed={100*has_box/n:.1f}%" + (f", correct={100*correct/n:.1f}%" if has_correct_field else ""))
    del d

for f in [
    "cache_rollouts_student_s42_m2048_n1024.pt",
    "cache_rollouts_after_p4_n1024_e3_s42_m2048_n1024.pt",
    "cache_rollouts_teacher_f16_s42_m2048_n1024.pt",
]:
    load_stats(f)
