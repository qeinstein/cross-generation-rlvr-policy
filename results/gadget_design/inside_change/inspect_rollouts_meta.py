import torch, numpy as np, os, re
from collections import Counter

base_dir = "/home/fluxx/Workspace/cross-generation-rlvr-policy/results/adapters_v2/7b_1.7b"

def summarize_rollouts(fname):
    d = torch.load(os.path.join(base_dir, fname), map_location="cpu", weights_only=False)
    print(f"\n=== {fname} ===")
    if isinstance(d, dict):
        print("Keys:", list(d.keys()))
        for k, v in d.items():
            if isinstance(v, (list, tuple)):
                print(f"  {k}: list len={len(v)}, sample type={type(v[0]) if v else None}")
            elif torch.is_tensor(v):
                print(f"  {k}: tensor shape={tuple(v.shape)} dtype={v.dtype}")
            else:
                print(f"  {k}: {type(v)} = {str(v)[:120]}")
    elif isinstance(d, list):
        print(f"list len={len(d)}, sample keys={list(d[0].keys()) if isinstance(d[0], dict) else type(d[0])}")
        if isinstance(d[0], dict):
            # Inspect ONLY entry 200 (safe fit problem, never 0-127!)
            e = d[200]
            for k, v in e.items():
                print(f"  sample[200][{k}]: {type(v)} len/val={len(v) if isinstance(v,(str,list)) else v}")
    del d

for f in [
    "cache_rollouts_student_s42_m2048_n1024.pt",
    "cache_rollouts_after_p4_n1024_e3_s42_m2048_n1024.pt",
    "cache_rollouts_teacher_f16_s42_m2048_n1024.pt",
]:
    summarize_rollouts(f)
