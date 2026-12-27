import os, json, torch, numpy as np

print("=== qwen_teacher arrays ===")
qt = os.path.expanduser("~/.cache/rlvr_tmp/shared/qwen_teacher")
for fn in sorted(os.listdir(qt)):
    a = np.load(os.path.join(qt, fn), mmap_mode="r")
    print(f"  {fn}: shape={a.shape}, dtype={a.dtype}")
p = np.load(os.path.join(qt, "prompt.npy"))
print("  prompt min/max/unique:", p.min(), p.max(), len(np.unique(p)))
print("  count in [128,191]:", ((p >= 128) & (p <= 191)).sum(), "in [192,1023]:", ((p >= 192) & (p <= 1023)).sum())

print("\n=== llama_teacher prompt ===")
lt = os.path.expanduser("~/.cache/rlvr_tmp/shared/llama_teacher")
lp = np.load(os.path.join(lt, "prompt.npy"))
print("  prompt min/max/unique:", lp.min(), lp.max(), len(np.unique(lp)))

print("\n=== Inspecting rollout caches (keys & metadata ONLY, no 0-127 or >=1152 content) ===")
for fn in [
    "results/adapters_v2/7b_1.7b/cache_rollouts_student_s42_m2048.pt",
    "results/adapters_v2/7b_1.7b/cache_rollouts_student_s42_m2048_n1024.pt",
    "results/adapters_v2/7b_1.7b/cache_rollouts_student_s42_m2048_n4096.pt",
    "results/adapters_v2/7b_1.7b/cache_rollouts_after_p4_n1024_e3_s42_m2048_n1024.pt",
    "results/adapters_v2/7b_1.7b/cache_rollouts_teacher_f16_s42_m2048_n1024.pt",
]:
    if not os.path.exists(fn):
        continue
    d = torch.load(fn, map_location="cpu", weights_only=False)
    print(f"\nFile: {fn} (type={type(d).__name__})")
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, list):
                sample_t = type(v[0]).__name__ if len(v) else "empty"
                extra = ""
                if len(v) and isinstance(v[0], dict):
                    extra = f" keys={list(v[0].keys())}"
                print(f"  {k}: list len={len(v)} elem={sample_t}{extra}")
            elif isinstance(v, (torch.Tensor, np.ndarray)):
                print(f"  {k}: {type(v).__name__} shape={tuple(v.shape)} dtype={v.dtype}")
            else:
                print(f"  {k}: {type(v).__name__} = {str(v)[:120]}")
    elif isinstance(d, list):
        print(f"  len={len(d)}, elem0 type={type(d[0]).__name__}")
        if isinstance(d[0], dict):
            print(f"  elem0 keys={list(d[0].keys())}")
    del d

print("\n=== Inspecting c4_*.json ===")
for fn in ["c4_teacher_s42.json", "c4_sharpen_s42.json", "c4_shuffled_s42.json", "p4_n1024_e3_s42.json"]:
    fp = os.path.join("results/adapters_v2/7b_1.7b", fn)
    if os.path.exists(fp):
        with open(fp) as f:
            print(fn, "->", f.read()[:500])
