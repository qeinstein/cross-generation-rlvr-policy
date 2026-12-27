import json, os, collections

base = os.path.expanduser("~/.cache/rlvr_tmp/research_lane3")
for fn in [
    "g_student_s42_m2048_n1024.json",
    "g_student_s42_m2048_n4096.json",
    "g_after_p4_n1024_e3_s42_m2048_n1024.json",
    "g_teacher_f16_s42_m2048_n1024.json",
    "g_dev_student_1.7b.json",
    "g_d_qwen.json",
    "g_d_granite.json",
    "g_d_olmo.json",
    "g_d_smol.json",
    "g_d_stable.json",
]:
    fp = os.path.join(base, fn)
    if not os.path.exists(fp):
        continue
    with open(fp) as f:
        d = json.load(f)
    if isinstance(d, dict):
        keys = list(d.keys())[:10]
        print(f"{fn}: dict keys={keys}")
        for k in keys[:3]:
            v = d[k]
            if isinstance(v, list):
                print(f"   [{k}] list len={len(v)} sample_keys={list(v[0].keys()) if v and isinstance(v[0], dict) else type(v[0]).__name__}")
    elif isinstance(d, list):
        print(f"{fn}: list len={len(d)}")
        if d and isinstance(d[0], dict):
            print(f"   keys={list(d[0].keys())}")
            pidxs = [x.get("prompt_idx", x.get("idx", x.get("pidx", -1))) for x in d]
            c = collections.Counter(pidxs)
            print(f"   unique pidxs={len(c)}, min={min(pidxs)}, max={max(pidxs)}, counts_per_pidx={collections.Counter(c.values()).most_common(5)}")
            # Only compute stats on allowed split 192..1023 (or 128..1023)
            allowed = [x for x in d if isinstance(x.get("prompt_idx", x.get("idx", x.get("pidx", -1))), int) and 192 <= x.get("prompt_idx", x.get("idx", x.get("pidx", -1))) <= 1023]
            if allowed:
                ok_key = next((k for k in ["ok", "correct", "right", "boxed_ok"] if k in allowed[0]), None)
                if ok_key:
                    acc = sum(1 for x in allowed if x[ok_key]) / len(allowed)
                    print(f"   allowed [192..1023] n={len(allowed)}, {ok_key}={acc:.4f}")
