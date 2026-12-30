import torch, numpy as np, os, re
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(
    "/home/fluxx/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B-Base/snapshots/ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
    local_files_only=True,
)
base_dir = "/home/fluxx/Workspace/cross-generation-rlvr-policy/results/adapters_v2/7b_1.7b"

def extract_boxed(text):
    idx = text.rfind("\\boxed{")
    if idx == -1: return None
    i, depth = idx + 7, 1
    while i < len(text) and depth > 0:
        if text[i] == "{": depth += 1
        elif text[i] == "}": depth -= 1
        i += 1
    return text[idx+7:i-1].strip() if depth == 0 else None

def norm_ans(a):
    if a is None: return None
    a = re.sub(r"\s+|\\circ|\^\\circ", "", a)
    return a

def load_dec(fname):
    d = torch.load(os.path.join(base_dir, fname), map_location="cpu", weights_only=False)
    out = {}
    for s in d["seqs"]:
        pidx = s["prompt_idx"]
        if 192 <= pidx < 1024:
            g_txt = tok.decode(s["ids"][s["p_len"]:].tolist(), skip_special_tokens=True)
            out[pidx] = (g_txt, len(s["ids"]) - s["p_len"], extract_boxed(g_txt))
    del d
    return out

stu = load_dec("cache_rollouts_student_s42_m2048_n1024.pt")
aft = load_dec("cache_rollouts_after_p4_n1024_e3_s42_m2048_n1024.pt")
tea = load_dec("cache_rollouts_teacher_f16_s42_m2048_n1024.pt")

def is_clean_english(txt, L):
    non_ascii = sum(ord(c) > 127 for c in txt)
    return L >= 40 and L < 2040 and (non_ascii / max(1, len(txt))) < 0.05

clean_stu = [i for i in stu if is_clean_english(stu[i][0], stu[i][1]) and stu[i][2] not in (None, "")]
dirty_stu = [i for i in stu if i not in clean_stu]
print(f"Total fit={len(stu)}: student clean_boxed={len(clean_stu)} ({100*len(clean_stu)/len(stu):.1f}%), dirty/nobox/short/cutoff={len(dirty_stu)} ({100*len(dirty_stu)/len(stu):.1f}%)")

for label, idxs in [("ALL fit", list(stu.keys())), ("Clean-boxed student subset", clean_stu), ("Dirty/nobox student subset", dirty_stu)]:
    s_ok = sum(norm_ans(stu[i][2]) == norm_ans(tea[i][2]) and tea[i][2] not in (None, "") for i in idxs)
    a_ok = sum(norm_ans(aft[i][2]) == norm_ans(tea[i][2]) and tea[i][2] not in (None, "") for i in idxs)
    print(f"  [{label}] n={len(idxs)}: stu==tea {100*s_ok/len(idxs):.1f}% -> aft==tea {100*a_ok/len(idxs):.1f}% (delta +{100*(a_ok-s_ok)/len(idxs):.1f} pp)")

# Look at 3 clean-student wrong -> after_p4 right examples to see what ACTUALLY changed in math reasoning!
shown = 0
for i in sorted(clean_stu):
    sb, ab, tb = norm_ans(stu[i][2]), norm_ans(aft[i][2]), norm_ans(tea[i][2])
    if sb != tb and ab == tb and tb not in (None, ""):
        print(f"\n--- CLEAN MATH FIX prob {i}: stu={sb} (len={stu[i][1]}) -> aft={ab} (len={aft[i][1]}) ---")
        print("STU tail:", stu[i][0][-350:].replace("\n", " | "))
        print("AFT tail:", aft[i][0][-350:].replace("\n", " | "))
        shown += 1
        if shown >= 3: break
