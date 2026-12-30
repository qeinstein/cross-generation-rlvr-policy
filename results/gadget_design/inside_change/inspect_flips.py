import torch, numpy as np, os, re
from collections import Counter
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

def norm_ans(a): return re.sub(r"\s+", "", a) if a is not None else None

def load_dec(fname):
    d = torch.load(os.path.join(base_dir, fname), map_location="cpu", weights_only=False)
    out = {}
    for s in d["seqs"]:
        pidx = s["prompt_idx"]
        if 192 <= pidx < 1024:
            p_txt = tok.decode(s["ids"][:s["p_len"]].tolist(), skip_special_tokens=True)
            g_txt = tok.decode(s["ids"][s["p_len"]:].tolist(), skip_special_tokens=True)
            out[pidx] = (p_txt, g_txt, extract_boxed(g_txt))
    del d
    return out

stu = load_dec("cache_rollouts_student_s42_m2048_n1024.pt")
aft = load_dec("cache_rollouts_after_p4_n1024_e3_s42_m2048_n1024.pt")
tea = load_dec("cache_rollouts_teacher_f16_s42_m2048_n1024.pt")

shown = 0
for pidx in sorted(stu):
    sb, ab, tb = norm_ans(stu[pidx][2]), norm_ans(aft[pidx][2]), norm_ans(tea[pidx][2])
    if sb is not None and tb is not None and sb != tb and ab == tb:
        print(f"\n================ FIT PROBLEM {pidx} (stu={sb} -> aft={ab} == tea) ================")
        print("PROMPT:", stu[pidx][0][-300:].replace("\n", " "))
        print("--- STUDENT (first 600 chars) ---\n", stu[pidx][1][:600])
        print("--- AFTER_P4 (first 600 chars) ---\n", aft[pidx][1][:600])
        shown += 1
        if shown >= 4:
            break

# Also check top 30 greedy flip pairs (base_tok -> RL_tok) in qwen_teacher FIT split
qdir = "/home/fluxx/.cache/rlvr_tmp/shared/qwen_teacher"
prompt = np.load(os.path.join(qdir, "prompt.npy"))
off = np.load(os.path.join(qdir, "off.npy"))
top = np.load(os.path.join(qdir, "top.npy"))
host = np.load(os.path.join(qdir, "host.npy")).astype(np.float32)
shift = np.load(os.path.join(qdir, "shift.npy")).astype(np.float32) / 256.0
fit_idx = np.concatenate([np.arange(off[i], off[i+1]) for i, p in enumerate(prompt) if 192 <= p <= 1023])
rng = np.random.default_rng(1)
sub = rng.choice(fit_idx, size=100000, replace=False)
h_s = host[sub]; s_s = np.clip(shift[sub], -3.0, 3.0); t_s = top[sub]
a0 = np.argmax(h_s, axis=1)
a1 = np.argmax(h_s + s_s, axis=1)
flips = np.where(a0 != a1)[0]
pairs = Counter()
for i in flips:
    w0 = tok.decode([int(t_s[i, a0[i]])])
    w1 = tok.decode([int(t_s[i, a1[i]])])
    pairs[(w0, w1)] += 1
print("\n=== Top 30 greedy flip pairs (base -> RL) out of", len(flips), "flips ===")
for (w0, w1), c in pairs.most_common(30):
    print(f"  {repr(w0)} -> {repr(w1)}: {c}")
# Check fraction of flips accounted for by top-100 pairs vs long tail
top100 = sum(c for _, c in pairs.most_common(100))
print(f"Unique flip pairs: {len(pairs)}, top-100 pairs share: {100*top100/len(flips):.1f}%")
