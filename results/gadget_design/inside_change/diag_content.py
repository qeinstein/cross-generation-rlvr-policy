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
    if idx == -1:
        return None
    i = idx + 7
    depth = 1
    while i < len(text) and depth > 0:
        if text[i] == "{": depth += 1
        elif text[i] == "}": depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[idx+7:i-1].strip()

def load_decoded(fname):
    d = torch.load(os.path.join(base_dir, fname), map_location="cpu", weights_only=False)
    out = {}
    for i in range(192, len(d["seqs"])):
        s = d["seqs"][i]
        pidx = s["prompt_idx"]
        if pidx < 192 or pidx >= 1024:
            continue
        gen_ids = s["ids"][s["p_len"]:].tolist()
        txt = tok.decode(gen_ids, skip_special_tokens=True)
        out[pidx] = (txt, len(gen_ids), extract_boxed(txt))
    del d
    return out

stu = load_decoded("cache_rollouts_student_s42_m2048_n1024.pt")
aft = load_decoded("cache_rollouts_after_p4_n1024_e3_s42_m2048_n1024.pt")
tea = load_decoded("cache_rollouts_teacher_f16_s42_m2048_n1024.pt")

common = sorted(set(stu) & set(aft) & set(tea))
print(f"Fit common problems: {len(common)}")

def norm_ans(a):
    if a is None: return None
    return re.sub(r"\s+", "", a)

# Use teacher's boxed answer as proxy reference (rough, just to see breakdown on fit split!)
s_box = sum(stu[i][2] is not None for i in common)
a_box = sum(aft[i][2] is not None for i in common)
t_box = sum(tea[i][2] is not None for i in common)

s_eq_t = sum(norm_ans(stu[i][2]) == norm_ans(tea[i][2]) and tea[i][2] is not None for i in common)
a_eq_t = sum(norm_ans(aft[i][2]) == norm_ans(tea[i][2]) and tea[i][2] is not None for i in common)

# Breakdown of flips from stu != tea to aft == tea
gain_from_nobox = 0
gain_from_wrongbox = 0
loss_to_nobox = 0
loss_to_wrongbox = 0
for i in common:
    tb = norm_ans(tea[i][2])
    if tb is None: continue
    sb = norm_ans(stu[i][2])
    ab = norm_ans(aft[i][2])
    if sb != tb and ab == tb:
        if sb is None: gain_from_nobox += 1
        else: gain_from_wrongbox += 1
    elif sb == tb and ab != tb:
        if ab is None: loss_to_nobox += 1
        else: loss_to_wrongbox += 1

print(f"Boxed rate: student={100*s_box/len(common):.1f}%, after_p4={100*a_box/len(common):.1f}%, teacher={100*t_box/len(common):.1f}%")
print(f"Exact-match w/ teacher boxed: student={100*s_eq_t/len(common):.1f}%, after_p4={100*a_eq_t/len(common):.1f}% (net +{100*(a_eq_t-s_eq_t)/len(common):.1f} pp)")
print(f"Flips (stu->aft vs teacher): +{gain_from_nobox} from no-box, +{gain_from_wrongbox} from wrong-box; -{loss_to_nobox} to no-box, -{loss_to_wrongbox} to wrong-box")

# Behavioral features comparison
pats = {
    "verify/check": r"\b(check|verify|double-check|confirm|let's check|checking)\b",
    "backtrack/wait": r"\b(wait|however|actually|mistake|oops|incorrect|hold on|re-evaluate|instead)\b",
    "step_struct": r"(\bStep \d|\n\d+\.|\*\*Step)",
    "latex_eq": r"(\\\[|\\begin\{align|\$\$)",
    "conclusion": r"\b(therefore|thus|hence|finally|conclude|in conclusion)\b",
    "let_open": r"^(Let|To|We|First|Given)\b",
}
for label, dic in [("student", stu), ("after_p4", aft), ("teacher", tea)]:
    stats = {}
    for pname, pat in pats.items():
        cnt = sum(bool(re.search(pat, dic[i][0], re.I)) for i in common)
        stats[pname] = round(100 * cnt / len(common), 1)
    # Count average paragraphs/newlines
    nls = np.mean([dic[i][0].count("\n") for i in common])
    eqs = np.mean([dic[i][0].count("=") for i in common])
    print(f"[{label}] avg_newlines={nls:.1f}, avg_='='={eqs:.1f}, rates(%)={stats}")

# Inspect qwen_teacher KL breakdown by token category on FIT problems (192..1023 ONLY!)
qdir = "/home/fluxx/.cache/rlvr_tmp/shared/qwen_teacher"
prompt = np.load(os.path.join(qdir, "prompt.npy"))
off = np.load(os.path.join(qdir, "off.npy"))
top = np.load(os.path.join(qdir, "top.npy"))
host = np.load(os.path.join(qdir, "host.npy")).astype(np.float32) / 256.0
shift = np.load(os.path.join(qdir, "shift.npy")).astype(np.float32) / 256.0
ent = np.load(os.path.join(qdir, "ent.npy")).astype(np.float32)

# Check host dtype / scaling!
host_raw = np.load(os.path.join(qdir, "host.npy"))
print("\nhost.npy dtype/min/max:", host_raw.dtype, host_raw[:100].min(), host_raw[:100].max())
if host_raw.dtype == np.float16 or host_raw.dtype == np.float32:
    host = host_raw.astype(np.float32)
else:
    host = host_raw.astype(np.float32) / 256.0

# Build fit mask (192 <= prompt <= 1023)
fit_idx = []
for seq_i, pidx in enumerate(prompt):
    if 192 <= pidx <= 1023:
        fit_idx.append(np.arange(off[seq_i], off[seq_i+1]))
fit_idx = np.concatenate(fit_idx)
print(f"qwen_teacher fit positions: {len(fit_idx)}")

# Subsample 100k fit positions for fast exact KL-by-category decomposition
rng = np.random.default_rng(0)
sub = rng.choice(fit_idx, size=min(100000, len(fit_idx)), replace=False)
h_sub = host[sub]
s_sub = np.clip(shift[sub], -3.0, 3.0)
t_sub = top[sub]

# Probabilities p0 and target q proportional to p0 * exp(shift)
p0 = np.exp(h_sub - h_sub.max(axis=1, keepdims=True))
p0 /= p0.sum(axis=1, keepdims=True)
lq = h_sub + s_sub
q = np.exp(lq - lq.max(axis=1, keepdims=True))
q /= q.sum(axis=1, keepdims=True)
# Per-position KL(q || p0) and per-token contribution q_k * (log q_k - log p0_k)
kl_pos = (q * (np.log(q + 1e-12) - np.log(p0 + 1e-12))).sum(axis=1)
print(f"Mean KL(q||p0) on fit sample: {kl_pos.mean():.4f} nats")

# Classify top-10k frequent tokens in t_sub
uniq_toks = np.unique(t_sub)
cat_map = {}
for tid in uniq_toks:
    s_txt = tok.decode([int(tid)])
    st = s_txt.strip()
    if s_txt.strip() == "" and "\n" in s_txt:
        cat = "newline/ws"
    elif st == "":
        cat = "space"
    elif re.fullmatch(r"[0-9]+", st):
        cat = "digits"
    elif re.fullmatch(r"[+\-*/=<>^_{}()\[\]\\|.,:;!?$]+", st) or "\\" in st:
        cat = "math_sym/latex"
    elif st.lower() in {"to", "let", "so", "thus", "therefore", "hence", "since", "because", "now", "next", "then", "first", "second", "third", "finally", "step", "we", "wait", "however", "but", "check", "verify", "if", "for", "given", "note", "notice", "substitute", "solve", "simplify", "expand", "factor", "combine", "divide", "multiply", "add", "subtract"}:
        cat = "reasoning/discourse"
    elif re.fullmatch(r"[A-Za-z]", st):
        cat = "single_var"
    else:
        cat = "other_word"
    cat_map[int(tid)] = cat

# Attribute each position's KL to the category of the argmax(q) token and to signed mass move
kl_by_topq_cat = Counter()
kl_by_tok_abs_shift = Counter()
for i in range(len(sub)):
    k_best = int(np.argmax(q[i]))
    c_best = cat_map[int(t_sub[i, k_best])]
    kl_by_topq_cat[c_best] += float(kl_pos[i])
    # Per-token weighted squared shift (Fisher approx: p0*(1-p0)*s^2 or q*|log q/p0|)
    for k in range(8):
        tid = int(t_sub[i, k])
        contrib = float(q[i, k] * abs(np.log(q[i, k] + 1e-12) - np.log(p0[i, k] + 1e-12)))
        kl_by_tok_abs_shift[cat_map[tid]] += contrib

tot_kl = sum(kl_by_topq_cat.values())
print("KL by winning-token category (%):", {k: round(100*v/tot_kl, 1) for k, v in kl_by_topq_cat.most_common()})
tot_abs = sum(kl_by_tok_abs_shift.values())
print("Weighted |log(q/p0)| by token category (%):", {k: round(100*v/tot_abs, 1) for k, v in kl_by_tok_abs_shift.most_common()})

# Also check how much KL occurs at positions where argmax(q) != argmax(p0) (DECISION FLIPS!)
flip_mask = np.argmax(q, axis=1) != np.argmax(p0, axis=1)
print(f"Greedy flip rate (argmax q != argmax p0): {100*flip_mask.mean():.2f}% of all tokens; holds {100*kl_pos[flip_mask].sum()/kl_pos.sum():.1f}% of total KL")
flip_cats = Counter()
for i in np.where(flip_mask)[0]:
    c1 = cat_map[int(t_sub[i, np.argmax(p0[i])])]
    c2 = cat_map[int(t_sub[i, np.argmax(q[i])])]
    flip_cats[(c1, c2)] += 1
print("Top 12 greedy flip transitions (base -> RL):", flip_cats.most_common(12))
