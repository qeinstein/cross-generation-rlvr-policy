import json, os, re, collections
import numpy as np

base = os.path.expanduser("~/.cache/rlvr_tmp/research_lane3")
Q = os.path.expanduser("~/.cache/rlvr_tmp/shared/qwen_teacher")

# Inspect g_d_*.json IDs and map to k using g_student_s42_m2048_n1024.json
st1_all = json.load(open(os.path.join(base, "g_student_s42_m2048_n1024.json")))
id_to_k = {o["id"]: int(o["k"]) for o in st1_all}

def load_split(fn, lo, hi):
    d = json.load(open(os.path.join(base, fn)))
    out = []
    for o in d:
        k = int(o["k"]) if "k" in o else id_to_k.get(o["id"], -1)
        if lo <= k <= hi:
            o2 = dict(o)
            o2["_k"] = k
            out.append(o2)
    return out

# Strictly fit=192..1023, choice=128..191 (NEVER touch 0..127 or >=1152)
st1_fit = load_split("g_student_s42_m2048_n1024.json", 192, 1023)
st1_val = load_split("g_student_s42_m2048_n1024.json", 128, 191)
st4_fit = load_split("g_student_s42_m2048_n4096.json", 192, 1023)
st4_val = load_split("g_student_s42_m2048_n4096.json", 128, 191)
tch_fit = load_split("g_teacher_f16_s42_m2048_n1024.json", 192, 1023)
aft_fit = load_split("g_after_p4_n1024_e3_s42_m2048_n1024.json", 192, 1023)

fams = {}
for fam in ["qwen", "granite", "olmo", "smol", "stable"]:
    fams[fam] = load_split(f"g_d_{fam}.json", 128, 1023)
    ok1 = np.mean([o["ok"] for o in fams[fam]])
    ok2 = np.mean([o.get("ok2", o["ok"]) for o in fams[fam]])
    bx = np.mean([o["pred"] is not None for o in fams[fam]])
    print(f"g_d_{fam:7s} [128..1023] n={len(fams[fam])}: ok={ok1*100:5.2f}%, ok2(lenient)={ok2*100:5.2f}%, boxed={bx*100:5.1f}%")

# Tokenizer-free behavioral / structural / process features of a trace
def extract_behav(o):
    t = o["text"]
    low = t.lower()
    n_char = max(1, len(t))
    n_tok = max(1, o["n"])
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    n_lines = max(1, len(lines))
    # Repetition detector: fraction of unique 5-grams of words
    words = re.findall(r"[a-zA-Z0-9\\]+", low)
    n_words = max(1, len(words))
    if len(words) >= 5:
        ng = [tuple(words[i:i+5]) for i in range(len(words)-4)]
        uniq5 = len(set(ng)) / len(ng)
    else:
        uniq5 = 1.0
    # Non-ASCII fraction (language switching)
    non_ascii = sum(1 for c in t if ord(c) > 127) / n_char
    # Math structure features (tokenizer-free)
    n_eq = t.count("=")
    n_latex = t.count("\\(") + t.count("\\[") + t.count("$")
    n_num = len(re.findall(r"\b\d+\b", t))
    # Discourse / process markers
    has_step_hdr = len(re.findall(r"(?:^|\n)\s*(?:#{1,4}\s*)?(?:step\s*\d+|\d+\.)", low))
    has_concl = int(any(w in low[-300:] for w in ["therefore", "thus", "hence", "final answer", "so the answer", "\\boxed"]))
    has_check = int(any(w in low for w in ["check", "verify", "confirm", "substitute", "plug"]))
    has_hesit = int(any(w in low for w in ["wait", "actually", "hmm", "oops", "mistake", "incorrect"]))
    has_plan = int(any(w in low[:250] for w in ["to find", "to solve", "to determine", "we need to", "we will", "first,"]))
    boxed = int(o["pred"] is not None and len(str(o["pred"]).strip()) > 0)
    trunc = int(n_tok >= 2040)
    # Equation progression: equations in first half vs second half
    mid = len(t) // 2
    eq_h1 = t[:mid].count("=") / max(1, mid / 100.0)
    eq_h2 = t[mid:].count("=") / max(1, (len(t) - mid) / 100.0)
    # Line length mean & std
    llens = [len(l) for l in lines]
    llen_med = float(np.median(llens)) if llens else 0.0
    return np.array([
        np.log1p(n_tok),
        np.log1p(n_lines),
        uniq5,
        non_ascii,
        n_eq / (n_char / 100.0),
        n_latex / (n_char / 100.0),
        n_num / (n_char / 100.0),
        min(has_step_hdr, 10) / 10.0,
        has_concl,
        has_check,
        has_hesit,
        has_plan,
        boxed,
        trunc,
        eq_h1,
        eq_h2,
        np.log1p(llen_med),
    ], dtype=np.float64)

FEAT_NAMES = ["log_tok", "log_lines", "uniq5", "non_ascii", "eq_dens", "latex_dens", "num_dens",
              "step_hdr", "concl", "check", "hesit", "plan", "boxed", "trunc", "eq_h1", "eq_h2", "log_llen"]

def fit_logreg(X, y, l2=1.0):
    mu = X.mean(0); sd = X.std(0) + 1e-6
    Xn = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
    w = np.zeros(Xn.shape[1])
    for _ in range(40):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xn @ w, -20, 20)))
        H = (Xn * (p * (1 - p))[:, None]).T @ Xn + l2 * np.eye(len(w))
        H[0, 0] -= l2
        g = Xn.T @ (p - y) + l2 * w; g[0] -= l2 * w[0]
        w -= np.linalg.solve(H, g)
    return mu, sd, w

def score_logreg(X, model):
    mu, sd, w = model
    Xn = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
    return Xn @ w

def auc(s, y):
    s, y = np.asarray(s), np.asarray(y)
    p, q = s[y == 1], s[y == 0]
    if len(p) == 0 or len(q) == 0: return float("nan")
    return float(((p[:, None] > q).mean() + 0.5 * (p[:, None] == q).mean()))

# Train RL-vs-Base discriminator ONLY on (teacher_7B_RL = 1 vs student_base = 0) on FIT [192..1023]
# ZERO correctness labels!
X_rl = np.stack([extract_behav(o) for o in tch_fit])
X_bs = np.stack([extract_behav(o) for o in st1_fit])
X_tr = np.vstack([X_rl, X_bs])
y_tr = np.concatenate([np.ones(len(X_rl)), np.zeros(len(X_bs))])

# Variant 1: ALL features; Variant 2: NO length/boxed/trunc (pure reasoning process/structure!)
idx_no_fmt = [i for i, n in enumerate(FEAT_NAMES) if n not in ("log_tok", "log_lines", "boxed", "trunc", "concl")]
m_all = fit_logreg(X_tr, y_tr, l2=5.0)
m_nofmt = fit_logreg(X_tr[:, idx_no_fmt], y_tr, l2=5.0)

print("\n=== Top weights of RL-vs-Base behavioral discriminator (NO correctness labels!) ===")
for n, w in sorted(zip(FEAT_NAMES, m_all[2][1:]), key=lambda x: -abs(x[1]))[:10]:
    print(f"  {n:12s}: {w:+.3f}")

# Test 1: Within-problem pairwise accuracy on Qwen3-1.7B (st1 vs st4 when one is right and one is wrong!)
print("\n=== WITHIN-PROBLEM PAIRWISE SELECTION (st1 vs st4, 1 right vs 1 wrong, diff cancelled!) ===")
for split_name, a1, a2 in [("FIT 192..1023", st1_fit, st4_fit), ("CHOICE 128..191", st1_val, st4_val)]:
    d1 = {o["_k"]: o for o in a1}; d2 = {o["_k"]: o for o in a2}
    pairs_all = [(d1[k], d2[k]) for k in d1 if k in d2 and d1[k]["ok"] != d2[k]["ok"]]
    pairs_box = [(x, y) for x, y in pairs_all if (x["pred"] is not None) and (y["pred"] is not None)]
    for tag, ps in [("ALL disagreements", pairs_all), ("BOTH BOXED disagreements", pairs_box)]:
        if not ps: continue
        fa = np.stack([extract_behav(x) for x, _ in ps])
        fb = np.stack([extract_behav(y) for _, y in ps])
        y_is_a = np.array([x["ok"] == 1 for x, _ in ps])
        sa_all, sb_all = score_logreg(fa, m_all), score_logreg(fb, m_all)
        sa_nf, sb_nf = score_logreg(fa[:, idx_no_fmt], m_nofmt), score_logreg(fb[:, idx_no_fmt], m_nofmt)
        acc_all = np.mean((sa_all > sb_all) == y_is_a)
        acc_nf = np.mean((sa_nf > sb_nf) == y_is_a)
        acc_short = np.mean((np.array([x["n"] for x, _ in ps]) < np.array([y["n"] for _, y in ps])) == y_is_a)
        acc_box = np.mean(((np.array([x["pred"] is not None for x, _ in ps]).astype(int) - np.array([y["pred"] is not None for _, y in ps]).astype(int)) > 0) == y_is_a)
        # Also: boxed-first, then RL-behav vs boxed-first, then short!
        s_bx_rl_a = (fa[:, FEAT_NAMES.index("boxed")] * 100) + sa_nf
        s_bx_rl_b = (fb[:, FEAT_NAMES.index("boxed")] * 100) + sb_nf
        s_bx_sh_a = (fa[:, FEAT_NAMES.index("boxed")] * 100) - fa[:, FEAT_NAMES.index("log_tok")]
        s_bx_sh_b = (fb[:, FEAT_NAMES.index("boxed")] * 100) - fb[:, FEAT_NAMES.index("log_tok")]
        print(f"  {split_name:15s} | {tag:24s} (n={len(ps):3d}): RL_all={acc_all*100:5.1f}% | RL_nofmt={acc_nf*100:5.1f}% | free_short={acc_short*100:5.1f}% | box+RL_nf={np.mean((s_bx_rl_a>s_bx_rl_b)==y_is_a)*100:5.1f}% | box+short={np.mean((s_bx_sh_a>s_bx_sh_b)==y_is_a)*100:5.1f}%")

# Test 2: UNSEEN FAMILIES (g_d_granite, olmo, smol, stable) on 128..1023
print("\n=== UNSEEN FAMILIES [128..1023]: Does Qwen RL-vs-Base discriminator predict correctness (ok2 lenient)? ===")
for fam in ["qwen", "granite", "olmo", "smol", "stable"]:
    arr = fams[fam]
    X = np.stack([extract_behav(o) for o in arr])
    y2 = np.array([o.get("ok2", o["ok"]) for o in arr])
    y1 = np.array([o["ok"] for o in arr])
    bx = np.array([o["pred"] is not None for o in arr])
    s_all = score_logreg(X, m_all)
    s_nf = score_logreg(X[:, idx_no_fmt], m_nofmt)
    s_short = -X[:, FEAT_NAMES.index("log_tok")]
    print(f"  {fam:8s} ALL (ok2={y2.sum():3d}): RL_all={auc(s_all, y2):.3f} | RL_nofmt={auc(s_nf, y2):.3f} | free_short={auc(s_short, y2):.3f} | free_boxed={auc(bx, y2):.3f}")
    if y1[bx].sum() >= 5 and (1 - y1[bx]).sum() >= 5:
        print(f"  {fam:8s} BOX (ok1={y1[bx].sum():3d}): RL_all={auc(s_all[bx], y1[bx]):.3f} | RL_nofmt={auc(s_nf[bx], y1[bx]):.3f} | free_short={auc(s_short[bx], y1[bx]):.3f}")

# Test 3: Verify WHY shift_sum got AUC 0.63/0.74 in 3_CHECK (was it purely length?)
L = {k: np.load(os.path.join(Q, f"{k}.npy"), mmap_mode="r") for k in ("top", "host", "tbase", "trl", "ent", "off", "ids", "idoff", "plen", "prompt", "shift")}
prompts = np.array(L["prompt"])
st1_map = {o["_k"]: o for o in (st1_fit + st1_val)}
rows = []
for j, k in enumerate(prompts):
    k = int(k)
    if not (128 <= k <= 1023): continue
    s = slice(L["off"][j], L["off"][j+1])
    y = np.array(L["ids"][L["idoff"][j] + L["plen"][j]:L["idoff"][j+1]])
    T = len(y)
    top = np.array(L["top"][s]); hit = (top == y[:, None]); idx = hit.argmax(1); ok = hit.any(1); r = np.arange(T)
    sh = np.array(L["shift"][s], np.float32) / 256.0
    h = np.array(L["host"][s], np.float32)
    d = sh[r, idx] * ok
    dc = np.clip(d, -3, 3)
    hl = np.where(ok, h[r, idx], -12.0)
    rows.append((st1_map[k]["ok"], st1_map[k]["pred"] is not None, T, d.sum(), dc.sum(), dc.mean(), hl.sum(), hl.mean()))
R = np.array(rows)
print("\n=== Length-confound check on qwen_teacher [128..1023] (n=%d) ===" % len(R))
for name, col in [("short(-T)", -R[:,2]), ("shift_sum", R[:,3]), ("shift_clip_sum", R[:,4]), ("shift_clip_mean", R[:,5]), ("host_sum", R[:,6]), ("host_mean", R[:,7])]:
    corr_len = np.corrcoef(col, -R[:,2])[0, 1]
    print(f"  {name:16s}: corr_with_short={corr_len:+.3f} | AUC_all={auc(col, R[:,0]):.3f} | AUC_boxed={auc(col[R[:,1]==1], R[R[:,1]==1, 0]):.3f}")
