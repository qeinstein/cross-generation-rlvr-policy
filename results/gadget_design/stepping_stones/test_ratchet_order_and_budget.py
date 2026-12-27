import glob, json, math, os, re, sys
sys.path.insert(0, "/home/fluxx/Workspace/cross-generation-rlvr-policy")
import datasets, numpy as np, torch
from src.eval_harness.math_grader_v2 import grade_v2
from src.eval_harness.verifiers import extract_boxed

OUT_DIR = os.path.expanduser("~/.cache/rlvr_tmp/dec27_1")
SAFE_START, SAFE_END = 192, 1024

tok_hex = json.load(open(os.path.expanduser("~/.cache/rlvr_tmp/shared/student_token_bytes_hex.json")))
def decode_ids(ids):
    return b"".join(bytes.fromhex(tok_hex[i]) for i in ids if 0 <= i < len(tok_hex) and tok_hex[i] is not None).decode("utf-8", "replace")

d_t = torch.load("results/adapters_v2/7b_1.7b/cache_rollouts_teacher_f16_s42_m2048_n1024.pt", map_location="cpu", weights_only=False)
pids = d_t["problem_ids"][SAFE_START:SAFE_END]
t_seqs = [(decode_ids(s["ids"][s["p_len"]:]), s["g_len"]) for s in d_t["seqs"][SAFE_START:SAFE_END]]
del d_t

d_s = torch.load("results/adapters_v2/7b_1.7b/cache_rollouts_student_s42_m2048_n1024.pt", map_location="cpu", weights_only=False)
assert d_s["problem_ids"][SAFE_START:SAFE_END] == pids
s_seqs = [(decode_ids(s["ids"][s["p_len"]:]), s["g_len"]) for s in d_s["seqs"][SAFE_START:SAFE_END]]
del d_s

arrow = glob.glob(os.path.expanduser("~/.cache/huggingface/datasets/SevenAIGmbH___math-lighteval/default/0.0.0/*/math-lighteval-train.arrow"))[0]
math_ds = datasets.Dataset.from_file(arrow)

TRIVIAL = {"0", "1", "2", "3", "4", "5", "-1", "-2", "10", "100"}
FRAC_RE = re.compile(r"\\d?frac\{\s*(-?\d+)\s*\}\{\s*(-?\d+)\s*\}")
SIMPLE_FRAC_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+)\s*/\s*(\d+)(?![A-Za-z0-9_])")
SQRT_RE = re.compile(r"\\sqrt\{\s*(\d+)\s*\}")
INT_RE = re.compile(r"(?<![A-Za-z0-9_\\\.])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])")

def canon_frac(a, b):
    if b == 0: return None
    if b < 0: a, b = -a, -b
    g = math.gcd(abs(a), b)
    a //= g; b //= g
    return str(a) if b == 1 else f"{a}/{b}"

def strip_boxed(t):
    p = t.rfind("\\boxed")
    return t[:p] if p != -1 else t

def extract_ordered(text, exclude):
    if not text: return []
    n = len(text)
    found = []
    for m in FRAC_RE.finditer(text):
        v = canon_frac(int(m.group(1)), int(m.group(2)))
        if v and v not in TRIVIAL and v not in exclude: found.append((m.start()/n, v))
    for m in SIMPLE_FRAC_RE.finditer(text):
        v = canon_frac(int(m.group(1)), int(m.group(2)))
        if v and v not in TRIVIAL and v not in exclude: found.append((m.start()/n, v))
    for m in SQRT_RE.finditer(text):
        v = f"sqrt({int(m.group(1))})"
        if v not in exclude: found.append((m.start()/n, v))
    for m in INT_RE.finditer(text):
        raw = m.group(1)
        if len(raw) > 10: continue
        try:
            fv = float(raw)
            v = str(int(fv)) if fv.is_integer() else f"{fv:.6g}"
            if v not in TRIVIAL and v not in exclude: found.append((m.start()/n, v))
        except Exception: pass
    found.sort(key=lambda x: x[0])
    seen = set(); out = []
    for pos, v in found:
        if v not in seen:
            seen.add(v); out.append((pos, v))
    return out

def extract_rhs(text, exclude):
    if not text: return []
    n = len(text)
    found = []
    for eq in re.finditer(r"=", text):
        win = text[eq.end():eq.end()+28]
        cands = []
        m = FRAC_RE.match(win.lstrip())
        if m:
            v = canon_frac(int(m.group(1)), int(m.group(2)))
            if v: cands.append(v)
        m2 = SQRT_RE.match(win.lstrip())
        if m2: cands.append(f"sqrt({int(m2.group(1))})")
        m3 = re.match(r"\s*(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])", win)
        if m3 and len(m3.group(1)) <= 10:
            try:
                fv = float(m3.group(1))
                cands.append(str(int(fv)) if fv.is_integer() else f"{fv:.6g}")
            except Exception: pass
        for v in cands:
            if v not in TRIVIAL and v not in exclude:
                found.append((eq.start()/n, v)); break
    seen = set(); out = []
    for pos, v in found:
        if v not in seen:
            seen.add(v); out.append((pos, v))
    return out

# Check ordering consistency (Kendall-like pairwise order preservation) and hop-by-hop dropoff!
order_pairs_ok = 0; order_pairs_tot = 0
hop_hit_wins = {0: [0,0], 1: [0,0], 2: [0,0]} # hop_idx -> [hits, total]
hop_hit_fails = {0: [0,0], 1: [0,0], 2: [0,0]}
# Compare Teacher RL spine vs MATH official reference solution spine!
ref_hit_win = []; ref_hit_fail = []
t_hit_win = []; t_hit_fail = []

for i, pid in enumerate(pids):
    row = math_ds[int(pid.split("_")[-1])]
    ans = extract_boxed(row["solution"]) or ""
    excl = {v for _, v in extract_ordered(row["problem"], set())} | {v for _, v in extract_ordered(ans, set())} | TRIVIAL

    t_gen, t_glen = t_seqs[i]
    s_gen, s_glen = s_seqs[i]
    t_ok = grade_v2(t_gen, ans)
    s_ok = grade_v2(s_gen, ans)
    if not t_ok: continue

    t_rhs = extract_rhs(strip_boxed(t_gen), excl)
    t_spine = t_rhs if len(t_rhs) >= 2 else extract_ordered(strip_boxed(t_gen), excl)
    if len(t_spine) > 6:
        idxs = np.linspace(0, len(t_spine)-1, 6).round().astype(int)
        t_spine = [t_spine[k] for k in sorted(set(idxs))]
    if not t_spine: continue

    s_ord = extract_ordered(strip_boxed(s_gen), set())
    s_pos = {v: pos for pos, v in s_ord}
    spine_vals = [v for _, v in t_spine]

    # Order preservation across matched pairs in Student B
    matched_pos = [s_pos[v] for v in spine_vals if v in s_pos]
    for a in range(len(matched_pos)):
        for b in range(a+1, len(matched_pos)):
            order_pairs_tot += 1
            if matched_pos[a] < matched_pos[b]:
                order_pairs_ok += 1

    # Hop-by-hop hit rates (first 3 hops)
    d_hop = hop_hit_wins if s_ok else hop_hit_fails
    for h in range(min(3, len(spine_vals))):
        d_hop[h][1] += 1
        if spine_vals[h] in s_pos:
            d_hop[h][0] += 1

    # Also compare with MATH human reference solution spine
    r_rhs = extract_rhs(strip_boxed(row["solution"]), excl)
    r_spine = r_rhs if len(r_rhs) >= 2 else extract_ordered(strip_boxed(row["solution"]), excl)
    if r_spine:
        rv = [v for _, v in r_spine[:6]]
        rh = sum(1 for v in rv if v in s_pos) / len(rv)
        th = sum(1 for v in spine_vals if v in s_pos) / len(spine_vals)
        if s_ok: ref_hit_win.append(rh); t_hit_win.append(th)
        else: ref_hit_fail.append(rh); t_hit_fail.append(th)

res = {
    "pairwise_order_preservation": round(order_pairs_ok / max(1, order_pairs_tot), 4),
    "order_pairs_tot": order_pairs_tot,
    "hop_hit_rate_student_wins": {f"hop_{h}": round(v[0]/max(1,v[1]), 4) for h, v in hop_hit_wins.items()},
    "hop_hit_rate_student_fails": {f"hop_{h}": round(v[0]/max(1,v[1]), 4) for h, v in hop_hit_fails.items()},
    "teacher_rl_spine_vs_human_ref_spine": {
        "n_both_nonempty": len(t_hit_win) + len(t_hit_fail),
        "teacher_rl_win_hit_frac": round(float(np.mean(t_hit_win)), 4),
        "teacher_rl_fail_hit_frac": round(float(np.mean(t_hit_fail)), 4),
        "human_ref_win_hit_frac": round(float(np.mean(ref_hit_win)), 4),
        "human_ref_fail_hit_frac": round(float(np.mean(ref_hit_fail)), 4),
    },
}
with open(os.path.join(OUT_DIR, "ratchet_order_budget.json"), "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
