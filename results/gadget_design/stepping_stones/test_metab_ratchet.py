import glob
import gzip
import json
import math
import os
import re
import sys
import time
from collections import Counter
sys.path.insert(0, "/home/fluxx/Workspace/cross-generation-rlvr-policy")
import datasets
import numpy as np
import torch

from src.eval_harness.math_grader_v2 import grade_v2
from src.eval_harness.verifiers import extract_boxed

OUT_DIR = os.path.expanduser("~/.cache/rlvr_tmp/dec27_1")
os.makedirs(OUT_DIR, exist_ok=True)

t0 = time.time()

# 1. Load tokenizer byte map
tok_hex = json.load(open(os.path.expanduser("~/.cache/rlvr_tmp/shared/student_token_bytes_hex.json")))
def decode_ids(ids):
    b = b"".join(bytes.fromhex(tok_hex[i]) for i in ids if 0 <= i < len(tok_hex) and tok_hex[i] is not None)
    return b.decode("utf-8", errors="replace")

# 2. Load cached rollouts (one at a time, extract only safe fit split 192..1023!)
# NEVER touch 0..127 (closed test) or >=1152 (reserved).
SAFE_START, SAFE_END = 192, 1024

d_t = torch.load("results/adapters_v2/7b_1.7b/cache_rollouts_teacher_f16_s42_m2048_n1024.pt", map_location="cpu", weights_only=False)
teacher_pids = d_t["problem_ids"][SAFE_START:SAFE_END]
teacher_seqs = [
    (decode_ids(s["ids"][:s["p_len"]]), decode_ids(s["ids"][s["p_len"]:]), s["g_len"])
    for s in d_t["seqs"][SAFE_START:SAFE_END]
]
del d_t

d_s = torch.load("results/adapters_v2/7b_1.7b/cache_rollouts_student_s42_m2048_n1024.pt", map_location="cpu", weights_only=False)
student_pids = d_s["problem_ids"][SAFE_START:SAFE_END]
assert teacher_pids == student_pids, "Problem ID mismatch"
student_seqs = [
    (decode_ids(s["ids"][:s["p_len"]]), decode_ids(s["ids"][s["p_len"]:]), s["g_len"])
    for s in d_s["seqs"][SAFE_START:SAFE_END]
]
del d_s

# Also load student entropy from shared/qwen_teacher (fit split 192..1023) for confidence baseline AUC
qdir = os.path.expanduser("~/.cache/rlvr_tmp/shared/qwen_teacher")
q_prompt = np.load(os.path.join(qdir, "prompt.npy"))
q_off = np.load(os.path.join(qdir, "off.npy"))
q_ent = np.load(os.path.join(qdir, "ent.npy"))
# Map prompt index -> mean entropy
ent_by_idx = {}
for i in range(len(q_prompt)):
    pidx = int(q_prompt[i])
    if SAFE_START <= pidx < SAFE_END:
        s0, s1 = int(q_off[i]), int(q_off[i + 1])
        if s1 > s0:
            ent_by_idx[pidx] = float(np.mean(q_ent[s0:s1]))

# 3. Load MATH-train offline from local HF arrow cache
arrow_files = glob.glob(os.path.expanduser("~/.cache/huggingface/datasets/SevenAIGmbH___math-lighteval/default/0.0.0/*/math-lighteval-train.arrow"))
assert arrow_files, "math-lighteval-train.arrow not found"
math_ds = datasets.Dataset.from_file(arrow_files[0])
def get_item(pid: str):
    row_idx = int(pid.split("_")[-1])
    row = math_ds[row_idx]
    ans = extract_boxed(row["solution"]) or ""
    return {"question": row["problem"], "answer": ans, "level": row["level"], "type": row["type"]}

# 4. Canonical intermediate extractor (purely deterministic, prose-free!)
# Extracts non-trivial mathematical numbers / reduced fractions / simplified RHS values
# from equations and expressions, normalized to canonical string form.
TRIVIAL = {"0", "1", "2", "3", "4", "5", "-1", "-2", "10", "100"}

FRAC_RE = re.compile(r"\\d?frac\{\s*(-?\d+)\s*\}\{\s*(-?\d+)\s*\}")
SIMPLE_FRAC_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+)\s*/\s*(\d+)(?![A-Za-z0-9_])")
SQRT_RE = re.compile(r"\\sqrt\{\s*(\d+)\s*\}")
INT_RE = re.compile(r"(?<![A-Za-z0-9_\\\.])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])")

def canon_frac(a: int, b: int) -> str | None:
    if b == 0:
        return None
    if b < 0:
        a, b = -a, -b
    g = math.gcd(abs(a), b)
    a //= g
    b //= g
    if b == 1:
        return str(a)
    return f"{a}/{b}"

def strip_boxed(text: str) -> str:
    # Remove the final \boxed{...} region so we only inspect INTERMEDIATE steps
    pos = text.rfind("\\boxed")
    if pos != -1:
        return text[:pos]
    return text

def extract_ordered_intermediates(text: str, exclude_set: set[str]) -> list[tuple[float, str]]:
    """Return ordered list of (normalized_char_pos, canonical_value) for non-trivial intermediate values."""
    if not text:
        return []
    n = len(text)
    found = []
    # 1. LaTeX fractions
    for m in FRAC_RE.finditer(text):
        val = canon_frac(int(m.group(1)), int(m.group(2)))
        if val and val not in TRIVIAL and val not in exclude_set:
            found.append((m.start() / n, val))
    # 2. Slash fractions
    for m in SIMPLE_FRAC_RE.finditer(text):
        val = canon_frac(int(m.group(1)), int(m.group(2)))
        if val and val not in TRIVIAL and val not in exclude_set:
            found.append((m.start() / n, val))
    # 3. Sqrt integers
    for m in SQRT_RE.finditer(text):
        val = f"sqrt({int(m.group(1))})"
        if val not in exclude_set:
            found.append((m.start() / n, val))
    # 4. Numbers (integers/decimals) - filter out trivial small ints and huge digit strings
    for m in INT_RE.finditer(text):
        raw = m.group(1)
        if len(raw) > 10:
            continue
        # normalize -0 or trailing .0
        try:
            if "." in raw:
                fv = float(raw)
                val = str(int(fv)) if fv.is_integer() else f"{fv:.6g}"
            else:
                val = str(int(raw))
        except Exception:
            continue
        if val not in TRIVIAL and val not in exclude_set:
            found.append((m.start() / n, val))

    # Deduplicate keeping FIRST occurrence in order
    found.sort(key=lambda x: x[0])
    seen = set()
    ordered = []
    for pos, val in found:
        if val not in seen:
            seen.add(val)
            ordered.append((pos, val))
    return ordered

def extract_equation_rhs_intermediates(text: str, exclude_set: set[str]) -> list[tuple[float, str]]:
    """Stricter extractor: ONLY values immediately following '=' (derived results, not copied inputs)."""
    if not text:
        return []
    n = len(text)
    found = []
    # Look at short window after '='
    for eq in re.finditer(r"=", text):
        win = text[eq.end():eq.end() + 28]
        # Take the first canonical token in the window
        cands = []
        m = FRAC_RE.match(win.lstrip())
        if m:
            v = canon_frac(int(m.group(1)), int(m.group(2)))
            if v: cands.append(v)
        m2 = SQRT_RE.match(win.lstrip())
        if m2:
            cands.append(f"sqrt({int(m2.group(1))})")
        m3 = re.match(r"\s*(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])", win)
        if m3 and len(m3.group(1)) <= 10:
            raw = m3.group(1)
            try:
                fv = float(raw)
                v = str(int(fv)) if fv.is_integer() else f"{fv:.6g}"
                cands.append(v)
            except Exception:
                pass
        for v in cands:
            if v not in TRIVIAL and v not in exclude_set:
                found.append((eq.start() / n, v))
                break
    seen = set()
    ordered = []
    for pos, val in found:
        if val not in seen:
            seen.add(val)
            ordered.append((pos, val))
    return ordered

def auc_score(y_true, y_score):
    # Mann-Whitney U AUC without sklearn dependency
    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

# 5. Evaluate across all 832 fit-split problems
records = []
for local_i, pid in enumerate(teacher_pids):
    global_idx = SAFE_START + local_i
    it = get_item(pid)
    t_prompt, t_gen, t_glen = teacher_seqs[local_i]
    s_prompt, s_gen, s_glen = student_seqs[local_i]

    t_ok = bool(grade_v2(t_gen, it["answer"]))
    s_ok = bool(grade_v2(s_gen, it["answer"]))

    # Build exclusion set: numbers already in the problem text + canonical final answer
    prompt_vals = {v for _, v in extract_ordered_intermediates(it["question"], set())}
    ans_vals = {v for _, v in extract_ordered_intermediates(str(it["answer"]), set())}
    exclude = prompt_vals | ans_vals | TRIVIAL

    # Extract intermediates from Teacher A's reasoning BEFORE \boxed{}
    t_body = strip_boxed(t_gen)
    t_inter_all = extract_ordered_intermediates(t_body, exclude)
    t_inter_rhs = extract_equation_rhs_intermediates(t_body, exclude)
    # Keep up to 6 evenly spaced RHS intermediates (or all-intermediates fallback if <2 RHS)
    t_spine = t_inter_rhs if len(t_inter_rhs) >= 2 else t_inter_all
    if len(t_spine) > 6:
        idxs = np.linspace(0, len(t_spine) - 1, 6).round().astype(int)
        t_spine = [t_spine[k] for k in sorted(set(idxs))]

    # Check Student B's body (BEFORE \boxed{}) and FIRST HALF (50%) and FIRST QUARTER (25%)
    s_body = strip_boxed(s_gen)
    s_vals_full = {v for _, v in extract_ordered_intermediates(s_body, set())}
    s_vals_50 = {v for _, v in extract_ordered_intermediates(s_body[:len(s_body) // 2], set())}
    s_vals_75 = {v for _, v in extract_ordered_intermediates(s_body[:(3 * len(s_body)) // 4], set())}
    s_ordered_full = extract_ordered_intermediates(s_body, set())
    s_pos_map = {v: pos for pos, v in s_ordered_full}

    spine_vals = [v for _, v in t_spine]
    n_spine = len(spine_vals)
    hits_full = [v for v in spine_vals if v in s_vals_full]
    hits_50 = [v for v in spine_vals if v in s_vals_50]
    hits_75 = [v for v in spine_vals if v in s_vals_75]

    # Longest matched prefix / last matched position in student trace
    hit_positions = [s_pos_map[v] for v in hits_full if v in s_pos_map]
    last_hit_pos = max(hit_positions) if hit_positions else 0.0
    first_hit_pos = min(hit_positions) if hit_positions else 1.0

    # Also check how many intermediates appear in Student B's trace if we only pick Teacher A's FIRST 2 checkpoints
    m1_hit_50 = (spine_vals[0] in s_vals_50) if n_spine >= 1 else False
    m1_hit_full = (spine_vals[0] in s_vals_full) if n_spine >= 1 else False

    records.append({
        "pid": pid,
        "idx": global_idx,
        "t_ok": t_ok,
        "s_ok": s_ok,
        "t_glen": t_glen,
        "s_glen": s_glen,
        "n_spine": n_spine,
        "spine": spine_vals,
        "hit_frac_full": len(hits_full) / n_spine if n_spine > 0 else None,
        "hit_frac_75": len(hits_75) / n_spine if n_spine > 0 else None,
        "hit_frac_50": len(hits_50) / n_spine if n_spine > 0 else None,
        "any_hit_full": len(hits_full) > 0 if n_spine > 0 else None,
        "any_hit_50": len(hits_50) > 0 if n_spine > 0 else None,
        "m1_hit_50": m1_hit_50,
        "m1_hit_full": m1_hit_full,
        "last_hit_pos": last_hit_pos,
        "first_hit_pos": first_hit_pos,
        "neg_ent": -ent_by_idx[global_idx] if global_idx in ent_by_idx else None,
        "q_len": len(it["question"]),
        "ans": str(it["answer"]),
        "level": it["level"],
        "s_vals_full": list(s_vals_full),
    })

# 6. Compute summary statistics on Teacher-solved problems with non-empty spine
n_all = len(records)
t_solved = [r for r in records if r["t_ok"]]
with_spine = [r for r in t_solved if r["n_spine"] > 0]
s_wins = [r for r in with_spine if r["s_ok"]]
s_fails = [r for r in with_spine if not r["s_ok"]]

# Q1: Cross-model recall (when Student B solves independently, does it hit Teacher A's intermediates?)
recall_any_win = np.mean([r["any_hit_full"] for r in s_wins])
recall_frac_win = np.mean([r["hit_frac_full"] for r in s_wins])
recall_any_fail = np.mean([r["any_hit_full"] for r in s_fails])
recall_frac_fail = np.mean([r["hit_frac_full"] for r in s_fails])

# Q2: Predictive power (AUC & conditional win rate) BEFORE \boxed{}, at 75%, and at 50% prefix!
y_true = [1 if r["s_ok"] else 0 for r in with_spine]
auc_full = auc_score(y_true, [r["hit_frac_full"] for r in with_spine])
auc_75 = auc_score(y_true, [r["hit_frac_75"] for r in with_spine])
auc_50 = auc_score(y_true, [r["hit_frac_50"] for r in with_spine])

# Compare against model's own confidence (-mean entropy) on the exact same subset where available
with_ent = [r for r in with_spine if r["neg_ent"] is not None]
auc_ent = auc_score([1 if r["s_ok"] else 0 for r in with_ent], [r["neg_ent"] for r in with_ent])
# Combined score (z-scored hit_frac_full + neg_ent)
hf_arr = np.array([r["hit_frac_full"] for r in with_ent])
ne_arr = np.array([r["neg_ent"] for r in with_ent])
comb = (hf_arr - hf_arr.mean()) / (hf_arr.std() + 1e-8) + (ne_arr - ne_arr.mean()) / (ne_arr.std() + 1e-8)
auc_comb = auc_score([1 if r["s_ok"] else 0 for r in with_ent], comb.tolist())

# Conditional win rates at 50% prefix (early-abort ratchet!) and full body
hit50_yes = [r["s_ok"] for r in with_spine if r["any_hit_50"]]
hit50_no = [r["s_ok"] for r in with_spine if not r["any_hit_50"]]
hitfull_yes = [r["s_ok"] for r in with_spine if r["any_hit_full"]]
hitfull_no = [r["s_ok"] for r in with_spine if not r["any_hit_full"]]
# High-hit (>=50% of spine matched) vs zero-hit
hit_ge50 = [r["s_ok"] for r in with_spine if r["hit_frac_full"] >= 0.5]
hit_eq0 = [r["s_ok"] for r in with_spine if r["hit_frac_full"] == 0.0]

# Q3: Partial progress inside Student B's FAILED rollouts (where Teacher A succeeded!)
# How often does a failed Student B rollout STILL hit >=1 intermediate before failing?
fail_partial_rate = np.mean([r["any_hit_full"] for r in s_fails])
fail_partial_positions = [r["last_hit_pos"] for r in s_fails if r["any_hit_full"]]
mean_saved_prefix_in_fails = float(np.mean(fail_partial_positions)) if fail_partial_positions else 0.0
# Mean generation lengths
mean_s_len_win = float(np.mean([r["s_glen"] for r in s_wins]))
mean_s_len_fail = float(np.mean([r["s_glen"] for r in s_fails]))

# Null control: match Student B's rollout against a DIFFERENT problem's spine (cyclic shift)
null_hits = []
for idx_r, r in enumerate(with_spine):
    other = with_spine[(idx_r + 17) % len(with_spine)]
    sv = set(r["s_vals_full"])
    nh = [v for v in other["spine"] if v in sv]
    null_hits.append(len(nh) / len(other["spine"]))
auc_null = auc_score(y_true, null_hits)

# Hard problems subset (Level 4 and Level 5)
hard = [r for r in with_spine if r["level"] in ("Level 4", "Level 5")]
hard_y = [1 if r["s_ok"] else 0 for r in hard]
hard_wins = [r for r in hard if r["s_ok"]]
hard_fails = [r for r in hard if not r["s_ok"]]

# Q4: Exact compressed file size of our .metab format (problems + answers + spines)
# Build real gzipped JSONL payload for the 832 problems and extrapolate to 1,983 problems
metab_payload = []
zip_floor_payload = []
for r in records:
    it = get_item(r["pid"])
    zip_floor_payload.append({"q": it["question"], "a": r["ans"]})
    metab_payload.append({"q": it["question"], "a": r["ans"], "m": r["spine"] if r["t_ok"] else []})

floor_gz = gzip.compress(json.dumps(zip_floor_payload, separators=(",", ":")).encode("utf-8"), compresslevel=9)
metab_gz = gzip.compress(json.dumps(metab_payload, separators=(",", ":")).encode("utf-8"), compresslevel=9)
spine_only_gz = gzip.compress(json.dumps([x["m"] for x in metab_payload], separators=(",", ":")).encode("utf-8"), compresslevel=9)

with open(os.path.join(OUT_DIR, "sample_832.metab.gz"), "wb") as f:
    f.write(metab_gz)

scale_1983 = 1983.0 / n_all
summary = {
    "n_fit_split": n_all,
    "teacher_acc": float(np.mean([r["t_ok"] for r in records])),
    "student_acc": float(np.mean([r["s_ok"] for r in records])),
    "n_teacher_solved": len(t_solved),
    "n_teacher_solved_with_spine": len(with_spine),
    "spine_coverage_of_teacher_wins": len(with_spine) / max(1, len(t_solved)),
    "mean_spine_len": float(np.mean([r["n_spine"] for r in with_spine])),
    "Q1_cross_model_recall": {
        "student_win_any_hit_rate": float(recall_any_win),
        "student_win_mean_hit_frac": float(recall_frac_win),
        "student_fail_any_hit_rate": float(recall_any_fail),
        "student_fail_mean_hit_frac": float(recall_frac_fail),
    },
    "Q2_discrimination": {
        "auc_hit_frac_before_boxed": float(auc_full),
        "auc_hit_frac_first_75pct": float(auc_75),
        "auc_hit_frac_first_50pct": float(auc_50),
        "auc_null_mismatched_spine": float(auc_null),
        "null_mean_hit_frac": float(np.mean(null_hits)),
        "auc_student_confidence_neg_ent": float(auc_ent),
        "auc_combined_spine_plus_conf": float(auc_comb),
        "p_win_given_any_hit_full": float(np.mean(hitfull_yes)) if hitfull_yes else None,
        "p_win_given_zero_hit_full": float(np.mean(hitfull_no)) if hitfull_no else None,
        "p_win_given_hit_ge_50pct_spine": float(np.mean(hit_ge50)) if hit_ge50 else None,
        "p_win_given_any_hit_first_50pct_tokens": float(np.mean(hit50_yes)) if hit50_yes else None,
        "p_win_given_zero_hit_first_50pct_tokens": float(np.mean(hit50_no)) if hit50_no else None,
        "n_hit50_yes": len(hit50_yes),
        "n_hit50_no": len(hit50_no),
    },
    "Q2b_hard_level45": {
        "n_hard": len(hard),
        "student_acc_hard": float(np.mean(hard_y)) if hard_y else None,
        "auc_hit_frac_hard": float(auc_score(hard_y, [r["hit_frac_full"] for r in hard])) if hard else None,
        "auc_hit_frac_50pct_hard": float(auc_score(hard_y, [r["hit_frac_50"] for r in hard])) if hard else None,
        "win_any_hit_hard": float(np.mean([r["any_hit_full"] for r in hard_wins])) if hard_wins else None,
        "fail_any_hit_hard": float(np.mean([r["any_hit_full"] for r in hard_fails])) if hard_fails else None,
        "win_mean_hit_frac_hard": float(np.mean([r["hit_frac_full"] for r in hard_wins])) if hard_wins else None,
        "fail_mean_hit_frac_hard": float(np.mean([r["hit_frac_full"] for r in hard_fails])) if hard_fails else None,
    },
    "Q3_partial_progress_in_student_failures": {
        "n_student_fails_where_teacher_won_and_has_spine": len(s_fails),
        "frac_failed_traces_hitting_ge1_intermediate": float(fail_partial_rate),
        "mean_last_hit_char_pos_in_partial_fails": mean_saved_prefix_in_fails,
        "mean_student_tokens_win": mean_s_len_win,
        "mean_student_tokens_fail": mean_s_len_fail,
    },
    "Q4_file_size_bytes": {
        "floor_832_gz": len(floor_gz),
        "metab_832_gz": len(metab_gz),
        "spine_only_832_gz": len(spine_only_gz),
        "est_floor_1983_kb": round(len(floor_gz) * scale_1983 / 1024.0, 1),
        "est_metab_1983_kb": round(len(metab_gz) * scale_1983 / 1024.0, 1),
        "est_spine_overhead_1983_kb": round((len(metab_gz) - len(floor_gz)) * scale_1983 / 1024.0, 1),
    },
    "wall_sec": round(time.time() - t0, 2),
}

with open(os.path.join(OUT_DIR, "metab_ratchet_test.json"), "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
