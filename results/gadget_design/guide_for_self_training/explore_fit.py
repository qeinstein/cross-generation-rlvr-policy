import json, os, collections, re
import numpy as np

base = os.path.expanduser("~/.cache/rlvr_tmp/research_lane3")

def load_fit(fn):
    d = json.load(open(os.path.join(base, fn)))
    # STRICTLY filter k in [192, 1023] (fit split only; never 0-127 or >=1152)
    return [o for o in d if 192 <= int(o.get("k", -1)) <= 1023]

st1 = load_fit("g_student_s42_m2048_n1024.json")
st4 = load_fit("g_student_s42_m2048_n4096.json")
aft = load_fit("g_after_p4_n1024_e3_s42_m2048_n1024.json")
tch = load_fit("g_teacher_f16_s42_m2048_n1024.json")

print(f"FIT [192..1023] counts: st1={len(st1)}, st4={len(st4)}, aft={len(aft)}, tch={len(tch)}")
for name, arr in [("student_n1024", st1), ("student_n4096", st4), ("after_p4 (+12 adapter)", aft), ("teacher_7B_RL", tch)]:
    ok = np.mean([o["ok"] for o in arr])
    boxed = np.mean([o["pred"] is not None for o in arr])
    lens = np.array([o["n"] for o in arr])
    trunc = np.mean(lens >= 2040)
    ok_given_box = np.mean([o["ok"] for o in arr if o["pred"] is not None])
    print(f"  {name:24s}: acc={ok*100:5.2f}%, boxed={boxed*100:5.2f}%, acc|box={ok_given_box*100:5.2f}%, trunc={trunc*100:4.2f}%, len_med={np.median(lens):.0f}, len_mean={np.mean(lens):.0f}")

# Check how many samples per problem we have across st1 + st4
by_id = collections.defaultdict(list)
for o in st1:
    by_id[o["id"]].append(o)
for o in st4:
    by_id[o["id"]].append(o)
counts = collections.Counter(len(v) for v in by_id.values())
print("\nSamples per problem in st1+st4 (fit split only):", counts.most_common(10))

# Also check id overlap between st1 and st4
ids1 = set(o["id"] for o in st1)
ids4 = set(o["id"] for o in st4)
print(f"Unique ids: st1={len(ids1)}, st4={len(ids4)}, overlap={len(ids1 & ids4)}")
# Check k distribution in st4
ks4 = collections.Counter(o["k"] for o in st4)
print("st4 samples per k (first 5):", ks4.most_common(5), "unique k in [192..1023]:", len(ks4))

# Check behavioral surface markers: student vs after_p4 vs teacher on fit split
def feats(o):
    t = o["text"]
    low = t.lower()
    lines = [l for l in t.splitlines() if l.strip()]
    return dict(
        ok=o["ok"],
        boxed=int(o["pred"] is not None),
        n=o["n"],
        trunc=int(o["n"] >= 2040),
        n_lines=len(lines),
        has_check=int(any(w in low for w in ["check", "verify", "double check", "confirm", "substitute", "plug"])),
        has_wait=int(any(w in low for w in ["wait", "actually", "hmm", "hold on", "oops", "mistake", "incorrect", "let's re", "re-check"])),
        has_step=int(any(w in low for w in ["step 1", "first,", "next,", "therefore", "thus,", "finally"])),
        has_case=int(any(w in low for w in ["case 1", "suppose", "assume", "consider"])),
        eq_count=t.count("="),
        eq_rate=t.count("=") / max(1, o["n"]),
        boxed_count=t.count("\\boxed"),
    )

print("\nBehavioral differences on FIT [192..1023]:")
for name, arr in [("student_n1024", st1), ("student_OK", [o for o in st1 if o["ok"]]), ("student_WRONG", [o for o in st1 if not o["ok"]]), ("after_p4", aft), ("teacher_7B_RL", tch)]:
    fs = [feats(o) for o in arr]
    keys = ["boxed", "trunc", "n", "n_lines", "has_check", "has_wait", "has_step", "has_case", "eq_rate", "boxed_count"]
    s = " | ".join(f"{k}={np.mean([f[k] for f in fs]):.3f}" for k in keys)
    print(f"  {name:14s}: {s}")
