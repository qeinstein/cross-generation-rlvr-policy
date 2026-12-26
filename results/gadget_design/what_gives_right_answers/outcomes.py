"""Old 300 dev problems (not the closed 0-127, not the reserved 1152+): split each arm's answers into right / cut off / no box / boxed wrong. Paired intervals by problem."""
import json, gzip, glob, re, sys
from pathlib import Path
import numpy as np
R = Path("/home/fluxx/Workspace/cross-generation-rlvr-policy/results/step1_teacher_eval")
ARMS = {"plain":"student_1.7b","sharpen":"student_1.7b+c4_sharpen_s42","shuffled":"student_1.7b+c4_shuffled_s42","shift(c4)":"student_1.7b+c4_teacher_s42","shift(p4)":"student_1.7b+p4_n1024_e3_s42","sft(d4)":"student_1.7b+d4_n1024_e3_s42","llama shift":"student_1.7b+ll_port_s42","rast":"rast_7b_1.7b_float16","teacher":"teacher_7b"}
out = {}; keep = {}
for name, m in ARMS.items():
    for T in ("0.0","0.3","0.5","0.7","1.0"):
        fs = glob.glob(str(R/"generations"/f"{glob.escape(m)}__dev__simplerl__T{T}__s42.json.gz")) + glob.glob(str(R/"generations"/f"{glob.escape(m)}__dev__simplerl__T{T}__s42__lam1.json.gz"))
        if not fs: continue
        f = Path(fs[0]); g = R/"grades_v2"/f.name.replace(".json.gz",".json")
        if not g.exists(): print("no grades", f.name); continue
        G = json.loads(g.read_text()); d = json.load(gzip.open(f,"rt")); assert [r["id"] for r in d["rows"]] == G["ids"]
        rows = []
        for r, gr in zip(d["rows"], G["grades"]):
            s = r["samples"]; k = len(s)
            cut = [x["finish"]=="length" for x in s]; box = ["\\boxed" in x["text"] for x in s]
            rows.append([np.mean(gr), np.mean([c and not q for c,q in zip(cut,gr)]), np.mean([(not c) and (not b) and not q for c,b,q in zip(cut,box,gr)]), np.mean([(not c) and b and not q for c,b,q in zip(cut,box,gr)]), np.mean([x["n_tokens"] for x in s])])
        keep[name,T] = np.array(rows); ids = G["ids"]; keep["ids"] = keep.get("ids", ids); assert keep["ids"] == ids
        a = keep[name,T].mean(0); out[f"{name}|{T}"] = a.tolist()
        print(f"{name:12s} T{T} right {100*a[0]:5.1f} | cut {100*a[1]:4.1f} nobox {100*a[2]:4.1f} boxed-wrong {100*a[3]:5.1f} | tokens {a[4]:.0f}")
rng = np.random.default_rng(0); ix = rng.integers(0,300,(10000,300))
print("\narm minus plain at the same temperature: right / fewer cut / fewer no box / fewer boxed wrong")
for (n,T) in [k for k in keep if k!="ids" and k[0]!="plain"]:
    e = 100*(keep[n,T]-keep["plain",T])[:,:4]*np.array([1,-1,-1,-1]); q = np.percentile(e[ix].mean(1),[2.5,97.5],axis=0)
    print(f"{n:12s} T{T} "+" | ".join(f"{e[:,i].mean():+5.1f} [{q[0,i]:.1f},{q[1,i]:.1f}]" for i in range(4)))
json.dump(out, open(Path.home()/".cache/rlvr_tmp/dec26_C/outcomes.json","w"), indent=1)
