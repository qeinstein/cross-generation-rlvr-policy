import sys; sys.path[:0]=["scripts","."]
import numpy as np, gzip, json
from analyze_v2 import grade_file, audit
G=audit.OUT_DIR/"generations"
def m(a): return np.mean([[np.mean(x) for x in grade_file(G/f"student_1.7b+{a}_s42__dev__simplerl__T{t}__s42.json.gz")["grades"]] for t in (0.7,1.0)],0)
if __name__=="__main__":
    v={a:m(a) for a in ("port_m2048_c3","sft_lr1e-3","dpo_lr3e-4")}; idx=np.random.default_rng(0).integers(0,300,(10000,300))
    for a,b in (("port_m2048_c3","dpo_lr3e-4"),("port_m2048_c3","sft_lr1e-3"),("sft_lr1e-3","dpo_lr3e-4")):
        d=v[a]-v[b]; print(a,"-",b,round(100*d.mean(),1),np.round(np.percentile(100*d[idx].mean(1),[2.5,97.5]),1))
    for f in sorted(G.glob("*__confirm__*")):
        if f.name.startswith(("student_1.7b_","teacher_7b_")): g=grade_file(f); print(f.name[:60], round(100*np.mean([np.mean(x) for x in g["grades"]]),1),"cut",round(100*g["cut_off"],1))
    for t in ("0.7","1.0"):
        g=grade_file(G/f"teacher_7b__dev__simplerl__T{t}__s42.json.gz"); print("teacher dev",t,round(100*np.mean([np.mean(x) for x in g["grades"]]),1))
    for a in v:
        d=json.load(gzip.open(G/f"student_1.7b+{a}_s42__dev__simplerl__T1.0__s42.json.gz","rt")); s=[x for r in d["rows"] for x in r["samples"]]
        print(a,"mean tokens",round(np.mean([x["n_tokens"] for x in s])),"boxed",round(100*np.mean(["\\boxed" in x["text"] for x in s]),1))
