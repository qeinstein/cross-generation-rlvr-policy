# SPEC... : held-out score per temperature of any file set, with paired intervals of the best against REF specs
import sys; sys.path[:0]=["scripts","."]
import analyze_v2 as az, numpy as np, glob, re, os, json, gzip
STYLE=os.environ.get("STYLE","simplerl")
G="results/step1_teacher_eval/generations/"
if __name__=="__main__":
    best={}
    fs={s:sorted(f for f in glob.glob(G+f"{s}__dev__{STYLE}__T*__s42*.json.gz")) for s in sys.argv[1:]}
    from pathlib import Path
    az.grade_many(sorted({Path(f) for v in fs.values() for f in v}))
    ids=None
    for s,v in fs.items():
        o={}
        for f in v:
            t=re.search(r"__T([\d.]+)__",f)[1]; m,ids=az.matrix([Path(f)],ids); o[t]=m
        b=max(o,key=lambda t:round(float(o[t].mean()),9)); best[s]=o[b][0] if o[b].ndim>1 else o[b]
        cut={t:round(100*az.grade_file(Path(f))["cut_off"],1) for t,f in zip([re.search(r"__T([\d.]+)__",f)[1] for f in v],v)}
        print(f"{s:45s}"," ".join(f"{t}:{100*float(o[t].mean()):.1f}" for t in sorted(o)),"| best",b,"| cut",cut)
    rng=np.random.default_rng(0); idx=rng.integers(0,len(ids),(10000,len(ids)))
    for s in list(best)[2:]:
        for r in list(best)[:2]:
            d=best[s]-best[r]; q=np.percentile(d[idx].mean(1),[2.5,97.5])*100
            print(f"{s} - {r}: {100*d.mean():+.1f} [{q[0]:.1f}, {q[1]:.1f}]")
