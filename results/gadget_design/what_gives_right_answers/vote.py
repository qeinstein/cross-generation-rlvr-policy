"""Dev problems: is the adapter's gain what plain self-agreement already gives? Votes over plain answers (T 0.3,0.5,0.7: 12 per problem), and where the gain sits by plain success rate (split: 8 answers bin the problem, 4 others are the baseline)."""
import json, gzip, sys
from pathlib import Path
import numpy as np
sys.path[:0]=["/home/fluxx/Workspace/cross-generation-rlvr-policy"]
from src.eval_harness.verifiers import extract_boxed
from src.eval_harness.math_grader_v2 import math_answers_match_v2 as same
R=Path("/home/fluxx/Workspace/cross-generation-rlvr-policy/results/step1_teacher_eval")
def load(m,T,s=""):
    n=f"{m}__dev__simplerl__T{T}__s42{s}.json"; d=json.load(gzip.open(R/"generations"/(n+".gz"),"rt")); g=json.loads((R/"grades_v2"/n).read_text())["grades"]
    return [[(extract_boxed(x["text"]) if "\\boxed" in x["text"] else None) for x in r["samples"]] for r in d["rows"]], np.array(g,float)
def vote(ans, gr):
    """index of the biggest group; ties to the first"""
    groups=[]
    for i,a in enumerate(ans):
        if not a: continue
        for g in groups:
            if ans[g[0]]==a or same(ans[g[0]],a): g.append(i); break
        else: groups.append([i])
    if not groups: return 0.0, 0.0
    b=max(groups,key=len); return float(gr[b[0]]), len(b)/len(ans)
res={}
def pooled(m,Ts): 
    xs=[load(m,T) for T in Ts]; return [sum((x[0][i] for x in xs),[]) for i in range(300)], np.concatenate([x[1] for x in xs],1)
rng=np.random.default_rng(0); ix=rng.integers(0,300,(10000,300)); ci=lambda d:"[%.1f, %.1f]"%tuple(np.percentile(100*d[ix].mean(1),[2.5,97.5]))
M={"plain":"student_1.7b","sharpen":"student_1.7b+c4_sharpen_s42","shift(c4)":"student_1.7b+c4_teacher_s42","shift(p4)":"student_1.7b+p4_n1024_e3_s42","sft":"student_1.7b+d4_n1024_e3_s42"}
P={k:pooled(v,("0.3","0.5","0.7")) for k,v in M.items()}
V={}
for k,(a,g) in P.items():
    v=np.array([vote(a[i],g[i]) for i in range(300)]); V[k]=v; print(f"{k:10s} one answer {100*g.mean():.1f}  vote of 12 {100*v[:,0].mean():.1f}  any of 12 right {100*g.max(1).mean():.1f}  mean agreement {v[:,1].mean():.2f}")
for k in ("shift(c4)","shift(p4)"):
    d=P[k][1].mean(1)-V["plain"][:,0]; print(k,"one answer minus plain vote",round(100*d.mean(),1),ci(d)); d=V[k][:,0]-V["plain"][:,0]; print(k,"vote minus plain vote",round(100*d.mean(),1),ci(d))
pg=P["plain"][1]; lo=pg[:,4:].mean(1); base=pg[:,:4].mean(1)
print("\ngain by plain success (8 other plain answers)")
for k in ("sharpen","shift(c4)","shift(p4)","sft"):
    e=P[k][1].mean(1)-base
    for a,b in ((-1,0),(0,.25),(.25,.5),(.5,.75),(.75,.999),(.999,1)):
        m=(lo>a)&(lo<=b); print(f"  {k:10s} ({a:.2f},{b:.2f}] n={m.sum():3d} plain {100*base[m].mean():5.1f} arm {100*P[k][1][m].mean():5.1f} contributes {100*e[m].sum()/300:+.1f}")
