"""Dev problems: is the adapter's gain what plain self-agreement already gives? Votes over plain answers (T 0.3,0.5,0.7: 12 per problem), and where the gain sits by plain success rate (split: 8 answers bin the problem, 4 others are the baseline)."""
import json, gzip, sys
from pathlib import Path
import numpy as np
sys.path[:0]=["/home/fluxx/Workspace/cross-generation-rlvr-policy"]
from src.eval_harness.verifiers import extract_boxed
from src.eval_harness.math_grader_v2 import math_answers_match_v2 as same
R=Path("/home/fluxx/Workspace/cross-generation-rlvr-policy/results/step1_teacher_eval")
def load(m,T,s=""):
    n=f"{m}__dev__simplerl__T{T}__s42{"__lam1" if m.startswith("rast") else ""}.json"; d=json.load(gzip.open(R/"generations"/(n+".gz"),"rt")); g=json.loads((R/"grades_v2"/n).read_text())["grades"]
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
M={"plain":"student_1.7b","shuffled":"student_1.7b+c4_shuffled_s42","sharpen":"student_1.7b+c4_sharpen_s42","p3 lr1 e12":"student_1.7b+p3_lr1e-3_e12_s42","p3 lr1 e12 tf32":"student_1.7b+p3_lr1e-3_e12_tf32_s42","p3 lr2 e12 tf32":"student_1.7b+p3_lr2e-3_e12_tf32_s42","shift(c4)":"student_1.7b+c4_teacher_s42","shift(p4)":"student_1.7b+p4_n1024_e3_s42","sft":"student_1.7b+d4_n1024_e3_s42","rast (full shift)":"rast_7b_1.7b_float16"}
P={k:pooled(v,("0.3","0.5","0.7")) for k,v in M.items()}; V={k:np.array([vote(a[i],g[i]) for i in range(300)])[:,0] for k,(a,g) in P.items()}
pg=P["plain"][1]; res={}
# the free vote uses 8 plain answers, the plain baseline the other 4 (all three rotations averaged), so that one answer is not counted on both sides
rot=[(list(range(4*r,4*r+4)),[j for j in range(12) if j//4!=r]) for r in range(3)]; v8=np.stack([[vote([P["plain"][0][i][j] for j in o],pg[i][o])[0] for i in range(300)] for _,o in rot]); b4=np.stack([pg[:,s].mean(1) for s,_ in rot])
print(f"plain: vote of 8 {100*v8.mean():.1f}; one answer where that vote is right {100*(b4*v8).sum()/v8.sum():.1f}, wrong {100*(b4*(1-v8)).sum()/(1-v8).sum():.1f}")
for k in M:
    one=P[k][1].mean(1); good=((one-b4)*v8).mean(0); bad=((one-b4)*(1-v8)).mean(0); d=V[k]-V["plain"]; e=one-V["plain"]
    res[k]=dict(one=one.mean(),vote=V[k].mean(),gain_vote_right=good.mean(),gain_vote_wrong=bad.mean())
    print(f"{k:18s} one {100*one.mean():5.1f} vote {100*V[k].mean():5.1f} | gain where plain vote right {100*good.mean():+5.1f} {ci(good)}, wrong {100*bad.mean():+5.1f} {ci(bad)} | one minus plain vote {100*e.mean():+5.1f} {ci(e)} | vote minus plain vote {100*d.mean():+5.1f} {ci(d)}",flush=True)
json.dump(res,open(Path(__file__).parent/"vote2.json","w"),indent=1)
