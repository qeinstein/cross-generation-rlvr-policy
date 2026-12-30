"""attrib.py again with a baseline b(problem) from other models' results on the same problem (independent of the plain answer's words, so still unbiased), cross-fitted. Only the contrasts that matter."""
import re,sys
from pathlib import Path
src=open(Path(__file__).parent/"attrib.py").read(); head,tail=src.split('print("\\n-- checks")'); exec(head)
L3=S/"research_lane3"; ids=[G[L["prompt"][i]]["id"] for i in A]; F=[X]
for f in ("g_after_p4_n1024_e3_s42_m2048_n1024","g_d_qwen","g_d_granite","g_d_smol","g_d_olmo","g_d_stable","g_student_s123_m2048","g_student_s456_m2048"):
    m={}
    for g in json.load(open(L3/f"{f}.json")): m.setdefault(g["id"],[]).append(g)
    if f=="g_student_s42_m2048_n1024": continue
    have=np.array([i in m for i in ids],float); okk=np.array([np.mean([x["ok"] for x in m[i]]) if i in m else 0 for i in ids]); ln=np.array([np.log(np.mean([x.get("n",500) or 500 for x in m[i]])) if i in m else 0 for i in ids]); print(f,"covers",have.mean().round(2),"corr with right",np.corrcoef(okk[have>0],ok[have>0])[0,1].round(2) if have.sum()>5 else None); F+= [np.stack([have,okk,ln],1)] if have.sum()>50 else []
X=np.concatenate(F,1); X=(X-X.mean(0))/(X.std(0)+1e-9)
def resid(r):
    H=X@np.linalg.solve(X.T@X+60*np.eye(X.shape[1]),X.T); e=(r-r.mean())-H@(r-r.mean()); return e/(1-np.diag(H))
Rs={"right":resid(ok),"cut":resid(cut.astype(float)),"no box":resid(nob.astype(float)),"boxed wrong":resid(bw.astype(float))}; print("variance of 'right' left",round(Rs["right"].var()/ok.var(),2))
exec(tail_defs:=head[head.index("rng=np.random.default_rng(0); draw"):head.index("hh=np.where")] if "hh=np.where" in head else "")
hh=np.where(nuc,h,0); c=(q*d).sum(1,keepdims=True); ch=(q*hh).sum(1,keepdims=True); lh=hh-ch
# sharpening-like part: anything that depends only on the word's own probability (20 bins of log p), fitted on the other half
half=ans%2; b=np.clip((-h/0.25).astype(int),0,39); rank=np.zeros_like(d)
for k in (0,1):
    m=(half==k); w=q[m]; num=np.bincount(b[m].ravel(),(w*(d-c)[m]).ravel(),40); den=np.bincount(b[m].ravel(),w.ravel(),40); rank[~m]=(num/(den+1e-6))[b[~m]]
beta=float((q*(d-c)*lh).sum()/(q*lh**2).sum()); rest=d-beta*hh
print("\n-- totals"); show("sharpen: log p",hh,True); show("Qwen shift",d,True); show("Llama shift",dl,True)
show("part that is a function of p only",rank,True); show("shift minus that part",d-rank,True); show("sharpening part (beta %.2f)"%beta,beta*hh); show("shift minus sharpening",rest,True)
cl=(q*dl).sum(1,keepdims=True); bl=float((q*(dl-cl)*lh).sum()/(q*lh**2).sum()); print("Llama beta",round(bl,3)); show("Llama minus sharpening",dl-bl*hh,True)
def kinds():
    def kind(b):
        t=b.decode("utf8","replace").strip()
        return 0 if re.fullmatch(r"\d+",t) else 1 if t=="" or re.fullmatch(r"[*#`\-_:.,;!?$()\[\]\\{}|]+",t) else 2 if re.search(r"[=+*/^<>\\{}]",t) else 3
    return np.array([kind(b) for b in names]+[3])
kt=kinds()[top]; print("\n-- shift by kind of word, split into sharpening and the rest")
for k,t in enumerate(("digits","layout","maths signs","words")): show(t+": sharpening",beta*hh*(kt==k)); show(t+": rest",rest*(kt==k))
kp=(q*(kt==0)).sum(1)>0.5; show("rest, at places where a number comes next",rest*kp[:,None]); show("rest, first 50 places",rest*(pos<50)[:,None]); show("rest, after 50",rest*(pos>=50)[:,None])
print(round(time.time()-t0),"s")
