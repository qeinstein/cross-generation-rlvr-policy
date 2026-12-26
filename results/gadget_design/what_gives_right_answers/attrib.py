"""First-order effect on right answers of adding eps * (a part of the shift) to the plain model, from cached plain answers (T=1, top_p 0.95).
d/d eps E[R] = E[(R - b(problem)) * sum_t s_t],  s_t = part_t(y_t) - E_p~[part_t],  p~ = nucleus of the plain model. Unbiased for that intervention at eps -> 0.
Problems 128-1023 only. Points per unit eps (eps = 1 would be the whole part, if it were linear)."""
import json, sys, time
from pathlib import Path
import numpy as np
S=Path.home()/".cache/rlvr_tmp"; t0=time.time(); D=S/"shared"/"qwen_teacher"
L={k:np.load(D/f"{k}.npy",mmap_mode="r") for k in ("ids","idoff","off","plen","prompt","top","host","shift","ent")}
Lsh=np.load(S/"shared/llama_teacher/shift.npy",mmap_mode="r"); Lid=np.load(S/"shared/llama_teacher/ids.npy",mmap_mode="r"); same_ids=Lid.shape==L["ids"].shape and np.array_equal(Lid[:200000],L["ids"][:200000])
G={g["k"]:g for g in json.load(open(S/"research_lane3/g_student_s42_m2048_n1024.json"))}
names=json.load(open(S/"shared/student_token_bytes_hex.json")); names=[bytes.fromhex(n) if n else b"" for n in names]
A=[i for i,p in enumerate(L["prompt"]) if 128<=p<1024]; lens=np.diff(L["off"]); rows=np.concatenate([np.arange(L["off"][i],L["off"][i+1]) for i in A]); ans=np.repeat(np.arange(len(A)),lens[A]); pos=np.concatenate([np.arange(lens[i]) for i in A])
y=np.concatenate([L["ids"][L["idoff"][i]+L["plen"][i]:L["idoff"][i+1]] for i in A]); assert len(y)==len(rows)
lo,hi=rows[0],rows[-1]+1; sel=rows-lo; take=lambda a: np.asarray(a[lo:hi])[sel]
top=take(L["top"]); h=take(L["host"]).astype(np.float32); d=take(L["shift"]).astype(np.float32)/256; dl=take(Lsh).astype(np.float32)/256; ent=take(L["ent"])
p=np.exp(h); assert (np.diff(h,axis=1)<=1e-3).mean()>.99
before=np.cumsum(p,1)-p; nuc=before<0.95; q=p*nuc; q/=q.sum(1,keepdims=True); hit=(top==y[:,None])&nuc; inn=hit.any(1); print("answers",len(A),"places",len(y),"word inside nucleus",inn.mean().round(4),"llama on the same answers",same_ids,round(time.time()-t0),"s",flush=True)
n=len(A); ok=np.array([G[L["prompt"][i]]["ok"] for i in A],float); glen=np.array([G[L["prompt"][i]]["n"] for i in A]); box=np.array(["\\boxed" in G[L["prompt"][i]]["text"] for i in A])
cut=(glen>=2048)&(ok==0); nob=(~box)&(~cut)&(ok==0); bw=box&(~cut)&(ok==0); print("plain right",ok.mean().round(3),"cut",cut.mean().round(3),"no box",nob.mean().round(3),"boxed wrong",bw.mean().round(3))
lev=np.array([G[L["prompt"][i]]["level"][-1]+G[L["prompt"][i]]["type"][:4] for i in A])
X=np.stack([lev==u for u in np.unique(lev)],1).astype(float)
def resid(r):  # leave-one-out ridge baseline from level and subject only
    H=X@np.linalg.solve(X.T@X+3*np.eye(X.shape[1]),X.T); m=r.mean(); e=(r-m)-H@(r-m); return e/(1-np.diag(H))
Rs={"right":resid(ok),"cut":resid(cut.astype(float)),"no box":resid(nob.astype(float)),"boxed wrong":resid(bw.astype(float))}
rng=np.random.default_rng(0); draw=rng.integers(0,n,(4000,n)); W=np.stack([np.bincount(j,minlength=n) for j in draw]).astype(np.float32)/n
def score(part):  # part: places x 32
    c=(q*part).sum(1); s=np.where(inn,(part*hit).sum(1)-c,0.0); v=(q*part**2).sum(1)-c*c; return np.bincount(ans,s,n), np.bincount(ans,v,n).mean()
res={}
def show(name,part,full=False):
    z,v=score(part); o=[]
    for k in (Rs if full else ("right",)):
        e=100*Rs[k]*z; b=W@e.astype(np.float32); o.append((k,e.mean(),*np.percentile(b,[2.5,97.5])))
    res[name]={"nats":float(v/2),**{k:[float(a),float(l),float(u)] for k,a,l,u in o}}
    print(f"{name:38s} size {v/2:6.2f} nats/answer | "+" | ".join(f"{k} {a:+6.1f} [{l:.1f},{u:.1f}]" for k,a,l,u in o),flush=True); return z
hh=np.where(nuc,h,0)
print("\n-- checks"); show("sharpen: log p (1/T)",hh,True); zq=show("Qwen shift",d,True); show("Llama shift",dl,True)
g=np.random.default_rng(1); show("Qwen shift, places shuffled",d[g.permutation(len(d))])
c=(q*d).sum(1,keepdims=True); ch=(q*hh).sum(1,keepdims=True); beta=float((q*(d-c)*(hh-ch)).sum()/(q*(hh-ch)**2).sum()); print("beta",round(beta,3)); show("shift: sharpening part",beta*hh); show("shift minus sharpening",d-beta*hh,True)
# one push per word, cross-fitted over two halves of the answers
V=len(names)+1; half=ans%2; bw_part=np.zeros_like(d)
for k in (0,1):
    m=half==k; w=(q*(d-c))[m]; num=np.bincount(top[m].ravel(),w.ravel(),V); den=np.bincount(top[m].ravel(),q[m].ravel(),V); b=num/(den+5); bw_part[~m]=b[top[~m]]
show("one push per word",bw_part,True); show("shift minus one push per word",d-bw_part,True)
print("\n-- where in the answer (disjoint)")
for a,b in ((0,1),(1,10),(10,50),(50,200),(200,500),(500,5000)): show(f"places {a}-{b}",d*((pos>=a)&(pos<b))[:,None])
print("\n-- how unsure the plain model is (disjoint)")
en=-(q*np.where(nuc,np.log(np.maximum(q,1e-9)),0)).sum(1); two=en>0; qs=np.quantile(en[two],[0,.5,.8,.95,1]); 
for a,b,t in zip(qs[:-1],qs[1:],("lower half","50-80%","80-95%","top 5%")): show(f"entropy {t} of open places",d*(two&(en>=a)&(en<(b if b<qs[-1] else 99)))[:,None])
print("\n-- does the shift change the first choice?")
fl=(np.where(nuc,h+d,-99).argmax(1)!=0); print("share of places",fl.mean().round(4)); show("places where first choice changes",d*fl[:,None],True); show("all other places",d*(~fl)[:,None],True)
print("\n-- which words are pushed (disjoint by word)")
import re
def kind(b):
    s=b.decode("utf8","replace"); t=s.strip()
    if b=="" or s.startswith("<|"): return 0
    if any(ord(c)>0x2E7F for c in s) or "\ufffd" in s: return 1
    if re.search(r"boxed|answer|Answer|final|Therefore|Thus|Hence|conclu",s): return 2
    if t=="" : return 3
    if re.fullmatch(r"[*#`\-_:.,;!?$()\[\]\\{}|]+",t): return 3
    if re.search(r"python|def|import|print|code|Code|sympy|```",s): return 4
    if re.fullmatch(r"[\d]+",t): return 5
    if re.search(r"[=+*/^<>\\{}]",t): return 6
    if t[:1].isupper(): return 7
    return 8
K=np.array([kind(b) for b in names]+[0]); kt=K[top]
for k,t in enumerate(("stop signs","foreign or broken","answer words","layout: space, marks, $","code words","digits","maths signs","words with a capital","other words")): show(t,d*(kt==k),True)
json.dump(res,open(S/"dec26_C/attrib.json","w"),indent=1); print(round(time.time()-t0),"s")
