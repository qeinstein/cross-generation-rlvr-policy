"""Dev problems, T 0.3/0.5/0.7. Does outward style explain the gain? (1) How style differs between arms. (2) Within a problem: are plain answers written in the adapter's style more often right?
(3) Reweight plain answers of a problem towards the adapter's style (classifier on style only, cross-fitted over problems) and read the accuracy: the share of the gain that style can carry IF style were the cause."""
import json,gzip,re
from pathlib import Path
import numpy as np
R=Path("/home/fluxx/Workspace/cross-generation-rlvr-policy/results/step1_teacher_eval"); M={"plain":"student_1.7b","sharpen":"student_1.7b+c4_sharpen_s42","shift(p4)":"student_1.7b+p4_n1024_e3_s42","shift(c4)":"student_1.7b+c4_teacher_s42","sft":"student_1.7b+d4_n1024_e3_s42"}
def feat(s):
    t=s["text"]; w=t.split(); o=w[0] if w else ""
    return [o=="To",o in("Let's","Let"),o.startswith("**") or o.startswith("#"),o in("Given","We"),np.log1p(s["n_tokens"]),t.count("\n\n")/max(len(w),1)*100,t.count("\\[")/max(len(w),1)*100,t.count("$")/max(len(w),1)*100,len(re.findall(r"^\s*\d+\.",t,re.M)),len(re.findall(r"[Ss]tep \d",t)),t.count("**")/max(len(w),1)*100,"```" in t or "python" in t,bool(re.search(r"\b([Vv]erify|[Cc]heck|[Ww]ait|recheck|correct)\b",t)),t.count("\\boxed"),"\\boxed" in t,"herefore" in t,s["finish"]=="length",bool(re.search(r"[\u3000-\u9fff]",t))]
N="opens To|opens Let|opens heading|opens Given/We|log tokens|blank lines|display maths|dollar|numbered|Step n|bold|code|check words|boxes|has box|therefore|cut off|Chinese".split("|")
F,Y={},{}
for k,m in M.items():
    f,y=[],[]
    for T in ("0.3","0.5","0.7"):
        n=f"{m}__dev__simplerl__T{T}__s42.json"; d=json.load(gzip.open(R/"generations"/(n+".gz"),"rt")); y.append(np.array(json.loads((R/"grades_v2"/n).read_text())["grades"],float)); f.append(np.array([[feat(s) for s in r["samples"]] for r in d["rows"]],float))
    F[k],Y[k]=np.concatenate(f,1),np.concatenate(y,1)
rng=np.random.default_rng(0); ix=rng.integers(0,300,(4000,300)); ci=lambda e:"%+5.1f [%.1f, %.1f]"%(e.mean(),*np.percentile(e[ix].mean(1),[2.5,97.5]))
p=F["plain"]; dy=Y["plain"]-Y["plain"].mean(1,keepdims=True)
print(f"{'feature':16s}"+"".join(f"{k:>11s}" for k in M)+"   within-problem: points of right per 1 sd (plain)")
for j,n in enumerate(N):
    x=p[:,:,j]; z=(x-x.mean(1,keepdims=True))/(x.std()+1e-9); e=100*(z*dy).mean(1)/max((z**2).mean(),1e-9); print(f"{n:16s}"+"".join(f"{F[k][:,:,j].mean():11.2f}" for k in M)+"   "+ci(e))
def logit(X,t,l=1.0,it=30):
    w=np.zeros(X.shape[1])
    for _ in range(it):
        q=1/(1+np.exp(-X@w)); g=X.T@(q-t)+l*w; w-=np.linalg.solve((X*(q*(1-q))[:,None]).T@X+l*np.eye(len(w)),g)
    return w
fold=np.arange(300)%5
for arm in ("sharpen","shift(c4)","shift(p4)","sft"):
    for tag,cols in (("style, no ending",[j for j,n in enumerate(N) if n not in("has box","boxes","cut off")]),("style and ending",list(range(len(N))))):
        a=np.concatenate([p,F[arm]],1)[:,:,cols]; mu,sd=a.mean((0,1)),a.std((0,1))+1e-9; P=np.concatenate([(p[:,:,cols]-mu)/sd,np.ones((300,12,1))],2); Q=np.concatenate([(F[arm][:,:,cols]-mu)/sd,np.ones((300,12,1))],2); lr=np.zeros((300,12)); right=[]
        for f in range(5):
            tr=fold!=f; w=logit(np.concatenate([P[tr].reshape(-1,P.shape[2]),Q[tr].reshape(-1,P.shape[2])]),np.r_[np.zeros(tr.sum()*12),np.ones(tr.sum()*12)]); lr[~tr]=P[~tr]@w; right+= [((P[~tr]@w)<0).mean(),((Q[~tr]@w)>0).mean()]
        W=np.exp(np.clip(lr,-6,6)); W/=W.sum(1,keepdims=True); e=100*((W*Y["plain"]).sum(1)-Y["plain"].mean(1)); print(f"{arm:10s} {tag:17s} classifier {100*np.mean(right):.0f}% | plain reweighted to its style {ci(e)} | real gain {ci(100*(Y[arm].mean(1)-Y['plain'].mean(1)))} | answers left per problem {np.mean(1/(W**2).sum(1)):.1f} of 12")
