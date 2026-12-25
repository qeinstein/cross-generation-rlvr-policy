# Own check: does the RL shift on an answer tell right answers from wrong ones better than the model's own confidence?
import json, numpy as np
Q="/home/fluxx/.cache/rlvr_tmp/shared/qwen_teacher/"; L={k:np.load(Q+k+".npy",mmap_mode="r") for k in ("top","host","tbase","trl","off","ids","idoff","plen","prompt")}
g={o["k"]:o for o in json.load(open("/home/fluxx/.cache/rlvr_tmp/research_lane3/g_student_s42_m2048_n1024.json"))}; X=[]
for j,k in enumerate(np.array(L["prompt"])):
    s=slice(L["off"][j],L["off"][j+1]); y=np.array(L["ids"][L["idoff"][j]+L["plen"][j]:L["idoff"][j+1]]); hit=np.array(L["top"][s])==y[:,None]; ok=hit.any(1); i=hit.argmax(1); r=np.arange(len(y))
    f=lambda n:np.array(L[n][s],np.float32)[r,i]; d=(f("trl")-f("tbase"))*ok; h=np.where(ok,f("host"),-12); o=g[int(k)]
    X.append((o["ok"],d.sum(),np.clip(d,-3,3).sum(),d.mean(),h.sum(),h.mean(),-len(y),f("trl")[ok].sum(),f("tbase")[ok].sum()))
X=np.array(X,float); y=X[:,0]==1; print(len(X),"answers, right",y.mean().round(3)); rng=np.random.default_rng(0)
def auc(s,y): r=np.empty(len(s)); r[np.argsort(s,kind="stable")]=np.arange(1,len(s)+1); n=y.sum(); return (r[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
for n,c in zip(("shift, summed","shift, clipped, summed","shift per word","own confidence, summed","own confidence per word","shortness alone","RL model's own summed log-prob","teacher base summed log-prob"),range(1,9)):
    b=[auc(X[p,c],y[p]) for p in (rng.integers(0,len(X),len(X)) for _ in range(400))]; print(f"{n:32s} {auc(X[:,c],y):.3f} [{np.percentile(b,2.5):.3f}, {np.percentile(b,97.5):.3f}]")
