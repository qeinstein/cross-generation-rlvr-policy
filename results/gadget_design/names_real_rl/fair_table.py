# fair_table.py HOST SEED : the word table fitted on the KL itself (scripts/names_step1.py), on exactly the places and splits of fit.py. The old table there averaged with sqrt(p) and was too weak.
import json, sys, glob, types, numpy as np, torch
torch.set_num_threads(1); R="/home/fluxx/.cache/rlvr_tmp/"; sys.path.insert(0,"/home/fluxx/Workspace/cross-generation-rlvr-policy/scripts"); import names_step1 as n1
host,seed=sys.argv[1],int(sys.argv[2]); L={k:np.load(R+f"shared/qwen_teacher/{k}.npy",mmap_mode="r") for k in ("top","host","tbase","trl","off")}
def places(n): z=[np.load(f) for f in sorted(glob.glob(R+f"realrl/st_{n}_*.npz"))]; return {k:np.concatenate([x[k] for x in z]) for k in ("kind","a","j","l1","l2")}
S,H=places("smol"),places(host); key=lambda d:np.array(L["off"])[d["a"]]+d["j"]; ks,kh=key(S),key(H); pos=np.intersect1d(ks[S["kind"]],kh[H["kind"]]); r=np.flatnonzero(S["kind"]); r=r[np.argsort(ks[r])]; ps=r[np.searchsorted(ks[r],pos)]; assert (ks[ps]==pos).all()
an=S["a"][ps]; u=np.random.default_rng(seed).permutation(np.unique(an)); te=np.isin(an,u[:60]); ch=np.isin(an,u[60:90]); I=lambda m:torch.tensor(np.flatnonzero(m)); D=types.SimpleNamespace(rows={"fit":I(~te&~ch),"choice":I(ch),"test":I(te)})
D.top=torch.tensor(np.array(L["top"][pos]).astype(np.int64)); D.h=torch.log_softmax(torch.tensor(np.array(L["host"][pos]).astype(np.float32)),1); D.d=torch.tensor(np.nan_to_num(np.array(L["trl"][pos]).astype(np.float32)-np.array(L["tbase"][pos]).astype(np.float32))).clamp(-3,3); D.q=torch.log_softmax(D.h+D.d,1); D.kl0=(D.q.exp()*(D.q-D.h)).sum(-1)
D.l1,D.l2=(torch.tensor(S[k][ps].astype(np.int64)) for k in ("l1","l2")); D.kl=types.MethodType(n1.Data.kl,D); D.closed=types.MethodType(n1.Data.closed,D); B=int(max(D.top.max(),D.l1.max(),D.l2.max()))+1
lv=[n1.Level(D,c,B) for c in (torch.zeros_like(D.l1),D.l1,D.l2*B+D.l1)]; best={}
for t in n1.TEMPS:
    for n,x in zip(("word","table1","table2"),n1.fitted_tables(D,t,lv)):
        if n not in best or x["choice"]>best[n]["choice"]: best[n]=x
old=json.load(open(R+f"realrl/fit_{host}_{seed}_qwen_teacher.json")); out={n:round(D.closed(D.kl(x["test"],D.rows["test"]),"test"),2) for n,x in best.items()}; print(host,seed,"fair:",out,"| old:",{k:round(v,2) for k,v in old.items()},"|",{n:(x["t"],x["lam"],x["rounds"]) for n,x in best.items()},flush=True)
json.dump(out,open(R+f"realrl/fair_{host}_{seed}.json","w"))
