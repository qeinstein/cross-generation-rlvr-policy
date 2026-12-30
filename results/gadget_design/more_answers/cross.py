# cross.py HELD_OUT SEED : one rule learned from one or two families, carried to a family left out through averages per word name (the family reads other answers than the sources). Scored on choice problems 128-191.
import sys, json, itertools, numpy as np, torch, torch.nn.functional as F, time
torch.set_num_threads(1); R="/home/fluxx/.cache/rlvr_tmp/"; O=R+"more_opus/"; held,seed=sys.argv[1],int(sys.argv[2]); fam=[f for f in ("smol","gpt2","pythia") if f!=held]; t0=time.time(); RK=64
D={}
for n in fam+[held]:
    z=np.load(O+f"cx_{n}.npz"); D[n]={k:z[k] for k in z.files}
part=lambda n,p:np.flatnonzero(D[n]["part"]==p)
common=lambda p:np.array(sorted(set.intersection(*[set(D[n]["pos"][part(n,p)].tolist()) for n in D])))
def pick(n,p,pos): r=part(n,p); r=r[np.argsort(D[n]["pos"][r])]; return r[np.searchsorted(D[n]["pos"][r],pos)]
prule,pch=common(0),common(2); pos=np.concatenate([prule,pch]); nr=len(prule); X={n:torch.tensor(D[n]["x"][np.concatenate([pick(n,0,prule),pick(n,2,pch)])]).flatten(1) for n in D}
r0=np.concatenate([pick(held,0,prule),pick(held,2,pch)]); an,pr=D[held]["a"][r0],D[held]["pr"][r0]
L={k:np.load(R+f"shared/qwen_teacher/{k}.npy",mmap_mode="r") for k in ("top","host","shift")}; top=np.array(L["top"][pos]).astype(np.int64); h=torch.log_softmax(torch.tensor(np.array(L["host"][pos]).astype(np.float32)),1); q=(h+torch.tensor(np.array(L["shift"][pos]).astype(np.float32)/256)).log_softmax(-1); kl0=(q.exp()*(q-h)).sum(-1)
u,c=np.unique(top[:nr],return_counts=True); words=u[c>=10]; W=len(words); sm=np.full(top.max()+1,W); sm[words]=np.arange(W); ci=torch.tensor(sm[top]); kl=lambda p,i:(q[i].exp()*(q[i]-(h[i]+p).log_softmax(-1))).sum(-1)
ua=np.random.default_rng(seed).permutation(np.unique(an[:nr])); dv=np.isin(an[:nr],ua[:40]); dev,fit=torch.tensor(np.flatnonzero(dv)),torch.tensor(np.flatnonzero(~dv)); cho=torch.arange(nr,len(pos)); P=pr[nr:]-128
def train(src,lr,agree=0.,drop=.5):
    g=torch.Generator().manual_seed(seed); torch.manual_seed(seed); U={n:torch.nn.Parameter(torch.randn(384,RK,generator=g)/384**.5) for n in src}; C=torch.nn.Parameter(torch.randn(W+1,RK,generator=g)*.01); b=torch.nn.Parameter(torch.zeros(W+1)); t=torch.nn.Parameter(torch.zeros(()))
    push=lambda z,i:t*h[i]+(b[ci[i]]+torch.einsum("nkr,nr->nk",C[ci[i]],z))*(ci[i]<W); N=250; opt=torch.optim.AdamW([{"params":[b,t],"lr":3e-3},{"params":[C,*U.values()],"lr":lr}],weight_decay=1e-2,betas=(.9,.99)); sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min((s+1)/40,1-s/N)); best=(1e9,)
    for s in range(1,N+1):
        i=fit[torch.randint(len(fit),(2048,),generator=g)]; zs=[F.dropout(X[n][i],drop)@U[n] for n in src]; loss=sum(kl(push(z,i),i).mean() for z in zs)/len(src)
        if agree: loss=loss+agree*((zs[0]-zs[1])**2).mean()/(torch.stack(zs).var(1).mean()+1e-6)*kl0.mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if s%25==0:
            with torch.no_grad(): v=sum(kl(push(X[n][dev]@U[n],dev),dev).sum().item() for n in src)/len(src)
            if v<best[0]: best=(v,s,{n:U[n].detach().clone() for n in src},[x.detach().clone() for x in (C,b,t)])
    v,s,U,(C,b,t)=best; return dict(dev=v,step=s,U=U,push=lambda z,i:t*h[i]+(b[ci[i]]+torch.einsum("nkr,nr->nk",C[ci[i]],z))*(ci[i]<W))
B=200000
def cells(z,l1,l2): a,b=torch.tensor(l1.astype(np.int64)),torch.tensor(l2.astype(np.int64)); u_,i,k=torch.cat([a,(b+1)*B+a]).unique(return_inverse=True,return_counts=True); return u_,torch.zeros(len(u_),z.shape[1]).index_add_(0,i,z.repeat(2,1)),k
def carry(rule,src,shuffle=False):
    r=[part(n,1) for n in src]; Z=torch.cat([torch.tensor(D[n]["x"][i]).flatten(1)@rule["U"][n] for n,i in zip(src,r)]); ka,sa,na=cells(Z,np.concatenate([D[n]["l1"][i] for n,i in zip(src,r)]),np.concatenate([D[n]["l2"][i] for n,i in zip(src,r)])); i=part(held,1); kb,sb,nb=cells(torch.tensor(D[held]["x"][i]).flatten(1),D[held]["l1"][i],D[held]["l2"][i])
    na=na/len(src); a,bb=(sa/(na*len(src))[:,None])[torch.isin(ka,kb)],(sb/nb[:,None])[torch.isin(kb,ka)]; w=(1/(1/na[torch.isin(ka,kb)]+1/nb[torch.isin(kb,ka)])).sqrt().clamp(max=5)[:,None]; g=torch.Generator().manual_seed(seed)
    if shuffle: a=a[torch.randperm(len(a),generator=g)]
    m0,n0=(a*w).sum(0)/w.sum(),(bb*w).sum(0)/w.sum(); ho=torch.randperm(len(a),generator=g)<len(a)//5; f=lambda r,l:torch.linalg.solve(((bb[r]-n0)*w[r]).T@((bb[r]-n0)*w[r])+l*torch.eye(384),((bb[r]-n0)*w[r]).T@((a[r]-m0)*w[r]))
    l=min((10,30,100,300,1000,3000),key=lambda l:((((bb[ho]-n0)@f(~ho,l)-(a[ho]-m0))*w[ho])**2).sum().item()); return (X[held][cho]-n0)@f(ho|~ho,l)+m0,len(a)
res,per={},{}
def rec(n,p): v=kl(p,cho).numpy(); per[n]=np.bincount(P,v,64); res[n]=round(100*(1-v.sum()/kl0[cho].sum().item()),2)
with torch.no_grad(): per["before"]=np.bincount(P,kl0[cho].numpy(),64)
best=lambda src,ag=0.:min((train(src,lr,ag) for lr in (1.5e-3,)),key=lambda r:r["dev"])
rules={("one",n):(best([n]),[n]) for n in fam}; rules[("both",)]=(best(fam),fam); rules[("both+agree",)]=(best(fam,.3),fam); own=best([held])
with torch.no_grad():
    for k,(r,src) in rules.items():
        for n in src: rec(f"{k} in source {n}",r["push"](X[n][cho]@r["U"][n],cho))
        z,m=carry(r,src); rec(f"{k} carried",r["push"](z,cho))
    z,_=carry(*rules[("both",)],shuffle=True); rec("both, names shuffled",rules[("both",)][0]["push"](z,cho)); rec("own fit",own["push"](X[held][cho]@own["U"][held],cho))
np.savez(O+f"cxres_{held}_{seed}.npz",**{k.replace("/","_"):v for k,v in per.items()}); res={k:float(v) for k,v in res.items()}; json.dump(res,open(f"/home/fluxx/Workspace/cross-generation-rlvr-policy/results/gadget_design/more_answers/cross_{held}_{seed}.json","w"),indent=1); print(held,seed,"fit places",len(fit),"choice places",len(cho),"names",m,round(time.time()-t0),"s\n",json.dumps(res,indent=0))
