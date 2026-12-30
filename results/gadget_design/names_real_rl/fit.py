# fit.py HOST SEED : the REAL RL change (Qwen2.5-7B SimpleRL minus base, on Qwen3-1.7B's answers). Source reader SmolLM2-135M, unseen reader HOST.
import json, sys, time, glob, numpy as np, torch
torch.set_num_threads(1); t0=time.time(); R="/home/fluxx/.cache/rlvr_tmp/"; host,seed=sys.argv[1],int(sys.argv[2]); SHIFT=sys.argv[3] if len(sys.argv)>3 else "qwen_teacher"; torch.manual_seed(seed); g=torch.Generator().manual_seed(seed)
L={k:np.load(R+"shared/"+SHIFT+f"/{k}.npy",mmap_mode="r") for k in ("top","host","tbase","trl","off")}; RK=64
def states(n): z=[np.load(f) for f in sorted(glob.glob(f"st_{n}_*.npz"))]; return {k:np.concatenate([x[k] for x in z]) for k in z[0].files}
S,H=states("smol"),states(host)
def white(d,fit):
    out=[]
    for q in range(3): a=torch.tensor(fit[:,q]).float(); mu=a.mean(0); w,U=torch.linalg.eigh((a-mu).T@(a-mu)/len(a)); s=U[:,-128:]/w[-128:].clamp(min=1e-8).sqrt(); out.append((torch.tensor(d[:,q]).float()-mu)@s)
    return torch.cat(out,1)
xs=white(S["X"],S["X"][~S["kind"]]); S.pop("X"); xh=white(H["X"],H["X"][~H["kind"]]); H.pop("X"); key=lambda d:np.array(L["off"])[d["a"]]+d["j"]
ks,kh=key(S),key(H); rs,rh=S["kind"],H["kind"]; pos=np.intersect1d(ks[rs],kh[rh]); ps=np.flatnonzero(rs)[np.searchsorted(ks[rs],pos)] if (np.diff(ks[rs])>0).all() else None
if ps is None:
    o=np.argsort(ks[rs]); ps=np.flatnonzero(rs)[o][np.searchsorted(ks[rs][o],pos)]
o=np.argsort(kh[rh]); ph=np.flatnonzero(rh)[o][np.searchsorted(kh[rh][o],pos)]; assert (ks[ps]==pos).all() and (kh[ph]==pos).all()
an=S["a"][ps]; l1,l2=S["l1"][ps].astype(np.int64),S["l2"][ps].astype(np.int64); u=np.random.default_rng(seed).permutation(np.unique(an)); te=np.isin(an,u[:60]); ch=np.isin(an,u[60:90]); tr=~te&~ch; Xs,Xh=xs[ps],xh[ph]
top=torch.tensor(np.array(L["top"][pos]).astype(np.int64)); h=torch.log_softmax(torch.tensor(np.array(L["host"][pos]).astype(np.float32)),1); d=torch.tensor(np.nan_to_num(np.array(L["trl"][pos]).astype(np.float32)-np.array(L["tbase"][pos]).astype(np.float32))).clamp(-3,3); d=d-(h.exp()*d).sum(1,keepdim=True); q=torch.log_softmax(h+d,1)
v,c=top[tr].unique(return_counts=True); keep=v[c>=10]; idx=torch.full((int(top.max())+1,),len(keep)); idx[keep]=torch.arange(len(keep)); ci=idx[top]
kl=lambda p,i:(q[i].exp()*(q[i]-torch.log_softmax(h[i]+p,1))).sum(1); base=kl(torch.zeros_like(h),slice(None)); T={n:torch.tensor(np.flatnonzero(m)) for n,m in (("tr",tr),("ch",ch),("te",te))}; closed=lambda p,i:100*(1-kl(p,i).sum()/base[i].sum()).item()
def train(X):                                         # push for word w = b_w + c_w . (U x); learning rate, dropout and stopping point are chosen on the choose answers
    best=(-1e9,); f=lambda X,i,b,C,U,dr=0:(b[ci[i]]+torch.einsum("tkr,tr->tk",C[ci[i]],torch.nn.functional.dropout(X,dr)@U))*(ci[i]<len(keep)); n=len(T["tr"])
    for lr,dr in ((3e-4,.2),(3e-4,.5),(1e-3,.5),(1e-4,.2)):
        b=torch.zeros(len(keep)+1,requires_grad=True); C=torch.zeros(len(keep)+1,RK).normal_(0,.01,generator=g).requires_grad_(); U=(torch.randn(X.shape[1],RK,generator=g)/X.shape[1]**.5).requires_grad_(); P=[b,C,U]; op=torch.optim.AdamW([dict(params=[b],lr=3e-3),dict(params=[C,U],lr=lr)],weight_decay=1e-2,betas=(.9,.99)); st=0; last=0; log=[]
        for e in range(12):
            for k in T["tr"][torch.randperm(n,generator=g)].split(512):
                loss=kl(f(X[k],k,b,C,U,dr),k).mean(); op.zero_grad(); loss.backward(); op.step(); st+=1
                if st%25==0:
                    with torch.no_grad(): s=closed(f(X[T["ch"]],T["ch"],b,C,U),T["ch"])
                    log.append(s)
                    if s>best[0]: best=(s,lr,dr,st,[p.detach().clone() for p in P])
                    if s>=max(log): last=st
            if st-last>250: break
    s,lr,dr,st,(b,C,U)=best; return dict(U=U,f=lambda z,i:(b[ci[i]]+torch.einsum("tkr,tr->tk",C[ci[i]],z))*(ci[i]<len(keep)),info=(round(s,2),lr,dr,st))
def table():
    B=200000; w=(h*.5).exp()[T["tr"]].numpy().ravel(); y=d[T["tr"]].numpy().ravel(); c=top.numpy(); K=lambda i,k:(np.asarray(k)[:,None]*0+c[i] if k is None else 0); keys=(np.zeros(len(top),np.int64),l1*B,(l2*B+l1)*B); tabs=[]
    for k in keys: kk=(k[T["tr"].numpy()][:,None]+c[T["tr"].numpy()]).ravel(); vv,j=np.unique(kk,return_inverse=True); tabs.append((vv,np.bincount(j,w),np.bincount(j,w*y)))
    def look(i,qq,deep):
        i=i.numpy(); r=np.zeros((len(i),32))
        for (vv,n,s),k in list(zip(tabs,keys))[:deep]: kk=k[i][:,None]+c[i]; p=np.minimum(np.searchsorted(vv,kk),len(vv)-1); r=np.where(vv[p]==kk,(s[p]+qq*r)/(n[p]+qq),r)
        return torch.tensor(r.astype(np.float32))
    return look
R_={}
def rec(n,p): R_[n]=kl(p,T["te"]).detach()
te_=T["te"]; ts=max((closed(t*h[T["ch"]],T["ch"]),t) for t in (-.2,-.1,0,.1,.2,.3,.45,.6,.8,1.)); rec("temperature only",ts[1]*h[te_])
lk=table()
for deep,n in ((1,"one push per word"),(3,"table by last two words")): _,qq,cc=max((closed(c_*lk(T["ch"],q_,deep),T["ch"]),q_,c_) for q_ in (.3,1,3,10) for c_ in (.5,.75,1)); rec(n,cc*lk(te_,qq,deep))
rule=train(Xs); own=train(Xh); print("chosen",rule["info"],own["info"],round(time.time()-t0),"s",flush=True)
with torch.no_grad():
    rec("rule read by SmolLM2 itself",rule["f"](Xs[te_]@rule["U"],te_)); rec("the unseen model's own fit",own["f"](Xh[te_]@own["U"],te_))
    zs=xs[~torch.tensor(rs)]@rule["U"]; ys=xh[~torch.tensor(rh)]; B=200000
    def cells(z,D,m): a=torch.tensor(D["l1"][m].astype(np.int64)); b=torch.tensor(D["l2"][m].astype(np.int64)); u_,i,k=torch.cat([a,(b+1)*B+a]).unique(return_inverse=True,return_counts=True); return u_,torch.zeros(len(u_),z.shape[1]).index_add_(0,i,z.repeat(2,1))/k[:,None],k
    (ua,a,na),(ub,b,nb)=cells(zs,S,~rs),cells(ys,H,~rh); i,j=torch.isin(ua,ub),torch.isin(ub,ua); a,b,w=a[i],b[j],(1/(1/na[i]+1/nb[j])).sqrt().clamp(max=5)[:,None]; m0=(a*w).sum(0)/w.sum(); n0=(b*w).sum(0)/w.sum()
    for nm,aa in (("carried by word names",a),("carried, names shuffled",a[torch.randperm(len(a),generator=g)])):
        ho=torch.randperm(len(a),generator=g)<len(a)//5; f=lambda r,l:torch.linalg.solve(((b[r]-n0)*w[r]).T@((b[r]-n0)*w[r])+l*torch.eye(b.shape[1]),((b[r]-n0)*w[r]).T@((aa[r]-m0)*w[r])); l=min((3,10,30,100,300,1000,3000),key=lambda l:((((b[ho]-n0)@f(~ho,l)-(aa[ho]-m0))*w[ho])**2).sum().item()); rec(nm,rule["f"]((Xh[te_]-n0)@f(ho|~ho,l)+m0,te_))
A=an[te_.numpy()]; un,ai=np.unique(A,return_inverse=True); X=np.bincount(ai,base[te_].numpy()); J=np.random.default_rng(0).integers(0,len(un),(1000,len(un))); ref=np.bincount(ai,R_["table by last two words"].numpy()); out={}
print(f"{host} seed {seed} {SHIFT}: places {len(pos)}, test answers {len(un)}, words with a push {len(keep)}, names matched {len(a)}")
for n,k in R_.items(): Y=np.bincount(ai,k.numpy()); s=100*(1-Y[J].sum(1)/X[J].sum(1)); dd=100*(ref[J].sum(1)-Y[J].sum(1))/X[J].sum(1); out[n]=100*(1-Y.sum()/X.sum()); print(f"  {n:30s} {out[n]:6.1f} [{np.percentile(s,2.5):5.1f},{np.percentile(s,97.5):5.1f}]   minus table {100*(ref.sum()-Y.sum())/X.sum():+5.1f} [{np.percentile(dd,2.5):+5.1f},{np.percentile(dd,97.5):+5.1f}]")
json.dump(out,open(f"fit_{host}_{seed}_{SHIFT}.json","w")); print(round(time.time()-t0),"s")
