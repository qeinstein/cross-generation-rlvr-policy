import numpy as np,itertools,os
F=[f for f in ("gpt2","opt","pythia") if os.path.exists(f"agree_{f}.npz")]; D={f:np.load(f"agree_{f}.npz") for f in F}; print("new places",{f:D[f]["where"].shape[1] for f in F})
z=lambda x:(lambda y:y/(np.sqrt((y**2).sum(-1,keepdims=True))+1e-12))(x-x.mean(-1,keepdims=True)); c=lambda x,y:(x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum())
for k in ("both","input","plain"):
    if any(k not in D[f].files for f in F): continue
    R=[]
    for a,b in itertools.combinations(F,2):
        n=min(D[a][k].shape[1],D[b][k].shape[1]); assert D[a]["where"].shape==D[b]["where"].shape and (D[a]["where"][0]==D[b]["where"][0]).all()
        x,y=D[a][k],D[b][k]; r=[]
        for sub in (0,1):                              # raw, then minus what the 7 scrambled pushes share
            X,Y=(x-sub*x[1:].mean(0)),(y-sub*y[1:].mean(0)); M=z(X[1:].mean(1))@z(Y[1:].mean(1)).T; K=len(M); r+=[np.diag(M).mean(),(M.sum()-np.trace(M))/(K*K-K),(M.argmax(1)==np.arange(K)).mean(),np.einsum('ipv,ipv->ip',z(X[1:]),z(Y[1:])).mean()]
            q=lambda u:u-u.mean(0); r+=[float(z(X[0].mean(0))@z(Y[0].mean(0))),c(z(X[0]),z(Y[0]))]
        R.append(r)
    R=np.array(R); m=R.mean(0)
    print(f"{k:6s} random pushes: same {m[0]:.2f} other {m[1]:.2f}; own part: same {m[6]:.2f} (pairs {R[:,6].round(2)}) other {m[7]:.2f} right partner {m[8]:.0%} (chance 14%) place by place {m[9]:.2f} | REAL RL shift: averaged {m[4]:.2f} place by place {m[5]:.2f}; minus the shared pull: averaged {m[10]:.2f} (pairs {R[:,10].round(2)}) place by place {m[11]:.2f}")
