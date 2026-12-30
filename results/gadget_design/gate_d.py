# only table D of gate.py, one kind per run (fresh draw of the shipped words)
# do "look for" weights c, fixed once, pick out the same words in another family? shipped words = texts 0-19, judged on texts 20-39
import numpy as np,itertools,sys
W="/home/fluxx/.cache/rlvr_tmp/fwdscan/"; F=[f for f in ("smol","gpt2","opt","pythia")]; rng=np.random.default_rng(0)
X={f:np.load(W+f+".npy").astype(np.float32) for f in F}   # depth x text x word x width
tr=lambda f,d:X[f][d,:20,2:].reshape(-1,X[f].shape[-1]); te=lambda f,d:X[f][d,20:,2:].reshape(-1,X[f].shape[-1])
import functools
@functools.lru_cache(maxsize=48)
def phi(f,d,kind):
    a,b=tr(f,d),te(f,d)
    if kind=="raw": return a,b
    mu=a.mean(0); a,b=a-mu,b-mu
    if kind=="centred": return a,b
    if kind=="per coordinate": s=a.std(0)+1e-6; return a/s,b/s
    lam=float(kind.split()[1]); u,s,v=np.linalg.svd(a,full_matrices=False); s2=s**2/len(a); w=v.T/np.sqrt(s2+lam*s2.mean())
    return a@w,b@w
cor=lambda a,b:((a-a.mean(0))*(b-b.mean(0))).sum(0)/np.sqrt(((a-a.mean(0))**2).sum(0)*((b-b.mean(0))**2).sum(0))
def gates(P,idx,c): a,b=P; return b@(a[idx].T@c)
n=len(tr(F[0],0))
print("D. weights chosen so that three families agree, then plugged into the fourth")
for k in (sys.argv[1],):
  for N in (256,1024):
    idx=rng.permutation(n)[:N]; out=[]
    for new in F:
        old=[f for f in F if f!=new]; K={f:(lambda P:(P[0]@P[0][idx].T,P[1]@P[0][idx].T))(phi(f,5,k)) for f in F}
        K={f:((a-a.mean(0))/a.std(),(b-a.mean(0))/a.std()) for f,(a,b) in K.items()}
        A=sum(K[f][0].T@K[f][0] for f in old)/n; Z=sum(K[f][0] for f in old)/3; B=Z.T@Z/n
        e=1e-2*np.trace(A)/N; L=np.linalg.inv(np.linalg.cholesky(A+e*np.eye(N))); w,V=np.linalg.eigh(L@B@L.T); C=(L.T@V[:,::-1])[:,:200]
        r=cor(K[new][1]@C,sum(K[f][1]@C for f in old)/3); q=np.mean([cor(K[f][1]@C,sum(K[g][1]@C for g in old if g!=f)/2) for f in old],0)
        out.append((r[:16].mean(),r[:64].mean(),r[64:200].mean(),(r>.7).sum(),q[:64].mean())); 
    print("  %-10s N=%4d "%(k,N)," | ".join("%s first16 %.2f first64 %.2f next136 %.2f, %d above 0.7 (among the old three %.2f)"%(f,*o) for f,o in zip(F,out)),flush=True)
