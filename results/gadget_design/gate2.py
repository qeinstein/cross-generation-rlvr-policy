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
import re,json
S="/home/fluxx/.cache/rlvr_tmp/shared/"; bb=json.load(open(S+"student_token_bytes_hex.json")); L=lambda q:np.load(S+"qwen_teacher/"+q+".npy",mmap_mode="r"); ids,io,pl=L("ids"),L("idoff"),L("plen"); T=[]
for k in range(0,1000,3):
    s=b"".join(bytes.fromhex((bb[t] if t<len(bb) else "") or "") for t in ids[io[k]+pl[k]:io[k+1]]).decode("utf8","ignore"); w=re.findall(r"\S+",s)
    if s.isascii() and len(w)>=150: T.append(w[:150])
    if len(T)==40: break
wd=np.array([x for t in T[20:] for x in t[2:]]); u,inv,ct=np.unique(wd,return_inverse=True,return_counts=True); keep=ct[inv]>=3
def within(g):   # remove what the word itself explains; keep only how the same word differs from place to place
    s=np.zeros((len(u),g.shape[1]),np.float32); np.add.at(s,inv,g); return (g-(s/ct[:,None])[inv])[keep]
n=len(tr(F[0],0)); print("words judged",len(wd),"repeated",keep.sum(),flush=True); idx=rng.permutation(n)[:1024]
for d,k in ((5,"white 0.1"),(5,"per coordinate"),(2,"white 0.1"),(8,"white 0.1")):
    K={f:(lambda P:(P[0]@P[0][idx].T,P[1]@P[0][idx].T))(phi(f,d,k)) for f in F}; K={f:((a-a.mean(0))/a.std(),(b-a.mean(0))/a.std()) for f,(a,b) in K.items()}; o=[]
    for new in F:
        old=[f for f in F if f!=new]; N=1024; A=sum(K[f][0].T@K[f][0] for f in old)/n; Z=sum(K[f][0] for f in old)/3; B=Z.T@Z/n
        LL=np.linalg.inv(np.linalg.cholesky(A+1e-2*np.trace(A)/N*np.eye(N))); w,V=np.linalg.eigh(LL@B@LL.T); C=(LL.T@V[:,::-1])[:,:200].astype(np.float32)
        x,y=K[new][1]@C,sum(K[f][1]@C for f in old)/3; r,q=cor(x,y),cor(within(x),within(y)); sh=1-within(x).var(0)/x[keep].var(0); o.append("%s all %.2f/%.2f/%.2f, same word %.2f/%.2f/%.2f, word explains %.2f"%(new,r[:16].mean(),r[:64].mean(),r[64:].mean(),q[:16].mean(),q[:64].mean(),q[64:].mean(),sh[:64].mean()))
    print("depth %.2f %s (first 16 / first 64 / next 136)\n   "%(.05+.1*d,k),"\n    ".join(o),flush=True)
