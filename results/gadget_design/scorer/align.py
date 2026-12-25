# My own check of lane 3's "same direction" number: split the answers in two halves, sum each arm's weight change per half,
# cross-half cosine, corrected for noise by the within-arm cross-half agreement. Plus the plain, uncorrected cosine across halves.
import sys, numpy as np
R="/home/fluxx/.cache/rlvr_tmp/research_lane3/"
for f in sys.argv[1:]:
    z=np.load(R+f,allow_pickle=False); G={k:z[k].astype(np.float64).reshape(len(z[k]),-1) for k in z.files if z[k].ndim>=2}; t=next(k for k in G if k=="true"); n=len(G[t]); rng=np.random.default_rng(3); print("==",f,n,"answers",next(iter(G.values())).shape)
    res={k:[] for k in G}; raw={k:[] for k in G}; rel=[]
    for _ in range(200):
        p=rng.permutation(n); a,b=p[:n//2],p[n//2:2*(n//2)]; S={k:(v[a].sum(0),v[b].sum(0)) for k,v in G.items()}; u=lambda x:x/np.linalg.norm(x); T=S[t]; rt=u(T[0])@u(T[1]); rel.append(rt)
        for k,(x,y) in S.items():
            c=(u(T[0])@u(y)+u(T[1])@u(x))/2; r=u(x)@u(y); raw[k].append(c); res[k].append(c/np.sqrt(rt*r) if r>0 and rt>0 else np.nan)
    print("   true change, half against half (how much is signal):",round(np.mean(rel),2))
    for k in G: print(f"   {k:22s} across halves, plain {np.mean(raw[k]):+.2f}   corrected for noise {np.nanmean(res[k]):+.2f}")
