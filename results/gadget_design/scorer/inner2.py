import numpy as np
z=np.load("/home/fluxx/.cache/rlvr_tmp/research_lane3/gradin_pythia.npz"); G={k:z[k].astype(np.float64).reshape(len(z[k]),12,1024) for k in z.files}; n=len(G["true"]); rng=np.random.default_rng(5)
sc=np.sqrt((G["true"]**2).mean((0,2)))+1e-30; print("size per matrix",(sc/sc.max()).round(3)); G={k:v/sc[None,:,None] for k,v in G.items()}; u=lambda x:x/np.linalg.norm(x)
def go(sel,tag):
    X={k:v[:,sel].reshape(n,-1) for k,v in G.items()}; out={k:[] for k in X}; rel=[]
    for _ in range(300):
        p=rng.permutation(n); a,b=p[:n//2],p[n//2:2*(n//2)]; S={k:(v[a].sum(0),v[b].sum(0)) for k,v in X.items()}; T=S["true"]; rel.append(u(T[0])@u(T[1]))
        for k,(x,y) in S.items(): out[k].append(((u(T[0])@u(y)+u(T[1])@u(x))/2, u(x)@u(y)))
    r=np.mean(rel); print(f"{tag}: true half against half {r:+.3f}  |  corrected: "+"  ".join(f"{k} {np.mean([c for c,_ in v])/np.sqrt(max(r,1e-9)*max(np.mean([q for _,q in v]),1e-9)):+.2f}" for k,v in out.items() if k!="true"))
go(list(range(12)),"all 12, layers equal size")
for i in range(12): go([i],f"matrix {i}")
