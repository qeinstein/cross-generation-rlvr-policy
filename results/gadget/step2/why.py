"""Laptop only. Do the trained nudges mean the same thing in the four practice families? Every host answers the same marked words, so a look-for vector
is compared by its signal at the 1,024 words, an add vector by how it lines up with the hosts' states at those words."""
import json, sys, torch, itertools, gc
R="out/"; torch.set_num_threads(2)
def mix(L,U):
    x=((torch.arange(L)+.5)/L*U-.5).clamp(0,U-1); lo=x.floor().long().clamp(max=U-2); m=torch.zeros(L,U); m[torch.arange(L),lo]=1-(x-lo); m[torch.arange(L),lo+1]=x-lo; return m
names={"d_qwen":"own_0_lr0.0003","d_smol":"own_1_lr0.0003","d_olmo":"own_2_lr0.0003","d_stable":"own_3_lr0.0003"}
W={k:torch.load(f"{R}runs/{k}.pt",weights_only=False,map_location="cpu") for k in ["joint_lr0.001_s0","joint_lr0.001_s1"]+[f"{v}_s0" for v in names.values()]}
g=torch.Generator().manual_seed(5); a0=W["joint_lr0.001_s0"]["a"]; W["random"]={"a":torch.randn(a0.shape,generator=g)*a0.std(),"b":torch.randn(a0.shape,generator=g)}
depths=[1,3,5,7,9,11]; out={}
c=lambda x:(x-x.mean(-1,keepdim=True))/(x-x.mean(-1,keepdim=True)).norm(dim=-1,keepdim=True)
gram={}
for d in names:
    s=torch.load(f"{R}data/scan_{d}.pt",mmap=True,map_location="cpu"); L=len(s["mean"])
    for u in depths:
        l=min(L-1,int((u+.5)/12*L)); EA=s["EA"][l].float()*s["max"]["EA"][l]; EB=s["EB"][l].float(); m=mix(L,12)[l]
        assert torch.isfinite(EB).all(); K=EB@EB.T; gram[d,u]=(K/K.trace())
        for k,w in W.items():
            a=(m[:,None,None]*w["a"]).sum(0); b=(m[:,None,None]*w["b"]).sum(0)
            out[d,u,k]=(c((a@EA)@EB.T), c((b@EB)@EB.T))
    del s; gc.collect()
pairs=list(itertools.combinations(names,2)); r=lambda x:round(float(x),2)
print("same file, two families: correlation of the signal at the marked words (look-for | add), mean over ranks, depths, 6 pairs")
for k in W: print(f"  {k:22s}", *[r(torch.stack([(out[p,u,k][i]*out[q,u,k][i]).sum(-1).mean() for p,q in pairs for u in depths]).mean()) for i in (0,1)])
print("own files of two families, best match between their 8 signals (chance: against random)")
for i,n in enumerate(("look-for","add")):
    f=lambda x,y:(x@y.T).abs().amax(-1).mean(); print("  ",n, r(torch.stack([f(out[p,u,names[p]+"_s0"][i],out[q,u,names[q]+"_s0"][i]) for p,q in pairs for u in depths]).mean()), "chance", r(torch.stack([f(out[p,u,names[p]+"_s0"][i],out[q,u,"random"][i]) for p,q in pairs for u in depths]).mean()))
print("how many of the 1,024 word directions carry signal in each host (participation of the spectrum):",{d:[r(1/((torch.linalg.eigvalsh(gram[d,u])**2).sum())) for u in (3,7)] for d in names})
