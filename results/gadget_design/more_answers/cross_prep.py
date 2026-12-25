# cross_prep.py : the states saved by the earlier laptop test (280 rule answers + 100 other answers per family) without any answer to problems 0-127; plus choice problems 128-191 read now.
# Whitened per family on its own fit reading. Writes more_opus/cx_FAMILY.npz
import sys, glob, numpy as np, torch
torch.set_num_threads(1); R="/home/fluxx/.cache/rlvr_tmp/"; O=R+"more_opus/"; K=128
L={k:np.load(R+f"shared/qwen_teacher/{k}.npy",mmap_mode="r") for k in ("off","ids","idoff","plen","prompt")}; ids=np.array(L["ids"])
for n in sys.argv[1:]:
    fs=sorted(glob.glob(R+f"realrl/st_{n}_*.npz")); g=lambda k:np.concatenate([np.load(f)[k] for f in fs]); a,j,kind=g("a"),g("j"),g("kind"); pr=np.array(L["prompt"])[a]; X=g("X")
    m=pr>=192; a,j,kind,pr,X=a[m],j[m],kind[m],pr[m],X[m]
    f=sorted(glob.glob(O+f"st_{n}_choice_*.npz")) or sorted(glob.glob(O+f"st_{n}_all_*.npz")); C=[]
    for q in f:
        z=np.load(q); p=np.array(L["prompt"])[z["a"]]; c=p<192; C.append((z["a"][c],z["j"][c],z["X"][c][:,[list(z["ks"]).index(k) for k in z["ks"][-3:]]].astype(np.float32)))
    ca,cj,cx=(np.concatenate([c[i] for c in C]) for i in range(3)); outx,outc=[],[]
    for q in range(3):
        s=torch.tensor(X[:,q]); mu=s.mean(0); w,U=torch.linalg.eigh((s-mu).T@(s-mu)/len(s)); P=U[:,-K:].flip(1)/w[-K:].flip(0).sqrt(); outx.append((s-mu)@P); outc.append((torch.tensor(cx[:,q])-mu)@P)
    A=np.concatenate([a,ca]); J=np.concatenate([j,cj]); at=np.array(L["idoff"])[A]+np.array(L["plen"])[A]+J
    np.savez(O+f"cx_{n}.npz",x=np.concatenate([torch.stack(outx,1).numpy(),torch.stack(outc,1).numpy()]).astype(np.float32),part=np.concatenate([np.where(kind,0,1),np.full(len(ca),2)]),a=A,pr=np.array(L["prompt"])[A],pos=np.array(L["off"])[A]+J,l1=ids[at-1],l2=ids[at-2]); print(n,"rule",kind.sum(),"avg",(~kind).sum(),"choice",len(ca),"answers",len(np.unique(ca)),flush=True)
