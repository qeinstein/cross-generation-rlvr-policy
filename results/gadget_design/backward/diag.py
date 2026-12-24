# the recommended installer on a real small model with the real RL shift: KL closed on shipped and on new texts, and the change of next-word scores for host-to-host comparison
import pickle; from common import *
from transformers.pytorch_utils import Conv1D
torch.set_num_threads(2); name=sys.argv[1]; arms=sys.argv[2].split(","); t0=time.time(); T=pickle.load(open("rl.pkl","rb"))
tok=AutoTokenizer.from_pretrained(W+name); m=AutoModelForCausalLM.from_pretrained(W+name,dtype=torch.float32).eval().requires_grad_(False); first=lambda s:tok(s,add_special_tokens=False)["input_ids"][0]; vid=torch.tensor([first(" "+v) for v in V])
mods={k:x for k,x in m.named_modules() if isinstance(x,(torch.nn.Linear,Conv1D)) and re.search(r"(layers|\.h)\.\d+\.",k)}; con={k:isinstance(x,Conv1D) for k,x in mods.items()}; ks=list(mods); Wo=m.get_output_embeddings().weight.detach()
def batch(idx):
    E=[];row=[];pos=[];cand=[];w=[]
    for i,q in enumerate(idx):
        s,pl=T[q]; e=tok(s,return_offsets_mapping=True,add_special_tokens=False); end=np.array([o[1] for o in e["offset_mapping"]]); E.append((e["input_ids"],None))
        for p,cs,ws in pl:
            j=np.searchsorted(end,p)
            if end[j]!=p: continue
            c=[first(x) for x in cs]; d={}
            for a,b in zip(c,ws): d.setdefault(a,[]).append(b)               # candidates that start with the same host token: average
            u=[(a,np.mean(b)) for a,b in d.items()]; u+=[(u[0][0],0.)]*(4-len(u)); row.append(i);pos.append(j);cand.append([a for a,_ in u]);w.append([b for _,b in u])
    X,mask=pad(E); return dict(X=X,mask=mask,row=torch.tensor(row),pos=torch.tensor(pos),cand=torch.tensor(cand),w=torch.tensor(w,dtype=torch.float32))
z=lambda B:m.base_model(B["X"])[0][B["row"],B["pos"]]@Wo.T
fit=[batch(range(i,i+3)) for i in range(0,6,3)]; cal=batch(range(24,26)); new=batch(range(28,30)); W0={k:x.weight.data for k,x in mods.items()}
def setw(D):
    for k,x in mods.items(): x.weight.data=W0[k] if D is None else W0[k]+D[k]
A={}; hs=[]
@torch.no_grad()
def lps(B): return z(B).log_softmax(-1)
def tg(lp,B,w=None): return lp.scatter_add(1,B["cand"],B["w"] if w is None else w).log_softmax(-1)
box={}
for k,x in mods.items(): hs.append(x.register_forward_hook((lambda k:lambda mo,i,o:A.__setitem__(k,A.get(k,0)+(lambda a:a.T@a)(i[0][box["mask"]])))(k)))
for B in fit: box["mask"]=B["mask"]; B["r"]=tg(lps(B),B).exp()
for h in hs: h.remove()
Ai={}; share={}
for k,C in A.items():
    if any(torch.equal(C,A[j]) for j in Ai if j.rsplit(".",1)[0]==k.rsplit(".",1)[0] and len(A[j])==len(C)): Ai[k]=[Ai[j] for j in Ai if len(A[j])==len(C) and torch.equal(C,A[j])][0]; continue
    Ai[k]=torch.linalg.inv(C+.1*C.diagonal().mean()*torch.eye(len(C)))
A.clear(); base_new=lps(new); base_cal=lps(cal); tn,tc=tg(base_new,new),tg(base_cal,cal); kl=lambda t,l:(t.exp()*(t-l)).sum(1).mean().item(); k0,kc=kl(tn,base_new),kl(tc,base_cal); kf0=None; print(name,"ready",round(time.time()-t0),"s places",sum(len(B["row"]) for B in fit),"KL new",round(k0,3),flush=True)

for x_ in mods.values(): x_.weight.requires_grad_(True)
G={k:0. for k in ks}; Ec={}; box["on"]=True
def bh(k):
    def f(mo,gi,go):
        if box["on"]: a=go[0][box["mask"]]; Ec[k]=Ec.get(k,0)+a.T@a
    return f
bhs=[x.register_full_backward_hook(bh(k)) for k,x in mods.items()]; gen=torch.Generator().manual_seed(3)
for B in fit:                                       # error-side covariance from words sampled from the host itself (label-free)
    box["mask"]=B["mask"]; zz=z(B); p_=zz.detach().softmax(-1); y=torch.multinomial(p_,1,generator=gen); torch.autograd.grad(zz,[mods[k].weight for k in ks],p_.scatter_add(1,y,-torch.ones(len(y),1)))
box["on"]=False
for h in bhs: h.remove()
Ei={k:torch.linalg.inv(C+.1*C.diagonal().mean()*torch.eye(len(C))) for k,C in Ec.items()}; print("error covariances",len(Ei),round(time.time()-t0),flush=True)
for B in fit:
    zz=z(B); g=torch.autograd.grad(zz,[mods[k].weight for k in ks],(zz.detach().softmax(-1)-B["r"])/len(B["r"]))
    for k,v in zip(ks,g): G[k]=G[k]+v/len(fit)
for x_ in mods.values(): x_.weight.requires_grad_(False)
wt=sum(v.pow(2).sum() for v in W0.values()).sqrt(); B=fit[0]
print("G/W by matrix",{k.split("layers.")[-1].split("h.")[-1]:float("%.2g"%(G[k].norm()/W0[k].norm())) for k in ks[:8]},{k:float("%.2g"%W0[k].norm()) for k in ks[:4]})
t=torch.log(B["r"]+1e-30); f0=kl(t,lps(B))
for nm in ("plain, one size","white, each matrix","white, one size","both, each matrix","both, one size"):
    H=G if nm[0]=="p" else {k:(Ai[k]@g if con[k] else g@Ai[k]) for k,g in G.items()}
    if nm[0]=="b": H={k:(g@Ei[k] if con[k] else Ei[k]@g) for k,g in H.items()}; tot=sum(g.pow(2).sum() for g in H.values()).sqrt()
    tot=sum(g.pow(2).sum() for g in H.values()).sqrt()
    S={k:-W0[k].norm()*g/g.norm() for k,g in H.items()} if "each" in nm else {k:-wt*g/tot for k,g in H.items()}; o=[]; sl=sum((G[k]*S[k]).sum() for k in ks).item()
    for s in (1e-5,1e-4,3e-4,1e-3,3e-3): setw({k:s*S[k] for k in ks}); o.append("%.0e: shipped %+.3f reserved %+.3f new %+.3f"%(s,1-kl(t,lps(B))/f0,1-kl(tc,lps(cal))/kc,1-kl(tn,lps(new))/k0))
    setw(None); print(f"{nm:20s} slope {sl:.3g} |"," | ".join(o),round(time.time()-t0),flush=True)
