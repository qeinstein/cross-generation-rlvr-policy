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
fit=[batch(range(i,i+3)) for i in range(0,12,3)]; new=batch(range(28,34)); cal=new; W0={k:x.weight.data for k,x in mods.items()}
def setw(D):
    for k,x in mods.items(): x.weight.data=W0[k] if D is None else W0[k]+D[k]
A={}; hs=[]; sel=lambda t:t[box["mask"]] if t.dim()==3 else t[box["mask"].flatten()]
@torch.no_grad()
def lps(B): return z(B).log_softmax(-1)
def tg(lp,B,w=None): return lp.scatter_add(1,B["cand"],B["w"] if w is None else w).log_softmax(-1)
box={}
for k,x in mods.items(): hs.append(x.register_forward_hook((lambda k:lambda mo,i,o:A.__setitem__(k,A.get(k,0)+(lambda a:a.T@a)(sel(i[0]))))(k)))
for B in fit: box["mask"]=B["mask"]; B["r"]=tg(lps(B),B).exp()
for h in hs: h.remove()
Ai={}; share={}
for k,C in A.items():
    if any(torch.equal(C,A[j]) for j in Ai if j.rsplit(".",1)[0]==k.rsplit(".",1)[0] and len(A[j])==len(C)): Ai[k]=[Ai[j] for j in Ai if len(A[j])==len(C) and torch.equal(C,A[j])][0]; continue
    Ai[k]=torch.linalg.inv(C+.1*C.diagonal().mean()*torch.eye(len(C)))
Ec={}
def bh(k):
    def f(mo,gi,go): a=sel(go[0]); Ec[k]=Ec.get(k,0)+a.T@a
    return f
bhs=[x.register_full_backward_hook(bh(k)) for k,x in mods.items()]; gs=torch.Generator().manual_seed(3)
for x_ in mods.values(): x_.weight.requires_grad_(True)
for B in fit:                                       # error-side covariance: words sampled from the host itself, no labels
    box["mask"]=B["mask"]; zz=z(B); p_=zz.detach().softmax(-1); y=torch.multinomial(p_,1,generator=gs); torch.autograd.grad(zz,[mods[k].weight for k in ks],p_.scatter_add(1,y,-torch.ones(len(y),1)))
for h in bhs: h.remove()
Ei={}
for k in list(Ec): C=Ec.pop(k); Ei[k]=torch.linalg.inv(C+.1*C.diagonal().mean()*torch.eye(len(C)))
A.clear(); base_new=lps(new); base_cal=lps(cal); tn,tc=tg(base_new,new),tg(base_cal,cal); kl=lambda t,l:(t.exp()*(t-l)).sum(1).mean().item(); k0,kc=kl(tn,base_new),kl(tc,base_cal); kf0=None; print(name,"ready",round(time.time()-t0),"s places",sum(len(B["row"]) for B in fit),"KL new",round(k0,3),flush=True)

# pushes: 0 = the real RL shift, 1..7 = the same numbers scrambled over places and candidates (same scramble in every host: keyed by text and character position)
nP=8; GG=[{k:0. for k in ks} for _ in range(nP)]
rng=np.random.default_rng(0); SW=[pickle.loads(pickle.dumps(T)) for _ in range(nP)]
allw=np.concatenate([[w for _,_,w in p] for _,p in T[:12]])
for q in range(1,nP):
    pm=rng.permutation(allw.size); f=allw.flatten()[pm].reshape(-1,4); i=0
    for a in range(12): SW[q][a]=(T[a][0],[(p,c,list(f[i+j])) for j,(p,c,_) in enumerate(T[a][1])]); i+=len(T[a][1])
T0=T; ws=[]
for q in range(nP): T=SW[q]; ws.append([batch(range(i,i+3))["w"] for i in range(0,12,3)])
T=T0; cw=[batch(range(i,i+3))["cand"] for i in range(0,12,3)]
for x_ in mods.values(): x_.weight.requires_grad_(True)
for j,B in enumerate(fit):
    zz=z(B); lp=zz.detach().log_softmax(-1); p=lp.exp()
    for q in range(nP):
        r=lp.scatter_add(1,cw[j],ws[q][j]).softmax(-1); g=torch.autograd.grad(zz,[mods[k].weight for k in ks],(p-r)/len(r),retain_graph=q<nP-1)
        for k,v in zip(ks,g): GG[q][k]=GG[q][k]+v
    del zz,g
for x_ in mods.values(): x_.weight.requires_grad_(False)
print("gradients",round(time.time()-t0),flush=True); wt=sum(v.pow(2).sum() for v in W0.values()).sqrt(); out={}; ref=base_new[:,vid].log_softmax(-1); st={"plain":1e-5,"input":3e-4,"both":1e-3}
for nm in ("both","input","plain"):
    res=[]
    for q in range(nP):
        S={}
        for k,g in GG[q].items():
            if nm!="plain": g=Ai[k]@g if con[k] else g@Ai[k]
            if nm=="both": g=g@Ei[k] if con[k] else Ei[k]@g
            S[k]=-g
        tot=sum(g.pow(2).sum() for g in S.values()).sqrt(); s=st[nm]
        for t in range(4):
            setw({k:s*wt*S[k]/tot for k in ks}); c=lps(new)[:,vid].log_softmax(-1)-ref; a=c.abs().mean().item()
            if .08<a<.13: break
            s*=min(max(.1/a,.1),10)
        st[nm]=s; res.append(c.numpy())
    out[nm]=np.stack(res); print(name,nm,"size %.1e move %.3f"%(s,a),round(time.time()-t0),flush=True); np.savez(f"agree_{name}.npz",where=np.stack([new["row"].numpy(),new["pos"].numpy()]),**out)
setw(None)
