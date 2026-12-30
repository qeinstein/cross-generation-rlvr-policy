from common import *
name=sys.argv[1]; t0=time.time(); SS=[torch.load(f"src{w}.pt",weights_only=False) for w in range(3)]; S=SS[0]; O={n:sorted([o for x in SS for o in x["out"][n]],key=lambda o:o["q"]) for n in S["out"]}; PS=torch.empty(128,SS[0]["sums"].shape[1]); [PS[w::3].copy_(x["sums"]) for w,x in enumerate(SS)]; tr,ch,te=texts(); tok,m=load(name); L=m.config.num_hidden_layers; k=round(.65*L)
bl=m.transformer.h if name=="gpt2" else m.model.decoder.layers if name=="opt" else m.gpt_neox.layers if name=="pythia" else m.model.layers; lay=bl[k-1]
V=m.get_output_embeddings().weight.shape[0]; vt={w:i for i,w in enumerate(tok.convert_ids_to_tokens(list(range(min(V,len(tok)))))) if w}; pair=[(i,vt[w]) for i,w in enumerate(S["toks"]) if w in vt]; si,ti=[torch.tensor(x) for x in zip(*pair)]; W=m.get_output_embeddings()
bos=[tok.bos_token_id] if name=="opt" else []
D={n:[] for n in O};
def fwd(x,push=None):
    hd=None
    if push is not None:
        def f(mod,i,o): h=o[0] if isinstance(o,tuple) else o; h2=h+push(h); return (h2,)+tuple(o[1:]) if isinstance(o,tuple) else h2
        hd=lay.register_forward_hook(f)
    r=m.base_model(x,output_hidden_states=True); 
    if hd: hd.remove()
    return r
for n,T in (("train",tr),("choose",ch),("test",te)):
    for q,(t,s) in enumerate(T):
        ids,E=ends(tok,t+s,len(t)); c=[(i,p) for i,p in enumerate(O[n][q]["p"]) if p in E]
        if n!="train": c=c[::max(1,len(c)//35)][:35]
        a=torch.tensor([i for i,_ in c]); j=torch.tensor([E[p]+len(bos) for _,p in c]); x=torch.tensor([bos+ids]); r=fwd(x); D[n].append(dict(a=a,j=j,x=x,h=r.hidden_states[k][0,j].clone(),l=torch.log_softmax(W(r.last_hidden_state[0,j])[:,ti],-1) if n!="train" else None))
Hs=torch.cat([o["h"] for o in O["train"]]); Ds=torch.cat([o["d"] for o in O["train"]]); mu=Hs.mean(0); md=Ds.mean(0)
X=Hs-mu; C=X.T@X/len(X); lam=.03*C.diagonal().mean(); G=torch.linalg.solve(C+lam*torch.eye(len(C)),X.T@(Ds-md)/len(X))
hv=torch.cat([o["h"] for o in O["choose"]]); dv=torch.cat([o["d"] for o in O["choose"]]); print(name,"rule explains",round(float(1-((hv-mu)@G+md-dv).pow(2).sum()/(dv-md).pow(2).sum()),3),"of the state change on new texts; shared words",len(si),flush=True)
A=torch.cat([O["train"][q]["h"][d["a"]] for q,d in enumerate(D["train"])]); B=torch.cat([d["h"] for d in D["train"]]); Ps=PS; Pt=torch.stack([m.base_model(torch.tensor([bos+tok(s,add_special_tokens=False)["input_ids"]]),output_hidden_states=True).hidden_states[k][0,-1] for s in sums()])
def fit(a,b,perm=False,rank=None):
    if perm: b=b[torch.randperm(len(b),generator=torch.Generator().manual_seed(1))]
    ma,mb_=a.mean(0),b.mean(0); a,b=a-ma,b-mb_; sa,sb=a.pow(2).sum(1).mean().sqrt(),b.pow(2).sum(1).mean().sqrt(); U,s,Vt=torch.linalg.svd((a/sa).T@(b/sb),full_matrices=False); r=rank or min(len(a)-1,len(s)); return ma,mb_,sa,sb,U[:,:r]@Vt[:r]
rng=torch.Generator().manual_seed(2); Z=torch.linalg.svd(torch.randn(A.shape[1],B.shape[1],generator=rng),full_matrices=False); mp={"sums":fit(Ps,Pt),"sums, shuffled":fit(Ps,Pt,True),"same real texts":fit(A,B),"same real texts, shuffled":fit(A,B,True)}; mp["random rotation"]=(*mp["sums"][:4],Z[0]@Z[2])
# the average state of ordinary text is the origin when the rule reads (own text of the new model, needs no pairing)
def rule(M,own=False):
    ma,mb_,sa,sb,Q=M; c=B.mean(0) if own else mb_; s0=mu if own else ma; return lambda h:(((((h-c)/sb)@Q.T*sa+s0-mu)@G+md)/sa)@Q*sb
def const(M): ma,mb_,sa,sb,Q=M; v=(md/sa)@Q*sb; return lambda h:v.expand_as(h)
def kl(tl,q): p=tl.exp(); return (p*(tl-q)).sum(1)
def score(n,f):                                        # f: per text -> new log-probs on shared words
    a=b=0; per=[]
    for q,d in enumerate(D[n]):
        sh=O[n][q]["sh"][d["a"]][:,si].float(); tl=torch.log_softmax(d["l"]+sh,-1); x=kl(tl,d["l"]).sum().item(); y=kl(tl,f(q,d)).sum().item(); per.append((x,y))
    per=np.array(per); return 100*(1-per[:,1].sum()/per[:,0].sum()),per
def patched(p,g): return lambda q,d: torch.log_softmax(W(fwd(d["x"],lambda h:g*p(h)).last_hidden_state[0,d["j"]])[:,ti],-1)
tab=sum(o["sm"] for o in O["train"])[si]/sum(len(o["p"]) for o in O["train"])
arms={"temperature only":(lambda g:lambda q,d:torch.log_softmax(d["l"]*g,-1),(.8,.9,1.1,1.2,1.35,1.5,1.8)),"one number per word (list)":(lambda g:lambda q,d:torch.log_softmax(d["l"]+g*tab,-1),(.3,.6,1,1.5))}
gs=(.1,.3,.6,1.)
for n,M in mp.items(): arms["rule via "+n]=(lambda g,p=rule(M,True):patched(p,g),gs)
arms["constant push via same real texts"]=(lambda g,p=const(mp["same real texts"]):patched(p,g),gs); arms["constant push via sums"]=(lambda g,p=const(mp["sums"]):patched(p,g),gs)
arms["rule via sums, Neon's centring"]=(lambda g,p=rule(mp["sums"]):patched(p,g),gs)
res={}; pers={}
for n,(mk,gg) in arms.items():
    c=[(score("choose",mk(g))[0],g) for g in gg]; b=max(c); v,per=score("test",mk(b[1])); pers[n]=per; i=np.random.default_rng(0).integers(0,len(per),(1000,len(per))); bs=100*(1-per[i,1].sum(1)/per[i,0].sum(1)); T=pers["temperature only"]; df=bs-100*(1-T[i,1].sum(1)/T[i,0].sum(1))
    res[n]=dict(closed=v,ci=np.percentile(bs,[2.5,97.5]).tolist(),over_temp=np.percentile(df,[2.5,50,97.5]).tolist(),strength=b[1],choose=c); print(f"{name:7s}{n:36s}{v:6.1f} [{np.percentile(bs,2.5):5.1f},{np.percentile(bs,97.5):5.1f}]  over temperature {np.median(df):+5.1f} [{np.percentile(df,2.5):+5.1f},{np.percentile(df,97.5):+5.1f}]  strength {b[1]}  {time.time()-t0:.0f}s",flush=True)
print(name,"test places",sum(len(d["j"]) for d in D["test"])); json.dump(res,open(f"res_{name}.json","w"),indent=1)
