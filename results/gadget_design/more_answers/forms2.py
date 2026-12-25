# forms.py MODEL OUT.jsonl "json settings" ... : fits forms of the rule on a share of the training problems; early stop on dev (960-1023); scored on choice (128-191) once per run.
import sys, json, time, numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(1); torch.set_flush_denormal(True); O="/home/fluxx/.cache/rlvr_tmp/more_opus/"; name,out=sys.argv[1],sys.argv[2]; t00=time.time()
Z=np.load(O+f"prep_{name}.npz"); x,h,d,ci,last,pr,V=(torch.from_numpy(Z[k]) for k in ("x","h","d","ci","last","pr","V")); W=len(Z["words"]); ci=ci.long()
q=(h+d).log_softmax(-1); kl0=(q.exp()*(q-h)).sum(-1); del d
I=lambda l,u:((pr>=l)&(pr<u)).nonzero()[:,0]; dev,cho=I(960,1024),I(128,192); lv=last.unique(); lt=torch.searchsorted(lv,last.contiguous())
kl=lambda p,i:(q[i].exp()*(q[i]-(h[i]+p).log_softmax(-1))).sum(-1)
class M(torch.nn.Module):
    def __init__(s,c,g):
        super().__init__(); p=torch.nn.Parameter; s.c=c; r=c["r"]; s.deps=c["deps"]; n=len(s.deps)*c["k"]; rn=lambda *a:torch.randn(*a,generator=g)
        s.b,s.t=p(torch.zeros(W+1)),p(torch.zeros(())); s.C=p(rn(W+1,r)*0.01)
        if n: s.U=p(rn(n,r)/max(n,1)**.5)
        if c["text"]: s.A=torch.nn.ParameterList([p(rn(len(lv),r)*0.05) for _ in range(c["text"])])
        if c["tie"]: s.M=p(rn(256,r)*0.01); s.register_buffer("V",torch.cat([V*c.get("vs",.1),torch.zeros(1,256)]))
        if c.get("shrink"): s.register_buffer("sh",torch.cat([c["mass"]/(c["mass"]+c["shrink"]),torch.zeros(1)])[:,None])
        if c["gate"]: s.G=p(torch.zeros(r))
        if c["mlp"]: s.P,s.Q=p(rn(r,c["mlp"])/r**.5),p(rn(c["mlp"],r)*0.01)
    def forward(s,i):
        c=s.c; z=0
        if s.deps: z=F.dropout(x[i][:,s.deps,:c["k"]].flatten(1).float(),c["drop"],s.training)@s.U
        for k in range(c["text"]): z=z+F.dropout(s.A[k][lt[i,k]],c["tdrop"],s.training)
        if c["mlp"]: z=z+F.dropout(F.gelu(z@s.P),0.2,s.training)@s.Q
        j=ci[i]; t=s.t+(z@s.G)[:,None] if c["gate"] else s.t
        C=s.C*s.sh if c.get("shrink") else s.C
        if c["tie"]: C=s.V@s.M+(0 if c.get("noC") else C)
        return t*h[i]+(s.b[j]+torch.einsum("nkr,nr->nk",F.embedding(j,C),z))*(j<W)
BASE=dict(k=128,r=64,lr=1e-3,drop=.5,deps=[1,2,3],text=0,tdrop=.3,tie=0,gate=0,mlp=0,wd=1e-2,share=1.0,draw=0,seed=0,steps=700,bs=2048,cwd=None,ema=.99)
def closed(m,i,full=False): m.eval(); v=torch.cat([kl(m(b),b) for b in i.split(16384)]); m.train(); s=100*(1-v.sum()/kl0[i].sum()).item(); return (s,v) if full else s
def run(c):
    t0=time.time(); c={**BASE,**c}; g=torch.Generator().manual_seed(c["seed"]); torch.manual_seed(c["seed"]); names=np.arange(192,960); keep=np.random.default_rng(c["draw"]).permutation(names)[:round(len(names)*c["share"])]
    tr=torch.from_numpy(np.isin(pr.numpy(),keep)).nonzero()[:,0]; m=M({**c,"mass":torch.zeros(W+1).index_add_(0,ci[tr].flatten(),h[tr].exp().flatten())[:W]},g); slow=[m.b,m.t]; rest=[p for n,p in m.named_parameters() if n not in("b","t","C")]
    opt=torch.optim.AdamW([{"params":slow,"lr":3e-3},{"params":[m.C],"lr":c["lr"],"weight_decay":c["wd"] if c["cwd"] is None else c["cwd"]},{"params":rest,"lr":c["lr"]}],weight_decay=c["wd"],betas=(.9,.99)); N=c["steps"]; sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min((s+1)/50,1-s/N))
    e={k:v.clone() for k,v in m.state_dict().items()}; best=(-1e9,);bestr=-1e9; perm=torch.randperm(len(tr),generator=g); at=0
    for s in range(1,N+1):
        if at+c["bs"]>len(tr): perm=torch.randperm(len(tr),generator=g); at=0
        i=tr[perm[at:at+c["bs"]]]; at+=c["bs"]; loss=kl(m(i),i).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        with torch.no_grad():
            b=min(c["ema"],s/(s+10)); [e[k].lerp_(v,1-b) for k,v in m.state_dict().items() if k not in("V","sh")]
            if s%50==0:
                raw={k:v.clone() for k,v in m.state_dict().items()}; r=closed(m,dev); m.load_state_dict(e); a=closed(m,dev); m.load_state_dict(raw); bestr=max(bestr,r)
                if a>best[0]: best=(a,s,{k:v.clone() for k,v in e.items()})
    m.load_state_dict(best[2])
    with torch.no_grad(): ch,v=closed(m,cho,True); ti=closed(m,tr[torch.randperm(len(tr),generator=g)[:30000]])
    res={**{k:v for k,v in c.items() if v!=BASE.get(k) and k!="save"},"places":len(tr),"dev":round(best[0],2),"dev_raw":round(bestr,2),"step":best[1],"of":N,"choice":round(ch,2),"train":round(ti,2),"t":round(m.t.item(),3),"s":round(time.time()-t0)}
    tag=c.get("save"); res.pop("save",None)
    if tag: P=pr[cho].numpy()-128; np.savez(O+f"per_{tag}.npz",left=np.bincount(P,v.numpy(),64),before=np.bincount(P,kl0[cho].numpy(),64)); torch.save({"c":c,"s":best[2]},O+f"m_{tag}.pt")
    print(tag or "",json.dumps(res),flush=True); open(out,"a").write(json.dumps({**res,"tag":tag})+"\n")
if __name__=="__main__":
    print("places train/dev/choice",int(((pr>=192)&(pr<960)).sum()),len(dev),len(cho),"plain KL",round(kl0[cho].mean().item(),4),round(time.time()-t00),"s",flush=True)
    for s in sys.argv[3:]: run(json.loads(s))
