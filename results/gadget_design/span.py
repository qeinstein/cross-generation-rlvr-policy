# can a rank-1 nudge at every layer be written with N shipped words? host SmolLM2-135M; shift = (instruct - base) clipped to 3, on maths answers; arms limit read / add directions to the span of N vectors
import sys,re,json,time,numpy as np,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
W="/home/fluxx/.cache/rlvr_tmp/fwdscan/"; S="/home/fluxx/.cache/rlvr_tmp/shared/"; T0=time.time(); steps=int(sys.argv[1]); arms=sys.argv[2].split(","); torch.manual_seed(0)
b=json.load(open(S+"student_token_bytes_hex.json")); L=lambda n:np.load(S+"qwen_teacher/"+n+".npy",mmap_mode="r"); ids,io,pl=L("ids"),L("idoff"),L("plen"); T=[]
for k in range(0,1000,3):
    s=b"".join(bytes.fromhex((b[t] if t<len(b) else "") or "") for t in ids[io[k]+pl[k]:io[k+1]]).decode("utf8","ignore")
    if s.isascii() and len(s)>900: T.append(s)
    if len(T)==56: break
tok=AutoTokenizer.from_pretrained(W+"smol"); X=torch.tensor([tok(s)["input_ids"][:96] for s in T]); scanX,trX,teX=X[:16],X[16:48],X[48:]
m=AutoModelForCausalLM.from_pretrained(W+"smol",dtype=torch.float32).eval().requires_grad_(False); t=AutoModelForCausalLM.from_pretrained(W+"smoli",dtype=torch.float32).eval().requires_grad_(False)
VS=torch.unique(torch.cat([X.flatten(),torch.arange(1000)])); new=torch.full((m.config.vocab_size,),-1); new[VS]=torch.arange(len(VS))   # score on the words that occur, renormalised: 15x cheaper
class O: pass
def lite(M):
    R=M.lm_head.weight[VS]
    def f(x): o=O(); o.logits=M.model(x).last_hidden_state@R.T; return o
    return f
full=m; m,t=lite(full),lite(t)
def target(x):
    with torch.no_grad(): p=m(x).logits[:,4:].log_softmax(-1); q=t(x).logits[:,4:].log_softmax(-1); return (p+(q-p).clamp(-3,3)).log_softmax(-1).half()
kl=lambda q,p:(q.exp()*(q-p)).sum(-1).mean()
trT=torch.cat([target(x) for x in trX.split(8)]); teT=torch.cat([target(x) for x in teX.split(8)]); del t; print("targets %.0fs"%(time.time()-T0),flush=True)
lay=full.model.layers; n=len(lay); d=full.config.hidden_size; H=[None]*n; G=[None]*n; P=[None]*n; mode="scan"
def hook(l):
    def f(mod,i,o):
        h=o[0] if isinstance(o,tuple) else o
        if mode=="scan": h=h.detach().requires_grad_() if l==0 else h; h.retain_grad() if l else None; H[l]=h; return (h,)+o[1:] if isinstance(o,tuple) else h
        if mode=="off": return o
        mu,s,A,B=P[l]; h=h+(((h-mu)/s)@A)[...,None]*(s*B); return (h,)+o[1:] if isinstance(o,tuple) else h
    return f
for l in range(n): lay[l].register_forward_hook(hook(l))
hs,gs=[[] for _ in lay],[[] for _ in lay]
for x in scanX.split(4):
    lp=m(x).logits[:,:-1].log_softmax(-1); (-lp.gather(-1,new[x[:,1:]][...,None]).sum()).backward()
    for l in range(n): hs[l].append(H[l].detach()[:,4:-1].reshape(-1,d)); gs[l].append(H[l].grad[:,4:-1].reshape(-1,d))
hs=[torch.cat(h) for h in hs]; gs=[torch.cat(g) for g in gs]; mus=[h.mean(0) for h in hs]; sc=[(h-u).pow(2).mean().sqrt() for h,u in zip(hs,mus)]
mode="off"
with torch.no_grad(): k0=np.mean([kl(teT[i:i+4].float(),m(teX[i:i+4]).logits[:,4:].log_softmax(-1)).item() for i in range(0,8,4)])
print("KL before %.4f, activation words %d"%(k0,len(hs[0])),flush=True); mode="on"; print("scan %.0fs"%(time.time()-T0),flush=True)
def basis(kind,N,l,g):
    if kind=="free": return torch.eye(d)
    M={"act":hs[l]-mus[l],"err":gs[l],"rand":torch.randn(len(hs[l]),d,generator=g)}[kind][torch.randperm(len(hs[l]),generator=g)[:N]]; return torch.linalg.qr(M.T)[0].T
for arm in arms:                                         # read:add:N
    r,a,N=arm.split(":"); N=int(N); g=torch.Generator().manual_seed(1); QA=[basis(r,N,l,g) for l in range(n)]; QB=[basis(a,N,l,g) for l in range(n)]
    ca=[torch.randn(len(q),generator=g).div(len(q)**.5).requires_grad_() for q in QA]; cb=[torch.zeros(len(q),requires_grad=True) for q in QB]
    opt=torch.optim.Adam([{"params":ca,"lr":.01},{"params":cb,"lr":.01}]); t0=time.time(); hist=[]
    for st in range(steps):
        for z in opt.param_groups: z["lr"]=.01*min(1,(st+1)/5)*(1-st/steps)
        for l in range(n): P[l]=(mus[l],sc[l],ca[l]@QA[l],cb[l]@QB[l])
        i=(st*4)%32; loss=kl(trT[i:i+4].float(),m(trX[i:i+4]).logits[:,4:].log_softmax(-1)); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ca+cb,1.); opt.step(); hist.append(loss.item())
    with torch.no_grad():
        for l in range(n): P[l]=(mus[l],sc[l],ca[l]@QA[l],cb[l]@QB[l])
        k=np.mean([kl(teT[i:i+4].float(),m(teX[i:i+4]).logits[:,4:].log_softmax(-1)).item() for i in range(0,8,4)])
    print("%-16s train KL first 8 %.4f last 8 %.4f | new texts %.4f, closes %.1f%% (%.0fs)"%(arm,np.mean(hist[:8]),np.mean(hist[-8:]),k,100*(1-k/k0),time.time()-t0),flush=True)
