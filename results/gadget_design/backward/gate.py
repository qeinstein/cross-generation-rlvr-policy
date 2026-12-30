# complete nudges at one depth: h += size * sum_r g_r(h) B_r, 12 random draws, rank 8. forward: look-for and add from activations; mix: same look-for, add from the gradient of the shipped pushes
from common import *
torch.set_num_threads(2); name=sys.argv[1]; t0=time.time(); m,vid,E=load(name); F_=torch.load("shipped.pt"); n=m.config.num_hidden_layers; d=round(.55*n)-1
layer=[x for k,x in m.named_modules() if re.search(r"(layers|\.h)\.%d$"%d,k)][0]; Wo=m.get_output_embeddings().weight.detach(); box={}
def hk(mod,i,o):
    h=o[0] if isinstance(o,tuple) else o
    if box.get("leaf"): h=h.detach().requires_grad_(); box["h"]=h
    if box.get("f"): h=h+box["f"](h)
    return (h,)+o[1:] if isinstance(o,tuple) else h
layer.register_forward_hook(hk); X,mask=pad(E[:12]); Xe,_=pad(E[12:]); row=torch.arange(12).repeat_interleave(77); pos=torch.cat([torch.tensor(a[2:79]) for _,a in E[:12]]); rowe=torch.cat([torch.full((len(a[5::2]),),i) for i,(_,a) in enumerate(E[12:])]); pose=torch.cat([torch.tensor(a[5::2]) for _,a in E[12:]])
@torch.no_grad()
def ev(): return (m.base_model(Xe)[0][rowe,pose]@Wo[vid].T).log_softmax(-1)
ref=ev(); box["leaf"]=True; z=m.base_model(X)[0][row,pos]@Wo.T; box["leaf"]=False; h0=box["h"]; H=h0.detach()[row,pos]; mu=H.mean(0); A=H-mu; C=A.T@A/len(A); lam=.1*C.trace()/len(C); ev_,U=torch.linalg.eigh(C); Wh=U@torch.diag((ev_.clamp_min(0)+lam)**-.5)@U.T; size=A.norm(dim=1).median()
lp=z.detach().log_softmax(-1); p=lp.exp(); cand=vid[F_["cand"]]; g=torch.Generator().manual_seed(1); a=torch.randn(12,8,len(H),generator=g); b=torch.randn(12,8,len(H),generator=g); un=A/(A.norm(dim=1,keepdim=True)+1e-6*A.norm(dim=1).max()); phi=A@Wh; out={"forward scan, look-for + add":[],"mix, look-for forward + add gradient":[],"mix, one add per draw no gate":[]}
def put(f):
    s=.25
    for _ in range(3):
        box["f"]=lambda h:s*size*f(h); c=ev()-ref; s_=s*.4/c.abs().mean().item()
        if abs(s_/s-1)<.05: break
        s=min(s_,4*s)
    box["f"]=None; return c.numpy()
for q in range(13):
    k=min(q,11); L=a[k]@phi; sd=(phi@L.T).std(0); gate=lambda h:((h-mu)@Wh@L.T)/sd
    r=lp.scatter_add(1,cand,F_["w"][q]).softmax(-1); e,=torch.autograd.grad(z,h0,(p-r)/len(r),retain_graph=q<12); 
    B=b[k]@un; B=B/B.norm(dim=1,keepdim=True); out["forward scan, look-for + add"].append(put(lambda h:gate(h)@B))
    Bg=-(gate(h0.detach())*mask[...,None]).flatten(0,1).T@e.flatten(0,1); Bg=Bg/Bg.norm(); out["mix, look-for forward + add gradient"].append(put(lambda h:gate(h)@Bg)); v=-e.sum((0,1)); v=v/v.norm(); out["mix, one add per draw no gate"].append(put(lambda h:v))
np.savez(f"b1_{name}_gate.npz",**{k.replace(" ","_"):np.stack(v) for k,v in out.items()}); print("done",{k:round(float(np.abs(np.stack(v)).mean()),3) for k,v in out.items()},round(time.time()-t0),"s")
