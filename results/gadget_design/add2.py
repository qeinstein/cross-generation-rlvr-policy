# do "add" weights b, fixed once, push the next word the same way in another family? forward version: sum b_j h(j); backward version: sum b_j dlogp(next word)/dh(j)
import sys,re,json,time,numpy as np,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
W="/home/fluxx/.cache/rlvr_tmp/fwdscan/"; name=sys.argv[1]; S="/home/fluxx/.cache/rlvr_tmp/shared/"; torch.manual_seed(0)
b=json.load(open(S+"student_token_bytes_hex.json")); L=lambda n:np.load(S+"qwen_teacher/"+n+".npy",mmap_mode="r"); ids,io,pl=L("ids"),L("idoff"),L("plen"); T=[]
for k in range(0,1000,3):
    s=b"".join(bytes.fromhex((b[t] if t<len(b) else "") or "") for t in ids[io[k]+pl[k]:io[k+1]]).decode("utf8","ignore"); w=[x.end() for x in re.finditer(r"\S+",s)]
    if s.isascii() and len(w)>=150: T.append((s[:w[79]],w[:80]))
    if len(T)==15: break
tok=AutoTokenizer.from_pretrained(W+name); m=AutoModelForCausalLM.from_pretrained(W+name,dtype=torch.float32).eval().requires_grad_(False)
V=json.load(open(W+"vocab_words.json")); vid=torch.tensor([tok(" "+v,add_special_tokens=False)["input_ids"][0] for v in V])
n=m.config.num_hidden_layers; d=round(float(sys.argv[2])*n)-1; layer=[x for k,x in m.named_modules() if re.search(r"(layers|\.h)\.%d$"%d,k)][0]
E=[]; Wo=m.get_output_embeddings().weight.detach()
for s,w in T:
    e=tok(s,return_offsets_mapping=True,add_special_tokens=False); end=np.array([o[1] for o in e["offset_mapping"]]); E.append((torch.tensor([e["input_ids"]]),torch.tensor(np.searchsorted(end,w))))
box={}
def grab(mod,i,o):
    h=o[0] if isinstance(o,tuple) else o
    if "add" in box: h=h+box["add"]
    else: h=h.detach().requires_grad_(); box["h"]=h
    return (h,)+o[1:] if isinstance(o,tuple) else h
layer.register_forward_hook(grab); H,G=[],[]; t0=time.time()
for x,at in E[:12]:                                    # the scan: activations and backward errors at the shipped words
    box.pop("add",None); lp=m(x).logits[0].log_softmax(-1); q=at[:-1]; q=q[q+1<x.shape[1]]; loss=lp[q,x[0,q+1]].sum(); g,=torch.autograd.grad(loss,box["h"]); H.append(box["h"].detach()[0,at[2:79]]); G.append(g[0,at[2:79]]*1.0)
H,G=torch.cat(H),torch.cat(G); mu=H.mean(0); A=H-mu; C=A.T@A/len(A); lam=.1*C.trace()/len(C); ev,U=torch.linalg.eigh(C); half=lambda p:U@torch.diag((ev.clamp_min(0)+lam)**p)@U.T
un=lambda M:M/(M.norm(dim=1,keepdim=True)+1e-6*M.norm(dim=1).max()); size=(A.norm(dim=1).median()).item(); D={"forward unit rows":un(A),"backward unit rows":un(G)}
c=torch.randn(12,len(H),generator=torch.Generator().manual_seed(1)); out={}
with torch.no_grad():
    ev_=E[12:15]; base=[]; box["add"]=0.
    def run(v):
        box["add"]=v; return torch.cat([(m.base_model(x)[0][0,at[5::2]]@Wo[vid].T).log_softmax(-1) for x,at in ev_])
    ref=run(0.)
    for k,M in D.items():
        v=c@M; v=v/v.norm(dim=1,keepdim=True)*size*.25; out[k]=torch.stack([run(z)-ref for z in v]).numpy()
np.savez(W+"add2_%s_%s.npz"%(name,sys.argv[2]),**{k.replace(" ","_"):v for k,v in out.items()}); print(name,"layer",d,"of",n,"%.0fs"%(time.time()-t0),{k:round(float(np.abs(v).mean()),3) for k,v in out.items()},flush=True)
