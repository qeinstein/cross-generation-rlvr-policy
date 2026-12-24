from common import *
torch.set_num_threads(2); lp={}
for n in ("smol","smoli"):
    m,vid,E=load(n); X,_=pad(E)
    with torch.no_grad(): lp[n]=torch.stack([m(X[i:i+1]).logits[0,torch.tensor(E[i][1])][:,vid].log_softmax(-1) for i in range(15)])
a=lp["smol"][:12,2:79].flatten(0,1); d=(lp["smoli"]-lp["smol"]); cand=a.topk(4,-1).indices
w=torch.randn(12,len(a),4,generator=torch.Generator().manual_seed(1))*1.5; real=d[:12,2:79].flatten(0,1).gather(1,cand).clamp(-3,3)
torch.save(dict(cand=cand,w=torch.cat([w,real[None]]),shift_new=d[12:15,5::2].flatten(0,1)),"shipped.pt"); print("places",len(a),"distinct candidates",len(cand.unique()),"real shift mean abs",round(real.abs().mean().item(),3))
