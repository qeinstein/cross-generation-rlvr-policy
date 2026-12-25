# ens.py : one file holding three rules side by side (the pushes of three seeds averaged; still one linear map in the new model) against single seeds; choice problems 128-191
import sys, io, contextlib, json, numpy as np, torch
S="/home/fluxx/Workspace/cross-generation-rlvr-policy/results/gadget_design/more_answers/"; sys.argv=["forms2.py","pythia","/dev/null"]; exec(open(S+"forms2.py").read()); out={}; P=pr[cho].numpy()-128
for n in ("base","gate"):
    ms=[]
    for k in ("","1","2"):
        z=torch.load(O+f"m_{n}{k}.pt",weights_only=False); c={**z["c"],"mass":torch.ones(W)}; m=M(c,torch.Generator()); m.load_state_dict({**{k2:v for k2,v in m.state_dict().items()},**z["s"]}); m.eval(); ms.append(m)
    with torch.no_grad():
        for i,nm in ((dev,"dev"),(cho,"choice")):
            single=[]; tot=0
            for m in ms: v=torch.cat([kl(m(b),b) for b in i.split(8192)]); single.append(round(100*(1-v.sum()/kl0[i].sum()).item(),2))
            v=torch.cat([kl(sum(m(b) for m in ms)/3,b) for b in i.split(8192)]); out[f"{n} {nm}"]={"single":single,"averaged":round(100*(1-v.sum()/kl0[i].sum()).item(),2)}
        np.savez(O+f"per_{n}_avg3.npz",left=np.bincount(P,v.numpy(),64),before=np.bincount(P,kl0[cho].numpy(),64))
json.dump(out,open(S+"ens.json","w"),indent=1); print(json.dumps(out,indent=1))
