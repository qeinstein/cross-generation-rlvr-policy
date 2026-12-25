# Positive control: the same rule in the model it was learnt in, the true state change there, and the true change carried to Pythia.
import sys
sys.argv=[sys.argv[0],sys.argv[1]]; code=open("tgt.py").read(); cut=code.index("arms={"); exec(code[:cut])
KEEP=14
for n in D: D[n]=D[n][:KEEP if n=="test" else 5 if n=="choose" else None]
def at(q_n,q,d,carry):                                # the true change of the state, put at the marked places only
    v=carry(O[q_n][q]["d"][d["a"]])
    def push(h): z=torch.zeros_like(h); z[0,d["j"]]=v; return z
    return push
I=(mu,mu,torch.tensor(1.),torch.tensor(1.),torch.eye(len(mu))) if name=="smol" else None; T={}
maps={"at home":I} if I else {"same real texts":mp["same real texts"],"sums":mp["sums"],"random rotation":mp["random rotation"]}
for n,M in maps.items():
    ma,mb_,sa,sb,Q=M
    for tag,mk in (("rule",lambda g:patched(rule(M,I is None),g)),("true change",None)):
        for g in ((.3,1.) if tag=="rule" else (.3,1.) if I is None else (1.,)):
            f=mk(g) if mk else (lambda q,d,g=g:torch.log_softmax(W(fwd(d["x"],at("test",q,d,lambda v:g*(v/sa)@Q*sb)).last_hidden_state[0,d["j"]])[:,ti],-1))
            print(f"{name:7s}{tag:12s} {n:18s} strength {g}: {score('test',f)[0]:6.1f}%  {time.time()-t0:.0f}s",flush=True)
