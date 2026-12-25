# tables.py SHARE DRAW : the fair two-word table and one push per word (code of scripts/names_step1.py) on the places of prep_pythia, settings on dev (960-1023), scored on choice (128-191)
import sys, json, types, numpy as np, torch, time
sys.dont_write_bytecode=True; torch.set_num_threads(1); sys.path.insert(0,"/home/fluxx/Workspace/cross-generation-rlvr-policy/scripts"); import names_step1 as n1
O="/home/fluxx/.cache/rlvr_tmp/more_opus/"; share,draw=float(sys.argv[1]),int(sys.argv[2]); t0=time.time(); Z=np.load(O+"prep_pythia.npz"); pr=Z["pr"]; keep=np.random.default_rng(draw).permutation(np.arange(192,960))[:round(768*share)]
I=lambda m:torch.tensor(np.flatnonzero(m)); D=types.SimpleNamespace(rows={"fit":I(np.isin(pr,keep)),"choice":I(pr>=960),"test":I(pr<192)}) # "test" here = the choice problems 128-191
D.top=torch.tensor(Z["top"].astype(np.int64)); D.h=torch.tensor(Z["h"]); D.q=(D.h+torch.tensor(Z["d"])).log_softmax(-1); D.kl0=(D.q.exp()*(D.q-D.h)).sum(-1); l=torch.tensor(Z["last"].astype(np.int64)); l1,l2=l[:,0],l[:,1]
D.kl=types.MethodType(n1.Data.kl,D); D.closed=types.MethodType(n1.Data.closed,D); B=int(max(D.top.max(),l.max()))+1; n1.LAMS,n1.ROUNDS=(5,30,100),(30,14,5); lv=[n1.Level(D,c,B) for c in (torch.zeros_like(l1),l1,l2*B+l1)]; best={}
for t in (.15,):
    for n,x in zip(("word","table1","table2"),n1.fitted_tables(D,t,lv)):
        if n not in best or x["choice"]>best[n]["choice"]: best[n]=x
P=pr[pr<192]-128; r={n:round(D.closed(D.kl(x["test"],D.rows["test"]),"test"),2) for n,x in best.items()}; v=D.kl(best["table2"]["test"],D.rows["test"]).numpy()
if share==1: np.savez(O+"per_table2.npz",left=np.bincount(P,v,64),before=np.bincount(P,D.kl0[D.rows["test"]].numpy(),64))
o={"share":share,"draw":draw,"places":len(D.rows["fit"]),"choice":r,"dev":{n:round(x["choice"],2) for n,x in best.items()},"t":best["table2"]["t"],"s":round(time.time()-t0)}; print(json.dumps(o),flush=True); open("/home/fluxx/Workspace/cross-generation-rlvr-policy/results/gadget_design/more_answers/tables.jsonl","a").write(json.dumps(o)+"\n")
