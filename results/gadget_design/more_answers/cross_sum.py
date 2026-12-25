# cross_sum.py : all cross runs, share closed on choice problems, mean over seeds, 95% interval of the differences (drawing problems)
import glob, json, numpy as np
O="/home/fluxx/.cache/rlvr_tmp/more_opus/"; out={}; pick=np.random.default_rng(0).integers(0,64,(5000,64)); sh=lambda v,b,i:100*(1-v[i].sum(-1)/b[i].sum(-1)); al=np.arange(64)
for h in ("pythia","gpt2","smol"):
    Z=[dict(np.load(f)) for f in sorted(glob.glob(O+f"cxres_{h}_*.npz"))]
    if not Z: continue
    b=Z[0]["before"]; m={k:np.mean([z[k] for z in Z],0) for k in Z[0] if k!="before"}; r={k:round(float(sh(v,b,al)),2) for k,v in m.items()}
    one=[k for k in m if k.startswith("('one'") and "carried" in k]; avg=np.mean([m[k] for k in one],0); r["one family, mean of the two, carried"]=round(float(sh(avg,b,al)),2)
    for k in ("('both',) carried","('both+agree',) carried"): g=sh(m[k],b,pick)-sh(avg,b,pick); r[f"{k} minus one family"]=[round(float(sh(m[k],b,al)-sh(avg,b,al)),2),*[round(float(x),2) for x in np.quantile(g,(.025,.975))]]
    r["seeds"]=len(Z); out[h]=r
json.dump(out,open("/home/fluxx/Workspace/cross-generation-rlvr-policy/results/gadget_design/more_answers/cross_summary.json","w"),indent=1); print(json.dumps(out,indent=1))
