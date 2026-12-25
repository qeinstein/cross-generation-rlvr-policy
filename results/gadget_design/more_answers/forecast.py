# forecast.py : from curve.jsonl, forms.jsonl, tables.jsonl: mean choice share per size, three extrapolations to 8x and 16x, paired intervals of the forms against "base"
import json, glob, numpy as np
O="/home/fluxx/.cache/rlvr_tmp/more_opus/"; J=lambda f:[json.loads(l) for l in open(f) if l.strip()]; C=J("curve.jsonl"); F=J("forms.jsonl"); T=J("tables.jsonl"); out={}
def fc(name,pts,kind="choice"):
    n=np.array(sorted(pts)); y=np.array([np.mean(pts[k]) for k in n]); r={"points":{str(k):round(float(v),2) for k,v in zip(n,y)}}; big=np.array([8,16.])
    p=np.polyfit(np.log2(n[-3:]),y[-3:],1); r["straight line in log size, last 3 (too high)"]=[round(float(v),1) for v in np.polyval(p,np.log2(big))]
    for a in (.5,1.0): X=np.stack([np.ones(len(n)),-n**-a],1); w=np.sqrt(n/n.max()); c=np.linalg.lstsq(X*w[:,None],y*w,rcond=None)[0]; r[f"A-B/n^{a}"]=[round(float(c[0]-c[1]*v**-a),1) for v in big]+["limit %.1f"%c[0],"misfit %.2f"%np.abs(X@c-y).max()]
    g=y[-1]-y[-2]; r["each doubling adds 0.8 of the one before"]=[round(float(y[-1]+g*sum(.8**i for i in range(1,k+1))),1) for k in (3,4)]
    if len(n)>4: a,b=y[0],y[1]; r["back test: size 1 foretold from 1/16 and 1/8"]={"0.8 rule":round(float(b+(b-a)*1.952),1),"straight line":round(float(b+3*(b-a)),1),"true":round(float(y[-1]),1)}
    out[name]=r
def pts(rows,f): d={}; [d.setdefault(r.get("share",1.0),[]).append(f(r)) for r in rows]; return d
R=[r for r in C if r.get("deps")!=[] and r.get("drop")==.3]+[r for r in F if r["tag"]=="base"][:1]; fc("rule",pts(R,lambda r:r["choice"])); fc("rule, dev score",pts(R,lambda r:r["dev"]))
X=[r for r in C if r.get("deps")==[]]+[r for r in F if r["tag"]=="textonly"]; fc("text-only stand-in (4 last words, rank 64)",pts(X,lambda r:r["choice"]))
for k in ("word","table2"): fc(k,pts(T,lambda r:r["choice"][k]))
out["train share, rule"]={str(k):round(float(np.mean(v)),1) for k,v in sorted(pts(R,lambda r:r["train"]).items())}
b=np.load(O+"per_base.npz"); pick=np.random.default_rng(0).integers(0,64,(5000,64)); G={}
for f in sorted(glob.glob(O+"per_*.npz")):
    z=np.load(f); s=lambda v,i:100*(1-v[i].sum(-1)/z["before"][i].sum(-1)); a=np.arange(64); g=s(z["left"],pick)-s(b["left"],pick); G[f.split("per_")[1][:-4]]={"choice":round(float(s(z["left"],a)),2),"minus base":round(float(s(z["left"],a)-s(b["left"],a)),2),"95%":[round(float(v),2) for v in np.quantile(g,(.025,.975))]}
out["forms"]=G; json.dump(out,open("forecast.json","w"),indent=1); print(json.dumps(out,indent=1))
