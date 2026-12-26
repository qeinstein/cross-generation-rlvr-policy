"""Can a host's own agreement choose which parts of a shipped change to keep? 24 disjoint parts of the shift (kind of word x sharpening/rest x place). Slopes from cached plain answers:
agreement = same final answer as ONE other plain answer (free signal), right = truth. Choose on half the problems by agreement, read the slope of 'right' on the other half. 400 random halves."""
from pathlib import Path
src=open(Path(__file__).parent/"attrib2.py").read(); exec(src.split('print("\\n-- totals")')[0])
import sys as _s; _s.path.insert(0,"/home/fluxx/Workspace/cross-generation-rlvr-policy")
from src.eval_harness.math_grader_v2 import math_answers_match_v2 as same
def kind(b):
    t=b.decode("utf8","replace").strip()
    return 0 if re.fullmatch(r"\d+",t) else 1 if t=="" or re.fullmatch(r"[*#`\-_:.,;!?$()\[\]\\{}|]+",t) else 2 if re.search(r"[=+*/^<>\\{}]",t) else 3
kt=np.array([kind(b) for b in names]+[3])[top]
other={g["id"]:g for g in json.load(open(L3/"g_d_qwen.json"))}; mine=[G[L["prompt"][i]] for i in A]
ag=np.array([bool(g["pred"]) and g["id"] in other and bool(other[g["id"]].get("pred")) and bool(same(g["pred"],other[g["id"]]["pred"])) for g in mine],float); print("agrees with one other plain answer",ag.mean().round(3),"right if so",ok[ag>0].mean().round(3),"right if not",ok[ag==0].mean().round(3))
Xr=X  # the baseline for agreement must not contain that other answer's success; for 'right' it may
Z,N=[],[]
for k,kn in enumerate(("digits","layout","maths","words")):
    for part,pn in ((beta*hh,"sharp"),(rest,"rest")):
        for a,b,t in ((0,50,"start"),(50,200,"middle"),(200,9999,"late")):
            z,v=score(part*((kt==k)&((pos>=a)&(pos<b))[:,None])); Z.append(z); N.append(f"{kn} {pn} {t}")
Z=np.stack(Z,1); er=resid(ok); ea=resid(ag); Sr,Sa=100*er[:,None]*Z,100*ea[:,None]*Z
print("whole shift: right %+.1f, agreement %+.1f"%(Sr.sum(1).mean(),Sa.sum(1).mean()))
for j in np.argsort(-Sr.mean(0)): print(f"  {N[j]:22s} right {Sr[:,j].mean():+6.1f} (se {Sr[:,j].std()/n**.5:.1f})   agreement {Sa[:,j].mean():+6.1f} (se {Sa[:,j].std()/n**.5:.1f})")
r=np.random.default_rng(0); out=[]
for _ in range(400):
    m=np.zeros(n,bool); m[r.permutation(n)[:n//2]]=1; keep=Sa[m].mean(0)>0; true=Sr[m].mean(0)>0; rnd=r.permutation(keep); o=Sr[~m].mean(0); out.append((o.sum(),o[keep].sum(),o[true].sum(),o[rnd].sum(),keep.sum()))
o=np.array(out); print("slope of right on the other half: whole %.1f | parts kept by agreement %.1f | by labels %.1f | as many random parts %.1f | parts kept %.1f of 24"%tuple(o.mean(0))); d=o[:,1]-o[:,0]; print("agreement choice minus whole: mean %.1f, 95%% of splits [%.1f, %.1f]"%(d.mean(),*np.percentile(d,[2.5,97.5])))
print(round(time.time()-t0),"s")
