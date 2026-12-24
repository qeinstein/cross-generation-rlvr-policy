# real RL shift (RL teacher minus its base) at word ends of shared texts, candidates as byte strings, no language model needed
import re,json,numpy as np,pickle
SH="/home/fluxx/.cache/rlvr_tmp/shared/"; b=json.load(open(SH+"student_token_bytes_hex.json")); L=lambda n:np.load(SH+"qwen_teacher/"+n+".npy",mmap_mode="r")
ids,io,pl,off,top,tb,tr=L("ids"),L("idoff"),L("plen"),L("off"),L("top"),L("tbase"),L("trl"); by=lambda t:bytes.fromhex((b[t] if t<len(b) else "") or ""); out=[]; sh=[]
for k in range(0,1000,3):
    tk=ids[io[k]+pl[k]:io[k+1]]; bs=[by(t) for t in tk]; s=b"".join(bs)
    try: s=s.decode("ascii")
    except: continue
    end=np.cumsum([len(x) for x in bs]); w=[x.end() for x in re.finditer(r"\S+",s)]
    if len(w)<150: continue
    pos=[]
    for e in w[2:80]:
        j=np.searchsorted(end,e)
        if end[j]!=e or j+1>=len(tk): continue                      # the word must end where a source token ends
        i=off[k]+j+1; c=top[i]; a,r=tb[i].astype(float),tr[i].astype(float); o=np.argsort(-np.maximum(a,r)); cs=[];ws=[]
        for q in o:
            x=by(c[q])
            try: x=x.decode("ascii")
            except: continue
            if x.strip()=="" and "\n" not in x: continue
            cs.append(x); ws.append(float(np.clip(r[q]-a[q],-3,3)))
            if len(cs)==4: break
        if len(cs)==4: pos.append((e,cs,ws)); sh+=ws
    out.append((s[:w[80]],pos))
    if len(out)==40: break
pickle.dump(out,open("rl.pkl","wb")); print(len(out),"texts",sum(len(p) for _,p in out),"places, mean |shift| %.3f, share above 1: %.3f"%(np.abs(sh).mean(),(np.abs(sh)>1).mean())); print(out[0][1][5:9])
