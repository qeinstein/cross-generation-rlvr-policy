# read.py MODEL SHARD SHARDS : a small model reads Qwen3's saved answers; keep its states at 45, 75, 95% depth after every place that both tokenizers share
import json, sys, time, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(1); torch.set_grad_enabled(False); torch.set_flush_denormal(True); t0=time.time(); R="/home/fluxx/.cache/rlvr_tmp/"; name,w,nw=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
Q=R+"shared/qwen_teacher/"; L={k:np.load(Q+k+".npy",mmap_mode="r") for k in ("off","ids","idoff","plen","prompt")}; H=json.load(open(R+"shared/student_token_bytes_hex.json")); pr={o["k"]:o["problem"] for o in json.load(open(R+"research_lane3/g_student_s42_m2048_n1024.json"))}
tok=AutoTokenizer.from_pretrained(R+"fwdscan/"+name); m=AutoModelForCausalLM.from_pretrained(R+"fwdscan/"+name,dtype=torch.float32).eval(); D=m.config.num_hidden_layers; ks=[round(D*x) for x in (.45,.75,.95)]
perm=np.random.default_rng(11).permutation(len(L["prompt"])); use=[]
for a in perm:
    y=np.array(L["ids"][L["idoff"][a]+L["plen"][a]:L["idoff"][a+1]]); b=[bytes.fromhex(H[t]) if t<len(H) and H[t] else b"" for t in y]; s=b"".join(b); p=pr[int(L["prompt"][a])]
    if len(y)>=80 and s.isascii() and p.isascii(): use.append((int(a),y,b,p))
    if len(use)==480: break
NR,NA=280,100; own=0 if name=="smol" else 1          # 280 answers for the rule; then 100 different ones for the source's averages and 100 others for the host's
job=[("rule",u) for u in use[:NR]]+[("avg",u) for u in use[NR+own*NA:NR+(own+1)*NA]]; out=[]
for n,(kind,(a,y,b,p)) in enumerate(job):
    if n%nw!=w: continue
    N=300 if kind=="rule" else 250; b=b[:N]; pre=p[-200:]+"\n\nAnswer: "; e=tok(pre+b"".join(b).decode("ascii"),add_special_tokens=False,return_offsets_mapping=True)
    ends={x[1]:i for i,x in enumerate(e["offset_mapping"])}; c=len(pre)+np.concatenate([[0],np.cumsum([len(x) for x in b])]); j=[k for k in range(2,len(b)) if int(c[k]) in ends]
    h=m.base_model(torch.tensor([e["input_ids"]]),output_hidden_states=True).hidden_states; i=[ends[int(c[k])] for k in j]
    out.append((kind,a,np.array(j),y[np.array(j)-1],y[np.array(j)-2],torch.stack([h[k][0,i] for k in ks],1).numpy().astype(np.float32)))
f=lambda q:np.concatenate([np.atleast_1d(x) for x in q])
np.savez(f"st_{name}_{w}.npz",kind=f([[o[0]=="rule"]*len(o[2]) for o in out]),a=f([[o[1]]*len(o[2]) for o in out]),j=f([o[2] for o in out]),l1=f([o[3] for o in out]),l2=f([o[4] for o in out]),X=np.concatenate([o[5] for o in out])); print(name,w,"answers",len(out),"places",sum(len(o[2]) for o in out),round(time.time()-t0),"s")
