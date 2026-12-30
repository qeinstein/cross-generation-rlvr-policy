# read.py MODEL WHICH SHARD SHARDS : a small model reads Qwen3-1.7B's cached answers (problems >= 128 only); states at four depths after every place both tokenizers share.
# WHICH: all | choice (problems 128-191) . Output ~/.cache/rlvr_tmp/more_opus/st_MODEL_WHICH_SHARD.npz
import json, sys, time, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(1); torch.set_grad_enabled(False); torch.set_flush_denormal(True); t0=time.time(); R="/home/fluxx/.cache/rlvr_tmp/"; name,which,w,nw=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
Q=R+"shared/qwen_teacher/"; L={k:np.load(Q+k+".npy",mmap_mode="r") for k in ("off","ids","idoff","plen","prompt")}; H=json.load(open(R+"shared/student_token_bytes_hex.json")); pr={o["k"]:o["problem"] for o in json.load(open(R+"research_lane3/g_student_s42_m2048_n1024.json"))}
tok=AutoTokenizer.from_pretrained(R+"fwdscan/"+name); m=AutoModelForCausalLM.from_pretrained(R+"fwdscan/"+name,dtype=torch.float32).eval(); D=m.config.num_hidden_layers
ks=sorted({1,*[round(D*x) for x in (.45,.75,.95)]}); MAX=1000 if name=="gpt2" else 2000; print(name,"depths",ks,flush=True)
P=np.array(L["prompt"]); use=[a for a in range(len(P)) if P[a]>=128 and (which=="all" or P[a]<192)][w::nw]; use.sort(key=lambda a:-(L["idoff"][a+1]-L["idoff"][a])); job=[]; skip=0
for a in use:
    y=np.array(L["ids"][L["idoff"][a]+L["plen"][a]:L["idoff"][a+1]]); b=[bytes.fromhex(H[t]) if t<len(H) and H[t] else b"" for t in y]; s=b"".join(b); p=pr[int(P[a])]
    if not s.isascii(): # cut at the first token that is not plain ASCII
        c=next(i for i,x in enumerate(b) if not x.isascii()); b,y=b[:c],y[:c]; skip+=1
    if len(y)<5: continue
    pre=p.encode("ascii","replace").decode()[-400:]+"\n\nAnswer: "; e=tok(pre+b"".join(b).decode("ascii"),add_special_tokens=False,return_offsets_mapping=True)
    ends={x[1]:i for i,x in enumerate(e["offset_mapping"][:MAX])}; c=len(pre)+np.concatenate([[0],np.cumsum([len(x) for x in b])]); j=[k for k in range(2,len(b)) if int(c[k]) in ends and c[k]>c[k-1]]
    job.append((int(a),e["input_ids"][:MAX],np.array(j,dtype=int),np.array([ends[int(c[k])] for k in j],dtype=int)))
out=[];n=0
for q in range(0,len(job),4):
    B=job[q:q+4]; x=torch.zeros(len(B),max(len(z[1]) for z in B),dtype=torch.long)
    for r,z in enumerate(B): x[r,:len(z[1])]=torch.tensor(z[1])
    h=m.base_model(x,output_hidden_states=True).hidden_states
    for r,(a,ids,j,i) in enumerate(B): out.append((a,j,torch.stack([h[k][r,i] for k in ks],1).numpy().astype(np.float16)))
    n+=x.numel()
    if q%40==0: print(q,len(job),n,round(time.time()-t0),"s",flush=True)
np.savez(R+f"more_opus/st_{name}_{which}_{w}.npz",a=np.concatenate([np.full(len(o[1]),o[0]) for o in out]),j=np.concatenate([o[1] for o in out]),X=np.concatenate([o[2] for o in out]),ks=ks); print(name,w,"answers",len(out),"cut",skip,"places",sum(len(o[1]) for o in out),round(time.time()-t0),"s")
