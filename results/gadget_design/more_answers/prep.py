# prep.py MODEL : places of st_MODEL_all_* joined with the RL shift; whitened states (measured on training places); word vectors from the reader's own output matrix, by word name.
# train = problems 192-959, dev = 960-1023 (stopping and settings), choice = 128-191 (scored). Problems 0-127 are never loaded.
import sys, json, glob, numpy as np, torch, time
from safetensors import safe_open
from transformers import AutoTokenizer
torch.set_num_threads(1); t0=time.time(); R="/home/fluxx/.cache/rlvr_tmp/"; O=R+"more_opus/"; name=sys.argv[1]; K=160
L={k:np.load(R+f"shared/qwen_teacher/{k}.npy",mmap_mode="r") for k in ("off","ids","idoff","plen","prompt","top","host","shift")}
Z=[np.load(f) for f in sorted(glob.glob(O+f"st_{name}_all_*.npz"))]; a=np.concatenate([z["a"] for z in Z]); j=np.concatenate([z["j"] for z in Z]); o=np.lexsort((j,a)); a,j=a[o],j[o]
pr=np.array(L["prompt"])[a]; assert pr.min()>=128; pos=np.array(L["off"])[a]+j; tr=(pr>=192)&(pr<960)
at=np.array(L["idoff"])[a]+np.array(L["plen"])[a]+j; ids=np.array(L["ids"]); last=np.stack([ids[at-k] for k in (1,2,3,4)],1)
inv=np.argsort(o); n0=0; X=None
for z in Z:  # one shard at a time through a file on disk, so memory stays small
    v=z["X"]; X=np.lib.format.open_memmap(O+f"tmp_{name}.npy","w+",np.float16,(len(a),)+v.shape[1:]) if X is None else X; X[inv[n0:n0+len(v)]]=v; n0+=len(v); del v
X.flush(); x=np.zeros((len(a),X.shape[1],K),np.float16)
for q in range(X.shape[1]):
    s=torch.tensor(X[np.flatnonzero(tr)[::3],q].astype(np.float32)); mu=s.mean(0); w,U=torch.linalg.eigh((s-mu).T@(s-mu)/len(s)); P=U[:,-K:].flip(1)/w[-K:].flip(0).clamp(min=1e-6*w[-1]).sqrt(); print("depth",q,"first",K,"hold %.3f"%(w[-K:].sum()/w.sum()),flush=True)
    for i in range(0,len(a),50000): x[i:i+50000,q]=((torch.tensor(X[i:i+50000,q].astype(np.float32))-mu)@P).clamp(-30,30).numpy()
top=np.array(L["top"][pos]); h=torch.log_softmax(torch.tensor(np.array(L["host"][pos]).astype(np.float32)),1).numpy(); d=np.array(L["shift"][pos]).astype(np.float32)/256
mass=np.bincount(top[tr].ravel(),np.exp(h[tr]).ravel()); words=np.sort(np.argsort(-mass)[:min(16000,(mass>0).sum())]); small=np.full(top.max()+1,len(words)); small[words]=np.arange(len(words))
H=json.load(open(R+"shared/student_token_bytes_hex.json")); tok=AutoTokenizer.from_pretrained(R+"fwdscan/"+name)
with safe_open(R+f"fwdscan/{name}/model.safetensors","pt") as f:
    key=[k for k in f.keys() if "embed_out" in k] or [k for k in f.keys() if "embed_tokens" in k or "wte" in k]; E=f.get_tensor(key[0]).float()
ok=np.zeros(len(words)); V=torch.zeros(len(words),E.shape[1])
for i,w in enumerate(words):
    s=bytes.fromhex(H[w]).decode("utf8","ignore") if w<len(H) and H[w] else ""; e=tok(s,add_special_tokens=False)["input_ids"] if s else []
    if e: V[i]=E[e].mean(0); ok[i]=len(e)
g=torch.tensor(ok>0); m=V[g].mean(0); w,U=torch.linalg.eigh((V[g]-m).T@(V[g]-m)/g.sum()); V=((V-m)@(U[:,-256:].flip(1)/w[-256:].flip(0).sqrt()))*g[:,None]
np.savez(O+f"prep_{name}.npz",x=x,h=h,d=d,ci=small[top].astype(np.int32),top=top,last=last.astype(np.int32),pr=pr,a=a,pos=pos,words=words,V=V.numpy(),mass=mass[words])
print(name,"places",len(a),{k:int(((pr>=l)&(pr<u)).sum()) for k,(l,u) in dict(train=(192,960),dev=(960,1024),choice=(128,192)).items()},"words",len(words),"one-token %.2f"%(ok==1).mean(),round(time.time()-t0),"s")
