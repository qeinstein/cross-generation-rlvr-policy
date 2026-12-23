# one model reads the same 40 maths texts; keep the residual stream at the last token of every word at 10 relative depths
import sys,re,json,time,numpy as np,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
W="/home/fluxx/.cache/rlvr_tmp/fwdscan/"; name=sys.argv[1]; S="/home/fluxx/.cache/rlvr_tmp/shared/"
b=json.load(open(S+"student_token_bytes_hex.json")); L=lambda n:np.load(S+"qwen_teacher/"+n+".npy",mmap_mode="r")
ids,io,pl=L("ids"),L("idoff"),L("plen"); T=[]
for k in range(0,1000,3):
    s=b"".join(bytes.fromhex((b[t] if t<len(b) else "") or "") for t in ids[io[k]+pl[k]:io[k+1]]).decode("utf8","ignore")
    w=[m.end() for m in re.finditer(r"\S+",s)]
    if s.isascii() and len(w)>=150: T.append((s[:w[149]],w[:150]))
    if len(T)==40: break
tok=AutoTokenizer.from_pretrained(W+name); m=AutoModelForCausalLM.from_pretrained(W+name,dtype=torch.float32).eval()
n=m.config.num_hidden_layers; dep=[round(f*n) for f in np.arange(.05,1,.1)]; t0=time.time(); H=[]; nt=0
with torch.inference_mode():
    for s,w in T:
        e=tok(s,return_offsets_mapping=True,add_special_tokens=False); end=np.array([o[1] for o in e["offset_mapping"]]); nt+=len(end)
        at=np.searchsorted(end,w)  # first token that reaches the end of the word
        h=m.base_model(torch.tensor([e["input_ids"]]),output_hidden_states=True).hidden_states
        H.append(torch.stack([h[d][0,at] for d in dep]).half().numpy())
np.save(W+name+".npy",np.stack(H,1)); print(name,"layers",n,"depths",dep,"tokens",nt,"%.0fs"%(time.time()-t0),np.stack(H,1).shape)
