import sys,re,json,time,numpy as np,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
W="/home/fluxx/.cache/rlvr_tmp/fwdscan/"; SH="/home/fluxx/.cache/rlvr_tmp/shared/"
def texts(n=15):
    b=json.load(open(SH+"student_token_bytes_hex.json")); L=lambda n:np.load(SH+"qwen_teacher/"+n+".npy",mmap_mode="r"); ids,io,pl=L("ids"),L("idoff"),L("plen"); T=[]
    for k in range(0,1000,3):
        s=b"".join(bytes.fromhex((b[t] if t<len(b) else "") or "") for t in ids[io[k]+pl[k]:io[k+1]]).decode("utf8","ignore"); w=[x.end() for x in re.finditer(r"\S+",s)]
        if s.isascii() and len(w)>=150: T.append((s[:w[79]],w[:80]))
        if len(T)==n: break
    return T
V=json.load(open(W+"vocab_words.json"))
def load(name):
    tok=AutoTokenizer.from_pretrained(W+("smol" if name=="smoli" else name)); m=AutoModelForCausalLM.from_pretrained(W+name,dtype=torch.float32).eval().requires_grad_(False)
    vid=torch.tensor([tok(" "+v,add_special_tokens=False)["input_ids"][0] for v in V]); E=[]
    for s,w in texts():
        e=tok(s,return_offsets_mapping=True,add_special_tokens=False); end=np.array([o[1] for o in e["offset_mapping"]]); E.append((e["input_ids"],np.searchsorted(end,w)))
    return m,vid,E
def pad(E):
    L=max(len(x) for x,_ in E); return torch.tensor([x+[0]*(L-len(x)) for x,_ in E]),torch.tensor([[1]*len(x)+[0]*(L-len(x)) for x,_ in E]).bool()
