import json, sys, time, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(1); torch.set_grad_enabled(False); torch.set_flush_denormal(True)
R="/home/fluxx/.cache/rlvr_tmp/"; F=R+"fwdscan/"
def load(n): return AutoTokenizer.from_pretrained(F+n), AutoModelForCausalLM.from_pretrained(F+n, dtype=torch.float32, attn_implementation="eager" if n=="pythia" else "sdpa").eval()
def texts():
    d=json.load(open(R+"research_lane3/stand.json")); out=[]
    for i in np.random.default_rng(7).permutation(len(d)):
        try: s=b"".join(bytes.fromhex(x) for x in d[i]["words"]).decode("utf-8")
        except UnicodeDecodeError: continue
        t=d[i]["problem"][:220]+"\n\nAnswer: "; 
        if s.isascii() and t.isascii() and len(s)>300: out.append((t,s[:420]))
    return out[:40],out[40:52],out[52:92]            # train, choose, test
def ends(tok,s,a):                                    # token index ending at each character position of the answer part
    e=tok(s,add_special_tokens=False,return_offsets_mapping=True); return e["input_ids"],{b:i for i,(x,b) in enumerate(e["offset_mapping"]) if b>=a}
def sums():
    P=[]
    for a in range(2,18):
        for b in range(2,10): P.append([f"Compute {a} + {b} =",f"If x = {a} then {b}x =",f"The product of {a} and {b} is",f"{a*b} divided by {b} equals"][len(P)%4])
    return P
