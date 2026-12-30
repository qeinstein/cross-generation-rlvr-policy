from common import *
w,nw=int(sys.argv[1]),int(sys.argv[2])
t0=time.time(); tr,ch,te=texts(); tb,mb=load("smol"); ti,mi=load("smoli"); L=mb.config.num_hidden_layers; k=round(.65*L); assert tb("a b 12")["input_ids"]==ti("a b 12")["input_ids"]
def run(s,a,cap=None):
    ids,E=ends(tb,s,a); x=torch.tensor([ids]); hb=mb.model(x,output_hidden_states=True); hi=mi.model(x,output_hidden_states=True); return E,hb,hi
out={"train":[],"choose":[],"test":[]}
for n,S in (("train",tr),("choose",ch),("test",te)):
    for q,(t,s) in enumerate(S):
        if q%nw!=w: continue
        E,hb,hi=run(t+s,len(t)); p=list(E); j=[E[q] for q in p]
        lb=torch.log_softmax(mb.lm_head(hb.last_hidden_state[0,j]),-1); li=torch.log_softmax(mi.lm_head(hi.last_hidden_state[0,j]),-1)
        sh=(li-lb).clamp(-3,3); out[n].append(dict(q=q,p=p,h=hb.hidden_states[k][0,j].clone(),d=(hi.hidden_states[k]-hb.hidden_states[k])[0,j].clone(),sh=sh.half() if n!="train" else None,sm=sh.sum(0) if n=="train" else None))
pr=[mb.model(torch.tensor([tb(s)["input_ids"]]),output_hidden_states=True).hidden_states[k][0,-1].clone() for i,s in enumerate(sums()) if i%nw==w]
torch.save(dict(out=out,sums=torch.stack(pr),toks=tb.convert_ids_to_tokens(list(range(mb.lm_head.weight.shape[0])))),f"src{w}.pt"); print("source done",round(time.time()-t0),"s",{n:sum(len(o["p"]) for o in v) for n,v in out.items()})
