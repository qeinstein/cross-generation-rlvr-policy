import numpy as np,itertools,sys
W="/home/fluxx/.cache/rlvr_tmp/fwdscan/"; F=("smol","gpt2","opt","pythia"); D={f:np.load(W+"add_%s_%s.npz"%(f,sys.argv[1])) for f in F}
z=lambda x:(lambda y:y/np.sqrt((y**2).sum(-1,keepdims=True)))(x-x.mean(-1,keepdims=True))
print("depth",sys.argv[1],"same weights, change of next-word scores: correlation between two families (same direction / different direction), averaged over places")
for k in D["smol"].files:
    o=[]
    for a,b in itertools.combinations(F,2):
        x,y=[z(np.nan_to_num(D[f][k]).mean(1)) for f in (a,b)]; M=x@y.T; o.append((np.diag(M).mean(),(M.sum()-np.trace(M))/(M.size-len(M)),(M.argmax(1)==np.arange(len(M))).mean()))
    o=np.array(o); print("  %-28s same %.2f different %.2f, right partner found %.0f%% (chance 8%%) | by pair"%(k,*o.mean(0)[:2],100*o[:,2].mean()),o[:,0].round(2))
