"""Does anything learned with REAL labels on other models add to a host's OWN votes?
Small-step law: moving a policy along a per-answer score s by k nats of KL changes P(right) by sqrt(2k)*cov(right,s)/std(s), all taken inside a problem.
So r = within-problem correlation of the score with right IS the first-order value of any update direction, whatever the wiring."""
import json,gzip,re,sys,numpy as np
from collections import Counter
sys.path.insert(0,'/home/fluxx/.cache/rlvr_tmp/dec26_D')
B='results/step1_teacher_eval/'
def box(t):
    k=t.rfind('\\boxed'); i=t.find('{',k) if k>=0 else -1
    if i<0: return None
    d=0
    for j in range(i,len(t)):
        d+=(t[j]=='{')-(t[j]=='}')
        if d==0: return re.sub(r'\\(text|mathrm|textbf)\{([^}]*)\}',r'\2',re.sub(r'\\[,;! ]|\\left|\\right|\s|\$|\\%|%','',t[i+1:j])).replace('dfrac','frac').replace('tfrac','frac').rstrip('.')
    return None
def load(n):
    g=json.load(open(B+f'grades_v2/{n}.json'))['grades']; r=json.load(gzip.open(B+f'generations/{n}.json.gz'))['rows']
    return {x['id']:[(s['text'],int(k)) for s,k in zip(x['samples'],gr)] for x,gr in zip(r,g)}
TK=re.compile(r'\\[a-zA-Z]+|[A-Za-z]+|\d|\n+|[^\sA-Za-z\d]')
def toks(t): 
    w=TK.findall(t[:12000]); w=['#' if x.isdigit() else ('\n' if x[0]=='\n' else x) for x in w]; return w
def feats(t):
    w=toks(t); c=Counter(w); c.update(a+'|'+b for a,b in zip(w,w[1:])); c.update({'^'+x:1 for x in w[:3]}); return c
def pack(files):
    P=[]
    for f in files:
        d=load(f)
        for i,s in d.items():
            a=[box(t) for t,_ in s]; c=Counter(x for x in a if x)
            P.append(dict(id=i,f=f,y=np.array([k for _,k in s],float),ans=a,vote=np.array([(c[x]-1)/(len(s)-1) if x else -.34 for x in a]),
              cnt=[feats(t) for t,_ in s],sc=np.array([[np.log(len(t)+1),x is not None,t.count('boxed'),np.log1p(t.count('\n\n'))] for (t,_),x in zip(s,a)],float)))
    return P
def merge(P,n):   # pool the settings of one problem so that the vote uses all samples
    D={}
    for p in P: D.setdefault(p['id'],[]).append(p)
    out=[]
    for i,q in D.items():
        a=sum((p['ans'] for p in q),[]); c=Counter(x for x in a if x); m=len(a)
        out.append(dict(id=i,y=np.concatenate([p['y'] for p in q]),ans=a,vote=np.array([(c[x]-1)/(m-1) if x else -1/m for x in a]),cnt=sum((p['cnt'] for p in q),[]),sc=np.concatenate([p['sc'] for p in q])))
    return out
S='__s42'
host=merge(pack([f'student_1.7b__dev__simplerl__T{t}{S}' for t in ('0.3','0.5','0.7')]),12)
src={'7B base':merge(pack([f'teacher_7b_base__confirm__simplerl__T1.0{S}',f'teacher_7b_base__confirm__harness__T0.7{S}']),8),
     '7B RL':merge(pack([f'teacher_7b__confirm__simplerl__T1.0{S}',f'teacher_7b__confirm__harness__T0.7{S}']),8)}
allsrc=src['7B base']+src['7B RL']
df=Counter(); 
for p in allsrc: 
    for c in p['cnt']: df.update(c.keys())
V=[w for w,_ in df.most_common(4000)]; ix={w:i for i,w in enumerate(V)}
def mat(P):
    X=[];y=[];v=[];g=[]
    for k,p in enumerate(P):
        M=np.zeros((len(p['y']),len(V)+4),np.float32)
        for r,c in enumerate(p['cnt']):
            for w,n in c.items():
                j=ix.get(w)
                if j is not None: M[r,j]=np.log1p(n)
        M[:,-4:]=p['sc']; M-=M.mean(0); X.append(M); y.append(p['y']-p['y'].mean()); v.append(p['vote']-p['vote'].mean()); g+= [k]*len(M)
    return np.concatenate(X),np.concatenate(y),np.concatenate(v),np.array(g)
Xh,yh,vh,gh=mat(host); Xs,ys,vs,gs=mat(allsrc); sd=Xs.std(0)+1e-3; Xh/=sd; Xs/=sd
def ridge(X,y,lam): K=X@X.T; return X.T@np.linalg.solve(K+lam*np.trace(K)/len(K)*np.eye(len(K)),y)
def corr(s,y): return float((s@y)/np.sqrt((s@s)*(y@y)+1e-12))
nh=len(host); G=[np.where(gh==k)[0] for k in range(nh)]
def boot(f,B=400,sub=None):
    r=np.random.default_rng(0); sub=np.arange(nh) if sub is None else sub; b=[]
    for _ in range(B): i=np.concatenate([G[k] for k in r.choice(sub,len(sub))]); b.append(f(i))
    return [round(float(q),3) for q in np.percentile(b,[2.5,97.5])]
R={}
def show(n,s,ref=None):
    R[n]=dict(r=round(corr(s,yh),3),ci=boot(lambda i:corr(s[i],yh[i])))
    if ref is not None: R[n]['minus_vote']=boot(lambda i:corr(s[i],yh[i])-corr(ref[i],yh[i]))
    print(f'{n:62s}',R[n],flush=True)
print('host answers',len(yh),'source answers',len(ys))
# choose ridge strength on sources only: train on 7B base, judge on 7B RL
nb=sum(len(p['y']) for p in src['7B base']); best=max((corr(Xs[nb:]@ridge(Xs[:nb],ys[:nb],l),ys[nb:]),l) for l in (1,10,100,1000)); lam=best[1]; print('source-to-source r, lam',best)
show('A. own vote on the same problem (needs 12 answers)',vh)
w=ridge(Xs,ys,lam); sj=Xh@w; show('B. text judge, REAL labels, other models',sj)
rg=np.random.default_rng(0); show('   same, labels shuffled inside problems',Xh@ridge(Xs,ys[np.concatenate([rg.permutation(np.where(gs==k)[0]) for k in range(gs.max()+1)])],lam))
js=np.zeros(len(ys)); js[:nb]=Xs[:nb]@ridge(Xs[nb:],ys[nb:],lam); js[nb:]=Xs[nb:]@ridge(Xs[:nb],ys[:nb],lam)
c=np.linalg.lstsq(np.c_[vs/vs.std(),js/js.std()],ys,rcond=None)[0]; print('weights learned on sources: vote, judge',c.round(3))
show('C. vote + portable judge (weights from the sources)',c[0]*vh/vs.std()+c[1]*sj/js.std(),vh)
# held-out problems: what the host can teach itself from its own votes on N problems, against the same with portable axes
rows=[]
U,_,Wt=np.linalg.svd(Xs[np.random.default_rng(1).choice(len(Xs),2500,False)],full_matrices=False)
q=32; Z=Wt[:q]*1.0                                           # big text directions of the sources
half=np.array([k%2 for k in gs]); ws=[ridge(Xs[(gs%8)==k],ys[(gs%8)==k],lam) for k in range(8)]; Ax=np.stack([a/np.linalg.norm(a) for a in ws]) # 8 axes that real labels point at
for N in (50,100,200):
    acc={k:[] for k in ('own votes, all words','own GOLD, all words','own votes, 8 portable axes','portable judge alone','portable judge + own votes')}
    for sd_ in range(8):
        r=np.random.default_rng(sd_); perm=r.permutation(nh); tr=np.concatenate([G[k] for k in perm[:N]]); te=np.concatenate([G[k] for k in perm[200:]])
        wv=ridge(Xh[tr],vh[tr],lam); wg=ridge(Xh[tr],yh[tr],lam); A=Xh@Ax.T; wa=ridge(A[tr],vh[tr],.1)
        z=lambda s:s/s.std(); own=z(Xh@wv)
        for k,s in {'own votes, all words':own,'own GOLD, all words':Xh@wg,'own votes, 8 portable axes':A@wa,'portable judge alone':sj,'portable judge + own votes':own+z(sj)}.items(): acc[k].append(corr(s[te],yh[te]))
    print('N problems =',N,{k:f'{np.mean(v):.3f} ({min(v):.3f}..{max(v):.3f})' for k,v in acc.items()},flush=True); R[f'heldout_N{N}']={k:[round(float(np.mean(v)),3),round(min(v),3),round(max(v),3)] for k,v in acc.items()}
# quality of vote pairs
ok=n=0
for p in host:
    c=Counter(x for x in p['ans'] if x)
    if len(c)<2: continue
    m=c.most_common(1)[0][0]
    a=[y for y,x in zip(p['y'],p['ans']) if x==m]; b=[y for y,x in zip(p['y'],p['ans']) if x!=m]
    if a and b: 
        d=[u-v for u in a for v in b]; ok+=np.mean([u>0 for u in d]); R.setdefault('_bad',[]).append(np.mean([u<0 for u in d])); n+=1
R['pairs']=dict(problems=n,majority_better=round(ok/n,3),majority_worse=round(float(np.mean(R.pop('_bad'))),3)); print('vote pairs',R['pairs'])
s2=np.mean([p['y'].var() for p in host]); print('std of right inside a problem',round(float(np.sqrt(s2)),3)); R['std_right']=float(np.sqrt(s2))
json.dump(R,open('/home/fluxx/.cache/rlvr_tmp/dec26_D/axes.json','w'),indent=1)
