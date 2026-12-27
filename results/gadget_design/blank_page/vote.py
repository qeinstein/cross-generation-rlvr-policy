# How far does the host's own majority reach, and where is the shift adapter right when the majority is wrong?
import json,gzip,re,random
from collections import Counter,defaultdict
B='results/step1_teacher_eval/'
def box(t):
    k=t.rfind('\\boxed'); 
    if k<0: return None
    i=t.find('{',k); 
    if i<0: return None
    d=0
    for j in range(i,len(t)):
        d+=(t[j]=='{')-(t[j]=='}')
        if d==0: 
            s=t[i+1:j]; s=re.sub(r'\\(text|mathrm|textbf)\{([^}]*)\}',r'\2',s); return re.sub(r'\\[,;! ]|\\left|\\right|\s|\$|\^\\circ|\^\{\\circ\}|\\%|%','',s).replace('dfrac','frac').replace('tfrac','frac').rstrip('.')
    return None
def L(n,T):
    f=f'{n}__dev__simplerl__T{T}__s42.json'; g=json.load(open(B+'grades_v2/'+f)); r=json.load(gzip.open(B+'generations/'+f+'.gz'))['rows']
    return {x['id']:[(box(s['text']),k,len(s['text'])) for s,k in zip(x['samples'],gr)] for x,gr in zip(r,g['grades'])}
base={T:L('student_1.7b',T) for T in ('0.3','0.5','0.7','1.0')}; sh={T:L('student_1.7b+c4_teacher_s42',T) for T in ('0.3','0.5','0.7')}
ids=list(base['0.7']); rng=random.Random(0)
def vote(s):
    c=Counter(a for a,_,_ in s if a); 
    if not c: return 0.
    m=max(c.values()); w=[a for a in c if c[a]==m]; return sum(max(k for a2,k,_ in s if a2==a) for a in w)/len(w)
out={}
def ci(v):
    r=random.Random(1); b=sorted(100*sum(r.choices(v,k=len(v)))/len(v) for _ in range(2000)); return [round(b[50],1),round(b[1949],1)]
for nm,Ts in (('T0.7 x4',('0.7',)),('T0.5+0.7 x8',('0.5','0.7')),('T0.3-0.7 x12',('0.3','0.5','0.7')),('T0.3-1.0 x16',('0.3','0.5','0.7','1.0'))):
    v=[vote(sum((base[T][i] for T in Ts),[])) for i in ids]; o=[max(k for T in Ts for _,k,_ in base[T][i]) for i in ids]
    out[nm]=dict(majority=round(100*sum(v)/300,1),ci=ci(v),any_right=round(100*sum(o)/300,1)); print(nm,out[nm])
nobox=100*sum(a is None for T in ('0.3','0.5','0.7') for i in ids for a,_,_ in base[T][i])/3600
print('no boxed answer base %.1f%%  shift %.1f%%'%(nobox,100*sum(a is None for T in sh for i in ids for a,_,_ in sh[T][i])/3600))
# split problems by the vote of T0.3+T1.0 (8 samples); measure base on 0.5/0.7 and adapter on 0.3-0.7 => no regression-to-mean
res={}
for i in ids:
    s=base['0.3'][i]+base['1.0'][i]; v=vote(s); o=max(k for _,k,_ in s); g='majority right' if v>=.5 else ('majority wrong, some right' if o else 'never right')
    b0=sum(k for T in ('0.5','0.7') for _,k,_ in base[T][i])/8; b1=sum(k for T in ('0.5','0.7') for _,k,_ in sh[T][i])/8; res.setdefault(g,[]).append((b0,b1))
for g,x in res.items():
    n=len(x); a=100*sum(z[0] for z in x)/n; b=100*sum(z[1] for z in x)/n; print(f'{g:28s} n={n:3d} base {a:5.1f} adapter {b:5.1f} adds {(b-a)*n/300:+.1f}  room if all right {(100-a)*n/300:.1f}'); out[g]=dict(n=n,base=a,adapter=b,adds=(b-a)*n/300)
# error type of base answers at T0.5/0.7
et=Counter()
for i in ids:
    for T in ('0.5','0.7'):
        for a,k,l in base[T][i]: et['right' if k else ('no box' if a is None else 'wrong box')]+=1
es=Counter()
for i in ids:
    for T in ('0.5','0.7'):
        for a,k,l in sh[T][i]: es['right' if k else ('no box' if a is None else 'wrong box')]+=1
print('base',{k:round(v/24,1) for k,v in et.items()},'adapter',{k:round(v/24,1) for k,v in es.items()})
out['errors']=dict(base=dict(et),adapter=dict(es)); json.dump(out,open('/home/fluxx/.cache/rlvr_tmp/dec26_D/vote.json','w'),indent=1)
