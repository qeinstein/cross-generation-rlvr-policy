# paired difference on the same 300 problems: real-shift adapter (one answer) minus the host's own vote over 12
import sys,random,json,io,contextlib
src=open('/home/fluxx/.cache/rlvr_tmp/dec26_D/vote.py').read().split("out={}")[0]; exec(src)
T3=('0.3','0.5','0.7'); r=random.Random(3)
v=[vote(sum((base[T][i] for T in T3),[])) for i in ids]
def one(d,T): return [sum(k for _,k,_ in d[T][i])/4 for i in ids]
c4=L('student_1.7b+c4_teacher_s42','0.0'); g0=[c4[i][0][1] for i in ids]
o={}
for n,x in {'adapter T0.3':one(sh,'0.3'),'adapter T0':g0,'plain T0.3':one(base,'0.3'),'RAST (7B beside it) T0.7':[sum(k for _,k,_ in z)/4 for z in L('student_1.7b','0.7').values()] if 0 else None}.items():
    if x is None: continue
    d=[a-b for a,b in zip(x,v)]; b=sorted(100*sum(r.choices(d,k=300))/300 for _ in range(4000)); o[n]=[round(100*sum(x)/300,1),round(100*sum(d)/300,1),round(b[100],1),round(b[3899],1)]; print(n,'acc, minus own vote (12), 95% interval',o[n])
sv=[vote(sum((sh[T][i] for T in T3),[])) for i in ids]; print('adapter + its own vote over 12: %.1f'%(sum(sv)/3)); o['adapter vote']=round(sum(sv)/3,1)
json.dump(o,open('/home/fluxx/.cache/rlvr_tmp/dec26_D/paired.json','w'))
