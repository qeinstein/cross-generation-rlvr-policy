# What does the +12 consist of? Uses only saved, already published grades of the 300 dev problems.
import json,glob,random
from collections import defaultdict
b='results/step1_teacher_eval/grades_v2/'
def G(name,T): 
    f=glob.glob(b+f'{name}__dev__simplerl__T{T}__s42.json'); e=json.load(open(f[0])); return dict(zip(e['ids'],e['grades'])),e['cut_off']
base={T:G('student_1.7b',T)[0] for T in ('0.0','0.3','0.5','0.7','1.0')}
arms={n:{T:G(m,T)[0] for T in ('0.0','0.3','0.5','0.7','1.0')} for n,m in dict(shift='student_1.7b+c4_teacher_s42',shuf='student_1.7b+c4_shuffled_s42',sharp='student_1.7b+c4_sharpen_s42',d4='student_1.7b+d4_n1024_e3_s42',s4='student_1.7b+s4_n1024_e3_s42').items()}
arms['rast']={T:G('rast_7b_1.7b_float16',T)[0] for T in ('0.0','0.3','0.5','0.7','1.0')} if False else None
ids=list(base['0.7'])
mean=lambda g:100*sum(sum(x)/len(x) for x in g.values())/len(g)
print('base',{T:(round(mean(base[T]),1),len(base[T][ids[0]])) for T in base})
for n,a in arms.items():
    if a: print(n,{T:round(mean(a[T]),1) for T in a})
# host strength per problem: all 13+ samples at T .3,.5,.7 (12 samples)
p={i:sum(sum(base[T][i]) for T in ('0.3','0.5','0.7'))/12 for i in ids}
bins=[(0,0.001,'never'),(0.001,0.34,'1-4 of 12'),(0.34,0.67,'5-8'),(0.67,0.999,'9-11'),(0.999,1.1,'always')]
print('host right-rate bin: share of problems | base T0.3-0.7 | shift adapter same temps | gain contributed (points)')
for n in ('shift','sharp','shuf','d4','s4'):
    print('--',n)
    a={i:sum(sum(arms[n][T][i]) for T in ('0.3','0.5','0.7'))/12 for i in ids}
    # regression to the mean is handled by splitting: bin on T0.3+0.7, compare base on 0.5
    bb={i:(sum(base['0.3'][i])+sum(base['0.7'][i]))/8 for i in ids}
    tot=0
    for lo,hi,lab in [(0,.001,'0/8'),(.001,.4,'1-3/8'),(.4,.7,'4-5/8'),(.7,.99,'6-7/8'),(.99,1.1,'8/8')]:
        s=[i for i in ids if lo<=bb[i]<hi]
        m0=sum(sum(base['0.5'][i])/4 for i in s)/len(s); m1=sum(a[i] for i in s)/len(s); c=100*(m1-m0)*len(s)/300; tot+=c
        print(f'  {lab:6s} n={len(s):3d}  base {100*m0:5.1f}  arm {100*m1:5.1f}  adds {c:+.1f}')
    print('  total',round(tot,1))
