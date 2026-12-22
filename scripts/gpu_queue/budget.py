# A100 hours left. tokens in millions / (tok/s); low = faster, high = slower
S=dict(dev=300,conf=500,gsm=1319,amc=40,aime=90,oly=674,he=164,mb=378,lcb=400,cd=300)
suites=S['gsm']*1+S['amc']*16+S['aime']*8+S['oly']*2
grid=lambda n,t: 300*(n*4*t+1*t)            # t prompts, temps 0(1 answer)+4x n
ad=lambda k,prompts=1: k*grid(2,prompts)    # adapters, 2 each
conf=lambda k: k*500*8
sp={'1.7':(12000,7000),'8':(5500,3500),'14':(2500,1400)}
ov=0.15 # engine starts, downloads, checks, hours per job
J=[]
def ev(stage,name,m,ans,tok): J.append((stage,name,ans*tok/sp[m][0]/3600+ov,ans*tok/sp[m][1]/3600+ov))
def fx(stage,name,lo,hi): J.append((stage,name,lo,hi))
a='A 1.7B main + Gate 1'
ev(a,'temps','1.7',ad(9),700); ev(a,'base grid','1.7',grid(4,2),800); ev(a,'MATH-500','1.7',conf(10),700)
fx(a,'RAST smoke+dev+conf',(300*17+4000)*650/2300/3600+.5,(300*17+4000)*650/717/3600+.7)
b='B 1.7B size/controls/other tests'
fx(b,'fits 18',18*110/3600+.2,18*275/3600+.3); ev(b,'eval','1.7',ad(21)+conf(22),750); ev(b,'suites','1.7',10*suites,900)
c='C 1.5B published RL'
ev(c,'bases','1.7',2*(grid(4,2)+4000),1300); fx(c,'fits',.6,1.3); ev(c,'eval','1.7',ad(6)+grid(4,1)+conf(7),900)
d='D 14B main (no RAST)'
fx(d,'rollouts+15 fits',4,8); ev(d,'variants','14',9*2*1200,620); ev(d,'eval','14',ad(9)+conf(9)+grid(4,2)+4000+10*suites,640); ev(d,'teacher base','14',4000,600)
d2='D2 14B RAST (needs 96GB+ or several GPUs)'
fx(d2,'RAST in GPU-h',(300*17+4000+suites)*650/900/3600*1.5,(300*17+4000+suites)*650/300/3600*2)
e='E 14B ranks'
fx(e,'12 fits',2.5,5); ev(e,'eval','14',ad(12)+conf(12),620)
f='F 7B self'
fx(f,'15 fits',1.5,3); ev(f,'eval','8',2*(grid(4,2)+4000)+ad(15)+conf(15),600)
g='G Llama, Qwen3.5 (14B/7B teachers)'
ev(g,'llama bases','8',2*(grid(4,2)+4000),1000); fx(g,'fits: port x4 pairs',2.5,5); ev(g,'llama eval','8',ad(6)+conf(6),800); ev(g,'lport','1.7',ad(3)+conf(3),700)
ev(g,'qwen35','8',grid(4,2)+4000+ad(3)+conf(3),1000)
fx(g,'offline DPO baselines (not yet written)',4,9)
h='H OLMo -> Qwen3-8B'
ev(h,'8b base','8',grid(4,3)+4000,900); fx(h,'fits',1,2.5); ev(h,'eval','8',ad(3,3)+conf(3),900)
i='I code pair'
ca=lambda n: 164*64+378*8+400*8
ev(i,'bases','8',2*(grid(4,2)+ca(1)),350); ev(i,'1.7 + adapters','1.7',grid(4,2)+ca(1)+ad(9,2)+9*ca(1),350); fx(i,'fits+rast',2.5,6)
fx('K OLMo base check','',37,160)
import collections
T=collections.OrderedDict()
for s,n,lo,hi in J: x=T.setdefault(s,[0,0]); x[0]+=lo; x[1]+=hi; print(f'  {s[:2]} {n:35s}{lo:6.1f}{hi:6.1f}')
for s,(lo,hi) in T.items(): print(f'{s:50s}{lo:7.1f}{hi:7.1f}')
k=[v for s,v in T.items() if s[0]!='K']; print('without K',sum(v[0] for v in k),sum(v[1] for v in k))
# own RL 1.7B, per seed: steps x 8192 answers x 800 tok
for st,v,tr in((60,12000,1.5),(120,7000,2.2)): print('RL seed',st, st*8192*800/v/3600*tr)
