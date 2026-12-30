import torch, math, torch.nn.functional as F
from torch.func import grad, vjp, jvp
# A model is (cfg, params). Weight matrices that get nudged are named *.W
def init(cfg, V, L, gen, dt):
    d,m,n=cfg['d'],cfg['m'],cfg['n']; P={}
    r=lambda *s,sc=1.:torch.randn(*s,generator=gen,dtype=dt)*sc
    P['emb']=r(V,d,sc=.5/math.sqrt(d)*4); P['pos']=r(L,d,sc=.02); P['out']=r(V,d,sc=1/math.sqrt(d))
    for i in range(n):
        for k,s in (('q',(d,d)),('k',(d,d)),('v',(d,d)),('o',(d,d)),('up',(m,d)),('dn',(d,m))):
            P[f'{i}.{k}.W']=r(*s,sc=1/math.sqrt(s[1])/(math.sqrt(2*n) if k in('o','dn') else 1))
        P[f'{i}.g1']=torch.ones(d,dtype=dt); P[f'{i}.g2']=torch.ones(d,dtype=dt)
    P['g']=torch.ones(d,dtype=dt); return P
def norm(x,g,k):
    if k=='ln': x=x-x.mean(-1,keepdim=True)
    return x/(x.pow(2).mean(-1,keepdim=True)+1e-6).sqrt()*g
def fwd(P,X,cfg,acts=None):
    B,T=X.shape; h=cfg['h']; x=P['emb'][X]+P['pos'][:T]; mask=torch.full((T,T),float('-inf'),dtype=x.dtype).triu(1)
    act={'relu':F.relu,'gelu':F.gelu,'silu':F.silu}[cfg['a']]
    def lin(n,y):
        if acts is not None: acts[n]=y
        return y@P[n].T
    for i in range(cfg['n']):
        y=norm(x,P[f'{i}.g1'],cfg['nm']); q,k,v=[lin(f'{i}.{c}.W',y).view(B,T,h,-1).transpose(1,2) for c in 'qkv']
        a=(q@k.transpose(-1,-2)/math.sqrt(q.shape[-1])+mask).softmax(-1)@v
        x=x+lin(f'{i}.o.W',a.transpose(1,2).reshape(B,T,-1))
        x=x+lin(f'{i}.dn.W',act(lin(f'{i}.up.W',norm(x,P[f'{i}.g2'],cfg['nm']))))
    return norm(x,P['g'],cfg['nm'])@P['out'].T
# ---- update shapes N(G) and their pull-backs N'(G)^T[g]
def N(G,kind):
    if kind=='full': return G/G.norm()
    if kind=='raw': return G
    U,S,Vh=torch.linalg.svd(G,full_matrices=False)
    if kind=='top1': return torch.outer(U[:,0],Vh[0])
    r=int(kind[1:]); return (U[:,:r]*S[:r])@Vh[:r]/S[:r].norm()
def pull(G,g,kind):
    if kind=='raw': return g
    if kind=='full':
        n=G.norm(); H=G/n; return (g-(g*H).sum()*H)/n
    if kind=='top1':
        # solve [s I,-G;-G',s I][x;y]=[g v ; g'u], x orth u, y orth v ; V = x v' + u y'
        U,S,Vh=torch.linalg.svd(G,full_matrices=False); u,v,s=U[:,0],Vh[0],S[0]
        a=g@v; a=a-(a@u)*u; b=g.T@u; b=b-(b@v)*v; G2=G-s*torch.outer(u,v)
        # x=(s a+G2 y)/.. eliminate: (s^2 I-G2'G2) y = s b + G2' a
        y=torch.linalg.solve(s*s*torch.eye(len(v),dtype=G.dtype)-G2.T@G2, s*b+G2.T@a); y=y-(y@v)*v; x=(a+G2@y)/s
        return torch.outer(x,v)+torch.outer(u,y)
    _,f=vjp(lambda M:N(M,kind),G); return f(g)[0]
class File:  # texts X, places (row,pos), cands [T,K], numbers w
    def __init__(s,X,row,pos,cand): s.X,s.row,s.pos,s.cand=X,row,pos,cand
def zf(P0,cfg,f,sl,names,acts=None):
    rows=f.row[sl]; ur,inv=rows.unique(return_inverse=True)
    def z(D):
        P=dict(P0); P.update({k:P0[k]+D[k] for k in names}); return fwd(P,f.X[ur],cfg,acts)[inv,f.pos[sl]]
    return z
def target(lp0,f,w): return (lp0.scatter_add(1,f.cand,w)).softmax(-1)
def install(P0,cfg,f,w,names,eta,rho,kind,J=1,slices=None,pre=None,refresh=False):
    """returns final delta and tape. eta: list of J sizes; rho: dict; pre: right preconditioner per matrix"""
    T=len(f.row); slices=slices or [torch.arange(T)]*J
    D={k:torch.zeros_like(P0[k]) for k in names}
    with torch.no_grad(): lp0=zf(P0,cfg,f,torch.arange(T),names)(D).log_softmax(-1)
    r=target(lp0,f,w); tape=[]
    for j in range(J):
        sl=slices[j]; z=zf(P0,cfg,f,sl,names); out,back=vjp(z,D); 
        rj=target(out.log_softmax(-1),File(f.X,None,None,f.cand[sl]),w[sl]) if refresh else r[sl]
        G=back((out.softmax(-1)-rj)/len(sl))[0]
        if pre: G={k:G[k]@pre[k] for k in names}
        S={k:-rho[k]*P0[k].norm()*N(G[k],kind) for k in names}
        tape.append((D,G,S,rj,sl)); D={k:D[k]+eta[j]*S[k] for k in names}
    return D,tape
def compile_grad(P0,cfg,f,w,names,eta,rho,kind,outer,J=1,slices=None,pre=None,hessian=True):
    D,tape=install(P0,cfg,f,w,names,eta,rho,kind,J,slices,pre)
    lam,L=torch.func.grad_and_value(outer)(D); gw=torch.zeros_like(w); ge=[0]*J; gr={k:0. for k in names}
    for j in reversed(range(J)):
        Dj,G,S,r,sl=tape[j]
        ge[j]=sum((lam[k]*S[k]).sum() for k in names)
        for k in names: gr[k]+=eta[j]*(lam[k]*S[k]).sum()/rho[k]
        V={k:pull(G[k],-eta[j]*rho[k]*P0[k].norm()*lam[k],kind) for k in names}
        if pre: V={k:V[k]@pre[k].T for k in names}
        z=zf(P0,cfg,f,sl,names)
        if j>0 and hessian:
            def phi(D_):
                o,u=jvp(z,(D_,),(V,)); return ((o.softmax(-1)-r)*u).sum()/len(sl),u
            h,u=grad(phi,has_aux=True)(Dj); lam={k:lam[k]+h[k] for k in names}
        else: u=jvp(z,(Dj,),(V,))[1]
        full=-r*(u-(r*u).sum(1,keepdim=True))/len(sl)
        gw.index_add_(0,sl,full.gather(1,f.cand[sl]))
    return L,gw,ge,gr
