import torch,sys
def d(o,n='',k=0):
    p='  '*k+n+': '
    if torch.is_tensor(o): print(p,'T',o.dtype,tuple(o.shape))
    elif isinstance(o,dict):
        print(p,'dict',len(o))
        for a in list(o)[:15]: d(o[a],str(a),k+1)
    elif isinstance(o,(list,tuple)):
        print(p,type(o).__name__,len(o)); 
        if len(o): d(o[0],'[0]',k+1)
    else: print(p,type(o).__name__,repr(o)[:400])
for f in sys.argv[1:]:
    print('##',f); d(torch.load(f,weights_only=False,map_location='cpu',mmap=True))
