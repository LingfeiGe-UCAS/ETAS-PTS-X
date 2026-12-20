import numpy as np,sys,time,json
from pathlib import Path
from regional import D,weights,REPLAY
B=D
from edges84 import chunk
names='SanJac SCEDC SaltonSea WHITE ComCat'.split()
sel='Mi Mn age_i age_j dist first last self old prior share axis alignment size long_cov long_align concord one'.split()
def make(a):
 f=B/a;d=D/a;d.mkdir(exist_ok=True)
 if (d/'edge.npy').exists() and (d/'edge.json').exists():return
 st=time.time();A=dict(np.load(f/'etas.npz'))
 with np.load(f/'base.npz') as z:b={k:z[k] for k in ['target','event','x','n','i','share','R']}
 lam=np.load(f/'birth.npz')['lam'];geo=dict(np.load(f/'geom.npz'));J=geo.pop('J');geo.pop('geo')
 for l in range(0,len(J),320):
  s=slice(l,l+320)
  z,k,ix,p=chunk(A,{u:v[s] for u,v in b.items()},lam,J[s],**geo)
  if l==0:
   m=np.lib.format.open_memmap(d/'edge.npy','w+',np.float32,(*J.shape,22))
   j=[ix.index(k.index(x)) for x in sel]
  m[s,...,:18]=z[...,j]
  m[s,...,18]=np.where((J[s]>=0)&(z[...,-5]<=25),-1+.2*z[...,-4]-z[...,j[7]],-100.)
  m[s,...,19:]=z[...,[len(ix)+3+p.index(x) for x in ['hist','pair','fine']]]
 m.flush();del m
 (d/'edge.json').write_text(json.dumps([k.index(x) for x in sel]))
 print(a,len(J),time.time()-st,flush=True)
if __name__=='__main__':
 for a in sys.argv[1:] or names:make(a)
