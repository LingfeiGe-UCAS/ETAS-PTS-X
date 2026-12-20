from edges import *
import torch,production as pr
from production import Hist,C1Net,SEEDS,arr,integer as ix,fp
torch.backends.cuda.matmul.allow_tf32=False
torch.cuda.set_per_process_memory_fraction(.765)
def geom(a):
 t=arr(a['t']);x,y=arr(a['xy']).T
 r=[]
 for j in range(0,len(t),256):
  l=slice(j,j+256);h=l.stop
  u=(x[l,None]-x[:h]).square()+(y[l,None]-y[:h]).square()
  u.masked_fill_(t[l,None]<=t[:h],torch.inf)
  ds,i=u.topk(24,largest=False)
  w=1/((1+ds/20)*(1+(t[l,None]-t[i]).clamp_min(0)/200)**.2)
  X=x[l,None]-x[i];Y=y[l,None]-y[i];m=w.sum(1)
  xx=(w*X*X).sum(1);yy=(w*Y*Y).sum(1);xy=(2*X*Y*w).sum(1)
  r.append(torch.stack([ds[:,2].sqrt().clamp(.04,25),.5*torch.atan2(xy,xx-yy),torch.hypot(xx-yy,xy)/(xx+yy+1)*m/(1.5+m)]))
 d,ang,st=torch.cat(r,1).float()
 root=fp(a['scale']).sqrt()
 return ang.cos(),ang.sin(),[(.12+(root*.85).clamp(.06,70),1),(.12+(root*.32).clamp(.06,70),1),((.19+.3*d).clamp_max(1.5),1+st),((.28+.6*d).clamp_max(4.2),1+6*st)]
def density(A,tgt,m,geo):
 ca,sa,pars=geo;ca=ca[:m];sa=sa[:m]
 x,y=A.T;dx=(x[tgt,None]-x[:m]).float();dy=(y[tgt,None]-y[:m]).float()
 u=(dx*ca+dy*sa).square();v=(dx*sa-dy*ca).square()
 def kernel(s,k):
  s=s[:m];k=k if type(k)==int else k[:m]
  return torch.exp(-.5*(u/k+v*k)/s.square())/(2*np.pi*s.square())
 return [kernel(*q) for q in pars]+[kernel(torch.full_like(ca,z),1) for z in [.75,1.2]]
def edge(z,w):
 h=z[...,:18].reshape(1,-1,18)@w[:,:18]
 q=(h[:,:,2:]+h[:,:,:2].tanh().bmm(w[:,18:,2:])).view(5,len(z),24,21,3)
 bb=z[None,...,18,None];c=(bb+1.25*q).clamp(-20,12).exp()*(bb>-99)
 return 1+c.sum((-1,-2)),.98*(c*z[None,...,19:]).sum((-1,-2))
def weights(H,nets,b,Q,rows,m):
 x,rate,share,I,J,T,lj,_,_,_,age,_,_,_,live=H.batch(rows)
 cut=H.last[rows];prev=H.prv[cut];ds=(H.xy[cut,0,None]-H.xy[:age.shape[1],0]).square()+(H.xy[cut,1,None]-H.xy[:age.shape[1],1]).square()
 f0=[H.mag[cut]-3.5,torch.log1p((H.t[cut]-H.t[prev])*1440),torch.linalg.norm(H.xy[cut]-H.xy[prev],dim=1).log1p(),H.birth[cut]]
 f0+= [f0[0]]*3+[rate.sum(1).log(),(share**2).sum(1).log(),(share*ds.log1p()).sum(1),torch.log1p((live&(age<1)).sum(1).double()),torch.log1p((live&(age<30)).sum(1).double())]
 for nd in [.02,1.,30.]:f0.extend([torch.log1p((live&(age<=nd)&(ds<100)).sum(1).double()),f0[0]])
 H.states[rows]=torch.stack(f0,1)
 del ds,share,age,rate
 c1=torch.stack([net(x).exp().double() for net in nets])
 g=Q[:,rows];ci=ix(b['i'][rows]);va=arr(b['valid'][rows]);org=arr(b['coef'][rows,:,2:26].transpose(1,0,2))
 comp=((c1-1)*I).sum(-1)+g[:,:,2]
 ii=ci[None].expand(5,-1,-1)
 c1.scatter_add_(2,ii,(org*g[:,:,3:27]-c1.gather(2,ii))*va)
 lam=lj*(g[:,:,0]+comp).exp()
 W=(c1*T/lam[:,:,None])[:,:,:m]
 return W.float(),(H.bg[H.obs[rows]]/lam).float()
def project(H,tgt,n,m,ww,ids,geo):
 x,y=H.xy[:m].float().T;t=H.t[:m];root=H.scale[:m].sqrt().float()
 gauss=density(H.xy,tgt,m,geo)
 old=(H.q-1)/(np.pi*H.scale[:m])*(1+((H.xy[tgt,None,0]-H.xy[:m,0]).square()+(H.xy[tgt,None,1]-H.xy[:m,1]).square())/H.scale[:m])**(-H.q)
 old=old.float()
 if hasattr(H,'boundary'):
  old/=H.boundary[:m]
  for i,g in enumerate(gauss):g.div_(H.norms[i,:m])
 def gather(g):return g.gather(1,ids)
 def acc(g):return torch.bmm(ww,g[...,None]).squeeze(-1)
 orig=acc(old)
 top=[gather(g) for g in gauss[:3]];tail=[acc(g)-orig for g in gauss[:3]]
 lag=(t[n,None]-t).float();seen=(lag>=0).float();lag.clamp_min_(0)
 for k,s,days,anchor,mag,post in [(4,9,5,.05,1,1),(1,22,1,.25,0,0),(5,35,20,.07,0,1),(5,10,25,.2,1,0),(3,35,15,.15,0,0)]:
  b=seen/(1+lag/days)**1.2
  V=torch.cat([b*gauss[k],b])
  val=torch.empty_like(lag)
  step=1536 if m>61000 else 2048
  for j in range(0,m,step):
   p=slice(j,j+step)
   a=(x[:,None]-x[p]).square_();dy=y[:,None]-y[p];a.addcmul_(dy,dy);del dy
   a.mul_(-.5/((s*root[p]).clamp(1,65).square() if mag else s*s)).exp_()
   if post:a.mul_(t[:,None]>=t[p])
   num,den=(V@a).chunk(2);num.add_(gauss[k][:,p],alpha=anchor)
   val[:,p]=num/den.add_(anchor)
   del a,num,den
  top.append(gather(val));tail.append(acc(val)-orig);del b,val,V
 order=[0,3,4,5,6,1,2,7]
 return gather(old),orig,torch.stack(top,-1)[:,:,order],torch.stack(tail,-1)[:,:,order]
@torch.no_grad()
def run(a):
 d=D/a;f=d
 if (d/'features.npz').exists():return
 st=time.time()
 A=dict(np.load(f/'etas.npz'));b=dict(np.load(f/'base.npz'))
 assert (A['t'].searchsorted(b['R'])==b['n']+1).all()
 if 'prior' in A:b['_context']=(A['prior'][:,[0,4,5]]*[1,.5,2]-[.5,0,1],b['x'][:,0,18:],None)
 H=Hist(A,b);geo=geom(A)
 H.states=arr(np.zeros((len(b['n']),18)));H.mag=arr(A['m']);H.prv=ix(A['t'].searchsorted(A['t'])-1)
 if 'prior' in A:
  H.boundary=fp(A['mass']/A['prod'])
  H.norms=fp(A['norms'])
 with np.load(f/'C1.npz') as z:
  nets=[C1Net(s) for s in SEEDS]
  for s,net in zip(SEEDS,nets):net.load_state_dict({k:fp(z[f'{s}_{k}']) for k in net.state_dict()})
 Q=arr(np.load(f/'n337.npz')['pieces'])
 N=len(b['n']);edgez=np.load(d/'edge.npy',mmap_mode='r')
 sel0=json.loads((d/'edge.json').read_text())
 w=fp(np.load(f/'fit337.npz')['w'].reshape(5,-1)[:,300:600].reshape(5,50,6)[:,sel0+[47,48]][:,:,[0,1,3,4,5]])
 result={};err=0.
 def put(key,x):result.setdefault(key,[]).append(x.cpu().numpy())
 cut=61440
 for l in list(range(0,min(cut,N),768))+list(range(cut,N,512)):
  r=min(N,l+(768 if l<cut else 512))
  checkpoint=d/f'chunk_{l}_{r}.npz'
  if checkpoint.exists():
   with np.load(checkpoint) as z:
    H.states[l:r]=arr(z['states'])
    for k in ['old','new','src','tail']:result.setdefault(k,[]).append(z[k])
    err=max(err,float(z['err']))
   continue
  if l%2304==0 or l>=cut:torch.cuda.empty_cache()
  sl=slice(l,r);n=H.last[sl];m=int(n[-1])+1
  ids=ix(b['i'][sl]);ii=ids[None].expand(5,-1,-1);va=fp(b['valid'][sl])
  assert (ids<=n[:,None]).all()
  W=torch.empty((5,r-l,m),device='cuda');bg=torch.empty((5,r-l),device='cuda')
  step=min(128, max(16,1900000//m))
  for j in range(l,r,step):
   p=slice(j,min(j+step,r));a0,bg0=weights(H,nets,b,Q,np.arange(j,p.stop),m)
   W[:,j-l:p.stop-l,:a0.shape[2]]=a0;W[:,j-l:p.stop-l,a0.shape[2]:]=0;bg[:,j-l:p.stop-l]=bg0
  assert not (W*(H.t[:m]>=H.R[sl,None])).any()
  wt=W.gather(2,ii)*va;W.scatter_(2,ii,0.)
  z,h=edge(fp(np.array(edgez[sl])),w)
  frac=.02+.98/z
  old,orig,new,tail=project(H,H.obs[sl],n,m,W.transpose(0,1),ids,geo)
  p0=old*frac+h/z
  test=(wt*p0).sum(-1)+orig.T+bg
  err=max(err,(test-1).abs().max().item(),(frac-Q[:,sl,27:51]).abs().max().item())
  if err>1e-4:raise RuntimeError((err,(test-1).abs().max(),(frac-Q[:,sl,27:51]).abs().max()))
  put('old',old);put('src',torch.stack([wt,wt*p0,z],3).transpose(0,1));put('new',new);put('tail',tail)
  del W
  if a=='ComCat':np.savez(checkpoint,err=err,states=H.states[l:r].cpu().numpy(),**{k:v[-1] for k,v in result.items()})
  if l%3840==0 or r==N:print(a,r,N,'err',err,'s',round(time.time()-st,2),flush=True)
 data={k:np.concatenate(x) for k,x in result.items()}
 np.savez(d/'library.npz',state=H.states.cpu().numpy()[None])
 np.savez(d/'features.npz',**data,init=w.cpu().numpy(),err=err)
if __name__=='__main__':
 import gc
 for a in sys.argv[1:] or names:
  run(a);gc.collect();torch.cuda.empty_cache()
