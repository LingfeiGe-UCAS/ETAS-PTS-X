from edges import *
import torch
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
seeds=[7,42,54,314,2026]
def feedback(delta,xy,t,n,target):
 # SC85 memory slot 9 uses 70% 8 km/64 preceding events and 30% slow history
 from scipy.spatial import cKDTree
 vs=np.log1p(.65*delta).clip(-1.5,3.5)
 ts=t[target];cut=ts.searchsorted(ts)
 p=np.concatenate([np.zeros_like(vs[:1]),vs.cumsum(0)])
 slow=((p[cut]-p[(cut-448).clip(0)])/np.sqrt(448)).clip(-2.5,2.5)
 tree=cKDTree(xy[target]);loc=np.zeros(vs.shape)
 for j in range(0,len(n),128):
  for i,ids in enumerate(tree.query_ball_point(xy[n[j:j+128]],8,return_sorted=True),j):
   c=__import__('bisect').bisect_left(ids,cut[i])
   z=ids[max(0,c-64):c]
   loc[i]=vs[z].sum(0,dtype=float)/np.sqrt(9+len(z))
 return (.7*loc.clip(-3,3)+.3*slow).astype('f')
def F(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def run(a):
 d=D/a;f=d
 feat=dict(np.load(d/'features.npz'));edge=np.load(d/'edge.npy',mmap_mode='r')
 ev=np.load(f/'base.npz');s=ev['stage'];tr=s=='train';n=ev['n']
 assert np.array_equal(np.flatnonzero(tr),np.arange(tr.sum()))
 A=np.load(f/'etas.npz');t=A['t'];xy=A['xy']
 assert np.all(t.searchsorted(t[ev['target']])==n+1)
 x=np.load(d/'library.npz')['state'][0,:,[0,1,2,3,7,8,9,10,11,12,14,16]].T
 x=np.clip((x-x[tr].mean(0))/x[tr].std(0).clip(.08),-4,4)
 src=feat['src']
 delta=(src[...,0,None]*feat['new'][:,None]-src[...,1,None]).sum(2)+feat['tail']
 fb=F(feedback(delta,xy,t,n,ev['target']))
 x=F(np.c_[x,np.ones(len(n))]);old,new,src,tail=[F(feat[k]) for k in ['old','new','src','tail']]
 U=np.zeros((5,38,37),'f');U[:,:20,:5]=feat['init']
 U[:,20:33,:2]=np.stack([np.random.default_rng(85200+seed).normal(size=(13,5))[:,:2] for seed in seeds])*.8/np.sqrt(13)
 U=F(U);W=U.clone().requires_grad_(True)
 lr=torch.full_like(W,.012);lr[:,:20]=.001
 mom=torch.zeros_like(W);var=torch.zeros_like(W)
 si=torch.arange(5,device='cuda')[:,None]
 def gain(ii):
  L=ii.shape[1];e=F(edge[ii])
  ii=torch.as_tensor(ii,device='cuda')
  h=e[...,:18].reshape(5,-1,18)@W[:,:18,:5]
  q=(h[:,:,2:]+h[:,:,:2].tanh().bmm(W[:,18:20,2:5])).reshape(5,L,24,21,3)
  bb=e[...,18,None];c=(bb+1.25*q).clamp(-20,12).exp()*(bb>-99)
  Z=1+c.sum((-1,-2));p=(.02+.98/Z)*old[ii]+.98*(c*e[...,19:]).sum((-1,-2))/Z
  wt,p0,z0=src[ii,si].unbind(-1)
  v=x[ii]@W[:,20:33];y=v[:,:,5::4]+v[:,:,:2].tanh().bmm(W[:,33:35,5::4])
  ev=1.5*fb[ii,si]
  beta=(.8-np.log(8)+2.3*y.tanh()+ev).clamp(-40,12).exp()
  lam=.75+.25*torch.sigmoid(2*ev.amax(-1)-.5)
  bs=beta.sum(-1)
  top=(wt*((new[ii]*beta[:,:,None]).sum(-1)-p*bs[...,None])/(Z/z0+bs[...,None])).sum(-1)
  extra=(tail[ii,si]*beta).sum(-1)/(1+bs)
  return torch.log1p(((wt*p-p0).sum(-1)+lam*(top+extra)).clamp_min(-.9999995))
 batches=np.stack([np.random.default_rng(85000+q).integers(0,tr.sum(),(384,64))[:256,:48] for q in seeds],1)
 if REPLAY:
  with np.load(weights(a)/'extension.npz') as archive:
   assert archive['seeds'].tolist()==seeds
   W=F(archive['W'])
  batches=[]
 for j,ii in enumerate(batches):
  loss=-gain(ii).mean(1).sum()+.002*(W-U).square().sum()
  grad=torch.autograd.grad(loss,W)[0]
  with torch.no_grad():
   mom.lerp_(grad,.1);var.mul_(.999).addcmul_(grad,grad,value=.001)
   step=(1-.999**(j+1))**.5/(1-.9**(j+1))*(.1+.45*(1+np.cos(np.pi*j/255)))
   W.add_(-lr*step*mom/(var.sqrt()+1e-8))
 with torch.no_grad():
  g=np.concatenate([gain(np.tile(np.arange(j,min(j+192,len(n))),(5,1))).cpu().numpy() for j in range(0,len(n),192)],1)
 assert np.isfinite(g).all()
 np.savez(d/'locked.npz',W=W.detach().cpu().numpy(),gain=g,seeds=seeds)
 print(a,len(n),g.mean(),g[:,s=='test'].mean(),flush=True)
if __name__=='__main__':
 for a in sys.argv[1:] or names:
  if not (D/a/'locked.npz').exists():run(a)
