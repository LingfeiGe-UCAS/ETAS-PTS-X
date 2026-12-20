from regional import *
from cuda84 import pairgrad
from scipy.optimize import check_grad
def fit(region):
    f=folder(region)
    if (f/'etas.json').exists():return
    t,xy,m,v,bounds,meta=source(region)
    begin=time.time()
    lo,hi=bounds[1:3];nt=t.searchsorted(hi,'right');ix=np.where((t>lo)&(t<=hi))[0];n=len(ix)
    meta['background']='uniform' if UNIFORM else 'KDE'
    smooth=(lambda weights: np.full(len(t),1./meta['area'])) if UNIFORM else kde(xy,ix,meta['area'])
    pos=arr(xy[:nt]).contiguous();tt=arr(t[:nt]).contiguous();dm=arr(m[:nt]).contiguous()
    L=(lo-tt).clamp_min(0);H=hi-tt
    vals=arr(np.empty((n,7)))
    w=np.ones(n);logbook=[]
    start=np.array([.32*n/(hi-lo),.4,1.25,.01,.13,.7,.65,.9])
    names=['mu','K','alpha','c','p_minus1','d','q_minus1','gamma']
    logs=[0,1,3,4,5,6];start[logs]=np.log(start[logs])
    limits=[(-12,6),(-9,2),(0,3.2),(-12,0),(-4,0.5),(-7,7),(-3.9,1.5),(0,3)]
    def decode(x):
        a=x.copy();a[logs]=np.exp(x[logs]);return a
    def loss(x,detail=False):
        mu,K,al,c,h,d,Q,y=decode(x)
        sc=d*torch.exp(y*dm);prod=K*torch.exp(al*dm)
        l1=torch.log1p(L/c);l2=torch.log1p(H/c)
        u=torch.exp(-h*l1);w2=torch.exp(-h*l2)
        J=u-w2;Jc=h*(u*L/(L+c)-w2*H/(H+c));Jh=h*(w2*l2-u*l1)
        A=prod*J;reg=mu*(hi-lo)
        grad=torch.stack([arr(reg),A.sum(),(dm*A).sum(),(prod*Jc).sum(),(prod*Jh).sum(),arr(0.),arr(0.),arr(0.)])
        pairgrad(n,1,256,vals,tt,pos,dm,prod,sc,nt-n,float(c),float(h),float(Q))
        b=mu*density
        lam=b+vals[:,0]
        if detail:return (b/lam).cpu().numpy()
        grad[0]-=(b/lam).sum()
        grad[1:]-=(vals/lam[:,None]).sum(0)
        N=A.sum()+reg-lam.log().sum()
        return N.item()/n,grad.cpu().numpy()/n
    for step in range(1 if UNIFORM else 4):
        dens=smooth(w);density=arr(dens[ix])
        if REPLAY:
            saved=load(weights(region)/'etas.json')['logbook'][step]
            start=np.array([saved['params'][k] for k in names])
            start[logs]=np.log(start[logs])
            w=loss(start,True)
            assert abs(loss(start)[0]-saved['nll'])<1e-6
            logbook.append(saved)
            continue
        if step==0:
            err=check_grad(lambda x:loss(x)[0],lambda x:loss(x)[1],start,epsilon=1e-6,direction='random',seed=101)
            assert err<2e-4,err
        opt=minimize(loss,start,jac=True,bounds=limits,method='L-BFGS-B',options=dict(ftol=1.e-11,gtol=2.e-6,maxiter=180,maxls=35))
        assert opt.success,(region,opt.message)
        start=opt.x;w=loss(start,True)
        logbook.append(dict(nll=float(opt.fun),steps=int(opt.nit),background=float(w.sum()),params=dict(zip(names,decode(start)))))
        print(region,step,round(opt.fun,6),opt.nit,round(time.time()-begin,1),flush=True)
    mu,K,al,c,h,d,Q,y=decode(start)
    scale=d*np.exp(y*m);prod=K*np.exp(al*m)
    meta.update(logbook=logbook,train_nll=logbook[-1]["nll"],grad_check=None if REPLAY else err)
    np.savez(f/'etas.npz',t=t,xy=xy,m=m+3.,mass=prod,prod=prod,scale=scale,bg=mu*dens,mu=mu,c=c,p=1+h,q=1+Q,v=v,bounds=bounds)
    dump(f/'etas.json',meta)
if __name__=='__main__':
    for area in sys.argv[1:] or AREAS:fit(area)
