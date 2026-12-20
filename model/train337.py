from regional import *
from types import SimpleNamespace
from core import Group,F,I,V,SFEATS,TFEATS
specs=[load(ROOT/'configs/pts.json')]
def fp64(o):
    for k,value in list(o.__dict__.items()):
        if isinstance(value,torch.Tensor) and value.dtype==torch.float32:setattr(o,k,value.double())
def decompose(g,sl):
    b=g.b;h=g.h;m=g.m
    tw,sw,pw=g.unpack(g.w)
    X=b.X[sl];L,R,J,N=X.shape
    W=torch.cat([tw[:,:N],sw[:,:N]],2)
    z=(X.reshape(-1,N)@W.transpose(0,1).reshape(N,-1)).view(-1,m,2,h+3).permute(1,2,0,3)
    val=z[:,:,:,h:]+torch.matmul(torch.tanh(z[:,:,:,:h]),torch.stack([tw[:,N:,h:],sw[:,N:,h:]],1))
    y=val.reshape(m,2,L,R,J,3)
    st=b.ok[sl][None]&g.asrc
    age=b.A[sl][None];distance=b.D[sl][None];lp=b.L[sl][None]
    self_=b.X[sl,:,:,b.names.index('self')][None]
    live=st&(age<=g.win)&(distance<=g.rad)&((self_<.5)|(g.tself>0))
    a=torch.exp((g.tb+g.prior*lp+g.tscale*y[:,0,...,0]).clamp(-17,14))*live
    val=((a[...,None]*y[:,0,...,1:]).sum(-2)/(1+a.sum(-1))[...,None]).tanh()
    v=g.cap[...,0]*val[...,0];delta=-g.tilt[...,0]*v+g.dv[...,0]*val[...,1]
    newp=b.p*torch.exp(delta);inv=torch.exp(-v)
    rat=torch.exp(delta-v+(1+b.p)*b.log[sl]-(1+newp)*torch.log1p(b.Z[sl]*inv))
    orig=g.base[sl];mult,j,t,dens,cost=orig[:,2:].split(24,dim=1)
    mass=mult*b.rem[sl]*torch.exp(-newp*torch.log1p(b.U[sl]*inv))*(-torch.expm1(-newp*torch.log1p(b.H[sl]*inv/(1+b.U[sl]*inv))))
    active=st&((age<=30.)|(g.old>0))&((self_<.5)|(g.incl>0))
    active=active|((self_>.5)&(g.incl>0)&g.asrc)
    active=active&(distance<=25.)
    logs=(g.sb+g.sprior*lp+self_*g.bias_self)[...,None]+g.samp[...,None]*y[:,1]
    coeff=torch.exp(logs.clamp(-20,12))*active[...,None]
    pd=b.pdf[sl].permute(3,0,1,2)[g.rank].permute(0,2,3,4,1)
    total=coeff.sum((-1,-2))
    new=(coeff*pd).sum((-1,-2))
    mix=.98*g.seedvec
    spat=j+mix*(new*dens-total*j)/(1+total)
    px=(b.x[sl].reshape(-1,28)@pw[:,:28].transpose(0,1).reshape(28,-1)).view(-1,m,g.ph+1).transpose(0,1)
    raw=px[:,:,g.ph]+torch.bmm(px[:,:,:g.ph].tanh(),pw[:,28:,g.ph:]).squeeze(-1)
    amp=(g.pcap[...,0]*raw.reshape(m,L,R).tanh()*g.asrc[...,0]).exp()
    adj=amp*rat
    comp=(amp*mass-cost).sum(2)
    lj=orig[:,0]+torch.log1p((spat*adj-j).sum(2))-comp
    lt=orig[:,1]+torch.log1p((t*(adj-1)).sum(2))-comp
    # ratios against C1, original radial share, N337 compensator change from C1
    frac=1-mix*total/(1+total)
    return torch.cat([lj[...,None],lt[...,None],comp[...,None],adj,frac,newp,inv,amp],2)[0]

def bank(z,raw,J,info,l,r,fit):
    b=SimpleNamespace(names=info['names'],kern=info['kern'],tag='dev',n=r-l,nt=r-l)
    get=F if fit else V
    N=len(b.names);ix=info['ix'];m=len(ix)
    assert set((TFEATS[1]+' '+SFEATS[7]).split()).issubset({b.names[j] for j in ix})
    b.X=torch.zeros((r-l,24,21,N),dtype=torch.float32 if fit else torch.float64,device='cuda')
    extra=torch.empty((r-l,24,21,6),device='cuda',dtype=b.X.dtype)
    for a in range(l,r,384):
        sl=slice(a,min(a+384,r));v=slice(a-l,sl.stop-l)
        tmp=get(np.array(raw[sl]))
        b.X[v,...,ix]=tmp[...,:m]
        extra[v]=tmp[...,m:]
    b.A,b.D,b.L=extra[...,:3].unbind(-1);b.pdf=extra[...,3:]
    b.ok=I(J[l:r])>=0
    b.x=get(z['x'][l:r]);b.p=float(z['P'])
    b.U=get(z['u'][l:r]);b.H=get(z['h'][l:r]);b.Z=b.U+b.H;b.log=b.Z.log1p();b.rem=get(z['remain'][l:r])
    b.w=F((np.bincount(z['block'][l:r])[z['block'][l:r]]+1)/90)
    v=z['coef'][l:r]
    b.coef=get(np.concatenate([np.zeros_like(v[:,:1]),v],1)).transpose(0,1).contiguous()
    return b
def run(area):
    f=folder(area)
    if (f/'n337.npz').exists():return
    t0=time.time();z=dict(np.load(f/'base.npz'));info=load(f/'edges.json')
    J=np.load(f/'geom.npz')['J'];raw=np.load(f/'edges.npy',mmap_mode='r')
    nt=int((z['stage']=='train').sum());N=len(J)
    b=bank(z,raw,J,info,0,nt,True)
    fitted=[];train=[]
    for seed in SEEDS:
        gp=Group(b,specs,seed);assert gp.size==[427]
        if REPLAY:
            with np.load(weights(area)/'pts.npz') as z0:
                assert z0['seeds'].tolist()==SEEDS
                gp.w=F(z0['w'][SEEDS.index(seed)])
            result=gp.evaluate()
        else:
            result=gp.fit()
        fitted.append(gp.w.detach().cpu().numpy());train.append(result[0].cpu().numpy().mean(0))
        print(area,seed,train[-1],round(time.time()-t0,1),flush=True)
    del b,gp
    np.savez(f/'fit337.npz',w=np.stack(fitted),seeds=SEEDS)
    torch.cuda.empty_cache()
    chunks=[];err=0.
    with torch.no_grad():
        for l in range(0,N,2048):
            r=min(l+2048,N);b=bank(z,raw,J,info,l,r,False)
            rec=[]
            for seed,w in zip(SEEDS,fitted):
                gp=Group(b,specs,seed);gp.w=V(w);fp64(gp)
                pred=torch.cat([decompose(gp,slice(j,j+256)) for j in range(0,r-l,256)],0)
                err=max(err,float(abs(gp.evaluate()[0]-pred[:,:2]).max()))
                rec.append(pred.cpu().numpy())
            chunks.append(np.stack(rec))
            del gp,b
    val=np.concatenate(chunks,axis=1)
    diff=abs(val[:,:nt,:2].mean(1)-np.array(train)).max()
    print(area,'error',err,diff,round(time.time()-t0,2),flush=True)
    assert err<1e-8 and diff<1e-4 and np.isfinite(val).all()
    np.savez(f/'n337.npz',pieces=val,err=err,diff=diff)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.76)
    for area in sys.argv[1:] or AREAS:
        run(area);gc.collect();torch.cuda.empty_cache()
