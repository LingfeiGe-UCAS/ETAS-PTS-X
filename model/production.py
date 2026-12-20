"""C1 catalogue-only features, local training and frozen transfer. No tied pair can trigger."""
from regional import *
import torch.nn as nn
def timetable(a):
    t=a['t'];bd=a['bounds']
    j=np.arange(t.searchsorted(bd[1],'right'),len(t))
    R=t[j];n=t.searchsorted(R)-1
    L=t[j-1]
    stage=np.where(R<=bd[2],'train',np.where(R<=bd[3],'validation','test'))
    block=((R-np.where(R<=bd[2],bd[1],np.where(R<=bd[3],bd[2],bd[3])))/90).astype(int)
    return dict(stage=stage,block=block,L=L,R=R,event=np.ones(len(n),bool),n=n,target=j)
def context(a,b):
    t,xy,mag,mass=[a[k] for k in ['t','xy','m','mass']];p,c=a['p'],a['c']
    prior=np.zeros((len(t),3));ctx=np.zeros((len(t),10))
    for i,now in enumerate(t):
        z,y=t.searchsorted([now-7,now]);dist=np.linalg.norm(xy[z:y]-xy[i],axis=1)
        near=(dist<=20).sum()
        prior[i]=[mag[i]-3.5,np.log1p(near)/2,2*near/max(1,y-z)-1]
        if i==0:continue
        L7,L30=t.searchsorted(np.nextafter(now,np.inf)-np.array([7.,30.]))
        L1,Lmo=t.searchsorted([now-1,now-30])
        offset=xy[L30:i+1]-xy[i]
        r=np.linalg.norm(offset,axis=1)
        d7=offset[L7-L30:]
        eig=np.linalg.eigvalsh(d7.T@d7/len(d7)).clip(0.)
        age=now-t[:i+1]
        rates=mass[:i+1]*(p-1)/c*(1+age/c)**(-p)
        w=rates/rates.sum()
        ctx[i]=[np.log1p(i-L1),np.log1p(i-Lmo),np.log1p(24*(t[i]-t[i-1])),
                (r[L7-L30:]<=5).mean(),(r<=20).mean(),(eig[1]-eig[0])/(1+eig.sum()),np.log1p(np.sqrt(eig.sum())),
                w[-1],w[L1:].sum(),w@mag[:i+1]]
    state=ctx[b['n']]
    sample=state[(b['stage']=='train')&b['event']]
    norm=np.stack([sample.mean(0),sample.std(0).clip(.1)])
    return prior,np.clip((state-norm[0])/norm[1],-5,5),norm
def fp(x):return arr(x,torch.float32)
def integer(x):return arr(x,torch.long)
class C1Net(nn.Module):
    def __init__(self,seed):
        super().__init__()
        spec=load(ROOT/'configs/production.json')
        self.W=nn.Parameter(fp(np.random.default_rng(seed).normal(0,.26,(28,8))))
        self.b=nn.Parameter(fp(np.zeros(8)))
        self.V=nn.Parameter(fp(np.zeros(8)))
        self.bias=nn.Parameter(fp([0.]))
        self.linear=nn.Parameter(fp(np.zeros(28)))
        mask=np.zeros(28);mask[spec['cols']]=1
        self.register_buffer('mask',fp(mask))
    def forward(self,x):
        shape=x.shape[:-1];z=x.reshape(-1,28)
        h=torch.nn.functional.silu(torch.addmm(self.b,z,self.W*self.mask[:,None]))
        return (.9*torch.tanh(h@self.V+self.bias+z@(self.linear*self.mask))).view(shape)
from prefix import HistMix
class Hist(HistMix):
    def __init__(self,a,b):
        self.b=b
        self.t,self.xy,self.mass,self.prod,self.scale,self.bg=[arr(a[k]) for k in ['t','xy','mass','prod','scale','bg']]
        self.mu,self.p,self.c,self.q=[float(a[k]) for k in ['mu','p','c','q']]
        self.index=integer(np.arange(len(self.t)))
        if '_context' in b:
            pre,x,self.norm=b.pop('_context')
        elif 'x' in b and 'norm' in b:
            t,xy,mag=a['t'],a['xy'],a['m']
            pre=np.empty((len(t),3))
            for i,now in enumerate(t):
                z,y=t.searchsorted([now-7,now])
                near=(np.linalg.norm(xy[z:y]-xy[i],axis=1)<=20).sum()
                pre[i]=[mag[i]-3.5,np.log1p(near)/2,2*near/max(1,y-z)-1]
            x=b['x'][:,0,18:].copy();self.norm=b['norm']
            assert np.array_equal(x,b['x'][:,-1,18:])
        else:
            pre,x,self.norm=context(a,b)
        self.prior=arr(pre);self.x=arr(x)
        self.last=integer(b['n']);self.obs=integer(np.maximum(b['target'],0))
        self.L,self.R,self.ev=[arr(b[k]) for k in ['L','R','event']]
        self.before=integer(a['t'].searchsorted(a['t'][b['n']]-1)-1)
        self.nt=int((b['stage']=='train').sum());self.N=len(b['n'])
        self.make()
    @torch.no_grad()
    def batch(self,rows):
        p,c,q=self.p,self.c,self.q;P=p-1
        end=min(len(self.t),((int(self.b['n'][rows].max())//4096)+1)*4096)
        v=integer(rows);n=self.last[v];j=self.obs[v];ev=self.ev[v];t=self.t[:end]
        i=self.index[:end];now=self.t[n,None];age=(now-t).clamp_min(0)
        active=i<=n[:,None]
        mass=self.mass[:end];scale=self.scale[:end]
        actual,cnt=self.lookup(n,end);before,cnt0=self.lookup(self.before[v],end);prev,_=self.lookup(n-1,end);self.extra=actual,cnt,before,cnt0,prev;expected=mass*(-torch.expm1(-P*torch.log1p(age/c)))
        ca=(actual-before).clamp_min(0)
        ea=expected+mass*torch.expm1(-P*torch.log1p((age-1).clamp_min(0)/c))
        dist=((self.xy[n,None,0]-self.xy[:end,0])**2+(self.xy[n,None,1]-self.xy[:end,1])**2).sqrt()
        rate=mass*P/c*(1+age/c)**(-p)*active;share=rate/rate.sum(1,keepdim=True)
        x=torch.empty((len(rows),end,28),device='cuda',dtype=torch.float32)
        x[:,:,:3]=self.prior[:end]
        x[:,:,3]=2*self.birth[:end]-1
        x[:,:,4]=torch.log1p(24*age)/3
        x[:,:,5]=(n[:,None]==i)
        x[:,:,6]=torch.asinh(rate.log()/4)
        x[:,:,7]=torch.log1p(100*share)/2
        x[:,:,8]=torch.log1p(actual);x[:,:,9]=torch.log1p(expected)
        x[:,:,10]=torch.log((actual+.1)/(expected+.1));x[:,:,11]=torch.log((actual+1)/(expected+1))
        x[:,:,12]=(actual-expected)/(expected+.25).sqrt()
        x[:,:,13]=torch.log1p(ca);x[:,:,14]=torch.log((ca+.1)/(ea+.1))
        x[:,:,15]=torch.log1p(cnt)/2
        x[:,:,16]=torch.log1p(dist)/2-1;x[:,:,17]=actual-prev
        x[:,:,18:]=self.x[v,None,:]
        x.clamp_(-5,5)
        L=self.L[v,None];R=self.R[v,None];lag=(L-t).clamp_min(0)
        intg=active*mass*(1+lag/c)**(-P)*(-torch.expm1(-P*torch.log1p((R-L)/(lag+c))))
        kernel=(P/c)*(1+(R-t).clamp_min(0)/c)**(-p)*active
        r2=(self.xy[j,None,0]-self.xy[:end,0])**2+(self.xy[j,None,1]-self.xy[:end,1])**2
        pt=kernel*self.prod[:end]*(q-1)/(np.pi*scale)*(1+r2/scale)**(-q)
        tm=kernel*mass;lj=self.bg[j]+pt.sum(1);lt=self.mu+tm.sum(1)
        area=intg.sum(1)+self.mu*(R-L)[:,0]
        base=torch.stack([area-ev*lj.log(),area-ev*lt.log()],1)
        return x,rate,share,intg,pt,tm,lj,lt,ev,base,age,now,L,R,active
    def train(self,seed):
        model=C1Net(seed)
        opt=torch.optim.Adam(model.parameters(),lr=.01,fused=True)
        batches=np.random.default_rng(5501+seed).integers(0,self.nt,(160,40))
        for sample in batches:
            x,_,share,T,J,_,lj,_,ev,*_=self.batch(sample)
            log=model(x)
            ex=log.expm1()
            gain=torch.log1p((ex*(J*ev[:,None]/lj[:,None]).float()).sum(1))-(ex*T.float()).sum(1)
            loss=(.005*(log.square()*share.float()).sum(1)-gain).mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        return model
    @torch.no_grad()
    def pack(self,models):
        out={}
        def add(k,v):out.setdefault(k,[]).append(v.cpu().numpy())
        for start in range(0,self.N,32):
            if start%4096==0:torch.cuda.empty_cache()
            if start%8192==0:print("pack",start,flush=True)
            v=np.arange(start,min(start+32,self.N))
            x,rate,share,T,J,H,lj,lt,ev,base,age,now,L,R,live=self.batch(v)
            ix=rate.topk(24,dim=1).indices
            top=lambda a:a.gather(1,ix)
            valid=top(live)
            # A masked slot has zero mass, time density, joint density and integral.
            ii=ix.masked_fill(~valid,0)
            add('i',ii.int());add('valid',valid);add('base',base);add('share',top(share))
            add('x',x[torch.arange(len(v),device='cuda')[:,None],ix])
            add('u',top((L-now)/(age+self.c)));add('h',top((R-L)/(age+self.c)))
            add('remain',top(self.mass[:age.shape[1]]*(1+age/self.c)**(1-self.p))*valid)
            add('orig',torch.stack([top(J)*ev[:,None]/lj[:,None],top(H)*ev[:,None]/lt[:,None],
                                    top(H)*ev[:,None]/lj[:,None],top(T)],-1))
            add('tail',torch.stack([(J.sum(1)-top(J).sum(1))*ev/lj,(H.sum(1)-top(H).sum(1))*ev/lt,T.sum(1)-top(T).sum(1)],1))
            coef=[]
            for model in models:
                mult=model(x).exp().double()
                j1=(J*mult).sum(1)+self.bg[self.obs[integer(v)]]
                t1=(H*mult).sum(1)+self.mu
                delta=(T*(mult-1)).sum(1)
                coef.append(torch.cat([((j1/lj).log()*ev-delta)[:,None],((t1/lt).log()*ev-delta)[:,None],
                        top(mult)*valid,top(mult*J)*ev[:,None]/j1[:,None],top(mult*H)*ev[:,None]/t1[:,None],
                        top(mult*H)*ev[:,None]/j1[:,None],top(mult*T)],1))
            add('coef',torch.stack(coef,1))
        return {k:np.concatenate(v) for k,v in out.items()}
def run(region):
    tic=time.time();f=folder(region)
    if (f/'base.npz').exists():return
    a=dict(np.load(f/'etas.npz'));b=timetable(a)
    if (f/'context.npz').exists():
        with np.load(f/'context.npz') as z:
            assert z['etas'].item()==sha(f/'etas.npz')
            b['_context']=tuple(z[k] for k in ('pre','x','norm'))
    hist=Hist(a,b);trained=[]
    for seed in SEEDS:
        if REPLAY:
            net=C1Net(seed)
            with np.load(weights(region)/'production.npz') as w:
                net.load_state_dict({k:fp(w[f'{seed}_{k}']) for k in net.state_dict()})
            trained.append(net.eval())
        else:
            trained.append(hist.train(seed))
        print(region,'C1',seed,round(time.time()-tic,1),flush=True)
    z=hist.pack(trained)
    assert all(np.isfinite(x).all() for x in z.values())
    np.savez(f/'C1.npz',**{f'{seed}_{k}':x.cpu().numpy() for seed,net in zip(SEEDS,trained) for k,x in net.state_dict().items()})
    np.savez(f/'birth.npz',lam=hist.lam.cpu().numpy(),birth=hist.birth.cpu().numpy())
    sel=b['stage']=='train'
    dif=z['base'][sel,0].sum()/b['event'][sel].sum()-load(f/'etas.json')['train_nll']
    print('eta check',dif,flush=True)
    assert abs(dif)<1e-7
    np.savez(f/'base.npz',**z,**b,norm=hist.norm,P=a['p']-1)
    print(region,'base done',round(time.time()-tic,1),flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.74)
    for region in sys.argv[1:] or AREAS:
        run(region)
        gc.collect();torch.cuda.empty_cache()
