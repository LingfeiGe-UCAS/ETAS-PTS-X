"""Masked productivity residual and temporal and spatial attention."""
from regional import *
from torch import nn
TOP=24
def V(x):return arr(np.ascontiguousarray(x))
def F(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
def I(x):return torch.as_tensor(x,dtype=torch.long,device='cuda')
SFEATS=[
'Mi Mj Mn age_i age_j dist spacing first last self recent share cov axis rank one',
'Mi Mj Mn age_i age_j signed_dt dist spacing first last self recent share cov axis rank near ratio alignment cluster background one',
'Mi Mj Mn age_i age_j signed_dt dist spacing first last self recent share cov axis rank near ratio alignment cluster background dx dy birth count residual source_rate prior day_gap old one',
'Mn axis first share recent spacing self old one',
'Mi Mj age_i age_j dx dy signed_dt dist spacing self old one',
'Mi Mj Mn age_i age_j signed_dt dist spacing first last self old recent share cov axis rank near ratio alignment cluster background long_cov long_align concord size one',
'Mi Mj Mn age_i age_j signed_dt dist spacing first last self old recent share cov axis near ratio alignment cluster background dx dy birth count residual source_rate prior day_gap long_cov long_align concord size jump excess one',
'Mi Mn age_i age_j dist first last self old prior share axis alignment size long_cov long_align concord one',
'Mi Mj Mn age_i age_j signed_dt dist first last old self rank share axis alignment size long_cov long_align concord near recent count after_local sign one',
'Mi Mj Mn signed_dt age_i age_j dist rank spacing old self share cluster source_rate long_cov long_align concord log_density sign birth count one',
'Mi Mj Mn age_i age_j dist share recent near first last rank self old axis long_cov concord one']
TFEATS=[
'Mi Mj age_i age_j signed_dt dx dy dist prior self last one',
'Mi Mj Mn age_i age_j signed_dt day_gap dx dy dist ratio prior self last count share birth excess dm one',
'Mi Mj Mn age_i age_j signed_dt day_gap dx dy dist ratio prior self last count share birth excess dm sign recent soon near rank residual spacing cluster source_rate one',
'Mi Mj age_i age_j signed_dt day_gap dist self last count share one',
'Mi Mj Mn age_i age_j signed_dt day_gap dx dy dist ratio prior self last count share birth excess dm observed expected count24 after_local lastprob jump log_density one',
'Mi Mj age_i age_j signed_dt day_gap dx dy prior first last count observed ratio jump log_density near late_share one']
class Group:
    """Each row is a separate network. The same numbered init is paired between controls."""
    def __init__(self,b,conf,seed):
        self.b=b;self.conf=conf;self.seed=seed;self.m=m=len(conf)
        self.base=b.coef[SEEDS.index(seed)+1]
        self.K=['T','S','P']
        self.N=N=len(b.names);self.h=h=max(c['width'] for c in conf)
        self.ph=ph=6
        self.nlev=3
        def arr(n):return F([c[n] for c in conf])
        for k in ['cap','tilt','dv','prior','sprior','tb','sb','win','rad','old','incl','active','pcap','tself','samp','bias_self']:
            setattr(self,k,arr(k).reshape(m,1,1,1))
        self.lr=arr('lr')[:,None];self.reg=arr('reg');self.balance=arr('bal')[:,None]
        self.temporal=arr('has_t').bool()[:,None,None];self.spatial=arr('has_s').bool()[:,None,None]
        self.T_equal=arr('equal_t').bool()[:,None,None,None]
        self.S_equal=arr('equal_s').bool()[:,None,None,None,None]
        self.asrc=F(np.arange(TOP))[None,None,:,None]<self.active
        self.rank=I([[b.kern.index(k) for k in c['kern']] for c in conf])
        self.mm=I(range(m))
        self.seedvec=F([float(c.get('smix',1)) for c in conf]).view(m,1,1)
        self.tscale=arr('tamp')[:,None,None,None]
        self.sizes=[(N+h,h+3),(N+h,h+3),(28+ph,ph+1)]
        self.beg=[];self.mask=[]
        for branch,(a,d) in zip(self.K,self.sizes):
            u=np.zeros((m,a,d),np.float32);mk=np.zeros_like(u)
            rand=np.random.default_rng(7600+seed+100*self.K.index(branch)).normal(size=(a,16))
            for i,c in enumerate(conf):
                if branch=='P':
                    if c['pcap']==0:continue
                    ix=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27]
                    hh=ph;ha=28;cap=ph
                else:
                    if not c['has_'+branch.lower()]:continue
                    features=(SFEATS if branch=='S' else TFEATS)[c['sf' if branch=='S' else 'tf']]
                    ix=[b.names.index(k) for k in features.split()]
                    hh=c['width'] if branch=='T' else c['sw']
                    cap=h;ha=N
                if hh:
                    u[i,ix,:hh]=rand[ix,:hh]*(.78/np.sqrt(len(ix)))
                    mk[i,ix,:hh]=1;mk[i,ha:ha+hh,cap:]=1
                mk[i,ix,cap:]=1
            self.beg.append(F(u).flatten(1));self.mask.append(F(mk).flatten(1))
        self.init=torch.cat(self.beg,1);self.mask=torch.cat(self.mask,1)
        self.size=self.mask.sum(1).to(torch.int64).cpu().tolist()
        self.lengths=[a*d for a,d in self.sizes]
        self.w=self.init
    def unpack(self,w):return [q.view(-1,*s) for q,s in zip(w.split(self.lengths,dim=1),self.sizes)]
    def predict(self,sl,detail=False,off=''):
        b=self.b;h=self.h;m=self.m
        tw,sw,pw=self.unpack(self.w)
        X=b.X[sl];L,R,J,N=X.shape
        # One matrix times all networks preserves paired source and neighbour features.
        W=torch.cat([tw[:,:N],sw[:,:N]],2)
        z=(X.reshape(-1,N)@W.transpose(0,1).reshape(N,-1)).view(-1,m,2,h+3).permute(1,2,0,3)
        val=z[:,:,:,h:]+torch.matmul(torch.tanh(z[:,:,:,:h]),torch.stack([tw[:,N:,h:],sw[:,N:,h:]],1))
        y=val.reshape(m,2,L,R,J,3)
        st=b.ok[sl][None]&self.asrc
        age=b.A[sl][None];distance=b.D[sl][None];lp=b.L[sl][None]
        isself=b.X[sl,:,:,b.names.index('self')][None]
        live=st&(age<=self.win)&(distance<=self.rad)&((isself<.5)|(self.tself>0))
        logit=self.tb+self.prior*lp+self.tscale*y[:,0,...,0]
        a=torch.exp(torch.where(self.T_equal,0.,logit.clamp(-17,14)))*live
        scale=1+a.sum(-1)
        val=((a[...,None]*y[:,0,...,1:]).sum(-2)/scale[...,None]).tanh()
        enabled=self.temporal if 'T' not in off else 0.
        v=self.cap[...,0]*val[...,0]*enabled
        delta=-self.tilt[...,0]*v+self.dv[...,0]*val[...,1]*enabled
        # change time SCALE and excess exponent of the conditional residual Omori density.
        newp=b.p*torch.exp(delta)
        inv=torch.exp(-v)
        rat=torch.exp(delta-v+(1+b.p)*b.log[sl]-(1+newp)*torch.log1p(b.Z[sl]*inv))
        orig=self.base[sl]
        mult,j,t,dens,cost=orig[:,2:].split(TOP,dim=1)
        mass=mult*b.rem[sl]*torch.exp(-newp*torch.log1p(b.U[sl]*inv))*(-torch.expm1(-newp*torch.log1p(b.H[sl]*inv/(1+b.U[sl]*inv))))
        # 16 recent candidates, 4 optional older ones, and the source itself.
        active=st&((age<=30.)|(self.old>0))&((isself<.5)|(self.incl>0))
        active=active|((isself>.5)&(self.incl>0)&self.asrc)
        active=active&(distance<=25.)
        logs=(self.sb+self.sprior*lp+isself*self.bias_self)[...,None]+self.samp[...,None]*y[:,1]
        # Equal score comparison retains an inferred total kernel mix in the later diagnostic.
        coeff=torch.exp(logs.clamp(-20,12))*active[...,None]
        coeff=torch.where(self.S_equal,coeff.sum(-2,keepdim=True)*active[...,None]/active.sum(-1,keepdim=True).clamp_min(1)[...,None],coeff)
        pd=b.pdf[sl].permute(3,0,1,2)[self.rank].permute(0,2,3,4,1)
        total=coeff.sum((-1,-2))
        new=(coeff*pd).sum((-1,-2))
        use=self.spatial if 'S' not in off else 0.
        mix=.98*self.seedvec*use
        spat=j+mix*(new*dens-total*j)/(1+total)
        xx=b.x[sl].reshape(-1,28);ph=self.ph
        yp=(xx@pw[:,:28].transpose(0,1).reshape(28,-1)).view(-1,m,ph+1).transpose(0,1)
        raw=yp[:,:,ph]+torch.bmm(yp[:,:,:ph].tanh(),pw[:,28:,ph:]).squeeze(-1)
        uu=self.pcap[...,0]*raw.reshape(m,L,R).tanh()*self.asrc[...,0]
        if 'P' in off:uu=uu*0
        amp=uu.exp()
        # unchanged sources, all prehistory and integrated KDE enter orig[:,0:2].
        comp=(amp*mass-cost).sum(2)
        gain=(spat*rat*amp-j).sum(2)
        g=orig[:,0]+torch.log1p(gain)-comp
        if detail:
            timeg=orig[:,1]+torch.log1p((t*(rat*amp-1)).sum(2))-comp
            return torch.stack([g,timeg],2)
        return g
    @torch.no_grad()
    def evaluate(self,off=''):
        step=max(48,min(768,5500//self.m))
        return torch.cat([self.predict(slice(l,l+step),True,off) for l in range(0,self.b.n,step)],dim=1)
    def fit(self):
        b=self.b;steps=self.conf[0]['steps']
        assert b.tag=='dev' and all(c['steps']==steps for c in self.conf)
        draws=I(np.random.default_rng(76000+self.seed).integers(0,b.nt,(steps,64)))
        w=self.init.clone().requires_grad_(True)
        mom=torch.zeros_like(w);var=mom.clone()
        for it,sl in enumerate(draws):
            self.w=w
            g=self.predict(sl)
            wt=b.w[sl][None]**self.balance
            loss=-(g*wt).sum(1)/wt.sum(1)+self.reg*(w-self.init).square().sum(1)
            grad=torch.autograd.grad(loss.sum(),w)[0]*self.mask
            with torch.no_grad():
                mom.lerp_(grad,.1);var.mul_(.999).addcmul_(grad,grad,value=.001)
                bias=(1-.999**(it+1))**.5/(1-.9**(it+1))
                step=bias*(.45 if it>=int(.85*steps) else 1.)
                w.add_(-self.lr*step*mom/(var.sqrt()+1.e-8))
        self.w=w.detach()
        return self.evaluate()
