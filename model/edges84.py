from pathlib import Path
import time,json,numpy as np,sys
from numpy.lib.format import open_memmap
K=16
def chunk(a,b,lam,J,axis,rel,density,la,le,lw):
    t,xy,mag=a['t'],a['xy'],a['m'];I,n=b['i'],b['n']
    valid=J>=0;e,r,v=np.where(valid)
    i=I[e,r];j=J[e,r,v];h=n[e];self_=v==0
    assert np.all((j<=h)&(i<=h))
    assert np.all(t[j]<b['R'][e])
    src=t[h]-t[i];age=t[h]-t[j];dt=t[j]-t[i]
    dx,dy=(xy[j]-xy[i]).T
    dist=np.hypot(dx,dy)
    k=np.minimum(i,j);l=np.maximum(i,j)
    p,c,q=map(float,[a['p'],a['c'],a['q']])
    sc=a['scale'][k]
    component=a['prod'][k]*(p-1)/c*(1+np.abs(dt)/c)**(-p)*(q-1)/(np.pi*sc)*(1+dist**2/sc)**(-q)
    # denominator at birth includes all earlier earthquakes and background
    rho=component/np.maximum(lam[l],1.e-100)
    rho[dt==0.]=0.
    rho[self_]=1.
    assert rho.max()<1+1e-8
    log=np.log(rho.clip(1.e-10,1))
    # The two versions retain the same physical prior and same candidate sets.
    info=b['x'][e,r];sh=b['share'][e,r]
    rank=np.minimum(v,K)/K
    gap=t[h]-t[h-1]
    aux=dict(Mi=mag[i]-3.5,Mj=mag[j]-3.5,Mn=mag[h]-3.5,dm=mag[j]-mag[i],birth=info[:,3],
             first=(i==h),last=(j==h),self=self_,old=(v>K),rank=rank,sign=np.sign(dt),
             recent=age<1,soon=age<1/24,prior=log/5+1,near=dist<3,
             share=np.log(1.e-8+sh)/4+1,count=info[:,18],residual=info[:,12],ratio=info[:,11],
             excess=info[:,14],cov=rel[j],axis=rel[i]*rel[j]*np.cos(2*(axis[j]-axis[i])),
             alignment=rel[j]*np.cos(2*(axis[j]-np.arctan2(dy,dx))),
             cluster=np.log1p(density[j])/2,source_rate=info[:,6],background=np.log(np.maximum(a['bg'][j],1e-12))/5+2,
             one=np.ones(len(e)),long_cov=le[j],long_align=le[j]*np.cos(2*(la[j]-np.arctan2(dy,dx))),
             concord=le[i]*le[j]*np.cos(2*(la[i]-la[j])),size=np.log(lw[j]),
             late_share=np.log1p(100*sh)/2-1,observed=info[:,8],expected=info[:,9],
             count24=info[:,13],after_local=info[:,15],lastprob=info[:,17],jump=info[:,16],
             log_density=np.log((t[h]-t[h-1]+.0001)/(src+.001))/5)
    physical=dict(age_i=src,age_j=age,signed_dt=dt,day_gap=gap,dist=dist,dx=dx,dy=dy,spacing=np.zeros_like(dist))
    # Linear counterpart is rescaled in the corresponding physical units.
    div=[30,30,30,10,25,25,25,15]
    units=[.001,.001,.001,.001,.1,.1,.1,.1]
    def transform(z,name,d,u,linear):
        a=z/d if linear else np.sign(z)*np.log1p(abs(z)/u)/np.log1p(d/u)
        return a*2-(0 if name in ['signed_dt','dx','dy'] else 1)
    F={key:transform(z,key,d,u,False) for (key,z),d,u in zip(physical.items(),div,units)}
    alt={key:transform(z,key,d,u,True) for (key,z),d,u in zip(physical.items(),div,units)}
    def pack(k):
        out=np.zeros((*J.shape,len(k)),np.float32)
        for a0,vec in enumerate(k.values()):out[...,a0][valid]=np.clip(vec,-4,4)
        assert np.isfinite(out).all()
        return out
    names=list(F)+list(aux)
    take='Mi Mj Mn age_i age_j signed_dt day_gap dx dy dist ratio prior self last count share birth excess dm one first old axis alignment size long_cov long_align concord'.split()
    ix=[names.index(x) for x in take]
    feat={**F,**aux}
    features=pack({k:feat[k] for k in take})
    # Build density-only columns, scoring event location never becomes a predictor.
    x,y=xy[j].T
    obs=np.maximum(b['target'][e],0)
    ox,oy=(xy[obs]-xy[j]).T
    scores={};errors={}
    def kernel(name,sig,ang,ratio):
        ca,sa=np.cos(ang),np.sin(ang)
        major=sig*np.sqrt(ratio);minor=sig/np.sqrt(ratio)
        integral=np.ones_like(x)
        errors[name]=[float(integral.min()),float(integral.max())]
        assert integral.min()>.01 and integral.max()<1+1e-8,(name,errors[name])
        dev=((ox*ca+oy*sa)/major)**2+((oy*ca-ox*sa)/minor)**2
        val=np.exp(-dev/2)/(2*np.pi*sig**2*integral)
        scores[name]=np.where(b['event'][e],val,0.)
    theta_pair=np.where(self_,axis[j],np.arctan2(dy,dx))
    # Source fallback scale from ETAS and local spacing. Neighbours use observed distance.
    ds=np.where(self_,np.sqrt(a['scale'][i]),dist)
    kernel('pair',.32+ds*.31,theta_pair,np.where(self_,1+1.6*rel[i],2.6))
    kernel('hist',.32+ds*.31,axis[j],1.6)
    kernel('fine',.14+.12*ds,la[j],1+1.8*le[j])
    pdf=np.zeros((*J.shape,len(scores)),np.float32)
    pdf[valid]=np.column_stack(list(scores.values()))
    assert np.isfinite(pdf).all()
    extra=np.zeros((*J.shape,3),np.float32)
    extra[valid]=np.column_stack((age,dist,log))


    return np.concatenate([features,extra,pdf],-1),names,ix,list(scores)
def build(region):
    f=Path(region)
    if (f/'edges.json').exists() and (f/'edges.npy').exists():return
    for _ in range(1800):
        if (f/'geom.npz').exists():break
        time.sleep(2)
    time.sleep(.5);tic=time.time()
    a=dict(np.load(f/'etas.npz'))
    with np.load(f/'base.npz') as v:b={k:v[k] for k in ['target','event','x','n','i','share','R']}
    lam=np.load(f/'birth.npz')['lam'];geo=dict(np.load(f/'geom.npz'));J=geo.pop('J');geo.pop('geo')
    for i in range(0,len(J),480):
        sl=slice(i,i+480)
        z,names,ix,kern=chunk(a,{k:x[sl] for k,x in b.items()},lam,J[sl],**geo)
        if i==0:mat=open_memmap(f/'edges.npy','w+',dtype=np.float32,shape=(len(J),*z.shape[1:]))
        mat[sl]=z
    mat.flush()
    (f/'edges.json').write_text(json.dumps(dict(names=names,ix=ix,kern=kern)))
    print(region,round(time.time()-tic,1),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:] or ['SanJac','SCEDC','WHITE','SaltonSea','ComCat']:build(name)
