"""CPU nearest-past neighbours. Run in system Python (numba)."""
from pathlib import Path
import time,sys,numpy as np,os
os.environ['NUMBA_NUM_THREADS']='6'
from numba import njit,prange
@njit(parallel=True)
def neighbours(t,x,n,I):
    N=len(t);axis=np.zeros(N);rel=np.zeros(N);den=np.zeros(N)
    long_axis=np.zeros(N);long_rel=np.zeros(N);width=np.ones(N)
    geo=np.zeros((N,4));geo[:,0]=4.;geo[:,3]=7.
    for h in prange(1,N):
        l=np.searchsorted(t,t[h]);d0=np.full(40,np.inf);idx=np.zeros(40,np.int64)
        a=0.;b=0.;c=0.;s=0.
        for j in range(l):
            u=x[j,0]-x[h,0];v=x[j,1]-x[h,1];d=u*u+v*v
            if h>=3 and t[j]>=t[h]-120.:
                w=np.exp(-d/60.-(t[h]-t[j])/45.)
                a+=w*(u*u-v*v);b+=w*2*u*v;c+=w*d;s+=w
            if d<d0[39]:
                r=39
                while r>0 and d<d0[r-1]:
                    d0[r]=d0[r-1];idx[r]=idx[r-1];r-=1
                d0[r]=d;idx[r]=j
        if s>0:
            axis[h]=.5*np.arctan2(b,a);rel[h]=np.hypot(a,b)/(c+1)*s/(2+s);den[h]=s
        a=0.;b=0.;c=0.;s=0.
        for r in range(min(l,24)):
            j=idx[r];d=d0[r];u=x[j,0]-x[h,0];v=x[j,1]-x[h,1]
            w=1/((1+d/25.)*(1+(t[h]-t[j])/200.)**.17)
            a+=w*(u*u-v*v);b+=w*2*u*v;c+=w*d;s+=w
        geo[h,0]=min(30.,max(.1,np.sqrt(d0[2])));geo[h,1]=.5*np.arctan2(b,a)
        geo[h,2]=np.hypot(a,b)/(2+c)*s/(2+s);geo[h,3]=min(60.,max(.25,np.sqrt(d0[11])))
        if d0[2]<=144:
            a=0.;b=0.;c=0.;s=0.
            for r in range(40):
                j=idx[r];d=d0[r]
                if d>144:break
                u=x[j,0]-x[h,0];v=x[j,1]-x[h,1];w=1/(2+d)
                a+=w*(u*u-v*v);b+=w*2*u*v;c+=w*d;s+=w
            long_axis[h]=.5*np.arctan2(b,a);long_rel[h]=np.hypot(a,b)/(c+1.5)
            width[h]=min(3.,max(.28,np.sqrt(c/(s+.1))*.35))
    J=np.full((len(n),24,21),-1,np.int32)
    for e in prange(len(n)):
        h=n[e];b=np.searchsorted(t,t[h]-30);lo=np.searchsorted(t,t[h]-1095.75)
        for v in range(24):
            i=I[e,v];J[e,v,0]=i;r=1
            for j in range(h,b-1,-1):
                if j==i:continue
                if (x[j,0]-x[i,0])**2+(x[j,1]-x[i,1])**2<=625:
                    J[e,v,r]=j;r+=1
                    if r==17:break
            d0=np.full(4,64.000000000001)
            for j in range(lo,b):
                if j==i:continue
                d=(x[j,0]-x[i,0])**2+(x[j,1]-x[i,1])**2
                if d<d0[3] and d<=64:
                    r=3
                    while r>0 and d<d0[r-1]:
                        d0[r]=d0[r-1];J[e,v,17+r]=J[e,v,16+r];r-=1
                    J[e,v,r+17]=j;d0[r]=d
    return J,axis,rel,den,long_axis,long_rel,width,geo
for name in sys.argv[1:] or ['SanJac','SCEDC','WHITE','SaltonSea','ComCat']:
    f=Path(name)
    if (f/'geom.npz').exists():continue
    for _ in range(1200):
        if (f/'base.npz').exists():break
        time.sleep(2)
    time.sleep(1);start=time.time()
    with np.load(f/'etas.npz') as a,np.load(f/'base.npz') as b:
        n=b['n'];J,axis,rel,den,la,le,lw,geo=neighbours(a['t'],a['xy'],n,b['i'])
        assert (J<=n[:,None,None]).all()
        np.savez(f/'geom.npz',J=J,axis=axis,rel=rel,density=den,la=la,le=le,lw=lw,geo=geo)
    print(name,time.time()-start,flush=True)
