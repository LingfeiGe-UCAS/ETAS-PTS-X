from cuda84 import compile_gpu
from regional import *
prefix,=compile_gpu(r"""
extern "C" __global__ void prefix(const double *C,const int *count,const double *tt,const double *xy,const double *prod,const double *sc,const double *lam,
 const long long *sel,double *out,double *near,int N,int M,int jump,double p,double c,double q){
 int i=blockIdx.y,j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=M)return;
 int stop=sel[i]+1,u=stop/jump;
 double z=C[(long long)u*N+j];int num=count[(long long)u*N+j];
 for(int k=u*jump;k<stop;k++){
  double dt=tt[k]-tt[j]; if(dt<=0.)continue;
  double x=xy[2*k]-xy[2*j],y=xy[2*k+1]-xy[2*j+1];
  double r=x*x+y*y;
  z+=prod[j]*(p-1.)/c*(q-1.)/(3.141592653589793*sc[j])*exp(-p*log(1.+dt/c)-q*log(1.+r/sc[j]))/lam[k];
  num+=(r<=400.);
 }
 out[i*M+j]=z;near[i*M+j]=num;
}
""",['prefix'])
class HistMix:
    def make(self):
        t=self.t;p,c,q=self.p,self.c,self.q;N=len(t)
        self.xy=self.xy.contiguous()
        jump=self.jump=2 if N<25000 else 8 if N<50500 else 12 if N<63000 else 16
        self.C=C=torch.zeros((N//jump+1,N),device='cuda',dtype=torch.float64)
        self.count=cnt=torch.zeros_like(C,dtype=torch.int32)
        self.birth=torch.empty_like(t);self.lam=torch.empty_like(t)
        for l in range(0,N,192):
            r=min(l+192,N);sl=slice(l,r);u=l//jump;v=r//jump
            age=t[sl,None]-t[:r]
            dsq=(self.xy[sl,None,0]-self.xy[:r,0]).square()+(self.xy[sl,None,1]-self.xy[:r,1]).square()
            j=self.prod[:r]*(p-1)/c*(1+age.clamp_min(0)/c)**(-p)*(age>0)*(q-1)/(torch.pi*self.scale[:r])*(1+dsq/self.scale[:r])**(-q)
            self.lam[sl]=self.bg[sl]+j.sum(1)
            rho=j/self.lam[sl,None]
            self.birth[sl]=rho.sum(1)
            C[u+1:v+1,:r]=rho.cumsum(0)[jump-1::jump]+C[u,:r]
            cnt[u+1:v+1,:r]=((age>0)&(dsq<=400)).cumsum(0,dtype=torch.int32)[jump-1::jump]+cnt[u,:r]
    def lookup(self,n,end):
        ans=torch.empty((len(n),end),device='cuda',dtype=torch.float64);cnt=torch.empty_like(ans)
        prefix((end+255)//256,len(n),256,self.C,self.count,self.t,self.xy,self.prod,self.scale,self.lam,n.contiguous(),ans,cnt,len(self.t),end,self.jump,self.p,self.c,self.q)
        return ans,cnt
