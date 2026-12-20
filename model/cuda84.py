"""Local CUDA reduction for the full-history ETAS log intensity and its derivatives."""
import ctypes as C, torch
from pathlib import Path
P=C.c_void_p
def ok(rc):
    if rc: raise RuntimeError('CUDA '+str(rc))
def compile_gpu(src,names):
    torch.cuda.init();torch.ones(1,device='cuda')
    nv=C.WinDLL(str(Path(torch.__file__).parent/'lib/nvrtc64_112_0.dll'))
    cu=C.WinDLL('nvcuda.dll')
    prog=P()
    ok(nv.nvrtcCreateProgram(C.byref(prog),src.encode(),b'cal.cu',0,None,None))
    opts=(C.c_char_p*2)(b'--gpu-architecture=compute_89',b'--std=c++14')
    rc=nv.nvrtcCompileProgram(prog,2,opts)
    if rc:
        size=C.c_size_t();nv.nvrtcGetProgramLogSize(prog,C.byref(size))
        buf=C.create_string_buffer(size.value);nv.nvrtcGetProgramLog(prog,buf);raise RuntimeError(buf.value)
    size=C.c_size_t();ok(nv.nvrtcGetPTXSize(prog,C.byref(size)))
    buf=C.create_string_buffer(size.value);ok(nv.nvrtcGetPTX(prog,buf));ok(nv.nvrtcDestroyProgram(C.byref(prog)))
    mod=P();ok(cu.cuModuleLoadData(C.byref(mod),buf))
    def bind(name):
        fn=P();ok(cu.cuModuleGetFunction(C.byref(fn),mod,name.encode()))
        def run(nx,ny,threads,*args):
            data=[P(a.data_ptr()) if torch.is_tensor(a) else C.c_double(a) if isinstance(a,float) else C.c_int(int(a)) for a in args]
            ptrs=(P*len(data))(*[C.addressof(v) for v in data])
            ok(cu.cuLaunchKernel(fn,int(nx),int(ny),1,int(threads),1,1,0,P(torch.cuda.current_stream().cuda_stream),ptrs,None))
        return run
    return [bind(k) for k in names]
src=r"""
extern "C" __global__ void pairgrad(double *out,const double *t,const double *xy,const double *m,
 const double *prod,const double *sc,int skip,double c,double h,double Q){
 int i=blockIdx.x+skip, lane=threadIdx.x;
 double a[7]={};
 for(int j=lane;j<i;j+=blockDim.x){
   double dt=t[i]-t[j];if(dt<=0)continue;
   double x=xy[2*i]-xy[2*j],y=xy[2*i+1]-xy[2*j+1];
   double r=fma(x,x,y*y),d=sc[j];
   double l=log(1.+dt/c),s=log(1.+r/d);
   double v=prod[j]*(h/c)*(Q/3.141592653589793)/d * exp(-(1.+h)*l-(1.+Q)*s);
   double g=v*((1.+Q)*r/(r+d)-1.);
   a[0]+=v;a[1]+=m[j]*v;a[2]+=v*((1.+h)*dt/(dt+c)-1.);
   a[3]+=v*(1.-h*l);a[4]+=g;a[5]+=v*(1.-Q*s);a[6]+=g*m[j];
 }
 __shared__ double tmp[7][32];
 #pragma unroll
 for(int k=0;k<7;k++){
   for(int d=16;d>0;d/=2)a[k]+=__shfl_down_sync(0xffffffff,a[k],d);
   if(lane%32==0)tmp[k][lane/32]=a[k];
 }
 __syncthreads();
 if(lane<7){
    double z=0.;for(int j=0;j<blockDim.x/32;j++)z+=tmp[lane][j];
    out[blockIdx.x*7+lane]=z;
 }
}
"""
pairgrad,=compile_gpu(src,['pairgrad'])
