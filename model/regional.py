import os,sys,numpy as np, pandas as pd,torch,time,hashlib,json,re,gc
from pathlib import Path
from scipy.optimize import minimize
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parent.parent
D=Path(os.environ['PTSX_RUN'])
SEEDS=[7,42,54,314,2026]
AREAS=['SanJac','WHITE','SCEDC','SaltonSea','ComCat']
UNIFORM=os.environ['PTSX_BG']=='uniform'
REPLAY=os.environ['PTSX_MODE']=='replay'
def weights(area):return ROOT/'weights'/os.environ['PTSX_BG']/area
torch.backends.cuda.matmul.allow_tf32=False
torch.set_num_threads(1)
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,o):Path(p).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arr(x,dt=torch.float64):return torch.as_tensor(x,device='cuda',dtype=dt)

def folder(region):
    f=D/region
    f.mkdir(exist_ok=True,parents=True)
    return f
def source(region):
    config=load(ROOT/'configs'/(region+'.json'))
    dates=config['dates'];mc=config['mc'];area=config['area'];look=config['look']
    path=Path(os.environ['PTSX_CSV'])
    if sha(path)!=config['input_sha256']:
        raise ValueError('Input SHA-256 does not match the reference catalog. Check the file and line endings.')
    raw=pd.read_csv(path);raw.time=pd.to_datetime(raw.time,format='mixed')
    raw=raw[(raw.magnitude>=mc)&(raw.time>=dates[0])&(raw.time<dates[-1])].sort_values('time')
    t=(raw.time-pd.Timestamp(dates[0])).dt.total_seconds().to_numpy()/86400.
    xy=np.ascontiguousarray(raw[['x','y']].to_numpy())
    m=raw.magnitude.to_numpy()-mc
    i,j=[int((raw.time<d).sum()) for d in dates[2:4]]
    assert (i-look,j-i,len(t)-j)==tuple(config[k] for k in ['training','validation','test'])
    assert np.diff(t).min()>=0 and np.isfinite(xy).all()
    return t,xy,m,np.array([]),np.array([0.,t[look-1],t[i-1],t[j-1],t[-1]]),config
def kde(xy,ix,area):
    bw=np.maximum(cKDTree(xy[ix]).query(xy[ix],k=6)[0][:,-1],5.)
    a=arr(xy[ix]);coef=arr(1/(2*np.pi*bw**2));b=arr(.5/bw**2)
    def smooth(weights):
        wt=coef*arr(weights);zs=[]
        for j in range(0,len(xy),384):
            z=arr(xy[j:j+384]);d=(z[:,None,0]-a[:,0])**2+(z[:,None,1]-a[:,1])**2
            zs.append(torch.exp(-d*b)@wt)
        val=torch.cat(zs).cpu().numpy()
        val[ix]-=wt.cpu().numpy()
        den=np.full(len(val),weights.sum());den[ix]-=weights
        return .99*val.clip(0)/den+.01/area
    return smooth
