"""Fit or replay PTS-X in a fresh workspace with user-supplied benchmark catalogs."""
import os, sys, argparse, subprocess, json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def score(folder):
    with np.load(folder/'base.npz') as b:
        base,stage=b['base'],b['stage']
    with np.load(folder/'n337.npz') as p:
        pts=p['pieces'][:,:,:2].astype(float)
    with np.load(folder/'locked.npz') as x:
        extra=x['gain'].astype(float)
    assert np.isfinite(pts).all() and np.isfinite(extra).all()
    model=pts.copy()
    model[:,:,0]+=extra
    result={}
    for key in ['train','validation','test']:
        ok=stage==key
        result[key]={'n':int(ok.sum())}
        for label,values in [('ETAS',base),('PTS',base-pts.mean(0)),('PTS-X',base-model.mean(0))]:
            joint,time=values[ok].mean(0)
            result[key][label]={'joint_nll':float(joint),'time_nll':float(time),'space_nll':float(joint-time)}
        dj,dt=model[:,ok].mean((0,1))
        result[key]['gain_vs_local_etas']={'joint':float(dj),'time':float(dt),'space':float(dj-dt)}
    (folder/'scores.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result['test'],indent=2))
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['fit','replay'])
    ap.add_argument('area',choices=['SanJac','WHITE','SCEDC','SaltonSea','ComCat'])
    ap.add_argument('catalog',type=Path)
    ap.add_argument('--background',choices=['kde','uniform'],default='kde')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--geometry-python',default=sys.executable,help='Python with numpy and numba')
    a=ap.parse_args()
    if not a.catalog.is_file(): ap.error('Specify an original benchmark CSV')
    if not __debug__: ap.error('Use a standard Python interpreter with assertions enabled')
    work=a.output.resolve()
    if (work/a.area).exists(): ap.error('Select a fresh output folder to avoid mixing fitted models')
    work.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PTSX_BG=a.background,PTSX_CSV=str(a.catalog.resolve()),PTSX_RUN=str(work),
             PTSX_MODE=a.mode,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    for stage in ['fit84','production','geo84','edges84','train337','edges','extend','train']:
        print('Running',stage,flush=True)
        binary=a.geometry_python if stage=='geo84' else sys.executable
        subprocess.run([binary,'-B','-u',str(ROOT/'model'/(stage+'.py')),a.area],env=env,cwd=work,check=True)
        if stage=='train337':
            (work/a.area/'edges.npy').unlink()
    score(work/a.area)
if __name__=='__main__':main()
