"""Verify distribution integrity, causal feedback, and optionally a fresh score report."""
from pathlib import Path
import hashlib,sys,json,os
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
assert __debug__, 'Turn assertions on'
for line in (root/'SHA256SUMS').read_text().splitlines():
    expected,rel=line.split('  ',1)
    assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==expected,rel
ref=pd.read_csv(root/'benchmarks/local_reference.csv')
assert ref.shape[0]==10
for a in ref.itertuples():
    p=root/'weights'/a.background/a.catalog
    with np.load(p/'production.npz',allow_pickle=False) as c, np.load(p/'pts.npz',allow_pickle=False) as b, np.load(p/'extension.npz',allow_pickle=False) as x:
        assert b['seeds'].tolist()==x['seeds'].tolist()==[7,42,54,314,2026]
        assert x['W'].shape==(5,38,37) and b['w'].shape==(5,1,838)
        for seed in b['seeds']:
            assert c[f'{seed}_W'].shape==(28,8)
        for z in [c,b,x]:
            for k in z.files: assert np.isfinite(z[k]).all()
    assert abs(a.joint-a.time-a.space)<1e-8
os.environ.update(PTSX_RUN=str(root),PTSX_MODE='replay',PTSX_BG='kde')
sys.path.insert(0,str(root/'model'))
from train import feedback
# Targets 2 and 3 have the same time and must not update one another.
t=np.array([0.,1.,2.,2.,3.,4.])
xy=np.zeros((6,2));tar=np.arange(1,6);n=t.searchsorted(t[tar])-1
delta=np.zeros((5,5,8));baseline=feedback(delta,xy,t,n,tar)
delta[1:]=1.
after=feedback(delta,xy,t,n,tar)
np.testing.assert_array_equal(after[:3],baseline[:3])
assert np.all(after[3:]>0)
print("Integrity and shape checks passed for 10 packs. Feedback tie test passed.")
if len(sys.argv)>1:
    folder=Path(sys.argv[1])
    rep=json.loads((folder/'scores.json').read_text())['test']
    bg=json.loads((folder/'etas.json').read_text())['background'].lower()
    r=ref[(ref.catalog==folder.name)&(ref.background==bg)].iloc[0]
    assert r.scored==rep['n']
    for k in ['joint','time','space']:
        np.testing.assert_allclose(rep['gain_vs_local_etas'][k],r[k],atol=1e-5,rtol=0)
    print("Test gains agree within 1e-5 nat/event.")
