import numpy as np
from scipy.ndimage import correlate1d
from cognitive_ultrasound.belief_equation import analyze, gain, matrices
import json

W=np.array([.0086,.0697,.29087,.6674,.92023,.67067,.29237,.06924,.00783])


def test_linear():
    mats,meta=matrices(W)
    p=mats['joint']
    idx=np.arange(14)
    x=np.zeros(112)
    x[idx]=np.arange(14)
    np.testing.assert_allclose(x[idx]@gain(mats['k9'],idx,False),
                               correlate1d(x,W,mode='constant'))
    assert meta['min_eig']>0 and p[0,-1]==0
    np.testing.assert_allclose(gain(p,idx[:1],True),p[:1])
    h=np.eye(112)[idx]
    np.testing.assert_allclose(gain(p,idx,True).T, p@h.T@np.linalg.inv(h@p@h.T+meta['R']*np.eye(14)),atol=1e-12)


def test_recursive():
    rng=np.random.default_rng(8)
    x=rng.uniform(-1,1,(16,112,112))
    mask=np.stack([rng.permutation(np.arange(112)<14) for _ in x])
    m=[x[0]]
    for z,a in zip(x[1:],mask[1:]):
        m.append(m[-1]+correlate1d((z-m[-1])*a,W,mode='constant'))
    a=dict(posterior=np.stack([m,m],1),raw_scores=rng.normal(size=mask.shape),mask=mask,
           measurements=x.swapaxes(1,2)[mask].reshape(-1,14,112))
    r=analyze(a,x,W)
    json.dumps(r,allow_nan=False)
    assert r['metrics']['k9']['worst']<1e-24
    assert r['metrics']['k9']['gain_u']>.9999
    assert r['ranks']['all_absdiff']['d90']==0
    assert 'first64_mean' not in r['ranks']
