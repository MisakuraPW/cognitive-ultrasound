import numpy as np
import torch
from cognitive_ultrasound.fusion_projection import D, moments, fit, pattern
from cognitive_ultrasound.hset import select


def test_line_and_pair_projections():
    rng=np.random.default_rng(8)
    s=rng.uniform(.01,1,(7,112))
    s[0,6]=0
    b=3*np.log(np.maximum(s,1e-9))+np.arange(7)[:,None]
    u=np.sin(D*2.)
    w=u+rng.normal(size=(7,112,1))
    w[:,np.eye(112,dtype=bool)]=100
    parts=[moments(b[a],w[a],s[a]) for a in (slice(2),slice(2,None))]
    ar,t=fit(parts)
    np.testing.assert_allclose([t["a"],t["base_r2"],t["U_explained"]],[3,1,1])
    assert t["n"]==7 and t["g_explained"]<=1
    np.testing.assert_allclose(ar["U"].sum(1),0,atol=1e-12)
    for j in range(1,112):
        np.testing.assert_allclose(ar["g"][j],ar["U"][D==j].mean())
    score=torch.tensor(b)
    assert torch.equal(select(score,torch.tensor(w))[1],
                       select(score,torch.tensor(ar["U"]).expand(7,-1,-1))[1])


def test_warm_only_pattern():
    a=np.zeros((13,112),bool)
    a[0,::8]=True
    a[1:,0:84:6]=True
    r=pattern(a)
    assert r["spacing6"]==1 and r["lag2"]==14 and r["spacing"]==6
