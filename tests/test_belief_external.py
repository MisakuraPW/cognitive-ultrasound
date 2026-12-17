import numpy as np
from cognitive_ultrasound.belief_external import analyze,prefix,rank_ci,COEF,WIDTH
from cognitive_ultrasound.belief_equation import matrices
from test_belief_equation import W


def test_prefix():
    rng=np.random.default_rng(77)
    x=rng.normal(size=(50,112,112)).astype('f')
    mask=np.stack([rng.permutation(np.arange(112)<14) for _ in x])
    y=np.where(mask[:,None],x,0)
    p=matrices(W)[0]['joint']
    z,pred,co=prefix(y[:32],mask[:32],p)
    hidden=np.where(mask[:,None],x,12.)
    assert z==prefix(hidden[:32],mask[:32],p)[0]
    np.testing.assert_allclose(co,COEF@[1,z])
    assert pred==WIDTH[0]+WIDTH[1]*z
    r=analyze(mask,y,x,x,W)
    assert r['eligible'] and r['hindsight']<=r['shared']
    assert r['width_pred']==pred and r['z']==z
    y[32]+=1
    x[32]+=1
    y[32]=np.where(mask[32,None],x[32],0)
    assert analyze(mask,y,x,x,W)['width_pred']==pred
    for n in (28,36):
        r=analyze(mask[:n],y[:n],x[:n],x[:n],W)
        assert r['eligible']==0 and 'width' not in r


def test_rerank():
    x=np.arange(100)
    assert rank_ci(x,-x)['rho']<-.9999


def test_calibration():
    from cognitive_ultrasound.belief_external import calibration
    x=np.ones((38,112,112))
    mask=np.tile(np.arange(112)<14,(38,1))
    x[:33]+=10
    x[:,:,0]+=100
    u=calibration(np.stack([x*0+2,x*0-2],1),x,mask)
    assert u['sum_squared_error']==u['free_pixels']==5*98*112
    assert u['sum_squared_spread']==4*u['free_pixels']
