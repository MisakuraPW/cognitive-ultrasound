import numpy as np
from cognitive_ultrasound.fusion_eval import proxy,population,plan,quality


def test_held_and_proxy():
    _,full,_=plan()
    dev,held=population(full)
    assert len(held)==160 and len(dev)==64 and not set(held)&set(full[:204]+full[-64:])
    x=np.random.default_rng(2).normal(size=(9,112,112,1)).astype("f")
    m=np.zeros((9,112),bool)
    m[:,::8]=True
    y=x.copy()
    y[0,:,1::8]+=9
    p=np.eye(112)*.9
    np.testing.assert_array_equal(proxy(x,m,p),proxy(y,m,p))
    r=quality(x,dict(images=x,masks=m))
    assert r.shape==(8,4) and (r[:,1]==1).all()
