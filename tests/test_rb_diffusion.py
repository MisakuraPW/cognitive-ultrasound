import numpy as np
from cognitive_ultrasound.rb_diffusion import inject,project_step

def test_dps_anchor_preserves_detail_and_slots():
    rng=np.random.default_rng(11)
    x=rng.normal(size=(1,112,112,3))
    g=rng.normal(size=(56,112))
    for shift in (True,False):
        y=inject(x,g,.25,shift,np)
        np.testing.assert_array_equal(y[...,:2],x[...,:2])
        d=y[...,2]-x[...,2]
        np.testing.assert_allclose(d[:,::2],d[:,1::2],atol=1e-12)
        low=.5*(x[:,::2,:,2]+x[:,1::2,:,2])
        np.testing.assert_allclose(d[:,::2],.25*(g[None] if shift else g-low),atol=1e-12)

def test_consistent_noise_and_endpoint():
    x=np.arange(12.).reshape(2,2,3)
    m=(x%2==0)
    y=x*0
    pred=x+1
    clean=np.where(m,y,pred)
    u=project_step(x,pred,y,m,.8,.6,.9,.4,False,np)
    np.testing.assert_allclose(u,.9*clean+.4*(x-.8*clean)/.6)
    np.testing.assert_array_equal(project_step(x,pred,y,m,1.,0.,1.,0.,True,np),clean)
