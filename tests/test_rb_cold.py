import torch
import numpy as np
from cognitive_ultrasound.rb_cold import Analytic,estimate,sparse_pair,interpolate
from cognitive_ultrasound.rb_start import serial,measures
from cognitive_ultrasound.rb_live import Reader,StudentFlow,Strategy


def fixture():
    torch.set_num_threads(2)
    d=torch.device("cpu")
    torch.manual_seed(2)
    x=torch.rand(9,112,112)*2-1
    mask=(torch.arange(112)%8==4)[None]
    return d,x,mask


def test_cold():
    d,x,m=fixture()
    x[0,:,4]=0
    low=sparse_pair(x[:1],m)
    torch.testing.assert_close(interpolate(low,m)[0],torch.tensor(np.stack(
        [np.interp(np.arange(112),np.flatnonzero(m),q[m[0]]) for q in low[0]]),dtype=x.dtype))
    init=Analytic(estimate(sparse_pair(x,torch.ones_like(x[:,0],dtype=torch.bool)).numpy()),d)
    for arm in ("interp","gauss"):
        rng=lambda:torch.Generator().manual_seed(46)
        z=init(x[:1],m,rng(),arm)
        torch.testing.assert_close(init(x[:1]*m[:,None],m,rng(),arm),z)
        assert z.shape==(1,4,56,112) and z.std(1).mean()>0
        torch.testing.assert_close(z*m[:,None,None],low[:,None].expand_as(z))
    nets=(StudentFlow("a-large",stable=True),Strategy("score"),Reader("bfmem"))
    a,b,t=serial(nets,init,"gauss","same","anonymous",x,m,d)
    assert measures(x.numpy(),a,b)["lines"]==14
    assert t["cold_total_ms"]>t["cold_init_ms"]>0
    x[2:]+=1
    p,q,_=serial(nets,init,"gauss","same","anonymous",x,m,d)
    np.testing.assert_array_equal(p[:2],a[:2])
    np.testing.assert_array_equal(q[:3],b[:3])

def test_flow():
    from cognitive_ultrasound.rb_coldflow import ColdFlow
    d,x,m=fixture()
    model=ColdFlow()
    g=lambda:torch.Generator().manual_seed(811)
    loss=model.loss(x,g())
    loss.backward()
    assert torch.isfinite(loss)
    z=model.draw(x[:1],m,g(),"flow")
    torch.testing.assert_close(z,model.draw(x[:1]*m[:,None],m,g(),"flow"))
    torch.testing.assert_close(z*m[:,None,None],sparse_pair(x[:1],m)[:,None].expand_as(z))
    assert z.std(1).mean()>0 and torch.isfinite(z).all()
