import numpy as np
import torch
import pytest
from cognitive_ultrasound.rb_live import stream,StudentFlow,Strategy,Reader
from cognitive_ultrasound.rb_hotcheck import Hot,execute,check


def test_causal_hot():
    torch.manual_seed(54)
    torch.set_num_threads(2)
    nets=(StudentFlow("a-large",stable=True),Strategy("score"),Reader("bfmem"))
    for q in nets:q.eval()
    x=torch.rand(7,112,112)
    m=(torch.arange(112)%8==5)[None]
    init=[torch.rand(1,2,112,112),m,x[0:1]*m[:,None]]
    y,mask,z,*_=stream(*nets,x,init,"anonymous")
    api=Hot(nets,x.device,False)
    with pytest.raises(RuntimeError):api.plan()
    a,_,_=execute(api,"anonymous",x,init)
    b,_,_=execute(api,"anonymous",x,init)
    for p,q in zip(a[:3],(y,mask,z)):np.testing.assert_array_equal(p.numpy(),q)
    assert check(x,dict(z=z,mask=mask),a,b)["exact"]
    with torch.no_grad():
        api.start("anonymous",init)
        current=api.plan()
        assert torch.equal(current,api._plan())
        with pytest.raises(RuntimeError):api.plan()
        old=api.consume(x[1:2])
        api.plan()
        api.consume(x[2:3])
        np.testing.assert_array_equal(old[0].numpy(),y[1])
    x[3:]+=1
    alt=execute(api,"anonymous",x,init)[0]
    assert torch.equal(alt[1][:4],a[1][:4])
    assert torch.equal(alt[0][:3],a[0][:3])
