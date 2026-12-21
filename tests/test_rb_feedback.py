import numpy as np
import torch
from cognitive_ultrasound.rb_feedback import Feedback,MODES,neighborhood
from cognitive_ultrasound.rb_feedback_run import prefix,correct,mini,distance,Reader


def test_feedback():
    torch.set_num_threads(2)
    torch.manual_seed(811)
    d=torch.device("cpu")
    x=torch.rand(14,112,112)
    m=torch.stack([torch.arange(112)%8==t%8 for t in range(len(x))])
    z=torch.rand(len(x),4,56,112)
    a=dict(label=x.numpy(),y=(x*m[:,None]).numpy(),mask=m.numpy(),z=z.numpy())
    reader=Reader("bfmem").eval()
    cache=prefix(reader,a,d)
    tie=cache["h"].clone()
    v,targets=mini([cache,cache],[(0,1),(1,6)],d)
    assert targets.shape==(14,112,112)
    assert len({sum(p.numel() for p in Feedback(k).parameters()) for k in MODES})==1
    for mode in MODES:
        net=Feedback(mode)
        torch.nn.init.normal_(net.kernel.weight,std=.02)
        pred=net(*v)
        (pred-targets).square().mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters())
        p,_=correct(net,cache,d,False)
        q,dt=correct(net,cache,d,True)
        assert len(dt)==12
        torch.testing.assert_close(p,q,atol=2e-6,rtol=1e-5)
        torch.testing.assert_close(p*m[:,None],x*m[:,None])
        torch.testing.assert_close(p[[0,-1]],cache["pred"][[0,-1]])
        b={k:t.clone() for k,t in cache.items()}
        for k in ("pred","y","h","z","label"):b[k][7:]+=1
        torch.testing.assert_close(p[:6],correct(net,b,d,False)[0][:6])
        torch.testing.assert_close(p,correct(net,dict(cache,z=z[:,[3,2,1,0]]),d,False)[0])
        if mode=="w":torch.testing.assert_close(p,correct(net,dict(cache,z=z*99),d,False)[0])
        distance(a["label"],a["mask"],cache["pred"].numpy(),p.numpy())
        torch.testing.assert_close(tie,cache["h"])
    u=torch.zeros(1,2,56,112)
    u[:,:,:,0]=1
    assert not neighborhood(u)[...,5:].any()
