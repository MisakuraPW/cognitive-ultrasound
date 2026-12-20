import numpy as np
import torch
from cognitive_ultrasound.rb_long import Reader,joined,data_for,ARMS
from test_rb_readout import example


def test_separate_routes():
    a=data_for(example())
    net=Reader("b2")
    params=sum(p.numel() for p in net.parameters())
    for arm in ARMS[:5]:
        net=Reader(arm)
        assert params==sum(p.numel() for p in net.parameters())
        v=net.condition(a)
        for name,active in [("dm",("b2d","b2u")),("innov",("b2i","b2u"))]:
            b=net.condition(dict(a,**{name:a[name]+1}))
            assert torch.equal(v,b)==(arm not in active)
    y=a["obs"]
    recovered=(.5*(y[:,::2]+y[:,1::2])-a["mu"]+a["dm"])*a["mask"][:,None]
    torch.testing.assert_close(recovered[1:],a["innov"][1:])


def test_join():
    a={k:np.tile(v,(4,)+(1,)*(v.ndim-1)) for k,v in example().items()}
    b=joined({k:v[:24] for k,v in a.items()},{k:v[24:] for k,v in a.items() if k!="y"})
    for k in a:np.testing.assert_array_equal(a[k],b[k])
    torch.testing.assert_close(data_for(a)["dm"][24],data_for(b)["dm"][24])
