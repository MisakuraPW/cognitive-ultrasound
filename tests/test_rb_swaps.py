import numpy as np
import torch
from cognitive_ultrasound.rb_innovation import ARMS,Increment,Context,features,correlation,local
from cognitive_ultrasound.rb_swaps import generate,configure,Legacy,Reader
from cognitive_ultrasound.rb_matched import ColdFlow,StudentFlow,Strategy


def test_paired_reveal():
    configure(True,2)
    models=ColdFlow().eval(),StudentFlow("a-large",stable=True).eval(),Strategy("score").eval()
    reader=Legacy(Reader("bfmem")).eval()
    x=torch.rand(4,112,112)*2-1
    a=generate(x,"test",1,models,reader)
    x[-1]*=-1
    b=generate(x,"test",1,models,reader)
    for k in a:
        if k!="gain":np.testing.assert_array_equal(a[k],b[k])
    np.testing.assert_array_equal(a["gain"][:-1],b["gain"][:-1])
    assert not np.array_equal(a["gain"][-1],b["gain"][-1])
    assert a["x"].shape==(3,62,112) and a["r"].shape==(3,8,14,7)
    assert (a["order"][range(3),a["pos"]]==a["cols"][:,0]).all()
    for o,cols in zip(a["order"],a["cols"]):
        assert len(set(o))==14 and len(set(cols))==7 and not set(cols[1:])&set(o)


def test_invariant_and_initial():
    configure(True,2)
    z=torch.randn(2,4,56,112)
    torch.testing.assert_close(correlation(z),correlation(z[:,[1,3,2,0]]))
    assert not correlation(z[:,:1].expand_as(z)).any()
    x=torch.randn(2,62,112)
    counts=[]
    for arm in ARMS:
        net=Increment(arm)
        counts.append(sum(v.numel() for v in net.parameters()))
        b,w=net(x,correlation(z))
        assert not b.any() and not w.any()
    assert len(set(counts))==1
