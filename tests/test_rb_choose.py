import torch
import numpy as np
from cognitive_ultrasound.rb_choose import run,coverage,BASE,periodic,replay
from cognitive_ultrasound.rb_live import Reader,StudentFlow,Strategy


def trial():
    torch.set_num_threads(2)
    torch.manual_seed(993)
    dev=torch.device("cpu")
    nets=(StudentFlow("a-large",stable=True),Strategy("score"),Reader("bfmem"))
    m=periodic("fixed",1,dev).numpy()
    x=np.random.default_rng(3).normal(size=(6,112,112)).astype("f")
    z=np.random.default_rng(4).normal(size=(6,4,56,112)).astype("f")
    mask=np.repeat(m,6,0)
    return nets,dict(mask=mask,y=x*mask[:,None],label=x,z=z),dev


def test_phases():
    nets,a,d=trial()
    for rule in BASE:
        p,m,_=run(nets,a,"anon",rule,d)
        assert (m.sum(1)==14).all()
        x=a["label"].copy()
        x[3:]+=1
        q,n,_=run(nets,dict(a,label=x),"anon",rule,d)
        np.testing.assert_array_equal(n[:4],m[:4])
        np.testing.assert_array_equal(p[:3],q[:3])
        np.testing.assert_array_equal((p-a["label"])*m[:,None],0)
        if rule=="jump":assert coverage(m)["blind3"]<.02
        if rule=="fixed":assert coverage(m)["gap"]==7
        assert np.isfinite(p).all()
    assert replay(nets[2],a,d).shape==a["label"].shape

def test_fanout():
    from cognitive_ultrasound.rb_actions import labels
    nets,a,d=trial()
    b=labels(nets,a,"anon",d,3)
    assert b["features"].shape==(5,12,112)
    assert (b["gain"][:,0]==0).all()
    x=a["label"].copy()
    x[1:]+=.3
    c=labels(nets,dict(a,label=x),"anon",d,3)
    for k in ("masks","features"):np.testing.assert_array_equal(b[k][0],c[k][0])
    assert np.max(abs(b["gain"][0]-c["gain"][0]))>0

def test_rank():
    from cognitive_ultrasound.rb_rank import Rank
    nets,a,d=trial()
    for arm in ("geom","belief"):
        q=Rank(arm)
        y,m,r=run(nets,a,"anon",arm,d,q)
        assert np.isfinite(y).all() and (m.sum(1)==14).all()
        assert abs(sum(v for k,v in r.items() if k.startswith("fraction"))-1)<1e-6
        f=torch.randn(3,12,112)
        masks=torch.rand(3,6,112)>.8
        pred=q(f,masks)
        assert (pred[:,0]==0).all()
        pred.square().mean().backward()
        if arm=="geom":
            f[:,5:]+=45
            torch.testing.assert_close(q(f,masks),pred)
