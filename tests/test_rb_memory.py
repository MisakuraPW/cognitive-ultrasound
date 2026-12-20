import numpy as np
import pytest
import torch

from cognitive_ultrasound import rb_memory as rm
from cognitive_ultrasound.rb_metrics import metrics
from cognitive_ultrasound.rb_model import sequence


def fake(n):
    torch.set_num_threads(2)
    rng=np.random.default_rng(7)
    x=rng.normal(size=(n,112,112)).astype("f")
    m=np.arange(112)[None]%8==np.arange(n)[:,None]%8
    return dict(label=x,mask=m,y=x*m[:,None],z=rng.normal(size=(n,4,56,112)).astype("f"))


def test_match_sampler():
    lengths=[60,64,40,63]*256
    expected=[]
    for e in (24,1024):
        r=np.random.default_rng([811,e])
        expected.extend((int(i),int(r.integers(1,lengths[i]-7))) for i in r.permutation(1024))
    assert expected==rm.schedule(lengths,24,811)
    assert expected!=rm.schedule(lengths,24,2718)


def test_inputs_and_recurrence():
    a=rm.data_for(fake(5))
    for arm,count in zip(rm.ARMS,[0,1,3,4]):
        net=rm.Reader(arm)
        assert sum(p.numel() for p in net.parameters())==118266
        c=net.condition(a)
        for k,name in enumerate(["mu","dm","innov","z"]):
            v=a[name] if k!=3 else a[name].std(1,unbiased=False)
            torch.testing.assert_close(c[:,13+k],v if k<count else torch.zeros_like(v))
        b={k:v[None] for k,v in a.items() if k!="label"}
        with torch.no_grad():
            whole,_=sequence(net,b)
            first,state=sequence(net,{k:v[:,:3] for k,v in b.items()})
            last,_=sequence(net,{k:v[:,3:] for k,v in b.items()},state)
            torch.testing.assert_close(whole,torch.cat([first,last],1))


@pytest.mark.parametrize("n",[33,64,65,89])
def test_full_slices(n):
    a=fake(n)
    x,m,y,z=(a[k] for k in ("label","mask","y","z"))
    rows={r["segment"]:r for r in rm.sections(x,y,m,z,np.arange(n)*.001)}
    assert rows["full"]["warm"]==n-1
    assert rows["head"]["psnr"]==metrics(x[:64],y[:64],m[:64],z[:64])["psnr"]
    assert rows["last16"]["psnr"]==rows["full"]["late_psnr"]
    if n>64:
        assert rows["post64"]["warm"]==n-64 and rows["post64"]["first"]==64
        assert rows["post64"]["readout_s"]==pytest.approx(sum(range(64,n))*.001)
    else:assert "post64" not in rows


def test_resume(tmp_path):
    a=fake(10)
    net=rm.Reader("bmum")
    opt=rm.optimizer(net)
    plan=[(0,1)]*4
    def step(model,adam):
        rm.train_plan(model,adam,[a],"cpu",plan,None,1)
    step(net,opt)
    rm.verify_updates(net,opt.state_dict(),1)
    with pytest.raises(ValueError):rm.verify_updates(net,opt.state_dict(),2)
    path=tmp_path/"state.pt"
    rm.snapshot(path,net,opt,dict(signature="test"))
    alt=rm.Reader("bmum")
    new=rm.optimizer(alt)
    rm.restore(path,alt,new,"test")
    step(alt,new)
    step(net,opt)
    for p,q in zip(net.parameters(),alt.parameters()):
        assert torch.equal(p,q)
