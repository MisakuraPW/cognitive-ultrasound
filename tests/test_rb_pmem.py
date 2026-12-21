import torch
import pytest
from cognitive_ultrasound.rb_pmem import *
from cognitive_ultrasound.rb_matched import StudentFlow,ColdFlow,Strategy


def setup():
    d=configure(True,2)
    torch.manual_seed(811)
    models=ColdFlow(),StudentFlow("a-large",stable=True),Strategy("original")
    reader=Legacy(Reader("bfmem"),Feedback("plain"))
    for m in (*models,reader):m.eval().requires_grad_(False)
    return models,reader,d


def test_sets_and_capacity():
    a=MemoryPolicy("pmem")
    u=MemoryPolicy("umem")
    assert sum(t.numel() for t in a.parameters())==sum(t.numel() for t in u.parameters())
    b,w=torch.randn(256,112),torch.randn(256,112,112)
    m,p,c,variants=propose(b,w,torch.Generator().manual_seed(17))
    assert (m.sum(1)==14).all() and (variants.sum(-1)==14).all()
    assert (variants.all(1).sum(1)==13).all() and (variants|p[:,None]).equal(variants)
    assert variants.gather(2,c[:,:,None]).all()
    assert set(p.sum(1).tolist())==set(range(14))


@pytest.mark.parametrize("kind",["pmem","umem"])
def test_live(kind):
    models,reader,d=setup()
    a=MemoryPolicy(kind).eval()
    api=MemoryStream(models,reader,a,d,False)
    x=torch.rand(8,112,112)*2-1
    mask,y,u,*_=samples(api,x,"cam",True)
    assert api.private.abs().max()>0
    assert (mask.sum(1)==14).all()
    api.reset("cam")
    assert not api.private.any()
    m,v,*_=samples(api,x,"cam",False)
    np.testing.assert_array_equal(mask,m)
    assert torch.equal(y,v)
    altered=x.clone()
    altered[~torch.tensor(mask)[:,None].expand_as(x)]=42.
    m,v,r,*_=samples(api,altered,"cam",True)
    np.testing.assert_array_equal(mask,m)
    assert torch.equal(y,v) and torch.equal(u,r)
    altered[4:]=0.
    m,v,r,*_=samples(api,altered,"cam",True)
    np.testing.assert_array_equal(mask[:5],m[:5])
    assert torch.equal(y[:4],v[:4]) and torch.equal(u[:3],r[:3])
    assert torch.equal(u[[0,-1]],y[[0,-1]])
    # Last measured y and previous posterior are the only data sources.
    z=torch.randn(2,4,56,112)
    obs=torch.randn(2,112,112)
    k=torch.rand(2,112)>.8
    h=a.initial(2,d)
    def call(z,h):return a(a.input(models[1],z),obs,k,h)
    s,b,w=call(z,h)
    s1,b1,w1=call(z[:,[1,3,2,0]],h)
    torch.testing.assert_close((s,b,w),(s1,b1,w1),atol=1.e-6,rtol=1.e-5)
    assert not torch.equal(b,call(z,s)[1])
    assert not torch.equal(b,call(z*0,h)[1])
    if kind=="pmem":
        assert a.input(None,z) is z
        v=z.clone()
        v[:,:,:,1::2]=v[:,[1,3,2,0],:,1::2]
        assert not torch.equal(w,call(v,h)[2])
    else:
        assert a.input(models[1],z).std(1).max()==0


@pytest.mark.parametrize("kind",["pmem","umem"])
def test_training(kind):
    models,reader,d=setup()
    a=MemoryPolicy(kind)
    opt=torch.optim.AdamW(a.parameters())
    prev=a.offset.detach().clone()
    result=rollout(a,opt,models,reader,torch.rand(2,10,112,112)*2-1,torch.tensor([10,7]),15)
    assert result.shape==(2,) and torch.isfinite(result).all()
    assert not torch.equal(prev,a.offset)
    assert all(v.grad is None for m in (*models,reader) for v in m.parameters())
    assert a.gate.weight.grad.norm()>0
    z=torch.randn(2,4,56,112)
    x=torch.rand(2,112,112)
    m=torch.zeros(2,112,dtype=torch.bool)
    m[:,::8]=True
    h=a(a.input(models[1],z),x,m,a.initial(2,d))[0]
    h.retain_grad()
    a(a.input(models[1],z),x,m,h)[1].square().mean().backward()
    assert h.grad.abs().sum()>0
