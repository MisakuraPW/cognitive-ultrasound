import torch
import numpy as np
import pytest
from cognitive_ultrasound.hset import ARMS, Strategy, marginal
from cognitive_ultrasound.hset_train import train_loss, validate, rollout, assessment, TRAIN
from cognitive_ultrasound.student_flow import StudentFlow
from cognitive_ultrasound.calibrate_fm import joint

torch.set_num_threads(2)


def setup():
    torch.manual_seed(44)
    z = torch.randn(2,4,56,112)
    x = torch.randn(2,10,112,112)
    mask = torch.zeros(2,112,dtype=torch.bool)
    mask[0,::8]=True
    mask[1,2::8]=True
    y=x[:,0]*mask[:,None]
    model=StudentFlow('a-small',stable=True).eval().requires_grad_(False)
    idx=torch.arange(112,dtype=torch.float64)
    p=.91*torch.exp(-.5*(idx[None]-idx[:,None]).square()/2)
    return z, [x,torch.randn(2,2,112,112),mask,y,torch.tensor([10,10])],model,p


def test_all_candidate_gains():
    z,inputs,model,p=setup()
    e=z[:,0].double()
    ids=torch.stack([torch.arange(13),torch.arange(13)+2])
    valid=torch.arange(13)[None]<torch.tensor([[0],[7]])
    score=marginal(e,p,ids,valid)
    for i in range(2):
        k=ids[i][valid[i]]
        def s(h):
            if not len(h):
                return 0.
            g=torch.linalg.solve(p[h][:,h]+.09*torch.eye(len(h)),p[h])
            return 1-(e[i]-e[i][:,h]@g).square().sum()/e[i].square().sum()
        for j in [0,1,9,14,111]:
            torch.testing.assert_close(score[i,j],s(torch.cat([k,torch.tensor([j])]))-s(k),atol=1e-8,rtol=1e-6)


@pytest.mark.parametrize("arm",ARMS)
def test_rollout_and_gradients(arm):
    z,inputs,model,p=setup()
    h=Strategy(arm)
    x,pair,m,y,n=inputs
    a,plan=h.plan(model,z)
    assert (a.sum(1)==14).all()
    a2,plan2=h.plan(model,z[:,[1,3,0,2]])
    if plan:
        torch.testing.assert_close(plan[0],plan2[0],atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(plan[1],plan2[1],atol=1e-6,rtol=1e-5)
    eps=torch.randn_like(model.initialize(pair,m,y,torch.randn(2,2,56,112)))
    v=h.assimilate(model,z,y,m,eps,p)
    u=h.assimilate(model,z,y+50*(~m[:,None]),m,eps,p)
    assert torch.equal(u,v)
    if h.gates:
        assert torch.equal(v,Strategy('original').assimilate(model,z,y,m,eps,p))
    loss=train_loss(model,h,inputs,p,0,0)
    loss.backward()
    for net in (h.gates,h.selector):
        if net is not None:
            assert sum(float(q.grad.abs().sum()) for q in net.parameters() if q.grad is not None)>0
    assert np.isfinite(validate(model,h,inputs,p)).all()
    init=[v[:1] for v in inputs[1:4]]
    r=rollout(model,h,x[0],init,'a',p)
    altered=x[0].clone()
    altered[1:]+=500*(~r[1][1:,None])
    r2=rollout(model,h,altered,init,'a',p)
    assert torch.equal(r[0],r2[0]) and torch.equal(r[1],r2[1])
    assert assessment(x[0],r,r2)['same']==14


def test_equal_capacity_and_nontrivial_interaction():
    z,items,f,p=setup()
    h=[Strategy(arm) for arm in ARMS[1:4]]
    assert len(set(sum(a.numel() for a in m.parameters()) for m in h))==1
    # Independent per-column shuffles preserve marginals but alter spatial features.
    other=z.clone()
    other[:,:,:,::2]=z.flip(1)[:,:,:,::2]
    for net in h[1:]:
        a,b=net.selector(z,None)
        assert b.std()>0 and not torch.allclose(a,net.selector(other,None)[0])
