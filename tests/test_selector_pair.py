from types import SimpleNamespace
import numpy as np
import torch
from cognitive_ultrasound.selector_pair import one_branch,adapt_scores,fit_scale
from cognitive_ultrasound.student_flow import StudentFlow
from cognitive_ultrasound.belief_adapt import Adapted
from cognitive_ultrasound.hset_train import Strategy,train_loss

def test_frozen_real_backbones_and_scale():
    torch.set_num_threads(2)
    torch.manual_seed(32)
    f=StudentFlow("a-large",stable=True)
    x=torch.rand(2,10,112,112)
    m=torch.rand(2,10,112).argsort(-1)<14
    y=x*m[:,:,None]
    pair=torch.rand(2,2,112,112)
    p=torch.eye(112,dtype=torch.float64)*.7
    for net in (f,Adapted("f2",f.state_dict())):
        net.eval().requires_grad_(False)
        scale=fit_scale(net,(x,pair,m,y),torch.device("cpu"),p,torch)
        head=Strategy("score")
        head.selector.register_forward_pre_hook(lambda _,args:(args[0],adapt_scores(args[1],scale,(-5.,1.))))
        loss=train_loss(net,head,(x,pair,m[:,0],y[:,0],None),p,0,0)
        loss.backward()
        assert torch.isfinite(loss) and all(a.grad is None for a in net.parameters())
        assert head.selector.offset.grad.abs().sum()>0

def test_shared_prefix_no_branch_leak():
    rng=np.random.default_rng(1)
    x=rng.normal(size=(7,112,112,1)).astype("f")
    m=rng.random((7,112)).argsort(1)<14
    ref=dict(masks=m,keys=np.arange(6),particle_keys=np.arange(6)+20,
             windows=rng.normal(size=(7,112,112,3)))
    def kernel(w,b,h,key,y,chosen):
        assert key==2 and np.array_equal(h[0,:,:2],m[1:3].T)
        assert np.all(y[:,~chosen.astype(bool)]==0)
        return w,b,h,3,22
    e=SimpleNamespace(kernel=kernel)
    a=one_branch(e,ref,x,3,m[3])
    x[3,:,~m[3]]=99
    x[4:]=99
    np.testing.assert_array_equal(a,one_branch(e,ref,x,3,m[3]))
