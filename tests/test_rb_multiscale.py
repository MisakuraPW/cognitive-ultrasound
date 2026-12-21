import numpy as np
import torch
from cognitive_ultrasound.rb_multiscale import Multi,association,seed_history


def test_causal_series():
    torch.manual_seed(21)
    torch.set_num_threads(2)
    x=torch.randn(8,112,112)
    masks=torch.stack([torch.arange(112)%8==j for j in range(8)])
    y=x*masks[:,None]
    y[0,0,0]=0
    z=torch.randn(8,4,56,112)
    net=Multi("corr")
    def walk(y,z,left=0,right=8,exp=None,state=None):
        out=[]
        for t in range(left,right):
            r,exp,state=net(y[t:t+1],masks[t:t+1],z[t:t+1],exp,state)
            out.append(r)
        return torch.cat(out),exp,state
    r,_,_=walk(y,z)
    r.square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    torch.testing.assert_close(r*masks[:,None],y)
    with torch.no_grad():
        a,e,h=walk(y,z,right=4)
        for i,k in zip(seed_history(y,masks,z,4),e):torch.testing.assert_close(i,k[0])
        b,_,_=walk(y,z,4,8,e,h)
        torch.testing.assert_close(torch.cat([a,b]),r)
        torch.testing.assert_close(walk(y,z[:,[1,3,0,2]])[0],r,atol=2e-6,rtol=1e-5)
        y2=y.clone()
        y2[4:]+=5
        torch.testing.assert_close(walk(y2,z)[0][:4],r[:4])
        torch.testing.assert_close(walk(x.masked_fill(masks[:,None],0)+y,y.new_zeros(z.shape))[0],walk(y,torch.zeros_like(z))[0])
        net.arm="w"
        torch.testing.assert_close(walk(y,z)[0],walk(y,z*100)[0])
        assert association(z[:,0:1].expand_as(z),y[:,::2],masks).abs().max()==0
        q=association(z,y[:,::2],masks)
        assert torch.isfinite(q).all() and (q*masks[:,None]).abs().sum()==0
        assert len({sum(p.numel() for p in Multi(arm).parameters()) for arm in ("w","fm","hist","corr")})==1

def test_batch():
    from cognitive_ultrasound.rb_multi_run import clip,sample,infer,regions,schedule
    torch.set_num_threads(2)
    m=torch.stack([torch.arange(112)%8==j%8 for j in range(17)])
    x=torch.rand(17,112,112)
    a=dict(mask=m,label=x,y=m[:,None]*x,z=torch.rand(17,4,56,112))
    net=Multi("corr")
    loss=clip(net,sample([a,a],[(0,1),(1,6)],"cpu"))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(0<s<=6 for k,s in schedule([14,14],1,811))
    im,dt=infer(net,a,torch.device("cpu"))
    assert len(dt)==17
    assert regions(x.numpy(),im,m.numpy())["d23_n"]>0
