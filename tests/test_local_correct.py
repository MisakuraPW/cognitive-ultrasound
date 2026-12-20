import torch
from cognitive_ultrasound.local_correct import Correct,unroll,Strategy,generator,development,calibrate
from cognitive_ultrasound.student_flow import StudentFlow


def test_physical_equivariance_and_visibility():
    torch.set_num_threads(2)
    torch.manual_seed(35)
    net=Correct()
    old=torch.randn(2,4,56,112)
    z=torch.randn_like(old)
    m=torch.arange(112)[None].repeat(2,1)%8==0
    y=torch.randn(2,112,112)
    assert torch.equal(net(old,z,y,m,"joint")[0],z)
    torch.nn.init.normal_(net.local[-1].weight)
    q,r=net(old,z,y,m,"readout")
    assert torch.equal(z,r)
    order=[3,1,0,2]
    v,s=net(old[:,order],z[:,order],y.masked_fill(~m[:,None],float("nan")),m,"joint")
    torch.testing.assert_close(q[:,order],v)
    assert torch.equal(v,s)
    u,_=net(old,z,y,m,"mean")
    torch.testing.assert_close(u.mean(1),q.mean(1))
    torch.testing.assert_close(u.std(1),z.std(1))
    a=q.std(1)/z.std(1)
    assert a.min()>.54 and a.max()<1.83
    assert (q.mean(1)-z.mean(1)).abs().max()<.201


def test_causal_online_and_frozen_gradients():
    torch.manual_seed(41)
    torch.set_num_threads(2)
    net=StudentFlow("a-large",stable=True).eval().requires_grad_(False)
    head=Strategy("score").eval().requires_grad_(False)
    mod=Correct()
    x=torch.rand(2,5,112,112)
    m=torch.arange(112)[None].repeat(2,1)%8==0
    items=[x,torch.rand(2,2,112,112),m,x[:,0]*m[:,None],torch.tensor([4,5])]
    def run(mode,**kw):
        return unroll(net,head,mod,items,mode,generator("cpu","online"),**kw)
    loss=run("joint",train=True)
    loss.backward()
    assert all(a.grad is None for a in [*net.parameters(),*head.parameters()])
    assert all(torch.isfinite(a.grad).all() for a in mod.parameters())
    torch.optim.AdamW(mod.parameters(),lr=.002).step()
    with torch.no_grad():
        z,mask,r=run("readout")
        assert (mask.sum(-1)==14).all()
        before=run("base",forced=mask)[0]
        torch.testing.assert_close(before,r,atol=0,rtol=0)
        scale=calibrate(net,head,mod,items,["joint"])["joint"]
        assert len(development(net,head,mod,items,scale))==3
        x[:,2:]+=100
        assert torch.equal(run("readout")[1][:,:3],mask[:,:3])
