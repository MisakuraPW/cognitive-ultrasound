import numpy as np
import torch
from cognitive_ultrasound.decision_chart import Channels,stats,evaluate
from cognitive_ultrasound.decision_probe import ARMS,IMPULSE,score
from cognitive_ultrasound.local_correct import Strategy,generator,unroll
from cognitive_ultrasound.student_flow import StudentFlow


def test_capacity_timing_and_joint():
    torch.set_num_threads(2)
    z=torch.randn(2,4,56,112)
    c=Channels("cpu")
    for mode in ARMS[1:]:
        view,state=c(z,z,None,None,mode)
        x=c.view(z,mode)
        torch.testing.assert_close(x,c.view(x,mode),atol=3e-6,rtol=1e-5)
        torch.testing.assert_close(x[:,[2,3,1,0]],c.view(z[:,[2,3,1,0]],mode))
        torch.testing.assert_close(view if mode.startswith("write") else state,z)
        if "m28" in mode:
            torch.testing.assert_close(stats(z)[2],stats(x)[2])
        else:
            torch.testing.assert_close(x.mean(1),z.mean(1))
    for a,b in zip(stats(z),stats(z.flip(1))):
        torch.testing.assert_close(a,b)


@torch.no_grad()
def test_real_controller_and_backend(monkeypatch):
    torch.set_num_threads(2)
    torch.manual_seed(41)
    net=StudentFlow("a-large",stable=True).eval()
    head=Strategy("score").eval()
    x=torch.rand(8,112,112)
    m=torch.arange(112)[None]%8==0
    init=[torch.rand(1,2,112,112),m,x[:1]*m[:,None]]
    items=[x[None],*init,torch.tensor([len(x)])]
    def roll(arm):
        return unroll(net,head,Channels("cpu"),items,arm,generator("cpu","case","online"))
    base,mask,_=roll("base")
    p=torch.eye(112,dtype=torch.float64)*.9
    fm=evaluate(net,head,x,init,"case",p,ARMS,[3],mask[0])
    assert fm["impulse"].shape[1]==len(IMPULSE)
    assert all(np.isfinite(v).all() for v in fm.values())
    class Engine:
        def run(self,a,m,y):
            return dict(images=y,keys=np.arange(len(m)-1))
    import cognitive_ultrasound.decision_probe as dp
    monkeypatch.setattr(dp,"TIMES",[3])
    monkeypatch.setattr(dp,"one_branch",lambda engine,b,x,t,m:x[t]*m[None,:,None])
    q=score(Engine(),x.numpy()[...,None],{},fm,dict(keys=np.arange(len(x)-1),masks=mask[0].numpy()),
            0,dict(warm=7,psnr=10))
    assert len(q["branches"])==len(ARMS)
    early={k:roll(k)[1][:,:4] for k in ARMS}
    x[3:]+=100
    for k in ARMS:
        assert torch.equal(early[k],roll(k)[1][:,:4])
