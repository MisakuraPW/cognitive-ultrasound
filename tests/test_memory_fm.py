import numpy as np
import torch
from cognitive_ultrasound.memory_fm import basis, encode, decode, run_model, simulate
from cognitive_ultrasound.memory_report import BACK, ARMS, aggregate, backend_metrics
from cognitive_ultrasound.student_flow import StudentFlow
from cognitive_ultrasound.belief_adapt import Adapted


def test_modes():
    z=torch.randn(2,4,56,112)
    d=basis('cpu')
    torch.testing.assert_close(d@d.T,torch.eye(112),atol=2e-6,rtol=0)
    for p in ARMS:
        b=encode(z,p,d)
        q=decode(b,d)
        if p==(112,112):
            assert torch.equal(z,q)
        else:
            assert sum(v.numel() for v in b)==2*56*(p[0]+3*p[1])
        u=q.mean(1)
        if p[0]==112:
            torch.testing.assert_close(u,z.mean(1))
        else:
            assert (u@d[p[0]:].T).abs().max()<1e-5
        if p[1]==112:
            torch.testing.assert_close(q-u[:,None],z-z.mean(1,keepdim=True))
        else:
            assert ((q-u[:,None])@d[p[1]:].T).abs().max()<1e-5


def test_full_protocol():
    torch.manual_seed(82)
    torch.set_num_threads(2)
    x=torch.randn(3,112,112)
    m=(torch.arange(112)%8==0)[None]
    init=torch.randn(1,2,112,112),m,x[:1]*m[:,None]
    f=StudentFlow('a-large',stable=True).eval()
    models={'f0':f,**{tag:Adapted(tag,f.state_dict()).eval() for tag in ['f1','f2']}}
    stats,out=simulate(models,x,init,'fake')
    assert len(stats)==52
    assert len(aggregate([dict(case=0,**r) for r in stats]))==26
    assert all(v.sum(1).tolist()==[14]*3 for k,v in out.items() if k in BACK)
    assert all(np.array_equal(out[k][:2],out[BACK[0]][:2]) for k in BACK)
    other=x.clone()
    other[1,:,~torch.as_tensor(out[BACK[0]][1])]+=100
    other[2]+=100
    _,shift=run_model(f,other,init,'fake','f0','online')
    for k,v in shift.items():
        assert np.array_equal(np.packbits(v.numpy(),axis=-1),out['f0_online_'+k])
    images=x.numpy()[...,None]
    results={k:dict(masks=out[k],keys=np.arange(2),images=images*.9,step_s=np.ones(2)) for k in BACK}
    rows=dict(backend_metrics(images,results))
    assert all(v['d_common']==0 for v in rows.values())
