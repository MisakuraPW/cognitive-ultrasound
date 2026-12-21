import numpy as np
import torch
from cognitive_ultrasound import rb_null as nf,rb_memory as mem


def test_matched_null():
    torch.set_num_threads(2)
    rng=np.random.default_rng(6)
    x=rng.normal(size=(10,112,112)).astype("f")
    m=np.broadcast_to(np.arange(112)%8==0,(10,112)).copy()
    a=dict(mask=m,y=x*m[:,None],label=x,z=rng.normal(size=(10,4,56,112)).astype("f"))
    counts=[]
    for arm in ("nw","nfm"):
        torch.manual_seed(811)
        net=nf.Reader(arm)
        counts.append(sum(p.numel() for p in net.parameters()))
        opt=mem.optimizer(net)
        loss=mem.train_plan(net,opt,[a],"cpu",[(0,1)]*4,torch.Generator().manual_seed(2),1)
        assert np.isfinite(loss).all()
        b=nf.data_for(a)
        y,t=nf.infer(net,b,torch.device("cpu"),1,timing=True,all_samples=True)
        b["label"]=torch.full_like(b["label"],3.)
        y1,_=nf.infer(net,b,torch.device("cpu"),1,timing=True)
        np.testing.assert_array_equal(y1[:,0],y[:,0])
        assert (t[:,1]>=t[:,0]).all() and not np.array_equal(y[:,0],y[:,1])
        for j in [0,1]:np.testing.assert_array_equal(y[:,j]*m[:,None],a["y"])
    assert counts[0]==counts[1]
