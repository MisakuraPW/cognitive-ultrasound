import numpy as np
import torch
from cognitive_ultrasound.recon_bank import windows,derived,acquire
from cognitive_ultrasound.hset_train import StudentFlow,Strategy

@torch.no_grad()
def test_stream_last_zero_and_no_leak():
    torch.set_num_threads(2)
    torch.manual_seed(33)
    model=StudentFlow("a-large",stable=True).eval()
    head=Strategy("score").eval()
    x=torch.rand(5,112,112)
    m=torch.arange(112)[None]%8==0
    x[0,:,0]=0
    init=[torch.rand(1,2,112,112),m,x[:1]*m[:,None]]
    a=acquire(model,head,x,init,"test",True)
    y,mask,valid=windows(a["y"],a["mask"])
    assert mask[0,-1,0] and not y[0,-1,:,0].any()
    assert valid.sum(1).tolist()==[1,2,3,3,3]
    np.testing.assert_array_equal(y[2],a["y"][:3])
    assert a["z"].shape==(5,4,56,112)
    mu,prev,delta,e=derived(a["z"],a["y"],a["mask"])
    np.testing.assert_array_equal(prev[1:],mu[:-1])
    assert not e[0].any() and not (e*~a["mask"][:,None]).any()
    from cognitive_ultrasound.rb_tail import extend
    tail=extend(model,head,x.numpy(),{k:a[k][:3] for k in ("z","mask")},"test",x.device)
    for k in ("z","mask"):
        np.testing.assert_array_equal(tail[k],a[k][3:])
    x[-1]+=0.25
    b=acquire(model,head,x,init,"test",False)
    np.testing.assert_array_equal(a["mask"],b["mask"])
    np.testing.assert_array_equal(a["z"][:-1],b["z"][:-1])
    assert not np.array_equal(a["z"][-1],b["z"][-1])


def test_separate_manifest():
    from cognitive_ultrasound.recon_bank import starts
    def stub(root,record,data,n,dev):
        return record["files"][n],dev
    args=(stub,None,{"files":{"a":1}},{"files":{"b":2}},None)
    assert starts(*args,"b","dev")== (2,True)
    assert starts(*args,"a","train")== (1,False)
