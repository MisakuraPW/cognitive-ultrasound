import numpy as np
import torch
from cognitive_ultrasound.rb_model import Reader,ARMS,merge,ld,null_loss,sample,sequence
from cognitive_ultrasound.rb_train import data_for,mini,objective,clips,snapshot,restore,infer
from cognitive_ultrasound.rb_metrics import metrics


def example():
    torch.set_num_threads(2)
    rng=np.random.default_rng(201)
    x=rng.normal(size=(10,112,112)).astype("f")
    m=np.arange(112)[None,:]%8==np.arange(10)[:,None]%8
    x[1,:,1]=0
    return dict(z=rng.normal(size=(10,4,56,112)).astype("f"),mask=m,y=x*m[:,None],label=x)


def test_algorithms():
    a=data_for(example())
    c=a["w"]
    x=a["label"]
    torch.testing.assert_close(merge(ld(x)),x)
    class Identity:
        def __call__(self,c,z,r,t):return .5*z,None
    e=torch.randn_like(x)
    t=torch.ones((10,1,1))*.4
    r=t*.5
    q=(~a["mask"])[:,None]
    z=(1-t)*x+t*e
    u=.5*z/t
    der=.5*u/t-.5*z/t.square()
    expect=(((u+(t-r)*der-e+x)*q).square().mean()*112/98)
    torch.testing.assert_close(null_loss(Identity(),a,c,e,r,t),expect)
    y=sample(Identity(),c,a,e)
    torch.testing.assert_close(y,torch.where(q,.5*e,x))


def test_arms_and_resume(tmp_path):
    x=example()
    a=data_for(x)
    p=clips([10],2)
    b=mini([a],p,"cpu")
    for arm in ARMS:
        net=Reader(arm)
        opt=torch.optim.AdamW(net.parameters())
        loss=objective(net,b,torch.Generator().manual_seed(1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        path=tmp_path/"state.pt"
        snapshot(path,net,opt,dict(signature="ok"))
        net2=Reader(arm)
        restore(path,net2,torch.optim.AdamW(net2.parameters()),"ok")
        y,_=infer(net,a,torch.device("cpu"),0,all_samples=True,timing=True)
        assert np.isfinite(metrics(x["label"],y[:,0],x["mask"],x["z"])["psnr"])
        alt={k:v.clone() for k,v in a.items()}
        alt["label"]+=3
        alt["z"][-1]+=10
        alt["w"][-1]+=8
        y2,_=infer(net2,alt,torch.device("cpu"),0,all_samples=True,timing=True)
        np.testing.assert_array_equal(y[:-1],y2[:-1])
        if arm=="bset":
            a2=dict(a,z=a["z"].flip(1))
            torch.testing.assert_close(net.condition(a),net.condition(a2))
        if arm in ("b1","nw","bwmem"):
            for k in ("mu","z","dm","innov"):alt[k][:]=torch.nan
            torch.testing.assert_close(net.condition(a)[:-1],net.condition(alt)[:-1])
