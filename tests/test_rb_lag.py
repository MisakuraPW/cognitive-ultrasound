import torch
import numpy as np
from cognitive_ultrasound import rb_lag as lag
from cognitive_ultrasound.rb_live import Reader,stream,StudentFlow,Strategy


def test_lag_bound_and_projection():
    torch.set_num_threads(2)
    torch.manual_seed(47)
    net=StudentFlow("a-large",stable=True).eval()
    head=Strategy("score").eval()
    reader=Reader("bfmem").eval().requires_grad_(False)
    x=torch.randn(6,112,112)
    mask=torch.arange(112)[None]%8==0
    init=[torch.randn(1,2,112,112),mask,x[:1]*mask[:,None]]
    y,m,z,*_=stream(net,head,reader,x,init,"one")
    model=lag.Lag()
    a=lag.data_for(dict(label=x.numpy(),z=z,y=x.numpy()*m[:,None],mask=m))
    b={k:v.unsqueeze(0) for k,v in a.items()}
    h,instant=lag.batch(reader,model,b)
    torch.testing.assert_close(h,instant[:,:-1])
    (h-b["label"][:,:-1]).square().mean().backward()
    assert model.body[-1].weight.grad.abs().sum()>0 and all(p.grad is None for p in reader.parameters())
    torch.nn.init.normal_(model.body[-1].weight,std=.01)
    obs=lag.Observer(model)
    y1,m1,z1,*_=stream(net,head,reader,x,init,"one",obs)
    for i,j in zip((y,m,z),(y1,m1,z1)):np.testing.assert_array_equal(i,j)
    out=obs.output()
    np.testing.assert_array_equal(out[[0,-1]],y[[0,-1]])
    np.testing.assert_array_equal(out*m[:,None],a["obs"].numpy())
    u,_=lag.batch(reader,model,b)
    np.testing.assert_allclose(out[1:-1],u[0,1:].detach().numpy(),atol=2e-5)
    changed=lag.Observer(model)
    x[4:]+=4
    stream(net,head,reader,x,init,"one",changed)
    np.testing.assert_array_equal(changed.output()[:3],out[:3])
    assert np.any(changed.output()[3]!=out[3])
    assert len(obs.cost)==len(x)-2

    instant_model=lag.Lag(0)
    instant_model.load_state_dict(model.state_dict())
    fixed=lag.Observer(instant_model)
    x0=b["label"][0].clone()
    x0[4:]-=4
    stream(net,head,reader,x0,init,"one",fixed)
    other=lag.Observer(instant_model)
    stream(net,head,reader,x,init,"one",other)
    np.testing.assert_array_equal(fixed.output()[:4],other.output()[:4])
    out,_=lag.batch(reader,instant_model,b)
    alt={k:v.clone() for k,v in b.items()}
    for k in alt:
        if alt[k].is_floating_point():alt[k][:,4:]+=2
    out2,_=lag.batch(reader,instant_model,alt)
    torch.testing.assert_close(out[:,:4],out2[:,:4])
    np.testing.assert_allclose(out[0,1:].detach().numpy(),fixed.output()[1:-1],atol=2e-5)
