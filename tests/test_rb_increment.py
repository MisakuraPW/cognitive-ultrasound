import numpy as np
import pytest
import torch
from cognitive_ultrasound.rb_increment import (ARMS,Stream,case,configure,samples,Increment,objective,
    compare,contrasts,restore,snapshot)
from cognitive_ultrasound.rb_standard import Legacy,Feedback,Reader,OnlineDual
from cognitive_ultrasound.rb_matched import Strategy,ColdFlow,StudentFlow


@pytest.mark.parametrize("arm",ARMS)
def test_equal_prefix(arm):
    configure(True,2)
    model=Increment(arm)
    n=4
    x=torch.rand(n,62,112)
    c=torch.rand(n,8,112,112)
    order=torch.stack([torch.randperm(112)[:14] for _ in range(n)])
    cols=torch.stack([torch.randperm(112)[:7] for _ in range(n)])
    pos=torch.tensor([0,1,7,13])
    i=torch.arange(n)
    rel=torch.stack([r[:,a][:,:,b] for r,a,b in zip(c,order,cols)])
    data=dict(x=x,r=rel,order=order,cols=cols,pos=pos,gain=torch.rand(n,7))
    opt=torch.optim.AdamW(model.parameters())
    for _ in range(3):
        opt.zero_grad()
        loss=objective(model,data,i)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()
    b,p=model(x,c)
    ref=torch.stack([(bb+pp[oo[:j]].sum(0))[cc] for bb,pp,oo,j,cc in zip(b,p,order,pos,cols)])
    torch.testing.assert_close(ref,model.sampled(x,rel,order,cols,pos))
    assert ref.abs().max()<=.75
    if arm!="j":assert torch.equal(p,model(x,None)[1])
    else:assert not torch.equal(p,model(x,c*0)[1])
    if arm=="s":assert torch.equal(b,model(torch.cat([x[:,:2],x[:,2:]*0],1))[0])


def test_stream_identity_and_recovery(tmp_path):
    d=configure(True,2)
    x=torch.rand(6,112,112)*2-1
    models=ColdFlow().eval(),StudentFlow("a-large",stable=True).eval(),Strategy("score").eval()
    reader=Legacy(Reader("bfmem"),Feedback("plain")).eval()
    anchor=OnlineDual("localf",models,reader,d,False)
    model=Increment("j").eval()
    api=Stream(models,reader,model,d,False)
    a=samples(anchor,x,"test",True)
    b=samples(api,x,"test",True)
    for i in range(3):np.testing.assert_array_equal(a[i],b[i])
    v=case(api,x,"test",0,None,("now","late"),None,True)
    ref=dict(rule="local",**v["rows"][0],blind3=.5,longest=7,age16=.1,never=0)
    ref.update({"late_"+k:y for k,y in v["rows"][1].items()})
    r=compare(v,dict(rows=[ref],bits=dict(local=v["bits"])))
    assert all(q["delta_all_psnr"]==0 for q in r["rows"])
    assert contrasts([r],"val")
    file=tmp_path/"state.pt"
    opt=torch.optim.AdamW(model.parameters())
    snapshot(file,model,opt,dict(signature="ok",epoch=3))
    assert restore(file,model,opt,"ok")["epoch"]==3
    with pytest.raises(ValueError):restore(file,model,opt,"no")
