import pytest
import torch
import numpy as np
from cognitive_ultrasound.rb_standard import (OnlineDual,Legacy,Lag,Feedback,Multi,Reader,Dual,
    case,samples,modes_for,configure,raw,REGISTRY,aggregate)
from cognitive_ultrasound.rb_policy_time import POLICIES,PolicyStream
from cognitive_ultrasound.rb_matched import ColdFlow,StudentFlow,Strategy,stream
from cognitive_ultrasound.rb_choose import depth_grid,input_step,sequence


@pytest.mark.parametrize("variant",["bwmem","b1","bset","lag0","lag1","plain","corr","carry","w"])
@torch.no_grad()
def test_adapter(variant):
    d=configure(True,2)
    x=torch.rand(6,112,112)*2-1
    x[0,:,0]=0
    models=ColdFlow().eval(),StudentFlow("a-large",stable=True).eval(),Strategy("score").eval()
    if variant in ("w","carry"):reader=Dual(variant)
    elif variant=="corr":reader=Legacy(Multi(variant))
    elif variant in ("lag0","lag1","plain"):
        reader=Legacy(Reader("bfmem"),Feedback("plain") if variant=="plain" else Lag(int(variant[-1])))
    else:reader=Legacy(Reader(variant))
    reader.eval()
    api=OnlineDual("scoref",models,reader,d,False)
    ref=stream(x,"id","scoref",models)
    mask=ref["mask"]
    tmpl=dict(case=0,frames=len(x),mask=raw(mask.numpy()))
    modes=modes_for(reader)
    results=case(api,x,"id",0,tmpl,modes,OnlineDual("scoref",models,reader,d,False))
    assert len(results["rows"])==len(modes)
    assert all(row["eager_error"]==0 for row in results["rows"])
    with pytest.raises(ValueError):aggregate([results],modes,False,{})
    if variant in ("bwmem","b1","bset"):
        w,prev,h=[],None,None
        m,p,*_=samples(api,x,"id",False)
        for t in range(len(x)):
            one,w,prev=input_step(w,prev,ref["z"][t:t+1],ref["y"][t:t+1],mask[t:t+1],depth_grid(d))
            y,h=sequence(reader.net,one,h)
            assert torch.equal(y[0,0],p[t])
        np.testing.assert_array_equal(m,mask.numpy())


def test_registry():
    jobs=[j for key,items in REGISTRY.items() if key not in POLICIES for a,s,j in items]
    assert len(set(jobs))==len(jobs)==44
    assert 2017792 not in jobs and 2027094 not in jobs


@pytest.mark.parametrize("group,a",[(k,r) for k,items in POLICIES.items() for r,_,_ in items])
@torch.no_grad()
def test_policy(group,a):
    from cognitive_ultrasound.rb_rank import Rank
    from cognitive_ultrasound.rb_cold import Analytic
    from cognitive_ultrasound.rb_cover import validate
    from cognitive_ultrasound.rb_age import plan
    from cognitive_ultrasound.predict_core import packed
    d=configure(True,2)
    x=torch.rand(10,112,112)*2-1
    models=ColdFlow().eval(),StudentFlow("a-large",stable=True).eval(),Strategy("score").eval()
    cfg=dict(group=group,rule=a,strength=.5,beta=0. if a=="local8" else 2.,static=torch.ones(1,112),
             coef=dict(coefficients=(torch.randn(35,4,2)*.1).tolist()))
    if group=="cold":cfg["analytic"]=Analytic((torch.zeros(8,112),torch.eye(112).expand(8,112,112)),d)
    if group=="direct":
        models=(*models[:2],Strategy(a).eval())
        def forbidden(*args):raise AssertionError("direct policies must not call F0 scores")
        models[1].scores=forbidden
    if a in ("belief","geom"):cfg["rank"]=Rank(a).eval()
    reader=Legacy(Reader("bfmem"),Feedback("plain")).eval()
    if a=="jump_self":models,reader=None,Legacy(Reader("bwmem")).eval()
    api=PolicyStream(cfg,models,reader,d,False)
    api.reset("id",True)
    history=[]
    for t in range(10):
        ix=api.plan()
        if t and (group in ("direct","gaps") or api.rank):
            api.graph=True
            try:assert torch.equal(api.mask,api._select())
            finally:api.graph=False
        if t and api.rank:
            other=cfg["rank"].decide(api.net,api.head,api.z,api.age,history,t)[0]
            assert torch.equal(api.mask,other)
        if t and group=="ages":
            b,w=api.head.selector(api.z,api.net.scores(packed(api.net,api.z)))
            assert torch.equal(api.mask,plan(b,w,api.age,a,.5)[0])
        history.append(api.mask.clone())
        y,u=api.receive(ix,x[t,:,ix].T)
        assert torch.equal(y[:,ix],x[t,:,ix])
        assert (u is not None)==(t>=2 and a!="jump_self")
    masks=torch.cat(history)
    assert torch.all(masks.sum(1)==14)
    if group=="cover":validate(masks.numpy(),a)
    m,_,_,_,_=samples(api,x,"id",False)
    np.testing.assert_array_equal(m,masks.numpy())
