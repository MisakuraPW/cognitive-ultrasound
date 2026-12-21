import pytest
import torch
import numpy as np
from cognitive_ultrasound.rb_standard import (OnlineDual,Legacy,Lag,Feedback,Multi,Reader,Dual,
    case,samples,modes_for,configure,raw,REGISTRY,aggregate)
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
    jobs=[j for items in REGISTRY.values() for a,s,j in items]
    assert len(set(jobs))==len(jobs)==44
    assert 2017792 not in jobs and 2027094 not in jobs
