import pytest
import torch
import numpy as np
from cognitive_ultrasound.rb_dual_online import ARMS,OnlineDual
from cognitive_ultrasound.rb_dual_time import check,samples,summarize
from cognitive_ultrasound.rb_matched import Dual,ColdFlow,StudentFlow,Strategy,stream,metrics,configure


@pytest.mark.parametrize("arm",ARMS)
def test_serial(arm):
    d=configure(True,2)
    x=torch.rand(10,112,112)*2-1
    x[0,:,0]=0
    models=None
    if arm.endswith("f"):
        models=ColdFlow().eval(),StudentFlow("a-large",stable=True).eval(),Strategy("score").eval()
    if arm=="spreadf":models=(*models,dict(coefficients=(torch.randn(35,4,2)*.1).tolist()))
    reader=Dual("w" if models is None else "predict").eval()
    api=OnlineDual(arm,models,reader,d,False)
    ref=stream(x,"id",arm,models,reader)
    old=dict(case=0,**metrics(x.numpy(),ref))
    record=check(api,x,"id",models,old,0)
    assert record["rows"][0]["image"]==0
    summary=summarize([record],api.adaptive)
    if api.adaptive:assert summary[-1]["n"]==1
    api.reset("id",True)
    ix=api.plan()
    with pytest.raises(RuntimeError):api.plan()
    with pytest.raises(ValueError):api.receive(ix.flip(0),x[0,:,ix].T)
    img,u=api.receive(ix,x[0,:,ix].T)
    keep=img.clone()
    with pytest.raises(RuntimeError):api.receive(ix,x[0,:,ix].T)
    samples(api,x,"other",False)
    assert torch.equal(img,keep)
    np.testing.assert_array_equal(img.numpy(),ref[1][0])
    assert u is None
