import numpy as np
import pytest
from cognitive_ultrasound.recon_audit import next_inputs,difference,trace_pair


def test_no_future_mask_or_buffer():
    b=np.arange(18).reshape(2,3,3)
    old=b%2
    m=np.array([0,1,0])
    buf,ma=next_inputs(b,old,np.zeros_like(b[...,:1]),m)
    np.testing.assert_array_equal(buf[...,:2],b[...,1:])
    np.testing.assert_array_equal(ma[...,:2],old[...,:2])
    assert np.all(buf[...,-1]==0) and np.all(ma[..., -1]==m)


def test_trace_oracle_and_strict_tolerance():
    h=np.ones((2,2))
    single=(h,h,np.stack([h,h]),np.stack([h,h]))
    dual=[np.stack([x,-x]) for x in single]
    pair=lambda: trace_pair([lambda *a:single,lambda *a:dual],h,h,h,h,h[0],h[0])
    assert pair()["clean"][1]["peak"]==0
    dual[0][0,0,0]=0
    with pytest.raises(AssertionError):
        pair()
    assert difference(np.array([.00025]),np.zeros(1))['bad']==1
    with pytest.raises(ValueError):difference([np.nan],[1])
