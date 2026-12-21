import numpy as np
import pytest
from cognitive_ultrasound.rb_testbank import evaluate,pack,unpack,slices


def test_untruncated_projection():
    n=67
    x=np.random.default_rng(12).normal(size=(n,112,112)).astype("f")
    x[1,0,0]=0
    m=np.broadcast_to(np.arange(112)%8==0,(n,112)).copy()
    z=np.zeros((n,4,56,112),"f")
    y=x*m[:,None]
    cache=pack(x,y,z,m)
    assert set(cache)=={"mask","z","observed"}
    np.testing.assert_array_equal(unpack(x,cache)["y"],y)
    r=evaluate(x,y,m,x[0])
    assert r["cold_psnr"]>100 and r["all_psnr"]>r["reader_all_psnr"]
    assert [len(x[v]) for v in slices(n).values()]==[67,66,65,64,16]
    y[1,0,0]=.1
    with pytest.raises(ValueError):evaluate(x,y,m,x[0])
    cache["observed"][0,1,1]+=1
    with pytest.raises(AssertionError):unpack(x,cache)


def test_family_and_coverage():
    from cognitive_ultrasound.rb_test import LOCKED,PRE,PLANS
    mem={(name,seed) for name in ("bwmem","bmum","bupmem","bfmem") for seed in PLANS}
    assert set(LOCKED)|{("bfmem",811)}==mem
    assert set(PRE)=={"b1","b2","b2i","b2d","b2u"}
    assert len(set(job for job,_ in LOCKED.values()))==7
    assert all(len(k)==64 for rec in [*LOCKED.values(),*PRE.values()] for k in rec[1:])
