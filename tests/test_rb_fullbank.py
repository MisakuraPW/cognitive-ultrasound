import numpy as np
import pytest
from cognitive_ultrasound.rb_fullbank import layout,combine


def test_disjoint():
    v=list(range(500))
    old=dict(dev=v[104:136],eval=v[204:300],train=list(range(500,1524)))
    more=v[300:]+v[:104]
    names=layout(v,v[104:204],old,more)
    assert len(names["eval"])==400 and not set(names["dev"])&set(names["eval"])
    with pytest.raises(ValueError):layout(v,v[104:204],old,more[:-1]+[104])


def test_join_full_and_short():
    for n in (32,64,135):
        x=np.ones((n,112,112),"f")
        z=np.random.default_rng(4).normal(size=(n,4,56,112)).astype("f")
        m=np.broadcast_to(np.arange(112)%8==0,(n,112))
        a=combine(x,dict(z=z[:64],mask=m[:64],label=x[:64]),z[64:],m[64:])
        np.testing.assert_array_equal(z,a["z"])
        np.testing.assert_array_equal(a["y"],x*m[:,None])
        with pytest.raises(ValueError):combine(x,None,z[:-1],m)
