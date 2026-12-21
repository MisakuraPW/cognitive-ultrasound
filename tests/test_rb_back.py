import numpy as np
from cognitive_ultrasound.rb_back import ids
from cognitive_ultrasound.rb_diffusion import hint,replay


def test_alignment():
    assert sorted(ids(0)+ids(1))==list(range(400))
    rng=np.random.default_rng(5)
    a=rng.normal(size=(112,112,3)).astype("f")
    bf=rng.normal(size=a.shape[:2]).astype("f")
    u=hint(a,bf,"bf8",np)
    np.testing.assert_array_equal(u[...,:2],a[...,:2])
    np.testing.assert_allclose(u[...,-1],.75*a[...,-1]+.25*bf,atol=1e-6)
    w=hint(a,(bf[::2]+bf[1::2])*.5,"mean8",np)
    np.testing.assert_allclose(w[::2,:,-1]+w[1::2,:,-1],u[::2,:,-1]+u[1::2,:,-1],atol=1e-6)
    masks=np.broadcast_to(np.arange(112)%8==0,(4,112))
    b=dict(bf=np.stack([bf+i for i in range(4)]),mask=masks,y=np.zeros((4,112,112),"f"))
    def step(h,y,m,k,x):
        np.testing.assert_array_equal(x,b["bf"][k])
        np.testing.assert_array_equal(m[0,:,-1],masks[k])
        return hint(h,x,"bf8",np)
    z,t=replay(("bf8",step),b,dict(resume_posterior_samples=a[None]),range(1,4))
    assert len(t)==3
    np.testing.assert_array_equal(z[0],a[...,-1])


def test_signed_zero_matches_prefix_digest():
    from cognitive_ultrasound.rb_back import raw,canonical
    mask=(np.arange(112)[None]%8)==0
    x=-np.ones((1,112,112),"f")
    x[0,0,0]=-0.
    y=x*mask[:,None]
    expected=np.where(mask[:,None],x,np.float32(0))
    assert raw(y)!=raw(expected)
    assert raw(canonical(dict(y=y,mask=mask)))==raw(expected)
