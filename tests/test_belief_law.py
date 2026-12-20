import numpy as np
from cognitive_ultrasound.belief_law import geometry,matched,events,distance,features,gram,fit


def test_unordered_columns_and_causal_features():
    rng=np.random.default_rng(16)
    z=rng.normal(size=(5,2,112,112)).astype("f")
    s,c=geometry(z)
    a,b=geometry(z[:,::-1])
    np.testing.assert_allclose(a,s,atol=1e-6)
    np.testing.assert_allclose(b,c,atol=1e-6)
    zz=z.copy()
    zz[:,:, :,1]=zz[:,::-1,:,1].copy()
    _,changed=geometry(zz)
    np.testing.assert_allclose(changed[:,0,1],-c[:,0,1],atol=1e-6)
    mask=np.tile(np.arange(112)%8==0,(4,1))
    d=distance(mask)
    assert d[0,-1]==7
    y=rng.normal(size=(4,112,112))
    m=z.mean(1)
    x=features(m,y,mask,d,s,c)
    z[-1]=77
    y+=100*~mask[:,None]
    np.testing.assert_array_equal(x,features(z.mean(1),y,mask,d,*geometry(z)))
    assert len(fit(gram(x,np.diff(s,axis=0)))["innovation"])==16
    assert all(r["lag"]==0 for r in events(mask,d,s,s,c) if r["group"]=="measured")


def test_zero_innovation_and_independent_keys():
    p=np.ones((4,2,112,112,3),dtype="f")
    p[:,1]=-1
    spread=np.ones((4,2,5,112,112))
    spread[:,:,2]*=.7
    q=matched(0,dict(mask=np.tile(np.arange(112)%8==0,(4,1)),
        prior=p[..., -1].mean(1),resume_posterior_samples=p,keys=np.arange(16).reshape(4,2,2),
        scores=spread.mean(-2),spread=spread))
    for row in q:
        np.testing.assert_allclose([row["sd_renew"],row["sd_delta"],row["sd_cos"]],[0,-.3,1])
