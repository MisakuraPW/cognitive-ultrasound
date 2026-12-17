import numpy as np
import pytest
from cognitive_ultrasound import fusion_long as f
from cognitive_ultrasound.fusion_eval import long_population, population
from cognitive_ultrasound import cross_lock


def test_order_and_complete(monkeypatch):
    v=list(range(500))
    assert long_population(v)==list(range(364,428))
    assert set(long_population(v)).isdisjoint(sum(population(v),[]))
    caps=[]
    def fake(data,role,n,cap=64):
        caps.append(cap)
        raise RuntimeError
    monkeypatch.setattr(cross_lock,"truth",fake)
    for full in (False,True):
        with pytest.raises(RuntimeError):
            cross_lock.read(None,None,'a',dict(full_video=True),full=full)
    assert caps[0]==64 and caps[1]>10000


def test_gradients():
    t,d,c=np.ogrid[:9,:7,:6]
    x=(t+2*d+3*c)[...,None].astype(float)
    y=2*x
    z=f.differences(x,y)
    assert z.shape==(8,9)
    np.testing.assert_allclose(z,np.tile([1,2,1,2,4,2,3,6,3],(8,1)))
    y=x.copy()
    y[0]+=10
    z=f.differences(x,y)
    assert z[0,0]==10 and (z[1:,0]==0).all()
    q=np.column_stack([np.ones((8,4)),z])
    s=list(f.sections(q))
    assert [a['warm_frames'] for a in s]==[8,3,3,2]
    assert s[0]['time_mae']==1.25 and s[1]['angle_ratio']==1
    q[4,2]=np.nan
    with pytest.raises(ValueError): list(f.sections(q))


def test_full_length_action_identity():
    m=np.zeros((96,112),bool)
    m[:,::8]=True
    x=np.ones((96,7,112,1),np.float32)
    a=dict(mask=m[0],prediction=x[0])
    r=dict(images=x.copy(),masks=m.copy(),keys=np.arange(95),step_s=np.ones(95))
    f.validate(x,a,m,r)
    r["masks"][-1]=np.roll(m[-1],1)
    with pytest.raises(ValueError): f.validate(x,a,m,r)
