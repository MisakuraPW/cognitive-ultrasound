import numpy as np
from cognitive_ultrasound.belief_spread import (taps,geometry,features,contrasts,fit,statistics,
    scores,rows,roll,sample_case,MODE)


def example():
    rng=np.random.default_rng(23)
    x=rng.normal(size=(5,112,112)).astype("f")
    mask=rng.random((5,112)).argsort(1)<14
    a=dict(posterior=rng.normal(size=(5,2,112,112)).astype("f"),
        measurements=x.swapaxes(1,2)[mask].reshape(5,14,112),mask=mask,raw_scores=rng.normal(size=(5,112)))
    return x,sample_case(a),.7*np.eye(112)


def test_boundary_and_visibility():
    x,(m,y,mask),p=example()
    g=geometry(mask,p)
    j,h=features(m[:-1],y,mask,g)
    assert h.shape==(4,112,112,39)
    np.testing.assert_allclose(j,.7*(x[1:]-m[:-1])*mask[:,None])
    alt=features(m[:-1],y+100*(~mask[:,None]),mask,g)
    for a,b in zip((j,h),alt):
        np.testing.assert_array_equal(a,b)
    x.fill(0)
    x[:,:,0]=1
    assert not taps(x)[:,:,-4:].any()
    assert taps(x)[0,0,3,3]==1


def test_zero_stimulus_history_and_continuous():
    x,(m,y,mask),p=example()
    z=dict(prior=m[:-1],mask=mask,y=np.stack([m[:-1]*mask[:,None],y,y],1),
           f=np.zeros((4,2,5,112,112)))
    j,h,b,step,u,d=contrasts(z,p)
    assert np.all((h-b)[...,:4]==0) and np.all(b[...,4:]==0)
    stat=statistics(m,y,mask,p)
    beta=fit(stat)
    assert len(MODE["depth"])==len(MODE["shared"])
    assert all(np.all(v[:4]==0) for v in fit(stat,True).values())
    assert len(rows(1,"step",dict(joint=scores(step,j,d))))>=6
    r=roll(m,y,mask,geometry(mask,p),beta,x)
    state=m[0].copy()
    for t in range(len(y)):
        state+=.7*(y[t]-state)*mask[t]
    assert all(v["stable"] for v in r.values())
    np.testing.assert_allclose(r["joint"]["late"],np.mean([(q**2).mean() for q in [
        # Last two updates of the four-transition clip.
        (state-m[-1]),(roll_three(m,y,mask)-m[-2])]]))


def roll_three(m,y,mask):
    state=m[0].copy()
    for t in range(3):
        state+=.7*(y[t]-state)*mask[t]
    return state
