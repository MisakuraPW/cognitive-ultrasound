import numpy as np
from cognitive_ultrasound.belief_origin import matrices,plans,natural,summarize

def test_held_and_intervention():
    rng=np.random.default_rng(407)
    mask=np.stack([np.roll(np.arange(112)%8==0,i) for i in range(6)])
    x=rng.normal(size=(6,112,112))
    a=dict(mask=mask,measurements=x.swapaxes(1,2)[mask].reshape(6,14,112),
           posterior=rng.normal(size=(6,2,112,112)),raw_scores=rng.normal(size=(6,112)))
    ops=matrices(np.array([0.,0.,0.,.1,.7,.1,0.,0.,0.]))[0]
    h=natural(a,x,ops)
    rows,space=natural(a,x,ops,np.zeros(6))
    assert len(space)==3
    assert all(r["past_new_mse"]==r["joint_mse"] for r in rows)
    x+=100*(~mask[:,None])
    np.testing.assert_allclose(natural(a,x,ops),h)
    d,e=plans(mask,x,ops)
    rows=summarize(d,np.repeat(e["joint"][:,None],2,1),e)
    assert rows[0]["joint_residual_cross"]==0 and rows[0]["joint_skill"]==1
