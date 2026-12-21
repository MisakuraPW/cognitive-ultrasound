import torch
import numpy as np
from cognitive_ultrasound.rb_cover import pair_maps,validate,Sweep,risk_map,RULES
from cognitive_ultrasound.rb_cover_run import Feedback,rollout,score
from cognitive_ultrasound.rb_online import ColdFlow,StudentFlow,Reader,Strategy
from cognitive_ultrasound.rb_risk import features,predict
from cognitive_ultrasound.rb_start import serial

torch.set_num_threads(2)


def fake():
    return dict(coefficients=(torch.randn(35,4,2)*.1).tolist())


def test_sweep_extremes_and_tail():
    rng=np.random.default_rng(7)
    sets=[np.zeros(112),np.ones(112),np.eye(112)[0],np.eye(112)[-1]]
    sets.extend(np.exp(rng.normal(0,14,(300,112))))
    bits=[]
    for r in sets:
        rho,p=pair_maps(r)
        assert rho.min()>=.501 and rho.max()<=1.499 and np.isclose(rho.sum(),112)
        v=np.zeros((16,112),bool)
        v[np.arange(16)[:,None],p]=True
        assert v.any(0).all() and (v.sum(1)==14).all()
        bits.append(v)
    assert np.array_equal(bits[1],np.arange(112)%8==3*np.arange(16)[:,None]%8)
    s=validate(np.concatenate([bits[0][:8],*bits,bits[-1][:9]]),"update")
    assert s["age_max"]<=30 and s["tail_frames"]==9 and s["block_missing"]==0


def test_history_matches_full_prefix():
    torch.manual_seed(8)
    n=87
    m=torch.rand(n,112).argsort(1)<14
    z=torch.randn(n,4,56,112)
    y=torch.randn(n,112,112)*m[:,None]
    c=fake()
    for arm,j in [("update",2),("spread",3)]:
        a=risk_map([(y[-40:],m[-40:],z[-40:])],c,arm)
        u=predict(features(y,m,z),c)[0][-8:,...,j].square().mean((0,1)).sqrt()
        torch.testing.assert_close(a[0],u)
    for rule in RULES[1:]:
        s=Sweep(rule,c,"cpu")
        for i in range(n):
            mi=s.action(i)
            assert mi.sum()==14
            s.observe(y[i:i+1]*mi[:,None],mi,z[i:i+1])


def test_counterfactual_and_reference():
    torch.manual_seed(14)
    net,head,reader,flow,late=[v.eval() for v in (StudentFlow("a-large",stable=True),Strategy("score"),
                                                   Reader("bfmem"),ColdFlow(),Feedback("plain"))]
    torch.nn.init.normal_(late.kernel.weight,std=.01)
    x=torch.randn(17,112,112)
    models=net,head,reader
    c=fake()
    def run(v,r):return rollout(models,flow,late,c,"same",v,r)
    a,b,m,_=run(x,"spread")
    y=x.clone()
    y[8:]+=1.
    u,v,changed,_=run(y,"spread")
    np.testing.assert_array_equal(a[:8],u[:8])
    np.testing.assert_array_equal(b[:7],v[:7])
    np.testing.assert_array_equal(m,changed)
    for im in [a,b]:
        np.testing.assert_array_equal(im.transpose(0,2,1)[m],x.numpy().transpose(0,2,1)[m])
    ref,k,_=serial(models,flow.draw,"flow","grid","same",x,None,torch.device("cpu"))
    out=run(x,"score")
    np.testing.assert_array_equal(out[0],ref)
    np.testing.assert_array_equal(out[2],k)
    from cognitive_ultrasound.rb_start import measures
    from cognitive_ultrasound.rb_choose import raw
    old=dict(case=0,mask=raw(k[0]),**measures(x.numpy(),ref,k))
    rows=score(x.numpy(),{r:run(x,r) for r in RULES},0,old)
    assert len(rows)==len(RULES)
