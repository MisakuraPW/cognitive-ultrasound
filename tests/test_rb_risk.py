import torch
import numpy as np
from cognitive_ultrasound import rb_risk as risk


def fake(seed=1):
    torch.manual_seed(seed)
    x=torch.randn(6,112,112)
    m=torch.zeros(6,112,dtype=torch.bool)
    for t in range(6):m[t,t::8]=True
    return dict(label=x,y=x*m[:,None],mask=m,z=torch.randn(6,4,56,112))


def test_alignment_and_noninterference():
    a=fake()
    now,nxt=risk.examples(a,"cpu")
    assert now[-1].sum()==490 and nxt[-1].sum()==560
    torch.testing.assert_close(nxt[2],(risk.low(a['label'])[1:]-a['z'][:-1].mean(1)).abs())
    a['z'][3:]=42
    a['mask'][3:]=a['mask'][3:].roll(1,-1)
    a['label'][3:]=11
    a['y']=a['label']*a['mask'][:,None]
    later=list(risk.examples(a,"cpu"))
    torch.testing.assert_close(nxt[1][:3],later[1][1][:3])
    torch.testing.assert_close(now[1][:2],later[0][1][:2])


def test_spread_ablation():
    a=fake()
    fn=lambda z:risk.features(a["y"],a["mask"],z)
    z=a["z"]
    x=fn(z)
    torch.testing.assert_close(fn(z.flip(1)),x,atol=2e-6,rtol=2e-5)
    v=fn(z.mean(1,keepdim=True).expand_as(z))
    torch.testing.assert_close(x[...,:27],v[...,:27])
    assert torch.count_nonzero(v[...,27:])==0


def test_fit_serializable_and_all_pixels():
    a,b=fake(),fake(2)
    train,dev=[risk.grams(x,'cpu') for x in (a,b)]
    models={k:risk.choose(g,h) for k,g,h in zip(risk.TASKS,train,dev)}
    rows=risk.evaluate(fake(3),"cpu",models)
    assert len(rows)==8
    for r in rows:
        assert sum(r[f"n{k}"] for k in range(5))==5*56*(98 if r["task"]=="now" else 112)
        assert 0<r["rank14"]<=1 and np.isfinite(r["nll"])
    assert len(risk.contrasts(rows,"sample"))==24
