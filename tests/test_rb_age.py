import numpy as np
import torch
from cognitive_ultrasound.rb_age import (plan,reward,select,gaps,AgeHead,choose,STRENGTH,
    scan,rollout,inspect,RULES,raw,evaluate,areas)
from cognitive_ultrasound.rb_online import ColdFlow,StudentFlow,Reader,Strategy
from cognitive_ultrasound.rb_feedback import Feedback


def test_real_age_not_neighborhood_or_clipped():
    h=AgeHead(None,"long",.5)
    m=(torch.arange(112)%8==0)[None]
    for _ in range(80):h.measured(m)
    assert h.age[0,1]==80 and h.age[0,0]==0
    h.measured(m.roll(1,1))
    assert h.age[0,1]==0 and h.age[0,0]==1 and h.age[0,2]==81
    a=torch.full((1,112),30.)
    a[0,-1]=0
    assert reward(a,"local")[0,0]==reward(a,"long")[0,0]
    assert reward(a,"local")[0,110]==reward(a,"long")[0,110]/2
    assert [int(v.sum()) for _,v in areas()]==[2,14,96]


def test_preserve_pair_and_short_control():
    b=torch.linspace(-1,1,112)[None]
    w=torch.zeros(1,112,112)
    w[0,111,2]=5
    a=torch.zeros_like(b)
    a[0,0]=120
    m,order=plan(b,w,a,"long",0)
    assert torch.equal(order,select(b,w)[1])
    assert order[0,1]==2
    assert plan(b,w,a,"long",.5)[0][0,0]
    assert not plan(b,w,a,"short",.5)[0][0,0]
    assert not plan(b,w,torch.zeros_like(a),"long",.5)[0][0,0]


def test_censoring_and_development():
    m=np.tile((np.arange(112)%8==0)[None],(70,1))
    assert gaps(m)["never"]==98 and gaps(m)["longest"]==70
    rows=[dict(rule=k,strength=v,case=i,now=1,late=1,utility=1-.001*v,age16=1-v/2,longest=4)
          for k in ("score","long","local") for v in ((0.,) if k=="score" else STRENGTH)
          for i in range(100)]
    params,_=choose(rows)
    assert params["long"]==params["short"]==2 and params["score"]==0


def test_closed_loop_zero_priority_and_future():
    torch.set_num_threads(2)
    torch.manual_seed(11)
    net,head,reader,flow,late=[v.eval() for v in (StudentFlow("a-large",stable=True),Strategy("score"),
                                                   Reader("bfmem"),ColdFlow(),Feedback("plain"))]
    torch.nn.init.normal_(late.kernel.weight,std=.02)
    nets=net,head,reader
    x=torch.randn(18,112,112)
    ref=rollout(nets,flow,late,None,"a",x,"score")
    g={k:scan(nets,flow,late,"a",x,k,0 if k=="score" else .5) for k in RULES}
    for v,w in zip(g["score"][:3],ref[:3]):np.testing.assert_array_equal(v,w)
    y=x.clone()
    y[10:]+=5
    a,b,m,_=scan(nets,flow,late,"a",y,"long",.5)
    for i,v in enumerate((a[:10],b[:9],m[:11])):
        np.testing.assert_array_equal(v,g["long"][i][:len(v)])
    im,_,m,_=ref
    old=dict(case=0,mask=raw(m[0]),**evaluate(x.numpy(),im,m,im[0]))
    rows=inspect(g,x.numpy(),0,old)
    assert len(rows)==4 and "edge_belief" in rows[0]
    assert sum(rows[0][k+"_never"] for k,_ in areas())==rows[0]["never"]
