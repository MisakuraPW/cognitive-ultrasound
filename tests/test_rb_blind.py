import numpy as np
import torch
from cognitive_ultrasound.rb_blind import gain,missing,plan,run,scan,choose,GRID,ARMS,summarize,inspect
from cognitive_ultrasound.rb_online import ColdFlow,StudentFlow,Reader,Strategy
from cognitive_ultrasound.rb_feedback import Feedback
from cognitive_ultrasound.rb_age import plan as age_plan
from cognitive_ultrasound.rb_choose import coverage


def test_true_marginal_no_wrap():
    torch.manual_seed(81)
    m=torch.rand(4,112).argsort(1)<14
    m[1:,0]=False
    a=torch.zeros(112)
    for v in m[1:3]:a=torch.where(v,0.,a+1)
    d=missing(a[None])
    assert not missing(a[None].clamp_max(1)).any()
    assert gain(torch.ones_like(d))[0,0].item()==np.float32(2/3)
    only=torch.zeros_like(d)
    only[0,0]=True
    assert gain(only)[0,-1]==0
    for j in range(112):
        mask=torch.zeros(112,dtype=torch.bool)
        mask[j]=True
        keep=d&((torch.arange(112)-j).abs()>1)
        assert abs(float(gain(d)[0,j]*3)-(d.sum()-keep.sum()))<1.e-5
        assert gain(keep)[0,j]==0
        assert int(keep.sum())==sum(not (m[1:3,max(0,k-1):k+2].any() or abs(j-k)<=1) for k in range(112))
    seq=torch.rand(4,112).argsort(1)<14
    aa=torch.zeros(112)
    for v in seq[1:3]:aa=torch.where(v,0.,aa+1)
    dd=missing(aa[None])
    for j in seq[3].nonzero().flatten():dd=dd&((torch.arange(112)-j).abs()>1)
    assert abs(coverage(seq.numpy())["blind3"]-dd.float().mean().item())<1.e-6


def test_greedy():
    torch.manual_seed(7)
    base=torch.randn(3,112)
    pair=torch.randn(3,112,112)*.1
    age=torch.randint(0,45,(3,112)).float()
    for k in ("joint","local"):
        assert torch.equal(plan(base,pair,age,k,0)[1],age_plan(base,pair,age,"local",.5)[1])
    assert torch.equal(plan(base,pair,age,"local8",0)[1],age_plan(base,pair,age.clamp_max(8),"local",.5)[1])
    m,seq=plan(base,pair,age,"blind",2)
    assert torch.all(m.sum(1)==14)
    for i in range(3):
        d=missing(age[i:i+1])
        for j,c in enumerate(seq[i]):
            s=base[i]+pair[i,seq[i,:j]].sum(0)+2*base[i].std(unbiased=False)*gain(d)[0]
            s[seq[i,:j]]=-torch.inf
            assert s.argmax()==c
            d=d&((torch.arange(112)-c).abs()>1)


def test_rollout():
    torch.set_num_threads(2)
    torch.manual_seed(2)
    net,head,reader,flow,late=[v.eval() for v in (StudentFlow("a-large",stable=True),Strategy("score"),
                                                   Reader("bfmem"),ColdFlow(),Feedback("plain"))]
    nets=net,head,reader
    x=torch.randn(17,112,112)
    old=scan(nets,flow,late,"a",x,"local",.5)
    g={k:run(nets,flow,late,"a",x,k,2. if k in ("joint","blind") else 0.) for k in ARMS}
    for u,v in zip(g["local"][:3],old[:3]):np.testing.assert_array_equal(u,v)
    xx=x.clone()
    xx[7:]+=3.
    y,u,m,_=run(nets,flow,late,"a",xx,"joint",2.)
    for a,b in zip((y[:7],u[:6],m[:8]),g["joint"][:3]):np.testing.assert_array_equal(a,b[:len(a)])
    rows=inspect(g,x.numpy(),0,None,ARMS)
    summary,paired=summarize(rows+[dict(rows[0],rule="score")],"val")
    assert len(summary)==5 and any(a["method"]=="interaction" for a in paired)
    dev=[dict(case=i,beta=b,utility=1 if b<5 else .98,now=1,late=1,blind3=1/(1+b))
         for i in range(100) for b in (0.,*GRID)]
    assert choose(dev)[0]==2.
