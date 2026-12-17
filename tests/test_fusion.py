import numpy as np
from cognitive_ultrasound.fusion_bench import decide
from cognitive_ultrasound.student_casl import CoarseProfile


def test_screen():
    rows=[dict(steps=s,arm=a,psnr=25+(a!="f0")*(1 if s!=4 else -1))
          for s in [4,16,50] for a in ("f0","score")]
    assert decide(rows)["choice"]==16
    for k in (4,16):
        v=CoarseProfile("coarse",steps=k,dps=k).variant()
        assert v["initial_step"]==450 and v["guidance_steps"]==k

from cognitive_ultrasound.fusion_eval import proxy,population,plan,quality


def test_capturable():
    import torch
    from cognitive_ultrasound.hset import select
    from cognitive_ultrasound.fusion_engine import capture_select
    from cognitive_ultrasound.fusion_bench import fingerprint
    assert fingerprint(__file__)["bytes"]>0
    for b in (1,4):
        s,w=torch.randn(b,112),torch.randn(b,112,112)
        assert torch.equal(select(s,w)[0],capture_select(s,w))


def test_final_lock_and_full_length(tmp_path):
    import pytest
    from cognitive_ultrasound.fusion_final import contract, check_choice, sparse, SHA, CHOICE
    if CHOICE is None:
        with pytest.raises(ValueError,match="disabled"):
            contract(tmp_path,tmp_path)
    with pytest.raises(ValueError):
        check_choice("score","0"*64,"1"*64)
    check_choice("score",SHA,"1"*64)
    x=np.ones((91,112,112,1),np.float32)
    m=np.zeros((91,112),bool)
    m[:,::8]=True
    assert sparse(x,m).shape==x.shape and sparse(x,m).sum()==91*14*112
    m[-1,2]=True
    with pytest.raises(ValueError):
        sparse(x,m)


def test_historical_excludes_shared_cold():
    import numpy as np
    from cognitive_ultrasound.fusion_final import historical
    a=np.zeros((3,112),bool)
    a[:,:14]=True
    b=a.copy()
    b[1:]=np.roll(b[1:],9,axis=1)
    r=dict(cold_s=2.,replay_s=1.,stream_s=.3,warm_action_s=[.005,.007],
           references=dict(native=dict(warm_action_s=[.15,.17])))
    info=historical(r,a,b,a)
    assert info["native_overlap"]==14 and info["f0_overlap"]==5
    np.testing.assert_allclose([info["f0_warm_action_s"],info["native_warm_action_s"]],[.006,.16])


def test_causal_online_and_reset():
    from test_hset import setup
    from cognitive_ultrasound.fusion_online import OnlinePlanner,acquire
    from cognitive_ultrasound.hset_train import rollout,Strategy
    from cognitive_ultrasound.fusion_train import Fusion
    import torch,pytest
    _,items,model,p=setup()
    x=items[0][0]
    init=[q[:1] for q in items[1:4]]
    head=Strategy("score").eval()
    for h in (head,Fusion(head.state_dict(),p,True).eval()):
        planner=OnlinePlanner(model,h,p)
        m,_,_,states=acquire(planner,x,init,"test",audit=True)
        z,a,_=rollout(model,h,x,init,"test",p)
        assert np.array_equal(m,a.numpy()) and torch.equal(z[:-1],torch.cat(states[1:]))
        changed=x.masked_fill(~a[:,None],1e6)
        assert np.array_equal(m,acquire(planner,changed,init,"test")[0])
        with pytest.raises(ValueError):
            planner.update(x[:1],~m[-1])


def test_external_masks(tmp_path):
    import pytest
    from cognitive_ultrasound.fusion_quick import supplied,paired,digest,sha256,atomic_json
    p=tmp_path/"masks"/"video.npz"
    p.parent.mkdir()
    m=np.zeros((5,112),bool)
    m[:,::8]=True
    np.savez(p,mask=m)
    r=dict(git="a"*40,config="b"*64,weights="c"*64,shared=digest({}),case="video.hdf5",
           source="cold",seed=44,sha256=sha256(p))
    atomic_json(p.with_suffix(".json"),r)
    args=(tmp_path,"video.hdf5","cold",{},m,dict(mask=m[0],seed=44))
    assert np.array_equal(supplied(*args)[0],m)
    m[1,0]=False
    np.savez(p,mask=m)
    with pytest.raises(ValueError):
        supplied(*args)
    atomic_json(p.with_suffix(".json"),dict(r,sha256=sha256(p)))
    with pytest.raises(ValueError):
        supplied(*args)
    rows=[dict(case=0,arm=str(i),steps=k,psnr=i,ssim=i,mae=i,unobserved_mae=i) for k in (16,50) for i in range(5)]
    assert len(paired(rows))==20


def test_subsample_keeps_original_ids(tmp_path):
    from cognitive_ultrasound.fusion_quick import subset,atomic_json
    import pytest
    f=tmp_path/"ids.json"
    atomic_json(f,[63,0,21])
    assert subset(64,f)==[63,0,21] and subset(64)==list(range(64))
    with pytest.raises(ValueError):
        subset(64,f,True)
    for x in ([],[3],[0,0],[-1,0],[0,64],[True,3],[2.5,0],["1",3],{"ids":[1,2]}):
        atomic_json(f,x)
        with pytest.raises(ValueError):
            subset(64,f)


def test_anonymous_rank():
    import math
    from cognitive_ultrasound.belief_fusion import ranks
    ids=np.random.default_rng(1).random((40,112)).argsort(1)[:,:14]
    m=np.zeros((len(ids),112),bool)
    np.put_along_axis(m,ids,True,axis=1)
    got=ranks(m)
    assert got.nbytes==8*len(ids)
    for i,row in enumerate(ids):
        assert int(got[i])==sum(math.comb(j,k+1) for k,j in enumerate(sorted(row)))


def test_pair_isolation_and_gradient():
    from test_hset import setup
    from cognitive_ultrasound.hset import Strategy
    from cognitive_ultrasound.fusion_train import Fusion,inputs,train_step
    import torch
    z,items,model,p=setup()
    old=Strategy("score")
    base=old.plan(model,z)
    zz=z.clone()
    zz[:,:,:,::2]=z[:,[1,0,3,2],:,::2]
    for emp in (False,True):
        torch.manual_seed(101)
        h=Fusion(old.state_dict(),p,emp)
        m,plan=h.plan(model,z)
        assert torch.equal(m,base[0])
        for a,b in zip(plan,base[1]):
            assert torch.equal(a,b)
        q=inputs(z,p.float(),emp)
        for a,b in zip(q,inputs(z[:,[3,2,1,0]],p.float(),emp)):
            torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)
        y=inputs(zz,p.float(),emp)
        assert torch.allclose(q[1],y[1],atol=1e-5) != emp
        items[-1][1]=7
        v=train_step(model,h,items,p,3107,0,1)
        assert v.isfinite() and all(a.grad is None for a in model.parameters())
        assert all(a.weight.grad.abs().sum()>0 for a in (h.line[-1],h.pair[-1]))
        items[0][1,7:]+=100
        h.zero_grad()
        assert v==train_step(model,h,items,p,3107,0,1)


def test_held_and_proxy():
    _,full,_=plan()
    dev,held=population(full)
    assert len(held)==160 and len(dev)==64 and not set(held)&set(full[:204]+full[-64:])
    x=np.random.default_rng(2).normal(size=(9,112,112,1)).astype("f")
    m=np.zeros((9,112),bool)
    m[:,::8]=True
    y=x.copy()
    y[0,:,1::8]+=9
    p=np.eye(112)*.9
    np.testing.assert_array_equal(proxy(x,m,p),proxy(y,m,p))
    r=quality(x,dict(images=x,masks=m))
    assert r.shape==(8,4) and (r[:,1]==1).all()
