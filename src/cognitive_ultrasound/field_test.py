"""Paired full-video test on the existing sparse-stream-v1 timing boundary."""
import gc
import hashlib
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .field_data import sha,log
from .field_mechanism import read,write_json,write_rows
from .field_model import PARTICLES, H, W, LINES
from .field_steps import clone_group,copy_group,assert_close


class Online:
    def __init__(self,net,device,capture=False):
        self.net=net
        self.d=device
        self.spec=spec=net.spec
        self.y=torch.zeros(1,spec.height,spec.width,device=device)
        self.m=net.policy.cold_mask.clone()
        self.eps=torch.zeros(1,spec.particles,2,net.flow.d,spec.bins,spec.width,device=device)
        self.picks=torch.zeros(1,spec.particles,device=device,dtype=torch.long)
        self.graphs={}
        self.t=self.pending=None
        b,s,*_=net.receive(self.y,self.m,None,None,self.eps,self.picks,False)
        self.b,self.s=clone_group(b),clone_group(s)
        if capture:
            self.capture()

    def update(self,key):
        cold=key=="cold"
        b,s,late,_,_=self.net.receive(self.y,self.m,None if cold else self.b,None if cold else self.s,
                                      self.eps,self.picks,key=="lag")
        copy_group(self.b,b)
        copy_group(self.s,s)
        return late

    def select(self):
        self.m.copy_(self.net.policy.choose(self.b)[0])

    def capture(self):
        # Caller has selected a non-default stream.
        for _ in range(3):
            for key in ("cold","warm","lag"):
                self.update(key)
                self.select()
        for key in ("cold","warm","lag","choose"):
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=torch.cuda.current_stream(self.d)):
                v=self.select() if key=="choose" else self.update(key)
            self.graphs[key]=(g,v)

    def reset(self,name,delay):
        self.t,self.pending,self.delay=0,None,delay
        self.rng=torch.Generator(device=self.d).manual_seed(
            int(hashlib.sha256(("field/v1/"+name).encode()).hexdigest()[:15],16))
        self.hi=torch.Generator(device=self.d).manual_seed(self.rng.initial_seed()+1) if self.net.flow.d==2 else None

    def plan(self):
        if self.pending is not None or self.t is None:
            raise RuntimeError("measurement pending or reset required")
        if not self.t:
            self.m.copy_(self.net.policy.cold_mask)
        elif self.graphs:
            self.graphs["choose"][0].replay()
        else:
            self.select()
        self.pending=self.m[0].cpu().nonzero().flatten()
        if len(self.pending)!=self.spec.lines:
            raise RuntimeError("invalid budget")
        return self.pending.clone()

    def receive(self,ix,values):
        if self.pending is None or not torch.equal(self.pending,ix):
            raise RuntimeError("unplanned measurement")
        if values.dtype!=torch.float32 or values.shape!=(self.spec.lines,self.spec.height) or not torch.isfinite(values).all():
            raise ValueError("invalid sparse data")
        self.y.zero_()
        self.y[0].index_copy_(1,ix.to(self.d),values.T)
        self.picks.random_(0,self.spec.particles,generator=self.rng)
        self.eps[:,:,:,0].normal_(generator=self.rng)
        if self.hi is not None:
            self.eps[:,:,:,1].normal_(generator=self.hi)
        key="cold" if not self.t else ("lag" if self.delay and self.t>=2 else "warm")
        if self.graphs:
            g,back=self.graphs[key]
            g.replay()
        else:
            back=self.update(key)
        self.t+=1
        self.pending=None
        return self.s.image[0].clone(),None if back is None else back[0].clone()


def check(api,eager,video):
    from .rb_dual_time import samples
    for mode in (True,False):
        m,x,y,*_=samples(api,video,"check",mode)
        other,u,v,*_=samples(eager,video,"check",mode)
        np.testing.assert_array_equal(m,other)
        assert_close((x,*api.b,*api.s),(u,*eager.b,*eager.s))
        if mode:
            assert_close((y,),(v,))


def passes(api,x,name,i):
    from .rb_dual_time import samples
    timing={}
    baseline=None
    for key in (("now","late") if i%2==0 else ("late","now")):
        m,y,back,dt,wall=samples(api,x,name,key=="late")
        if not np.isfinite(dt).all() or wall<=0 or not (m.sum(1)==LINES).all():
            raise ValueError("timing or budget")
        if baseline is not None:
            np.testing.assert_array_equal(m,baseline[0])
            if not torch.equal(y,baseline[1]):
                raise ValueError("unexpected delayed feedback")
        baseline=(m,y)
        if key=="late":
            if not torch.equal(back[[0,-1]],y[[0,-1]]):
                raise ValueError("delay boundary")
            late=back
        timing[key]=dict(dt=dt.tolist(),wall=wall)
    return m,y.cpu().numpy(),late.cpu().numpy(),timing


def score_case(dst,signature,i,target,m,now,late,times):
    from .rb_testbank import evaluate
    rows=[]
    for key,display in (("now",now),("late",late)):
        stats={k:(v.item() if isinstance(v,np.generic) else v) for k,v in
               evaluate(target,display,m,display[0]).items()}
        dt=np.array(times[key]["dt"])
        rows.append(dict(case=i,mode=key,wait_frames=int(key=="late"),
                         wall_s=times[key]["wall"],cold_ms=dt[0,1],first_warm_ms=dt[1,1],
                         decision_ms=dt[2:,0].mean(),steady_ms=dt[2:,1].mean(),**stats))
    # Masks suffice for coverage/repetition analyses. Never export patient images.
    write_json(dst,dict(signature=signature,rows=rows,times=times,
                        mask_bits=np.packbits(m,axis=1).tobytes().hex()))


@torch.no_grad()
def test(out,model,device,data,names,lengths,selected,signature):
    from .rb_dual_time import summarize
    begin=time.monotonic()
    model.eval().requires_grad_(False)
    ref=Online(model,device)
    test_video=torch.from_numpy(read(data/"val"/names["val"][0])[:17]).to(device)
    try:
        api=Online(model,device,True)
        check(api,ref,test_video)
        runtime="cuda-graph"
    except (RuntimeError,AssertionError) as e:
        # Never report graph numbers as comparable if its replay failed.
        log("ONLINE_EAGER_ONLY",error=str(e)[:320])
        api=ref
        runtime="eager"
    gc.collect()
    card=torch.cuda.get_device_name()
    test_sig=f"{signature}/{selected['sha256']}/{runtime}/{card}"
    dest=out/"test-cases"
    dest.mkdir(exist_ok=True)
    pending=deque()
    log("TEST_START",checkpoint=selected,card=card,online=runtime)
    completed=0
    with ThreadPoolExecutor(2) as pool:
        for i,name in enumerate(names["test"]):
            dst=dest/f"{i:04d}.json"
            if dst.exists():
                record=json.loads(dst.read_text())
                if record["signature"]!=test_sig:
                    raise ValueError("test resume mismatch")
            else:
                x=read(data/"test"/name)
                if len(x)!=lengths["test"][i]:
                    raise ValueError("wrong video length")
                q=passes(api,torch.from_numpy(x).to(device),name,i)
                pending.append(pool.submit(score_case,dst,test_sig,i,x,*q))
                completed+=1
            if len(pending)>3:
                pending.popleft().result()
            if (i+1)%25==0:
                log("TEST_PROGRESS",done=i+1,new=completed,sec=round(time.monotonic()-begin,1))
        for f in pending:
            f.result()
    cases=[json.loads((dest/f"{i:04d}.json").read_text()) for i in range(len(names["test"]))]
    rows=[r for c in cases for r in c["rows"]]
    write_rows(out/"test-cases.csv",rows)
    timing=summarize(cases,False)
    write_rows(out/"timings.csv",timing)
    metrics={}
    for key in ("now","late"):
        rs=[row for row in rows if row["mode"]==key]
        if ([r["frames"] for r in rs]!=lengths["test"] or
                any(r["lines"]!=LINES or r["projection"] for r in rs)):
            raise ValueError("incomplete test")
        v={k:float(np.mean([r[k] for r in rs])) for k in rs[0]
           if k.startswith(("all_","lag1_","tail_","warm_")) or k=="cold_psnr"}
        v.update({t["metric"]:float(t["mean"]) for t in timing if t["mode"]==key})
        v["fps"]=next(float(t["fps"]) for t in timing if t["mode"]==key)
        metrics[key]=v
    result=dict(signature=test_sig,checkpoint=selected,device=card,online=runtime,
                cases=len(cases),frames=sum(lengths["test"]),timing="sparse-stream-v1",
                budget=LINES,projection=0,metrics=metrics,case_sha256=sha(out/"test-cases.csv"))
    write_json(out/"test.json",result)
    return result
