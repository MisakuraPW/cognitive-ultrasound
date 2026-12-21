"""Single-owner sparse Dual deployment. No cold archive, simulator or labels."""
import torch
from .rb_dual import State
from .rb_cover import Sweep
from .rb_age import reward
from .fusion_engine import capture_select
from .predict_core import generator,packed,process_noise,tick

ARMS=("scoref","localf","jumpw","jumpf","lastw","lastf","spreadf")


class OnlineDual:
    """reset(video_key, delayed); then plan() -> receive(ordered_indices, samples).

    CPU indices use ascending zero-based angle, samples are [14,112] FP32.
    Output is an owned device image followed by an optional t-1 image.
    Never replace the first or last displayed image.
    """
    @torch.no_grad()
    def __init__(self,arm,models,reader,device,graph=True):
        self.arm,self.reader,self.d,self.graph=arm,reader,device,graph
        self.fm=arm.endswith("f")
        if (arm not in ARMS or self.fm!=(models is not None) or
            reader.mode not in (("predict","carry","w") if self.fm else ("w",)) or reader.training):
            raise ValueError("model contract")
        if self.fm:
            self.flow,self.net,self.head=models[:3]
            if any(m.training for m in models[:3]):raise ValueError("training")
        self.coef=models[3] if arm=="spreadf" else None
        self.learned=arm in ("scoref","localf")
        self.adaptive=arm in ("lastw","lastf","spreadf")
        self.column=torch.arange(112,device=device)[None]
        self.mask=self.column%8==0
        self.age=torch.zeros(1,112,device=device)
        self.y=torch.zeros(1,112,112,device=device)
        self.z=torch.zeros(1,4,56,112,device=device) if self.fm else None
        if self.fm:self.eps=torch.zeros_like(packed(self.net,self.z))
        state=reader(self.y,self.mask,self.z,None,False)[0]
        self.s=type(state)(*(v.clone() for v in state))
        self.t=None
        self.capture_s=0.
        if graph:self._capture()

    def _select(self):
        b,w=self.head.selector(self.z,self.net.scores(packed(self.net,self.z)))
        if self.arm=="localf":
            b=b+.5*b.std(1,unbiased=False,keepdim=True).clamp_min(1.e-6)*reward(self.age,"local")
        return capture_select(b,w)

    def _update(self,back):
        z=None
        if self.fm:
            z=self.head.assimilate(self.net,self.z,self.y,self.mask,self.eps,None)
        new,u,_,_=self.reader(self.y,self.mask,z,self.s,delayed=back)
        if self.fm:self.z.copy_(z)
        # The reader stores the mask by reference. State buffers must never
        # alias measurement scratch, caller images or the next graph's outputs.
        for dst,src in zip(self.s,new):
            if src is not dst:dst.copy_(src)
        return u

    def _capture(self):
        if self.d.type!="cuda":raise ValueError("CUDA device required")
        d=self.d
        start=tick(d)
        stream=torch.cuda.Stream(device=d)
        stream.wait_stream(torch.cuda.current_stream(d))
        self.graphs={}
        with torch.cuda.stream(stream):
            for _ in range(4):
                if self.learned:self._select()
                self._update(False)
                self._update(True)
            if self.learned:
                self.select=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.select,stream=stream):
                    self.proposal=self._select()
                self.select.replay()
            for lag in (False,True):
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):
                    out=self._update(lag)
                self.graphs[lag]=(g,out)
                g.replay()
        torch.cuda.current_stream(d).wait_stream(stream)
        self.capture_s=tick(d)-start

    def reset(self,key,delayed=False):
        self.t=0
        self.delayed=delayed
        self.pending=None
        self.age.zero_()
        if self.fm:
            self.rng=generator(self.d,key,"online")
            torch.randn(1,2,56,112,device=self.d,generator=self.rng)
            self.cold=generator(self.d,key,"blind-start")
        self.sweep=None
        if self.adaptive:self.sweep=Sweep("spread" if self.arm=="spreadf" else "last",self.coef,self.d)

    def _initial(self):
        return self.flow.draw(self.y,self.mask,self.cold,"flow")

    def _schedule(self):
        return self.column%8==3*self.t%8

    @torch.no_grad()
    def plan(self):
        if self.t is None or self.pending is not None:raise RuntimeError("reset or consume first")
        if self.sweep is not None:
            m=self.sweep.action(self.t)
        elif self.learned and self.t:
            if self.graph:
                self.select.replay()
                m=self.proposal
            else:m=self._select()
        else:m=self._schedule()
        self.mask.copy_(m)
        self.pending=self.mask[0].cpu().nonzero().flatten()
        if len(self.pending)!=14:raise ValueError("budget")
        return self.pending.clone()

    @torch.no_grad()
    def receive(self,indices,samples):
        if self.t is None or self.pending is None:raise RuntimeError("plan first")
        ix=torch.as_tensor(indices,device="cpu")
        if ix.dtype not in (torch.int32,torch.int64) or not torch.equal(ix,self.pending):raise ValueError("angle order")
        v=torch.as_tensor(samples,device=self.d)
        if v.dtype!=torch.float32 or v.shape!=(14,112) or not torch.isfinite(v).all():raise ValueError("samples")
        self.y.zero_()
        self.y[0].index_copy_(1,self.pending.to(self.d),v.T)
        if self.arm=="localf":
            self.age.copy_(torch.where(self.mask,0.,self.age+1))
        u=None
        if self.t==0:
            if self.fm:self.z.copy_(self._initial())
            s=self.reader(self.y,self.mask,self.z,None,False)[0]
            for dst,src in zip(self.s,s):dst.copy_(src)
        else:
            if self.fm:self.eps.copy_(process_noise(self.net,packed(self.net,self.z),self.rng))
            back=self.t>=2 and self.delayed
            if self.graph:
                g,u=self.graphs[back]
                g.replay()
            else:u=self._update(back)
        if self.sweep is not None:
            if self.arm=="spreadf":
                self.sweep.observe(self.y.clone(),self.mask.clone(),self.z.clone())
            else:self.sweep.observe(self.y,self.mask,None)
        self.t+=1
        self.pending=None
        return self.s.image[0].clone(),None if u is None else u[0].clone()
