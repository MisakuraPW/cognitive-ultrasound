"""Single-owner sparse 14-line FP32 stream. No reference files or teacher inference."""
from pathlib import Path
import os
import torch
from .rb_hot import Hot
from .rb_live import input_step,sequence,generator,Reader,Strategy,StudentFlow,load
from .rb_lag import Lag
from .rb_coldflow import ColdFlow
from .provenance import sha256


WEIGHTS={
    "flow.pt":"d62bd15255dc32d4e27ff6c26ab65d921aef239fef78035b94ee3221c67343bd",
    "f0.pt":"e04e178b4f3d2dd8cbb92ae7fc01a80163c626a7474d3b4420db07315298cabd",
    "score.pt":"a5b1014b1acc99bab83fab33fb1614713837d04dc773ab632b8d2187b86a42d3",
    "reader.pt":"7962f0c12602c4ef3b7eadb53f1ca0bb4ac078b677b665c085108ae651af6708",
    "lag.pt":"d24c285800e3273117c428eda35e30c5f37bce85dd9bdde815c52ec984331983"}


def weights(paths,device):
    if not isinstance(paths,dict):paths={key:Path(paths)/key for key in WEIGHTS}
    modules=[ColdFlow(),StudentFlow("a-large",stable=True),Strategy("score"),Reader("bfmem"),Lag(1)]
    for name,module in zip(WEIGHTS,modules,strict=True):
        if sha256(paths[name])!=WEIGHTS[name]:raise ValueError("weight signature: "+name)
        params=load(paths[name])
        module.load_state_dict(params["model"] if name=="f0.pt" else params,strict=True)
        module.to(device).eval().requires_grad_(False)
    return modules


class SparseOnline:
    """reset(seed, delayed) then plan() and receive(indices, values) once per frame.

    indices: sorted 0-based 14-vector on host. values: FP32 [14,112], angle
    then depth, normalized polar samples. Returns durable device [112,112]
    images in depth x angle order. No second output until target 1 at t=2.
    Use the immediate image for both endpoints. No flush measurement.
    """
    @classmethod
    def from_folder(cls,folder,device="cuda",graph=True):
        d=torch.device(device)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32=False
        return cls(weights(folder,d),d,graph)

    def __init__(self,modules,device,graph=True):
        self.flow,net,head,reader,self.lag=modules
        if self.flow.training or self.lag.training:raise ValueError("training mode")
        self.device=device
        self.hot=Hot((net,head,reader),device,graph)
        self.step=None

    def reset(self,seed,delayed=False):
        self.step=0
        self.delayed=delayed
        self.previous=None
        self.pending=None
        self.hot.phase="new"
        self.hot.rng=generator(self.device,seed,"online")
        # Match the historic warm noise offset. This discarded draw carries no data.
        torch.randn(1,2,56,112,generator=self.hot.rng,device=self.device)
        self.cold_rng=generator(self.device,seed,"blind-start")

    @torch.no_grad()
    def plan(self):
        if self.step is None or self.pending is not None:raise RuntimeError("reset or supply previous scan")
        if self.step:
            mask=self.hot.plan()[0]
        else:
            self.hot.mask.copy_((torch.arange(112,device=self.device)%8==0)[None])
            mask=self.hot.mask[0].cpu()
        self.pending=mask.nonzero().flatten()
        if len(self.pending)!=14:raise ValueError("invalid plan")
        return self.pending.clone()

    def _first(self,y):
        h=self.hot
        h.z.copy_(self.flow.draw(y,h.mask,self.cold_rng,"flow"))
        one,w,mu=input_step([],None,h.z,y,h.mask,h.grid)
        img,state=sequence(h.reader,one,None)
        h.hist.zero_()
        h.hist[-1].copy_(torch.stack(w[0]))
        h.prev.copy_(mu)
        h.state.copy_(state)
        h.phase="ready"
        return img[:,0].clone()

    @torch.no_grad()
    def receive(self,indices,values):
        if self.pending is None:raise RuntimeError("plan before measurement")
        ix=torch.as_tensor(indices,device="cpu")
        if ix.dtype not in (torch.int64,torch.int32) or not torch.equal(ix,self.pending):
            raise ValueError("wrong columns or order")
        v=torch.as_tensor(values,device=self.device)
        if v.dtype!=torch.float32 or v.shape!=(14,112):raise ValueError("14 by 112 FP32")
        if not torch.isfinite(v).all():raise ValueError("non-finite measurements")
        y=v.new_zeros(1,112,112)
        y[0].index_copy_(1,self.pending.to(self.device),v.T)
        h=self.hot
        img=self._first(y) if self.step==0 else h.consume(y)
        refined=None
        if self.delayed and self.step:
            if self.previous is not None:
                prev,image,old=self.previous
                low=(y[:,::2]+y[:,1::2])*.5
                b=dict(obs=y,mask=h.mask,innov=(low-old["mu"])*h.mask[:,None],dm=h.prev-old["mu"])
                refined=self.lag(prev,image,old,b)[0]
            # Never alias graph-owned storage or an image owned by the caller.
            self.previous=(h.state.clone(),img.clone(),dict(
                mu=h.prev.clone(),mask=h.mask.clone(),z=h.z.clone(),obs=y))
        self.step+=1
        self.pending=None
        return img[0],refined
