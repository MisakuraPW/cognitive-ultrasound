"""One causal video at a time. Only a sparse frame and the executed action cross the API."""
import numpy as np
import torch
from .hset_train import from_cold
from .predict_core import process_noise,packed,generator,tick
from .fusion_engine import capture_select


class OnlinePlanner:
    """Inputs on the model device, one sequence owner per instance. Outputs on CPU."""
    def __init__(self,model,head,p,graph=False):
        self.model=model
        self.head=head
        self.p=p
        self.device=p.device
        self.capture_s=0.
        self.graph=None
        self.state=None
        if model.training or getattr(head,"training",False):
            raise ValueError("eval mode required")
        if graph:
            if self.device.type!="cuda" or getattr(head,"selector",None) is None:
                raise ValueError("CUDA and a score-family selector required")
            self._capture()

    def _step(self,z,obs,mask,noise):
        z=self.head.assimilate(self.model,z,obs,mask,noise,self.p)
        if hasattr(self.head,"logits"):
            b,w=self.head.logits(self.model,z)
        else:
            b,w=self.head.selector(z,self.model.scores(packed(self.model,z)))
        return z,capture_select(b,w)

    @torch.no_grad()
    def _capture(self):
        d=self.device
        start=tick(d)
        stream=torch.cuda.Stream(device=d)
        stream.wait_stream(torch.cuda.current_stream(d))
        with torch.cuda.stream(stream):
            z=torch.zeros(1,4,56,112,device=d)
            y=torch.zeros(1,112,112,device=d)
            h=torch.arange(112,device=d)[None]%8==0
            self.buffers=(z,y,h,torch.zeros_like(packed(self.model,z)))
            for _ in range(4):
                self._step(*self.buffers)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                self.result=self._step(*self.buffers)
            self.graph.replay()
        torch.cuda.current_stream(d).wait_stream(stream)
        self.capture_s=tick(d)-start

    def _publish(self,mask):
        value=mask[0].cpu().numpy().copy()
        if value.shape!=(112,) or value.dtype!=bool or value.sum()!=14:
            raise ValueError("invalid action")
        self.expected=value
        return value.copy()

    @torch.no_grad()
    def start(self,name,cold_pair,cold_mask,cold_obs):
        self.rng=generator(self.device,name,"online")
        self.state=from_cold(self.model,(cold_pair,cold_mask,cold_obs),self.rng)
        return self._publish(self.head.plan(self.model,self.state)[0])

    @torch.no_grad()
    def update(self,measurement,executed):
        """measurement is [1,112,112], executed is a host bool vector of length 112."""
        if self.state is None or not np.array_equal(executed,self.expected):
            raise ValueError("out-of-order measurement")
        if measurement.shape!=(1,112,112) or measurement.dtype!=torch.float32 or measurement.device!=self.device:
            # CUDA without an explicit index denotes the current device.
            if not (measurement.shape==(1,112,112) and measurement.dtype==torch.float32 and
                    self.device.type=="cuda" and self.device.index is None and measurement.is_cuda and
                    measurement.get_device()==torch.cuda.current_device()):
                raise ValueError("measurement contract")
        mask=torch.as_tensor(self.expected[None],device=self.device)
        obs=measurement.masked_fill(~mask[:,None],0)
        eps=process_noise(self.model,packed(self.model,self.state),self.rng)
        if self.graph is None:
            self.state=self.head.assimilate(self.model,self.state,obs,mask,eps,self.p)
            action=self.head.plan(self.model,self.state)[0]
        else:
            for dst,src in zip(self.buffers,(self.state,obs,mask,eps)):
                dst.copy_(src)
            self.graph.replay()
            self.state,action=self.result
        return self._publish(action)

    def snapshot(self):
        return self.state.detach().clone()


def acquire(planner,x,init,name,audit=False):
    d=planner.device
    start=tick(d)
    h=planner.start(name,*init)
    masks=[init[1][0].cpu().numpy(),h]
    times=[(tick(d)-start)*1000]
    snapshots=[planner.snapshot()] if audit else []
    for t in range(1,len(x)-1):
        obs=x[t:t+1].masked_fill(~torch.as_tensor(h[None,None],device=d),0)
        begin=tick(d)
        h=planner.update(obs,h)
        times.append((tick(d)-begin)*1000)
        masks.append(h)
        if audit:
            snapshots.append(planner.snapshot())
    wall=tick(d)-start
    if not torch.isfinite(planner.state).all():
        raise FloatingPointError("online state")
    return np.stack(masks),np.array(times),dict(stream_s=wall,action_ms=np.mean(times[1:]),
        p95_ms=np.quantile(times[1:],.95),capture_s=planner.capture_s,graph=planner.graph is not None),snapshots
