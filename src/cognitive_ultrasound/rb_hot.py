"""Causal FP32 planner and reconstruction graphs for a single streaming video."""
import torch
from .rb_choose import depth_grid,packed,input_step,sequence,generator,tick,process_noise
from .rb_live import from_cold
from .fusion_engine import capture_select


class Hot:
    """One owner, one sequence in flight. Return independent, durable frame tensors."""
    @torch.no_grad()
    def __init__(self,nets,device,graph=True):
        net,head,reader=nets
        if any(m.training for m in nets) or reader.arm!="bfmem":raise ValueError("frozen BFmem required")
        if graph and device.type!="cuda":raise ValueError("CUDA required")
        self.device=device
        self.net,self.head,self.reader=nets
        self.grid=depth_grid(device)
        self.z=torch.zeros(1,4,56,112,device=device)
        self.hist=torch.zeros(2,4,1,56,112,device=device)
        self.prev=torch.zeros(1,56,112,device=device)
        self.state=torch.zeros(1,16,56,112,device=device)
        self.obs=torch.zeros(1,112,112,device=device)
        self.mask=(torch.arange(112,device=device)[None]%8==0)
        self.eps=torch.zeros_like(packed(net,self.z))
        self.graph=graph
        self.capture_s=0.
        self.phase="new"
        if graph:self.capture()

    def _plan(self):
        b,w=self.head.selector(self.z,self.net.scores(packed(self.net,self.z)))
        return capture_select(b,w)

    def _update(self):
        z=self.head.assimilate(self.net,self.z,self.obs,self.mask,self.eps,None)
        history=[tuple(frame.unbind(0)) for frame in self.hist.unbind(0)]
        data,w,prev=input_step(history,self.prev,z,self.obs,self.mask,self.grid)
        img,state=sequence(self.reader,data,self.state)
        new=torch.stack([torch.stack(f) for f in w[-2:]])
        # Graph-local outputs must be computed before any persistent buffer is overwritten.
        self.z.copy_(z)
        self.hist.copy_(new)
        self.prev.copy_(prev)
        self.state.copy_(state)
        return img[:,0]

    def capture(self):
        d=self.device
        begin=tick(d)
        s=torch.cuda.Stream(device=d)
        s.wait_stream(torch.cuda.current_stream(d))
        with torch.cuda.stream(s):
            for _ in range(4):
                self._plan()
                self._update()
            self.select_graph=torch.cuda.CUDAGraph()
            self.read_graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.select_graph,stream=s):
                self.proposal=self._plan()
            with torch.cuda.graph(self.read_graph,stream=s):
                self.frame=self._update()
            self.select_graph.replay()
            self.read_graph.replay()
        torch.cuda.current_stream(d).wait_stream(s)
        self.capture_s=tick(d)-begin

    @torch.no_grad()
    def start(self,name,initial):
        self.rng=generator(self.device,name,"online")
        self.z.copy_(from_cold(self.net,initial,self.rng))
        m,y=initial[1:]
        data,w,prev=input_step([],None,self.z,y,m,self.grid)
        img,h=sequence(self.reader,data,None)
        self.hist.zero_()
        self.hist[-1].copy_(torch.stack(w[0]))
        self.prev.copy_(prev)
        self.state.copy_(h)
        self.phase="ready"
        return img[:,0].clone()

    @torch.no_grad()
    def plan(self):
        if self.phase!="ready":raise RuntimeError("need initial or next measurement")
        if self.graph:
            self.select_graph.replay()
            self.mask.copy_(self.proposal)
        else:self.mask.copy_(self.head.plan(self.net,self.z)[0])
        self.phase="measuring"
        return self.mask.to("cpu",copy=True)

    @torch.no_grad()
    def consume(self,obs):
        if self.phase!="measuring":raise RuntimeError("no pending action")
        if obs.shape!=self.obs.shape or obs.dtype!=torch.float32:raise ValueError("measurement")
        self.obs.copy_(torch.where(self.mask[:,None],obs,0.))
        self.eps.copy_(process_noise(self.net,packed(self.net,self.z),self.rng))
        if self.graph:
            self.read_graph.replay()
            img=self.frame
        else:img=self._update()
        self.phase="ready"
        return img.clone()
