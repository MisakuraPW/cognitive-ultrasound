"""Original frozen acquisition rules, no new fitting or selector search."""
import torch
from .rb_actions import proposals,SETS
from .rb_age import reward
from .rb_blind import plan
from .rb_choose import generator,packed,periodic
from .rb_cover import Sweep
from .rb_density import Rhythm
from .rb_dual_online import OnlineDual
from .fusion_engine import capture_select

POLICIES={
    "direct":[("particles",4071,1977238),("structured",4071,1977236)],
    "classic":[(r,811,j) for r,j in (("fixed",2027611),("cycle",2027611),("reverse",2027611),
        ("random",2027611),("f0",2027611),("geom",2027757),("belief",2027756),("jump_self",2030100))],
    "density":[(r,811,2031720) for r in ("jump","shared","last","mean","particles")],
    "cover":[(r,811,2032735) for r in ("jump","last","particles","update","spread","mixed")],
    "ages":[(r,811,2032949) for r in ("short","long","local")],
    "gaps":[(r,811,2036194) for r in ("blind","joint","local8")],
    "cold":[(r,811,2027813) for r in ("interp","gauss")]}


class PolicyStream(OnlineDual):
    def __init__(self,config,models,reader,device,graph=True):
        self.cfg=config
        g,r=config["group"],config["rule"]
        self.g,self.r=g,r
        self.rank=r in ("belief","geom")
        super().__init__("jumpw" if models is None else "scoref",models,reader,device,False)
        self.learned=g in ("ages","gaps","cold","direct") or self.rank or r=="f0"
        self.graph=graph
        self.adaptive=g=="cover" and r!="jump"
        if self.rank:
            self.history=[torch.zeros_like(self.mask) for _ in range(3)]
            self.phases={k:torch.zeros_like(self.mask) for k in SETS[3:]}
            self.patterns=[{k:periodic(k,j+1,device) for k in SETS[3:]} for j in range(8)]
        if graph:self._capture()

    def _initial(self):
        if self.g=="cold":
            return self.cfg["analytic"](self.y,self.mask,self.cold,self.r)
        return super()._initial()

    def _select(self):
        if self.g=="direct":
            if self.head.selector.mode!=self.r:raise ValueError("head mismatch")
            if not self.graph:return self.head.plan(self.net,self.z)[0]
            return capture_select(*self.head.selector(self.z,None))
        if self.rank:
            f,m=proposals(self.net,self.head,self.z,self.age,self.history,None,self.phases,capture=self.graph)
            i=self.cfg["rank"](f,m).argmax(1)
            return m.gather(1,i[:,None,None].expand(-1,1,112))[:,0]
        if self.r=="f0":return self.net.action(packed(self.net,self.z))
        b,w=self.head.selector(self.z,self.net.scores(packed(self.net,self.z)))
        if self.g=="gaps":return plan(b,w,self.age,self.r,self.cfg["beta"])[0]
        if self.g=="ages":
            b=b+reward(self.age,self.r)*b.std(1,unbiased=False,keepdim=True).clamp_min(1.e-6)*self.cfg["strength"]
        return capture_select(b,w)

    def reset(self,key,delayed=False):
        super().reset(key,delayed)
        if self.g=="cover":self.sweep=Sweep(self.r,self.cfg.get("coef"),self.d)
        if self.g=="density":self.rhythm=Rhythm(self.r,self.cfg["static"])
        if self.r=="random":self.random=generator(self.d,key,"random-set")
        if self.rank:
            self.age.fill_(32)
            for h in self.history:h.zero_()

    def _schedule(self):
        if self.t==0:return self.column%8==(5 if self.r=="jump_self" else 0)
        if self.g=="density":return self.rhythm.action(self.t)
        if self.r=="random":
            idx=torch.randperm(112,generator=self.random,device=self.d)[:14]
            return torch.zeros_like(self.mask).scatter(1,idx[None],True)
        return periodic("jump" if self.r=="jump_self" else self.r,self.t,self.d)

    @torch.no_grad()
    def plan(self):
        if self.rank and self.t:
            for k,m in self.patterns[(self.t-1)%8].items():self.phases[k].copy_(m)
        return super().plan()

    @torch.no_grad()
    def receive(self,indices,samples):
        # Keep sweep history independent of reused capture buffers.
        sweep=self.sweep
        self.sweep=None
        try:result=super().receive(indices,samples)
        finally:self.sweep=sweep
        if self.rank:
            self.age.copy_(torch.where(self.mask,0.,(self.age+1).clamp_max(32)))
            for dst,src in zip(self.history,self.history[1:]+[self.mask]):dst.copy_(src)
        if self.g in ("ages","gaps"):self.age.copy_(torch.where(self.mask,0.,self.age+1))
        if sweep is not None:
            if self.r in ("last","jump"):sweep.observe(self.y,self.mask,None)
            else:sweep.observe(self.y.clone(),self.mask.clone(),self.z.clone())
        if self.g=="density" and self.t>1:self.rhythm.observe(self.y,self.mask,self.z)
        return result
