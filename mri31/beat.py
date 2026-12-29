"""Plan complete cine sweeps from immutable, already acquired multi-coil data."""
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .cycle import Trace, measured, noise_stream, mixed_precision
from .network import greedy


@dataclass(frozen=True)
class BeatBudget:
    w: int
    r: int

    def __post_init__(self):
        if type(self.w) is not int or self.w < 16 or type(self.r) is not int or self.r not in (16,8,4):
            raise ValueError('beat protocol requires width >=16 and total R=16,8,4')

    protocol = 'beat'

    @property
    def beats(self):
        return 16//self.r

    def endpoint(self, beat):
        if type(beat) is not int or not 1 <= beat <= self.beats:
            raise ValueError('invalid beat endpoint')
        return (self.w*beat+15)//16

    @property
    def k(self):
        return self.endpoint(self.beats)

    @property
    def acs(self):
        return self.endpoint(1)

    def center(self,b,dev):
        start = self.w//2-self.acs//2
        j = torch.arange(self.w,device=dev)
        return ((j>=start)&(j<start+self.acs)).expand(b,-1)

    def info(self):
        return dict(protocol=self.protocol,R=self.r,ky=self.w,lines=self.k,acs=self.acs,
                    actual_R=self.w/self.k,beats=self.beats,
                    cumulative=[self.endpoint(i+1) for i in range(self.beats)])


class Step(NamedTuple):
    # Policy may see this next endpoint only, never the final stopping budget.
    acs: int
    k: int


class CyclePolicy(nn.Module):
    """Retain Wide's per-phase set interactions. Add phase-specific context
    from all known lines, with periodic time but nonperiodic ky padding."""
    def __init__(self, wide, d=32):
        super().__init__()
        self.wide = wide
        self.local = nn.Sequential(nn.Conv2d(10,d,(1,5),padding=(0,2)),nn.SiLU(),
                                   nn.Conv2d(d,d,(1,5),padding=(0,2)),nn.SiLU())
        self.temporal = nn.Conv2d(d,d,(3,1),padding=(1,0),padding_mode='circular')
        self.fuse = nn.Sequential(nn.Conv2d(4*d,d,(1,5),padding=(0,2)),nn.SiLU(),
                                  nn.Conv2d(d,1,1))

    @staticmethod
    def features(obs,mask):
        t,b,c,h,w = obs.shape
        # No image reference, per-video statistics or unmeasured values.
        mag = measured(obs,mask).abs().square().sum(2)
        bins = F.adaptive_avg_pool2d(mag.flatten(0,1)[:,None],(8,w))
        bins = torch.log1p(20*bins.sqrt()).reshape(t,b,8,w)
        pos = (torch.arange(w,device=obs.device)-w//2)/(w/2)
        return torch.cat((bins,mask[:,:,None].float(),pos.expand(t,b,1,w)),2).permute(1,2,0,3)

    def context(self,features):
        a = self.local(features)
        near = F.silu(self.temporal(a))
        global_line = a.mean(2,keepdim=True).expand_as(a)
        # Interaction allows distant ky to see differences in phase evidence.
        summary = a.mean(3,keepdim=True).expand_as(a)
        return self.fuse(torch.cat((a,near,global_line,summary+global_line.mean(3,keepdim=True)),1))[:,0]

    def scores(self,ev,ctr,meta,context=None):
        u,p = self.wide(ev.previous,ev.visible,ctr,meta,ev.step,True,True,True,acquired=ev.known)
        if context is None:
            context = self.context(ev.features)
        return u+context[:,ev.phase].float(),p


@dataclass
class BeatDecision:
    phase: int
    sweep: int
    previous: object
    visible: torch.Tensor
    known: torch.Tensor
    step: Step
    features: torch.Tensor
    chosen: torch.Tensor = None

    def scores(self,net,ctr,meta,budget):
        # Rebuild trainable graph from frozen observation features after no_grad rollout.
        return net.policy.scores(self,ctr,meta)


@torch.no_grad()
def plan(net,obs,known,meta,budget,seed,sweep,probe=None):
    """One synchronous decision. Inputs contain no later measurements."""
    t,b,_,_,w = obs.shape
    ctr = budget.center(b,obs.device)
    left,right = budget.endpoint(sweep+1),budget.endpoint(sweep+2)
    if (t<2 or w!=budget.w or known.shape!=(t,b,w) or known.dtype!=torch.bool
            or (known.sum(-1)!=left).any() or (ctr&~known).any()):
        raise ValueError('bad planning snapshot')
    obs = measured(obs,known)
    features = net.policy.features(obs,known)
    saved = None
    delta = torch.zeros_like(known)
    with mixed_precision(obs):
        context = net.policy.context(features)
        # Independently encode each returned phase. Use its one-phase forecast
        # only for the corresponding cyclic successor, including last -> zero.
        # No recurrent scan origin; every score sees the same completed tape.
        for j,eps in enumerate(noise_stream(obs,seed)):
            old,_,_ = net.update(None,obs[j],known[j],ctr,eps)
            i = (j+1)%t
            event = BeatDecision(i,sweep,old,obs[i],known[i],Step(budget.acs,right),features)
            u,p = net.policy.scores(event,ctr,meta,context)
            chosen = greedy(u,p,known[i],right,left)
            delta[i] = chosen & ~known[i]
            if probe==(sweep,i):
                event.chosen = chosen
                saved = event
    if (delta&known).any() or (delta.sum(-1)!=right-left).any():
        raise RuntimeError('invalid batch of new lines')
    return delta,saved


@torch.no_grad()
def acquire_beats(net,y,meta,budget,seed,probe=None,override=None,reference=None):
    """Simulator. Sweep 0 chooses physical batch 2. Prefix interventions
    branch from an already sealed plan, never from its returned measurements."""
    t,b,_,_,w = y.shape
    n = budget.beats-1
    if w!=budget.w or t<2 or not isinstance(net.policy,CyclePolicy):
        raise ValueError('expected a cycle policy and matching cine')
    if probe is not None and not (0<=probe[0]<n and 0<=probe[1]<t):
        raise ValueError('not a learnable decision')
    if (override is not None and probe is None) or (reference is not None and override is None):
        raise ValueError('missing intervention')
    known = budget.center(b,y.device)[None].expand(t,-1,-1).clone()
    seq = []
    saved = None
    for sweep in range(n):
        if reference is not None and sweep<=probe[0]:
            delta = reference.peripheral[sweep].clone()
            event = reference.probe if sweep==probe[0] else None
        else:
            delta,event = plan(net,measured(y,known),known,meta,budget,seed,sweep,probe)
        if event is not None:
            saved = event
            if override is not None:
                i=probe[1]
                if (event.phase!=i or event.sweep!=sweep or not torch.equal(event.known,known[i])
                        or override.dtype!=torch.bool or override.shape!=known[i].shape
                        or (known[i]&~override).any() or (override.sum(-1)!=budget.endpoint(sweep+2)).any()):
                    raise ValueError('invalid intervention')
                delta[i]=override & ~known[i]
        seq.append(delta)
        known=known|delta
    return Trace(known,seq,saved)


def prefix(trace,budget):
    if len(trace.peripheral)<budget.beats-1:
        raise ValueError('incomplete trajectory')
    t,b,w=trace.mask.shape
    steps=trace.peripheral[:budget.beats-1]
    mask=budget.center(b,trace.mask.device).expand(t,b,w).clone()
    for step in steps:
        mask |= step
    if w!=budget.w or (mask.sum(-1)!=budget.k).any():
        raise ValueError('wrong prefix budget')
    return Trace(mask,steps)
