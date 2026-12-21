"""Causal density transport with guaranteed coverage on aligned 16-frame blocks."""
from collections import deque
import numpy as np
import torch
from .rb_risk import features,predict,ARMS
from .rb_density import kernel,transform,rms
from .rb_choose import coverage

RULES=("score","jump","last","particles","update","spread","mixed")


def pair_maps(r):
    """Project by a scalar shift, then fill the holes in the second sweep."""
    r=np.asarray(r,np.float64)
    if r.shape!=(112,) or not np.isfinite(r).all() or r.min()<0:raise ValueError("density")
    r=r/r.mean() if r.mean()>0 else np.ones(112)
    l,h=-r.max(),2.
    for _ in range(52):
        b=(l+h)/2
        if np.clip(r+b,.501,1.499).sum()<112:l=b
        else:h=b
    rho=np.clip(r+(l+h)/2,.501,1.499)
    u=np.searchsorted(np.cumsum(rho),np.arange(112)+.5)
    v=u.copy()
    v[:-1]+=np.diff(u)==2
    pos=np.stack([a[3*j%8::8] for a in (u,v) for j in range(8)])
    if (abs(rho.sum()-112)>1e-8 or u[0]!=0 or u[-1]!=111 or np.diff(u).max()>2
        or np.unique(pos).size!=112 or np.any(np.diff(pos,axis=1)<=0)):
        raise ValueError("invalid coverage")
    return rho,pos


def risk_map(history,coef,arm):
    # Age saturates at 32. Forty trailing frames also preserve t-2 for every
    # selected row. Compute the original features without any target masks.
    y,m,z=(torch.cat(v) for v in zip(*history))
    if len(m)<8:raise ValueError("history")
    x=features(y,m,z)[-8:]
    q=predict(x,coef)[0][...,ARMS.index(arm)]
    return q.square().mean((0,1)).sqrt()[None]


class Sweep:
    def __init__(self,rule,coef,device):
        if rule not in RULES[1:]:raise ValueError(rule)
        self.rule=rule
        self.coef=coef
        self.device=device
        self.k=kernel(device)
        self.past=deque(maxlen=40)
        self.last=torch.zeros(1,56,112,device=device)
        self.maps=[]
        self.count=0
        self.idx=None
        self.initial=torch.arange(112,device=device)[None]%8

    def observe(self,y,m,z):
        if self.rule=="last":
            self.last=torch.where(m[:,None],.5*(y[:,::2]+y[:,1::2]),self.last)
        if self.rule not in ("jump","last"):
            self.past.append((y,m,z))
        self.count+=1

    def signal(self):
        rule=self.rule
        if rule=="last":return rms(self.last)
        if rule=="jump":return torch.ones(1,112,device=self.device)
        if rule in ("particles","mixed"):
            grad=rms(torch.cat([v[2] for v in list(self.past)[-8:]])).mean(0,keepdim=True)
            if rule=="particles":return grad
        risk=risk_map(self.past,self.coef,"spread" if rule=="mixed" else rule)
        if rule!="mixed":return risk
        return ((grad/grad.mean().clamp_min(1e-8))*(risk/risk.mean().clamp_min(1e-8))).sqrt()

    def action(self,t):
        if t!=self.count:raise ValueError("missing or future data")
        if t<8:return self.initial==3*t%8
        j=(t-8)%16
        if not j:
            q=transform(self.signal(),self.k)[0].cpu().double().numpy()
            if self.maps:q=.5*(q+self.maps[-1])
            rho,pos=pair_maps(q)
            self.maps.append(rho)
            self.idx=torch.as_tensor(pos,device=self.device)
        return torch.zeros(1,112,dtype=torch.bool,device=self.device).scatter_(1,self.idx[j:j+1],True)


def validate(m,rule):
    if len(m)<8 or m.shape[1:]!=(112,) or not np.all(m.sum(1)==14):raise ValueError("scan")
    stats=coverage(m)
    k,r=divmod(len(m)-8,16)
    blocks=m[8:8+k*16].reshape(k,16,112)
    misses=(~blocks.any(1)).sum(1)
    stats.update(blocks=k,block_missing=int(misses.sum()),tail_frames=r,
                 tail_missing=int((~m[-r:].any(0)).sum()) if r else None,
                 sliding16_missing=float((~np.lib.stride_tricks.sliding_window_view(m,16,axis=0).any(-1)).sum(1).mean()) if len(m)>=16 else None)
    if rule!="score":
        j=np.arange(112)[None]%8==3*np.arange(len(m))[:,None]%8
        n=len(m) if rule=="jump" else 8
        if not np.array_equal(m[:n],j[:n]) or misses.any() or stats["age_max"]>30:
            raise ValueError("coverage")
    return stats
