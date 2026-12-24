"""Causal multiscale readout. No image labels, acquisition writes or future states."""
import torch
from torch import nn
from torch.nn import functional as F
from .rb_model import Block,ld,merge

ARMS=("w","fm","hist","corr")


def association(prior,innovation,mask):
    """Eight adjacent sources. Estimate only a local scalar slope, shrink toward zero."""
    e=prior-prior.mean(1,keepdim=True)
    v=e.square().mean(1)
    # Local paired deviations, no circular wrap. Shape B,K,H,W,9.
    other=F.pad(e,(4,4)).unfold(-1,9,1)
    cross=(e[...,None]*other).mean(1)
    src=F.pad(v,(4,4)).unfold(-1,9,1)
    # Cov/(Var+ridge) attenuated by 1/2 for four samples. Limit leverage.
    slope=(.5*cross/(src+.0025)).clamp(-1,1)
    h=F.pad(mask.float(),(4,4)).unfold(-1,9,1)[:,None]
    err=F.pad(innovation,(4,4)).unfold(-1,9,1)
    prompt=(slope*err*h).sum(-1)/h.sum(-1).clamp_min(1)
    return prompt.masked_fill(mask[:,None],0)


def distances(mask):
    width=mask.shape[-1]
    pos=torch.arange(width,device=mask.device)[None]
    a=torch.where(mask,pos,-width).cummax(-1).values
    b=torch.where(mask,pos,2*width).flip(-1).cummin(-1).values.flip(-1)
    return torch.minimum(pos-a,b-pos).float().clamp_max(12)/12


class Multi(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:raise ValueError(arm)
        self.arm=arm
        self.register_buffer("depth",torch.linspace(-1,1,56)[None,:,None])
        self.gate=nn.Sequential(nn.Conv2d(6,12,1),nn.SiLU(),nn.Conv2d(12,1,1),nn.Sigmoid())
        # W (13), prior observation memory (4), FM (4), hint (1), image memory (2), state (16).
        self.inp=nn.Sequential(nn.Conv2d(40,32,3,padding=1),nn.SiLU(),Block(32,1))
        self.down=nn.Sequential(nn.Conv2d(32,48,4,2,1),nn.SiLU(),Block(48,1),Block(48,2))
        self.up=nn.Conv2d(48,32,1)
        self.cell=nn.Conv2d(48,32,3,padding=1)
        self.out=nn.Sequential(nn.Conv2d(48,32,3,padding=1),nn.SiLU(),Block(32,1),nn.Conv2d(32,2,3,padding=1))

    def forward(self,y,m,z,explicit=None,hidden=None):
        # y only contains actual observations. m remains explicit even for a measured zero.
        obs=ld(y.masked_fill(~m[:,None],0))
        low=obs[:,0]
        batch=len(y)
        pos=self.depth.expand_as(low)
        def field(v):return v[:,None].expand_as(low)
        if explicit is None:
            past=y.new_zeros(batch,8,56,112)
            last=torch.zeros_like(obs)
            age=low.new_full((batch,112),32.)
            prior=z
        else:
            past,last,age,prior=explicit
        prior=torch.where(past[:,7:8,:1,:1].bool(),prior,z)
        h,base=(y.new_zeros(batch,16,56,112),torch.zeros_like(obs)) if hidden is None else hidden
        frame=torch.cat([obs,field(m)[:,None],torch.ones_like(obs[:,:1])],1)
        mu=z.mean(1)
        dm=mu-prior.mean(1)
        err=(low-prior.mean(1))*m[:,None]*past[:,7,:1,:1]
        sd=z.std(1,unbiased=False)
        dist=field(distances(m))
        history=torch.cat([last,field(age/32)[:,None],dist[:,None]],1)
        if self.arm in ("w","fm"):history=torch.zeros_like(history)
        fm=torch.stack([mu,dm,err,sd],1)
        if self.arm=="w":fm=torch.zeros_like(fm)
        if self.arm=="corr":
            hint=association(prior,err,m)
            rel=torch.stack([pos,field(age/32),dist,sd,prior.std(1,unbiased=False),hint.abs()],1)
            hint=self.gate(rel)*hint[:,None]
        else:
            hint=torch.zeros_like(obs[:,:1])
        fine=self.inp(torch.cat([past,frame,pos[:,None],history,fm,hint,base,h],1))
        multi=fine+F.interpolate(self.up(self.down(fine)),size=(56,112),mode="bilinear",align_corners=False)
        g,v=self.cell(torch.cat([multi,h],1)).chunk(2,1)
        h=h+g.sigmoid()*(v.tanh()-h)
        # Propagate the previous estimate, overwrite acquired low and detail exactly.
        pred=.85*base+self.out(torch.cat([multi,h],1))
        u=torch.where(m[:,None,None],obs,pred.clamp(-1.5,1.5))
        x=torch.where(m[:,None],y,merge(u))
        last=torch.where(m[:,None,None],obs,last)
        age=torch.where(m,0.,(age+1).clamp_max(32))
        return x,(torch.cat([past[:,4:],frame],1),last,age,z),(h,u)


def seed_history(y,m,z,t):
    """Exact measurement memory immediately before t, for random-access training."""
    if t==0:return None
    k=torch.arange(t,device=y.device)[:,None]
    idx=torch.where(m[:t],k,-1).amax(0)
    last=y[idx.clamp_min(0),:,torch.arange(112,device=y.device)].T.masked_fill(idx[None]<0,0)
    age=(t-1-idx).clamp_max(32).float().masked_fill(idx<0,32)
    past=[]
    for j in (t-2,t-1):
        if j<0:past.append(y.new_zeros(4,56,112))
        else:
            lo=ld(y[j:j+1].masked_fill(~m[j][None,None],0))[0]
            past.append(torch.cat([lo,m[j][None,None].expand(1,56,112),torch.ones_like(lo[:1])],0))
    return torch.cat(past,0),ld(last[None])[0],age,z[t-1]
