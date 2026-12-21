"""Causal adapters of frozen readers; all consume exactly the same sparse stream."""
from typing import NamedTuple
import torch
from torch import Tensor,nn
from .rb_choose import depth_grid
from .rb_live import input_step,sequence
from .rb_multiscale import Multi
from .rb_lag import Lag


class Memory(NamedTuple):
    image:Tensor
    h:Tensor
    past:Tensor
    mu:Tensor
    obs:Tensor
    mask:Tensor
    z:Tensor
    delta:Tensor
    innovation:Tensor
    raw:Tensor


class Scale(NamedTuple):
    image:Tensor
    past:Tensor
    last:Tensor
    age:Tensor
    prior:Tensor
    h:Tensor
    base:Tensor


class Legacy(nn.Module):
    mode="predict"
    def __init__(self,net,head=None):
        super().__init__()
        self.net,self.head=net,head
        if net.arm=="bwmem":self.mode="w"
        self.instant=isinstance(head,Lag) and not head.lag
        self.supports_delay=head is not None and not self.instant
        self.register_buffer("depth",depth_grid("cpu"),persistent=False)

    def forward(self,y,m,z,s=None,delayed=False):
        if isinstance(self.net,Multi):
            ex=(s.past,s.last,s.age,s.prior) if s is not None else None
            hid=(s.h,s.base) if s is not None else None
            img,explicit,hidden=self.net(y,m,z,ex,hid)
            return Scale(img,*explicit,*hidden),None,None,None
        if z is None:
            if self.net.arm!="bwmem":raise ValueError("FM input required")
            z=y.new_zeros((len(y),4,56,112))
        hist=[] if s is None else [tuple(frame.unbind(0)) for frame in s.past.unbind(0)]
        one,frames,mu=input_step(hist,None if s is None else s.mu,z,y,m,self.depth)
        img,h=sequence(self.net,one,None if s is None else s.h)
        raw=img=img[:,0]
        if h is None:h=y.new_zeros(1)
        a={k:v[:,0] for k,v in one.items()}
        late=None
        if s is not None:
            if self.instant:
                img=self.head(h,img,a,a)
            elif delayed and self.supports_delay:
                if isinstance(self.head,Lag):
                    prev=dict(mu=s.mu,z=s.z,mask=s.mask,obs=s.obs,dm=s.delta,innov=s.innovation)
                    late=self.head(s.h,s.image,prev,a)
                else:late=self.head(s.image,s.h,h,s.obs,s.mask,y,m,s.z,z)
        new=torch.stack(frames[-1])
        past=torch.stack([torch.zeros_like(new) if s is None else s.past[1],new])
        state=Memory(img,h,past,mu,y,m,z,a["dm"],a["innov"],raw)
        return state,late,None,None
