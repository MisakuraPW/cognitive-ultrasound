"""Pre-measurement prediction and two readouts of a single causal update."""
from typing import NamedTuple
import torch
from torch import nn
import torch.nn.functional as F
from .rb_model import ld,merge,Block
from .rb_multiscale import distances


class State(NamedTuple):
    history: torch.Tensor
    last: torch.Tensor
    age: torch.Tensor
    h: torch.Tensor
    image: torch.Tensor
    mu: torch.Tensor
    sd: torch.Tensor
    obs: torch.Tensor
    mask: torch.Tensor

    def truncated(self):
        return State(*(v.detach() for v in self))


class Dual(nn.Module):
    def __init__(self,mode,depth_bins=56):
        super().__init__()
        if mode not in ("carry","predict","w"):raise ValueError(mode)
        self.mode=mode
        self.register_buffer("depth",torch.linspace(-1,1,depth_bins)[None,None,:,None])
        # Pre-measurement input: private state, previous image, old FM, last
        # observations, age and depth. No argument for y_t, M_t or posterior_t.
        self.forecast=nn.Sequential(nn.Conv2d(24,24,3,padding=1),nn.SiLU(),
            Block(24,1),Block(24,2),nn.Conv2d(24,2,3,padding=1))
        # W 13, held observations/geometry 4, posterior summary 4, prior 2,
        # innovation 2, previous estimate 2, private memory 16.
        self.inp=nn.Sequential(nn.Conv2d(43,32,3,padding=1),nn.SiLU(),Block(32,1))
        self.down=nn.Sequential(nn.Conv2d(32,48,4,2,1),nn.SiLU(),Block(48,1),Block(48,2))
        self.up=nn.Conv2d(48,32,1)
        self.cell=nn.Conv2d(48,32,3,padding=1)
        self.now=nn.Sequential(nn.Conv2d(48,32,3,padding=1),nn.SiLU(),Block(32,1),nn.Conv2d(32,2,3,padding=1))
        # Two hidden states, previous image, innovation, new mask/distance.
        self.smooth=nn.Sequential(nn.Conv2d(38,24,3,padding=1),nn.SiLU(),Block(24,1),
            Block(24,2),nn.Conv2d(24,4,3,padding=1))

    def predict(self,s):
        b=len(s.image)
        pos=self.depth.expand(b,1,-1,s.image.size(-1))
        feat=torch.cat([s.h,ld(s.image),s.mu[:,None],s.sd[:,None],s.last,
                        (s.age/32)[:,None,None].expand_as(pos),pos],1)
        return merge((ld(s.image)+self.forecast(feat)).clamp(-1.5,1.5))

    def forward(self,y,m,z,state=None,delayed=True,*,evidence=None):
        b=len(y)
        h,w=y.size(-2)//2,y.size(-1)
        pos=self.depth.expand(b,1,h,w)
        if state is None:
            blank=y.new_zeros(b,h,w)
            s=State(y.new_zeros(b,8,h,w),y.new_zeros(b,2,h,w),
                    y.new_full((b,w),32.),y.new_zeros(b,16,h,w),
                    torch.zeros_like(y),blank,blank,torch.zeros_like(y),torch.zeros_like(m))
            pred=torch.zeros_like(y)
        else:
            s=state
            pred=self.predict(s)
        base=s.image if self.mode=="carry" else pred
        # Mask even on inputs that have already been zero-filled by the bank.
        obs=torch.where(m[:,None],y,0.)
        nu=ld(torch.where(m[:,None],obs-base,0.))
        def field(v):return v[:,None,None].expand_as(pos)
        frame=torch.cat([ld(obs),field(m),torch.ones_like(pos)],1)
        dist=field(distances(m))
        if self.mode=="w":
            mu,sd=s.mu,s.sd
            fm=torch.zeros_like(frame)
        else:
            mu,sd=z if isinstance(z,tuple) else (z.mean(1),z.std(1,unbiased=False))
            dm=mu-s.mu if state is not None else torch.zeros_like(mu)
            obs_err=(frame[:,0]-s.mu)*m[:,None] if state is not None else dm
            fm=torch.stack([mu,dm,obs_err,sd],1)
        fine=self.inp(torch.cat([s.history,frame,pos,s.last,field(s.age/32),dist,
                                 fm,ld(base),nu,ld(s.image),s.h],1))
        if evidence is not None:
            if evidence.shape!=fine.shape:raise ValueError("misaligned receiver evidence")
            fine=fine+evidence
        features=fine+F.interpolate(self.up(self.down(fine)),size=(h,w),mode="bilinear",align_corners=False)
        gate,value=self.cell(torch.cat([features,s.h],1)).chunk(2,1)
        h=s.h+gate.sigmoid()*(value.tanh()-s.h)
        proposal=(.85*ld(base)+self.now(torch.cat([features,h],1))).clamp(-1.5,1.5)
        img=torch.where(m[:,None],obs,merge(proposal))
        cur=State(torch.cat([s.history[:,4:],frame],1),torch.where(m[:,None,None],frame[:,:2],s.last),
                  torch.where(m,0.,(s.age+1).clamp_max(32)),h,img,mu,sd,obs,m)
        late=self.refine(s,cur,nu,dist) if delayed and state is not None else None
        return cur,late,pred,(nu,dist)

    def refine(self,s,cur,nu,dist):
        mask=cur.mask[:,None,None].expand_as(dist)
        v=torch.cat([s.h,cur.h-s.h,ld(s.image),nu,mask,dist],1)
        gain,correction=self.smooth(v).chunk(2,1)
        return torch.where(s.mask[:,None],s.obs,s.image+merge(gain.sigmoid()*correction))
