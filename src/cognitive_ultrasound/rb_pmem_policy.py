"""Private recurrent selector. No reader, reference actions or future samples in this module."""
import torch
from torch import nn
from .predict_core import packed
from .rb_dual_online import OnlineDual
from .fusion_engine import capture_select


class MemoryPolicy(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in ("pmem","umem"):
            raise ValueError("memory kind")
        self.kind=kind
        self.encode=nn.Sequential(nn.Conv2d(1,8,(7,3),(7,1),(0,1)),nn.SiLU(),
                                  nn.Conv2d(8,8,3,padding=1),nn.SiLU())
        self.embed=nn.Sequential(nn.Conv1d(64,24,1),nn.SiLU())
        self.echo=nn.Sequential(nn.Conv1d(113,24,1),nn.SiLU())
        self.gate=nn.Conv1d(112,80,5,padding=2)
        self.mix=nn.Sequential(nn.Conv1d(112,48,3,padding=1),nn.SiLU(),
                               nn.Conv1d(48,48,3,padding=1),nn.SiLU())
        self.out=nn.Conv1d(48,26,1)
        # Learned relative angle, no hand-set exclusion radius or sign.
        self.offset=nn.Parameter(torch.zeros(112))
        a=torch.arange(112)
        self.register_buffer("distance",(a[:,None]-a).abs())

    def initial(self,b,d):
        return torch.zeros(b,40,112,device=d)

    def input(self,net,z):
        if self.kind=="pmem":
            return z
        score=net.scores(packed(net,z))
        # Same tensor shape and encoder. No access to the particles downstream.
        return ((score.clamp_min(1e-9).log()+5)*.25)[:,None,None].expand(-1,4,56,-1)

    def forward(self,belief,y,mask,h):
        b=len(y)
        observed=torch.where(mask[:,None],y,0.)
        e=self.echo(torch.cat([observed,mask[:,None].float()],1))
        p=self.encode(belief.reshape(b*4,1,56,112)).flatten(1,2)
        p=self.embed(p).reshape(b,4,24,112)
        # Local spatial features are extracted *within* each particle first.
        pooled=torch.cat([e,p.mean(1),p.square().mean(1)],1)
        gate,proposal=self.gate(torch.cat([pooled,h],1)).chunk(2,1)
        state=h+gate.sigmoid()*(proposal.tanh()-h)
        v=self.mix(torch.cat([pooled,state],1))
        base,q,k,strength=self.out(v).split((1,12,12,1),1)
        f=p.flatten(1,2)
        gram=(f.transpose(1,2)@f)/96
        pair=(q.transpose(1,2)@k)/12**.5+self.offset[self.distance][None]
        pair=pair+strength.transpose(1,2)*gram
        return state,base[:,0],pair


class MemoryStream(OnlineDual):
    def __init__(self,models,reader,policy,d,graph=True):
        self.policy=policy
        self.private=policy.initial(1,d)
        super().__init__("scoref",models,reader,d,graph)

    def reset(self,key,delayed=False):
        super().reset(key,delayed)
        self.private.zero_()

    def _select(self):
        # Called once BEFORE the next measurement. y and mask still belong to
        # the previous reveal. The first action bypasses this method.
        state,b,w=self.policy(self.policy.input(self.net,self.z),self.y,self.mask,self.private)
        self.private.copy_(state)
        return capture_select(b,w)
