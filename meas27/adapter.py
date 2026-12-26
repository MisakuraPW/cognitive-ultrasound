"""TD with a transmit or phase-encoding interface and a causal image-domain reader."""
import math
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F

from cognitive_ultrasound.field_model import ConditionalField, ColumnPolicy, FieldSpec
from cognitive_ultrasound.rb_model import ld, merge, Block
from cognitive_ultrasound.rb_cold import interpolate
from .transfer_data import H_MR, H_RF, ACS, RF_K, acs

def root_sum(k):
    return k.abs().square().sum(1).sqrt()

def inverse_ky(z):
    # coil energy does not change if we omit the unitary phase modulation from
    # the ky offset, but retain the same centering as in the reference.
    return root_sum(torch.fft.fftshift(torch.fft.ifft(torch.fft.ifftshift(z,dim=-1),
                                                    dim=-1,norm='ortho'),dim=-1))

def line_signal(x,mr):
    """No cross-transmit or cross-ky information is used for the field feature."""
    if mr:
        return (torch.log1p(100*root_sum(x))*(2./math.log(1001.))-1).clamp(-1,1)
    return (x[:,0]*2-1).clamp(-1,1)

def selected(raw,mask):
    return torch.where(mask[:,None,None,:],raw,0.)

class Memory(NamedTuple):
    h:torch.Tensor
    image:torch.Tensor
    stored:torch.Tensor
    def stopped(self):
        return Memory(*(x.detach() for x in self))

class Readout(nn.Module):
    """Keep all complex channels for MRI and use a gated, causal measurement memory.
    For RF the prior field estimates describe local raw energy, not beamformed pixels.
    Neither domain ever overwrites an image column with a raw input.
    """
    def __init__(self,mr):
        super().__init__()
        self.mr=mr
        self.predict=nn.Sequential(nn.Conv2d(18,24,3,padding=1),nn.SiLU(),Block(24,1),nn.Conv2d(24,2,3,padding=1))
        # 10 current input maps + two predicted / two previous channels + recurrent state.
        self.encode=nn.Sequential(nn.Conv2d(40,32,3,padding=1),nn.SiLU(),Block(32,1),Block(32,2))
        self.low=nn.Sequential(nn.Conv2d(32,40,4,2,1),nn.SiLU(),Block(40,1),Block(40,2),nn.Conv2d(40,32,1))
        self.cell=nn.Conv2d(48,32,3,padding=1)
        self.head=nn.Sequential(nn.Conv2d(48,32,3,padding=1),nn.SiLU(),Block(32,1),nn.Conv2d(32,2,3,padding=1))
        self.lag=nn.Sequential(nn.Conv2d(38,24,3,padding=1),nn.SiLU(),Block(24,1),Block(24,2),nn.Conv2d(24,4,3,padding=1))

    def inputs(self,obs,m,b,previous):
        z=b.post.detach()
        mu=merge(z.mean(1)); sd=merge(z.flatten(0,1)).view(len(z),z.shape[1],*mu.shape[1:]).std(1,unbiased=False)
        age=b.age[:,None].expand_as(mu)
        flag=m[:,None].expand_as(mu)
        if self.mr:
            old=torch.zeros_like(obs) if previous is None else previous.stored
            held=torch.where(flag[:,None],obs,old)
            raw=inverse_ky(obs)
            age_decay=(-age/8).exp()
            diff=(line_signal(held,True)-mu).abs()
            gated=held*torch.where(flag,1.,age_decay*torch.exp(-4*diff-2*sd))[:,None]
            tmp=inverse_ky(torch.cat([held,gated],0))
            full,base=tmp.chunk(2,0)
            # Field and mask live in k space. Only synthesized images, the PSF
            # and readout-wise statistics are aligned with the spatial image.
            def band(u):return u.mean(-1,keepdim=True).expand_as(raw)
            psf=torch.fft.fftshift(torch.fft.ifft(m.float(),dim=-1).abs(),dim=-1)
            inp=torch.stack([raw,base,full,base-raw,full-raw,band(mu),band(sd),band(diff),
                         band(age_decay),psf[:,None].expand_as(raw)],1)
            simple=raw
        else:
            # Pure, same-mask coherent envelope interpolation is the input baseline.
            old=torch.zeros_like(obs[:,0:1]) if previous is None else previous.stored
            held=torch.where(flag[:,None],obs[:,0:1],old)
            simple=interpolate(obs[:,1],m)
            base=simple
            inp=torch.cat([obs,flag[:,None],mu[:,None],sd[:,None],held],1)
        return inp,base,simple,held

    def forward(self,obs,m,b,old,delay):
        data,base,raw,held=self.inputs(obs,m,b,old)
        h0=data.new_zeros(len(base),16,base.shape[1]//2,base.shape[2]) if old is None else old.h
        prev=base if old is None else old.image
        x=ld(prev)
        pred=x if old is None else (x+self.predict(torch.cat([h0,x],1)).float()).clamp(-.5,1.5)
        # Depth folding preserves the complete angular or phase direction.
        y=torch.cat([data[:,:,::2],data[:,:,1::2],pred,x,h0],1)
        u=self.encode(y.contiguous(memory_format=torch.channels_last))
        u=u+F.interpolate(self.low(u),size=u.shape[-2:],mode='bilinear',align_corners=False)
        gate,value=self.cell(torch.cat([u,h0],1)).float().chunk(2,1)
        h=h0+gate.sigmoid()*(value.tanh()-h0)
        result=base+merge(self.head(torch.cat([u,h],1)).float())
        image=result.clamp(-.5,1.5)
        late=None
        if delay and old is not None:
            d,c=self.lag(torch.cat([h0,h-h0,x,ld(image)-pred,ld(base)],1)).float().chunk(2,1)
            late=prev+merge(d.sigmoid()*c)
        return Memory(h,image,held),late,merge(pred),raw

class Transfer(nn.Module):
    def __init__(self,mr):
        super().__init__()
        self.mr=mr
        self.height=H_MR if mr else H_RF
        spec=FieldSpec(self.height,140,RF_K)
        self.flow=ConditionalField('fresh_TD',spec)
        self.policy=ColumnPolicy(spec)
        self.reader=Readout(mr)
        self.policy._non_persistent_buffers_set.update(['position','cold_mask'])
        self.width=0

    def configure(self,w):
        if self.width==w:return
        k=(w+3)//4 if self.mr else getattr(self,'rf_budget',RF_K)
        spec=FieldSpec(self.height,w,k)
        self.spec=self.policy.spec=self.flow.spec=spec
        d=self.flow.depth.device
        self.policy.position=torch.linspace(-1,1,w,device=d)[None,None]
        required=torch.zeros(1,w,dtype=torch.bool)
        if self.mr:required[:,acs(w//2)]=True
        self.required=required.to(d)
        idx=(torch.rand((1,w),generator=torch.Generator().manual_seed(811+w))
                  .masked_fill(required,2.)).topk(k,1).indices
        self.policy.cold_mask=torch.zeros_like(required).scatter_(1,idx,True).to(d)
        self.width=w

    def choose(self,previous,rand,explore=False):
        if previous is None:
            return self.policy.cold_mask.expand(rand.shape[0],-1),None
        score=self.policy(previous.truncated(),raw=True)
        x=rand if explore else score.detach().clamp(-4,4)
        idx=x.masked_fill(self.required,torch.inf).topk(self.spec.lines,1,sorted=False).indices
        return torch.zeros_like(x,dtype=torch.bool).scatter_(1,idx,True),score

    def receive(self,obs,m,previous,state,eps,idx,delay,labels=None,clock=None,has_next=None):
        y=line_signal(obs,self.mr)
        b,ctx=self.flow(y,m,previous,eps,idx,labels,clock,has_next)
        s,late,pred,raw=self.reader(obs,m,b,state,delay)
        return b,s,late,pred,raw,ctx

    def noise(self,batch,seed,fit):
        k=self.spec.particles+int(fit)
        d=self.flow.depth.device
        g=torch.Generator(device=d).manual_seed(seed)
        eps=torch.randn(batch,k,2,2,self.spec.bins,self.spec.width,device=d,generator=g)
        idx=torch.randint(4,(batch,k),device=d,generator=g)
        tau=torch.rand(batch,device=d,generator=g)
        rand=torch.rand(batch,self.spec.width,device=d,generator=g)
        draw=torch.rand(batch,self.spec.width,device=d,generator=g)
        return eps,idx,tau,rand,draw

    def candidates(self,m,draw):
        # Mandatory MRI ACS cannot be deleted.
        drop=draw.masked_fill(~m | self.required,-torch.inf).argmax(1,keepdim=True)
        ids=torch.cat([drop,draw.masked_fill(m,-torch.inf).topk(3,1).indices],1)
        base=m.scatter(1,drop,False)
        return ids,base[:,None].expand(-1,4,-1).scatter(2,ids[:,:,None],True)

    @torch.no_grad()
    def gain(self,raw,truth,truth_prev,m,previous,memory,eps,idx,draw):
        # A shared K-1 prefix cancels after within-set centering. Simulate the
        # restored line and three alternatives with identical noise. Discard states.
        ids,proposals=self.candidates(m,draw)
        b=len(m)
        def repeat(x):return x.repeat_interleave(4,dim=0)
        def clone(s):return type(s)(*(repeat(v.detach()) for v in s))
        alt=proposals.flatten(0,1)
        _,cur,late,_,_,_=self.receive(selected(repeat(raw),alt),alt,clone(previous),clone(memory),
                                       repeat(eps[:,:4]),repeat(idx[:,:4]),True)
        def loss(x,y):return (x-repeat(y)).square().mean((1,2)).view(b,4)
        risks=(loss(cur.image,truth)+loss(late,truth_prev))*.5
        # Same unit as the signed [-1,1] summed column MSE in TD.
        reward=(risks.mean(1,keepdim=True)-risks)*(self.width*4*20.)
        return ids,reward
