"""Causal full-grid conditional flow, learned set design and recurrent unrolled SENSE."""
from typing import NamedTuple
import torch
from torch import nn
import torch.nn.functional as F
from .physics import (as_real,as_complex,adj,encode,rss,ifft,reveal,consistent,maps,
                      project_particles,assimilate,gram_lines,encoding_overlap,sample)

class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.body=nn.Sequential(nn.GroupNorm(4,d),nn.SiLU(),nn.Conv2d(d,d,3,padding=1),
                                nn.GroupNorm(4,d),nn.SiLU(),nn.Conv2d(d,d,3,padding=1))
    def forward(self,x):return x+self.body(x)

class Spatial(nn.Module):
    def __init__(self,cin,d,cout):
        super().__init__()
        self.start=nn.Sequential(nn.Conv2d(cin,d,3,padding=1),Block(d))
        self.mid=nn.Sequential(nn.Conv2d(d,d*2,3,stride=2,padding=1),Block(2*d),
                               Block(2*d),nn.Conv2d(2*d,d,3,padding=1))
        self.end=nn.Sequential(Block(d),nn.Conv2d(d,cout,1))
    def forward(self,x):
        a=self.start(x.contiguous(memory_format=torch.channels_last))
        return self.end(a+F.interpolate(self.mid(a),size=a.shape[-2:],mode='bilinear',align_corners=False)).float()

class State(NamedTuple):
    maps:torch.Tensor
    overlap:torch.Tensor
    held:torch.Tensor
    age:torch.Tensor
    post:torch.Tensor
    forecast:torch.Tensor
    spread:torch.Tensor
    fh:torch.Tensor
    def stop(self):return State(*(v.detach() for v in self))

class Memory(NamedTuple):
    img:torch.Tensor
    h:torch.Tensor
    data:torch.Tensor
    mask:torch.Tensor
    sens:torch.Tensor
    def stop(self):return Memory(*(v.detach() for v in self))

def spread(p):
    return (p-p.mean(1,keepdim=True)).abs().square().mean(1).add(1e-8).sqrt()

def frames(a,b):
    return torch.cat([as_real(a),as_real(b)],1)

class Belief(nn.Module):
    """Conditionally refreshed paired samples (current, next) in a common
    complex reference. At deployment no trajectory labels are passed."""
    def __init__(self,d,point=False):
        super().__init__()
        self.point=point
        self.cond=Spatial(21,d,24)
        self.velocity=nn.Sequential(nn.Conv2d(21,d,3,padding=1),Block(d),Block(d),
                                    nn.SiLU(),nn.Conv2d(d,4,3,padding=1))
        if point:self.velocity.requires_grad_(False)
    def field(self,u,context,tau):
        b,n,_,h,w=u.shape
        tt=tau.expand(b,n,1,h,w)
        z=torch.cat([u,context[:,None].expand(-1,n,-1,-1,-1),tt],2)
        return self.velocity(z.flatten(0,1).contiguous(memory_format=torch.channels_last)).float().view(b,n,4,h,w)
    def forward(self,z,prior,cold,noise):
        v=self.cond(z)
        h=v[:,:16]
        mu0=prior+.15*as_complex(v[:,16:18])
        mu1=mu0+.15*as_complex(v[:,18:20])
        mean=frames(mu0,mu1)
        std=.04*F.softplus(v[:,20:24])+.001
        if self.point:
            return mu0[:,None],mu1[:,None],h,(mean,std)
        n=4 if cold else 2
        u=noise
        for i in range(n):
            t=z.new_full((len(z),1,1,1,1),i/n)
            u=u+self.field(u,h,t)/n
        z=mean[:,None]+std[:,None]*u
        post=torch.complex(z[:,:,0],z[:,:,1])
        future=torch.complex(z[:,:,2],z[:,:,3])
        return post,future,h,(mean,std)

    def supervise(self,b,ctx,y,z,has_next):
        # Sampling an independent conditional flow path never alters the rollout.
        m,scale=ctx
        u=adj(y,b.maps)
        nxt=adj(z,b.maps)
        truth=frames(u,nxt)
        valid=truth.new_ones((1,4,1,1))
        if not has_next:valid[:,2:]=0
        def avg(a):return (a*valid).mean((1,2,3))*(1 if has_next else 2)
        diag=(truth-m).abs()
        mse=avg(diag.square())
        cal=avg((scale-diag.detach()).abs())
        if self.point:return 5*mse+cal
        # Variance standardization is detached from the velocity regression.
        x1=(truth-m.detach())/scale.detach()
        eps=torch.randn_like(x1)
        tau=torch.rand(len(m),1,1,1,device=m.device)
        vel=self.field(((1-tau)*eps+tau*x1)[:,None],b.fh,tau[:,None])[:,0]
        fm=avg(F.smooth_l1_loss(vel,x1-eps,reduction='none'))
        def energy(p,gt):
            # Fair finite-ensemble energy score on complex values.
            loss=(p-gt[:,None]).abs().mean((1,2,3))
            return loss-.5*(p[:,:,None]-p[:,None,:]).abs().mean((1,2,3,4))*p.shape[1]/(p.shape[1]-1)
        es=energy(b.post,u)
        if has_next: es=.5*(es+energy(b.forecast,nxt))
        return .025*fm+5*mse+cal+es

class Selector(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.embed=nn.Sequential(nn.Conv1d(26,d*2,3,padding=1),nn.SiLU(),
                nn.Conv1d(d*2,d*2,3,padding=1),nn.SiLU(),nn.Conv1d(d*2,33,1))
        self.relate=nn.Sequential(nn.Conv2d(6,16,1),nn.SiLU(),nn.Conv2d(16,1,1))
        self.pilot=Spatial(8,d,2)

    def forward(self,old,acs,ctr,geom,budget,see,system,pair,*,acquired=None):
        old=old.stop()
        # In a later segment, the same phase already has peripheral measurements.
        # Admit these in the innovation only. Calibration remains ACS-only.
        visible=ctr if acquired is None else acquired
        data=reveal(acs,visible)
        acs=reveal(data,ctr)
        # The past-only arm has no access to the current central readouts.
        s=maps(acs,ctr,old.maps) if see else old.maps
        p=old.forecast
        b,n,h,w=p.shape
        q=p.mean(1)
        yp=project_particles(p,s)
        center=yp.mean(1)
        residual=reveal(data-center,visible) if see else torch.zeros_like(acs)
        nu=adj(residual,s)
        low=adj(acs,s) if see else torch.zeros_like(q)
        adjustment=self.pilot(torch.cat((frames(q,nu),as_real(low),old.spread[:,None],nu.abs()[:,None]),1))
        proposal=q+nu+.08*as_complex(adjustment)
        pred=encode(proposal,s)
        coord=(torch.arange(w,device=q.device)-w//2)/(w/2)
        def level(a): return torch.log1p(20*a.abs().square().sum(1).mean(1).clamp_min(1e-12).sqrt())
        def bc(a):return a.reshape(b,1).expand(b,w)
        pos=coord.expand(b,-1)
        d=yp-center[:,None]
        # Correlation of complex predicted lines, retaining relative phase.
        def corr(a,c):
            z=(a*c.conj()).sum((1,2))
            return z/(a.abs().square().sum((1,2))*c.abs().square().sum((1,2))).clamp_min(1e-10).sqrt()
        hist=corr(pred,old.held)
        local=corr(pred,torch.roll(pred,1,-1))
        features=[pos,pos.abs(),level(pred),level(center),level(pred-center),level(old.held),
             level(pred-old.held),old.age/24,ctr.float(),hist.real,hist.imag,local.real,local.imag,
             level(d.flatten(1,2))/(n**.5),bc(old.spread.mean((1,2))),bc(nu.abs().mean((1,2))),
             bc(nu.abs().square().mean((1,2)).sqrt()),bc(low.abs().mean((1,2))),
             torch.full_like(pos,budget.k/w),torch.full_like(pos,budget.acs/w)]
        sys=[bc(x) for x in geom.unbind(1)]
        sys.append(bc(s.abs().pow(4).sum(1).mean((1,2))))
        sys.append(bc(level(residual).sum(-1)/budget.acs))
        features.extend(sys if system else [torch.zeros_like(pos)]*len(sys))
        f=self.embed(torch.stack(features,1)).float()
        un=f[:,0]
        q,k=f[:,1:].chunk(2,1)
        sim=(q.transpose(1,2)@k)*.25
        ix=torch.arange(w,device=q.device)
        dist=(ix[:,None]-ix).abs()
        a=dist.float().expand(b,-1,-1)
        zeros=torch.zeros_like(a)
        if pair:
            g=gram_lines(yp).flatten(2)
            unit=F.normalize(g,dim=-1)
            cross=unit@unit.transpose(1,2)
            # Keep scale as well as the particle-space directions distinguished by a line.
            signal=torch.log1p(g.norm(dim=-1))
            size=torch.minimum(signal[:,:,None],signal[:,None,:])
        else:cross=size=zeros
        enc=old.overlap[:,dist] if system else zeros
        inp=torch.stack([.5*(sim+sim.transpose(1,2)),a/w,1/(1+a),enc,cross,size],1)
        two=self.relate(inp)[:,0].float()/budget.k**.5
        return un,two.masked_fill(dist==0,0.)

@torch.no_grad()
def greedy(un,pairs,ctr,k,acs):
    used=ctr.clone()
    v=un+(pairs*used[:,:,None]).sum(1)
    for _ in range(k-acs):
        j=v.masked_fill(used,-torch.inf).argmax(1,keepdim=True)
        used.scatter_(1,j,True)
        v=v+pairs.gather(1,j[:,:,None].expand(-1,1,v.size(-1))).squeeze(1)
    return used

class Reader(nn.Module):
    """Private reconstruction state. Hard write-back always precedes RSS, including lag."""
    def __init__(self,d,steps):
        super().__init__()
        self.prior=Spatial(28,d,20)
        self.reg=nn.ModuleList([Spatial(26,d,2) for _ in range(steps)])
        self.step=nn.Parameter(torch.ones(steps))
        self.late=Spatial(38,d,2)
    def forward(self,y,m,b,ctx,previous,lag):
        s=b.maps
        v=adj(y,s)
        base,nu,sd,prior=ctx
        last=v if previous is None else previous.img
        h=v.real.new_zeros((len(y),16,*v.shape[-2:])) if previous is None else previous.h
        # Decode private history, complex innovation and the inferred current state.
        psf=ifft(m.float()).abs()[:,None,:].expand_as(v.real)
        a=torch.cat([h,frames(v,last),frames(prior,base),as_real(nu),sd[:,None],psf[:,None]],1)
        u=self.prior(a)
        state=h+torch.sigmoid(u[:,16:17])*(u[:,:16].tanh()-h)
        x=base+as_complex(u[:,17:19])*.15+torch.sigmoid(u[:,19])*(prior-base)
        for i,reg in enumerate(self.reg):
            grad=adj(reveal(encode(x,s)-y,m),s)
            z=x-2*self.step[i].sigmoid()*grad
            x=z+.08*as_complex(reg(torch.cat([state,frames(z,grad),frames(base,prior),sd[:,None],psf[:,None]],1)))
        fitted=consistent(x,y,m,s)
        image=rss(fitted)
        mem=Memory(adj(fitted,s),state,y,m,s)
        delayed=None
        if lag and previous is not None:
            r=self.late(torch.cat((previous.h,state,frames(previous.img,mem.img),as_real(nu)),1))
            proposal=previous.img+.10*as_complex(r)
            delayed=rss(consistent(proposal,previous.data,previous.mask,previous.sens))
        return mem,image,delayed,fitted
