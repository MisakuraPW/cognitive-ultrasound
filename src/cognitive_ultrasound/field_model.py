"""From-scratch streaming field. No pretrained dependencies or precomputed action space.

The policy sees a posterior and a paired forecast, prior to *any* current read.
The readout's hidden state is private. No image may feed the acquisition branch.
"""
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .rb_model import Block, ld
from .rb_dual import Dual
from .rb_cold import interpolate

PARTICLES = 4
W = 112
H = 56
LINES = 14
FACTORS = ("Base", "T", "D", "P", "TD", "TP", "DP", "TDP")
FRESH_MODES = {"fresh" if k=="Base" else "fresh_"+k: k for k in FACTORS}
VARIANTS = ("fresh", "carry", "detail", "direct", "through")


@dataclass(frozen=True)
class FieldSpec:
    """Dimensions used by the streaming API. The EchoNet trial retains its locked defaults."""
    height: int = 112
    width: int = W
    lines: int = LINES
    particles: int = PARTICLES
    initial: tuple[int, ...] | None = None

    def __post_init__(self):
        if any(type(x) is not int for x in (self.height,self.width,self.lines,self.particles)):
            raise ValueError("expected integer acquisition dimensions")
        if self.height < 16 or self.height % 4 or self.width < 2:
            raise ValueError("two depth folds require height divisible by four, at least 16")
        if not 0 < self.lines < self.width or self.particles < 2:
            raise ValueError("need both held-out lines and an ensemble")
        if self.initial is not None and (len(self.initial)!=self.lines or
                len(set(self.initial))!=self.lines or
                any(type(j) is not int or j<0 or j>=self.width for j in self.initial)):
            raise ValueError("invalid initial measurement")

    @property
    def bins(self):
        return self.height//2

    @property
    def correction(self):
        return self.width/(self.width-self.lines)

    def first(self):
        # A fixed first exposure only. This is never used for a subsequent action.
        m=torch.zeros(1,self.width,dtype=torch.bool)
        idx=self.initial if self.initial is not None else tuple(
            i*self.width//self.lines for i in range(self.lines))
        m[0,list(idx)]=True
        return m


def masked(frame, mask):
    return torch.where(mask[:, None], frame, 0.)


def pack(x):
    # Lossless depth-to-channel folding. There is never downsampling along angles.
    return torch.cat((x[:, :, ::2], x[:, :, 1::2]), 1)


def unpack(x):
    return torch.stack(x.chunk(2, 1), 3).flatten(2, 3)


class Field(NamedTuple):
    post: torch.Tensor          # B,K,D,H,W
    forecast: torch.Tensor      # paired, same particle index
    last: torch.Tensor          # most recent real measurements B,2,H,W
    age: torch.Tensor           # frames since read B,W

    def truncated(self):
        return Field(*(v.detach() for v in self))


class ConditionalField(nn.Module):
    def __init__(self, variant, spec=FieldSpec()):
        super().__init__()
        # Only the original five participate in the validation choice.
        if variant not in VARIANTS and variant!="empirical" and variant not in FRESH_MODES:
            raise ValueError(variant)
        self.variant = variant
        switches = FRESH_MODES.get(variant, "")
        self.cross_frame = variant == "through" or "T" in switches
        self.empirical_warm = variant == "empirical" or "P" in switches
        self.spec = spec
        H = spec.bins
        self.d = d = 2 if variant == "detail" or "D" in switches else 1
        self.register_buffer("depth", torch.linspace(-1, 1, H)[None, None, :, None])
        weights = 2*torch.arange(spec.particles,dtype=torch.float32)+1-spec.particles
        self.register_buffer("weights", weights[None,:,None,None,None])
        self.kernel = nn.Parameter(torch.tensor(
            [.05, .15, .35, .70, 1., .70, .35, .15, .05]).view(1, 1, 1, 9).repeat(d,1,1,1))
        # measured low/detail, mask, last low/detail, age, depth, cold, prior,
        # previous mean, spread, innovation, locally propagated estimate.
        self.encoder = nn.Sequential(
            nn.Conv2d((8+5*d)*2, 32, 3, padding=1), nn.SiLU(),
            Block(32,1), Block(32,2), Block(32,4), Block(32,1),
            nn.Conv2d(32, 16+4*d, 3, padding=1))
        self.velocity = nn.Sequential(
            nn.Conv2d(16+4*d+1, 24, 3, padding=1), nn.SiLU(),
            Block(24,1), Block(24,2), nn.Conv2d(24,4*d,3,padding=1))

    def source(self, eps, indices, old, mask, ctr=None, supervised=False):
        """eps[B,M,2,D,H,W]. Same source law for CFM and ODE integration.

        Carry transports one uniformly sampled paired deviation per path.
        Recenter and top up variance to compare conditionally matched marginal
        noise levels. Spatial and temporal dependence is retained in the mixture.
        """
        H,W = eps.shape[-2:]
        if old is None or self.variant in FRESH_MODES:
            u = eps * (.16 if old is None else .12)
        elif self.variant in ("direct","empirical"):
            # Move the old forecast cloud as a set. Every member is used once.
            # There is no new warm noise. An extra CFM training path starts
            # at a uniform member; never target particle k with a teacher k.
            start=old.forecast
            if supervised:
                ix=indices[:,-1:,None,None,None].expand(-1,-1,self.d,H,W)
                start=torch.cat((start,start.gather(1,ix)),1)
            u=start[:,:,None] - ctr.detach()[:,None]
            if u.shape != eps.shape:
                raise ValueError("direct transport requires constant particle count")
        else:
            z = old.forecast
            a = .10 * ((z - z.mean(1,keepdim=True)) * 10).tanh()
            a = a - a.mean(1,keepdim=True)
            # Var(a) <= .10^2, so there is always some independent innovation.
            scale = (.12**2 - a.square().mean(1,keepdim=True)).clamp_min(.004).sqrt()
            pick = indices[:,:,None,None,None].expand(-1,-1,self.d,H,W)
            u = a.gather(1,pick)[:,:,None] + scale[:,:,None] * eps
        return torch.stack((u[:,:,0].masked_fill(mask[:,None,None,None],0.),u[:,:,1]),2)

    def prepare(self, y, mask, old, evidence=None):
        H,W = self.spec.bins, self.spec.width
        m = mask[:,None,None]
        obs = ld(masked(y,mask))
        z = obs[:, :self.d]
        b = len(y)
        if old is None:
            prior = interpolate(z.flatten(0,1), mask.repeat_interleave(self.d,0)).reshape_as(z)
            previous, spread = prior, torch.zeros_like(z)
            age, last = torch.full_like(y[:,0],32.), torch.zeros_like(obs)
        else:
            prior = old.forecast.mean(1)
            previous = old.post.mean(1)
            spread = old.forecast.std(1,unbiased=False)
            age, last = old.age, old.last
        delta = torch.where(m, z-prior, 0.)
        base = prior + F.conv2d(delta,self.kernel,padding=(0,4),groups=self.d).float()
        coord = self.depth.expand(b,1,H,W)
        feat = torch.cat((obs,m.expand_as(coord),last,(age[:,None,None]/32).expand_as(coord),coord,
                          torch.ones_like(coord) if old is None else torch.zeros_like(coord),
                          prior,previous,spread,delta,base),1)
        out = self.encoder(pack(feat).contiguous(memory_format=torch.channels_last))
        if evidence is not None:
            if evidence.shape != out.shape:
                raise ValueError("misaligned measurement features")
            out = out + evidence
        h = unpack(out[:, :4*self.d]).reshape(b,2,self.d,H,W).float()
        ctr = (base[:,None] + h).clamp(-1.4,1.4)
        ctr = torch.stack((torch.where(m,z,ctr[:,0]), ctr[:,1]),1)
        return ctr, out[:,4*self.d:], prior, base, age, last, obs

    def forward(self, y, mask, old, eps, indices, target=None, tau=None, has_next=None, evidence=None):
        ctr, cond, prior, base, age, last, obs = self.prepare(y, mask, old, evidence)
        src = self.source(eps, indices, old, mask, ctr, target is not None)
        b = len(y)
        H,W = self.spec.bins, self.spec.width
        k = eps.shape[1] - int(target is not None)
        u = src[:, :k]
        steps = 4 if old is None else 2
        # Fuse the independent supervised vector-field call into the first ODE
        # call. Convolutions have no batch statistics. No label enters a sample.
        velocity_err = None
        if target is not None:
            u0 = src[:, k].detach()
            residual = target - ctr.detach()
            midpoint = torch.lerp(u0, residual, tau[:,None,None,None,None])
        c = cond[:,None].expand(-1,k,-1,-1,-1)
        for i in range(steps):
            t = u.new_full((b,k,1,H//2,W),i/steps)
            if i == 0 and target is not None:
                h = torch.cat((u,midpoint[:,None]),1)
                times = torch.cat((t,tau[:,None,None,None,None].expand(-1,1,1,H//2,W)),1)
                context = cond[:,None].expand(-1,k+1,-1,-1,-1)
            else:
                h,times,context = u,t,c
            # AMP convolutions, FP32 ODE, sampling and loss reductions.
            p = pack(h.reshape(-1,2*self.d,H,W))
            inp = torch.cat((p,context.flatten(0,1),times.flatten(0,1)),1)
            v = self.velocity(inp.contiguous(memory_format=torch.channels_last))
            v = unpack(v.float()).reshape_as(h)
            v = torch.stack((v[:,:,0].masked_fill(mask[:,None,None,None],0.), v[:,:,1]),2)
            if i == 0 and target is not None:
                velocity_err = (v[:,k] - (residual-u0)).square().mean((1,2,3,4)) * has_next
            u = u + v[:,:k] / steps
        draws = (ctr[:,None]+u).clamp(-1.5,1.5)
        post = torch.where(mask[:,None,None,None],obs[:,None,:self.d],draws[:,:,0])
        state = Field(post,draws[:,:,1],torch.where(mask[:,None,None],obs,last),
                      torch.where(mask,0.,(age+1).clamp_max(32.)))
        ctx = (prior,base,ctr,velocity_err)
        return state,ctx

    def score(self,samples,truth,empirical=False):
        # Fair-CRPS formula. Its iid correction is not a claim of independence
        # for a deterministically transported or resampled ensemble.
        k = self.spec.particles
        # In the warm deterministic-ensemble diagnostic, score the finite
        # distribution itself. Its diagonal self-distances contribute zero.
        dispersion = (samples.sort(dim=1).values*self.weights).sum(1)/(k*(k if empirical else k-1))
        return ((samples - truth[:,None]).abs().mean(1)-dispersion).mean((1,2,3))

    def losses(self,b,ctx,mask,target,has_next,warm=False):
        _,base,ctr,fm = ctx
        error = (ctr-target).square().mean((2,3,4))
        mean = error[:,0]+error[:,1]*has_next
        emp = warm and self.empirical_warm
        crps = self.score(b.post,target[:,0],emp) + has_next*self.score(b.forecast,target[:,1],emp)
        local = ((base-target[:,0]).square()*(~mask[:,None,None])).mean((1,2,3))
        return torch.stack((fm,mean,crps,local),1)


class ColumnPolicy(nn.Module):
    """Predict pre-observation innovation energy; all columns compete freely."""
    def __init__(self,spec=FieldSpec()):
        super().__init__()
        self.spec = spec
        W = spec.width
        self.register_buffer("cold_mask",spec.first())
        self.register_buffer("position",torch.linspace(-1,1,W)[None,None,:])
        self.net = nn.Sequential(nn.Conv1d(7*11+2,48,1), nn.SiLU(),
                                 nn.Conv1d(48,48,5,padding=2),nn.SiLU(),
                                 nn.Conv1d(48,32,5,padding=2),nn.SiLU(),nn.Conv1d(32,1,1))

    def descriptors(self,b):
        x, f = b.post[:,:,0], b.forecast[:,:,0]
        prev,mu = x.mean(1), f.mean(1)
        a, c = x-prev[:,None], f-mu[:,None]
        # Invariant under a joint permutation; pairing and cross-angle products survive.
        paired = (a*c).mean(1)
        angular = (c*F.pad(c[..., :-1],(1,0))).mean(1)
        high = (b.forecast[:,:,1].std(1,unbiased=False) if b.forecast.size(2)==2
                else torch.zeros_like(mu))
        feat = torch.stack((mu,prev,mu-prev,c.square().mean(1).sqrt(),(f-x).std(1,unbiased=False),
                            paired*10, angular*10,b.last[:,0],(mu-b.last[:,0]).abs(),
                            b.last[:,1].abs(),high),1)
        h,w=feat.shape[-2:]
        if h%7:
            bands = F.adaptive_avg_pool2d(feat,(7,w)).flatten(1,2)
        else:
            bands = feat.reshape(len(x),11,7,h//7,w).mean(3).flatten(1,2)
        return torch.cat((bands,(b.age/32)[:,None],self.position.expand(len(x),-1,-1)),1)

    def forward(self,b,raw=False):
        log_energy = self.net(self.descriptors(b))
        score = log_energy[:,0].float()
        return score if raw else score.clamp(-4.,4.)

    def choose(self,b,perturb=None):
        log_q = self(b)
        ranked = log_q if perturb is None else log_q + perturb
        ix = ranked.topk(self.spec.lines,dim=1,sorted=False).indices
        m = torch.zeros_like(log_q,dtype=torch.bool).scatter_(1,ix,True)
        return m,log_q

    @staticmethod
    def supervision(log_q,prior,truth):
        # Positive quasi-likelihood. Its minimizer is the conditional expected
        # pre-read column error. A full target is used only *after* the decision.
        energy = (truth[:,0]-prior[:,0].detach()).square().mean(1)*20 + .02
        return (energy*(-log_q).exp()+log_q).mean(1)


class Engine(nn.Module):
    def __init__(self,variant,spec=FieldSpec()):
        super().__init__()
        self.spec=spec
        self.policy = ColumnPolicy(spec)
        self.reader = Dual("predict",depth_bins=spec.bins)
        self.flow = ConditionalField(variant,spec)

    def receive(self, y, mask, old, memory, eps, indices, delayed,
                target=None, tau=None, has_next=None):
        b,ctx = self.flow(y,mask,old,eps,indices,target,tau,has_next)
        # Same reader interface across all arms. High-frequency measurements
        # and raw masks remain available even in the compact-state arm.
        state,back,pred,_ = self.reader(y,mask,b.post[:,:,0].detach(),memory,delayed)
        return b,state,back,pred,ctx
