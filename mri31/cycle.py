"""Retrospective segmented cine. A sweep is a simulated information boundary,
not a recovered heart beat. Inference never receives a fully sampled target."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .network import greedy
from .physics import adj, encode, consistent, as_complex, as_real, ifft, maps, reveal, rss
from .run import cold, ssim


def mixed_precision(y):
    return torch.autocast(device_type=y.device.type, dtype=torch.bfloat16, enabled=y.is_cuda)


def measured(y, masks):
    return torch.where(masks[:, :, None, None], y, 0.)


def high_band(w, device):
    return (torch.arange(w, device=device)-w//2).abs() >= w/4


@dataclass
class Decision:
    phase: int
    sweep: int
    previous: object
    visible: torch.Tensor
    known: torch.Tensor
    chosen: torch.Tensor

    def scores(self, net, ctr, meta, budget):
        return net.policy(self.previous, self.visible, ctr, meta, budget,
                          True, True, True, acquired=self.known)


@dataclass
class Trace:
    mask: torch.Tensor
    peripheral: list
    probe: object = None


def noise_stream(y, seed):
    # Keep identical per-phase noise in each replay, including legacy RNG advances.
    gen = torch.Generator(device=y.device).manual_seed(seed)
    t,b,_,h,w = y.shape
    for i in range(t):
        if i:
            torch.rand(b,w,device=y.device,generator=gen)
        yield torch.randn(b,4,4,h,w,device=y.device,generator=gen)


@torch.no_grad()
def acquire(net, y, meta, budget, seed, rounds, probe=None, override=None):
    """0 = original phase stream, 1 = ACS then one planned sweep, 2+ = segmented.
    probe=(sweep, phase) checkpoints a decision for credit assignment. An optional
    intervention replaces only this decision. Subsequent decisions are recomputed.
    """
    t,b,_,_,w = y.shape
    if net.mode not in ('wide','joint') or t<2 or budget.w!=w:
        raise ValueError('expected joint FM and a multi-phase cine')
    ctr = budget.center(b, y.device)
    n = budget.k-budget.acs
    if not 0 <= rounds <= n:
        raise ValueError('infeasible segment count')
    if probe is not None and not (0<=probe[0]<max(1,rounds) and 0<probe[1]<t):
        raise ValueError('fixed first phase cannot be intervened on')
    if override is not None and probe is None:
        raise ValueError('unspecified intervention')
    mask = ctr[None].expand(t,-1,-1).clone()
    trace = Trace(mask, [])
    # Preserve the complete original cold set across schedules. Split it once.
    fixed = net.choose(None, reveal(y[0],ctr), ctr, meta, budget, cold(ctr))[0] & ~ctr
    order = cold(ctr).masked_fill(~fixed,-1).topk(n).indices
    steps = max(rounds,1)
    with mixed_precision(y):
        for j in range(steps):
            left, right = j*n//steps, (j+1)*n//steps
            delta = torch.zeros_like(mask)
            delta[0].scatter_(1,order[:,left:right],True)
            # Re-filter the accumulated tape from scratch once per planning pass.
            # This keeps age on the phase clock and never counts a line twice.
            old = None
            for i,noise in enumerate(noise_stream(y,seed)):
                known = mask[i].clone()
                obs = reveal(y[i],known)
                if i:
                    event = Decision(i,j,old,obs,known,None)
                    scores = event.scores(net,ctr,meta,budget)
                    chosen = greedy(*scores,known,budget.acs+right,budget.acs+left)
                    if probe == (j,i):
                        if override is not None:
                            if (override.dtype != torch.bool or override.shape != known.shape
                                    or (known & ~override).any()
                                    or not (override.sum(1)==budget.acs+right).all()):
                                raise ValueError('intervention changed a prior read or the budget')
                            chosen = override
                        event.chosen = chosen
                        trace.probe = event
                    delta[i] = chosen & ~known
                if rounds == 0:
                    # Original policy commits each phase before moving to the next.
                    known = known | delta[i]
                    obs = reveal(y[i],known)
                if i+1 < t:
                    old,_,_ = net.update(old,obs,known,ctr,noise)
            # In segmented mode no value from this sweep was available to the
            # planner. The next pass is the earliest it can influence an action.
            if (mask & delta).any() or not (delta.sum(-1)==right-left).all():
                raise RuntimeError('duplicate or incomplete readout')
            mask |= delta
            trace.peripheral.append(delta)
    if not (mask.sum(-1)==budget.k).all() or (ctr & ~mask).any():
        raise RuntimeError('budget violation')
    return trace


@torch.no_grad()
def replay(net, data, mask, ctr, seed, *, legacy=True, conditions=True):
    """After sealing actions, replay identical FM features for all acquisition clocks.
    Rephase complex features into the same sensitivity basis as the cycle reader.
    """
    obs = measured(data,mask)
    if not (ctr & mask).eq(ctr).all():
        raise ValueError('missing calibration')
    sens = maps(obs.mean(0),ctr)
    bb = mem = None
    features, immediate, lag = [], [], []
    with mixed_precision(obs):
        for i,noise in enumerate(noise_stream(obs,seed)):
            bb,inp,_ = net.update(bb,obs[i],mask[i],ctr,noise)
            if conditions:
                base,innovation,sd,mean = inp
                align = (sens.conj()*bb.maps).sum(1)
                features.append(torch.cat([as_real(mean*align),as_real(base*align),
                                           as_real(innovation*align),sd[:,None]],1))
            if legacy:
                mem,im,prev,_ = net.reconstruct(bb, inp, obs[i], mask[i], mem, True)
                immediate.append(im)
                if prev is not None:
                    lag.append(prev)
    ctx = torch.stack(features) if conditions else None
    old = (torch.stack(immediate),torch.stack(lag+[immediate[-1]])) if legacy else None
    return sens,ctx,old


def cg_dc(proposal, rhs, s, mask, lam, steps):
    """Solve (E* M E + lambda I)x = E* y + lambda proposal per cardiac phase."""
    def normal(z):
        return adj(reveal(encode(z,s),mask),s)+lam*z
    def norm2(z):
        return z.abs().square().sum((-2,-1),keepdim=True)
    x = proposal
    p = r = rhs + lam*proposal - normal(x)
    rr = norm2(r)
    for _ in range(steps):
        a = normal(p)
        alpha = rr / (p.conj()*a).real.sum((-2,-1),keepdim=True).clamp_min(1e-12)
        x = x + alpha*p
        r = r - alpha*a
        new = norm2(r)
        p = r + (new/rr.clamp_min(1e-12))*p
        rr = new
    return x


class STBlock(nn.Module):
    """Spatial + periodic temporal refinement, no pooling of the cardiac clock."""
    def __init__(self, cin, d):
        super().__init__()
        self.spatial = nn.Sequential(nn.Conv3d(cin,d,(1,3,3),padding=(0,1,1)),
                                     nn.GroupNorm(4,d),nn.SiLU())
        self.temporal = nn.Sequential(nn.Conv3d(d,d,(3,1,1),padding=(1,0,0),padding_mode='circular'),
                                      nn.GroupNorm(4,d),nn.SiLU())

    def forward(self,x):
        h = self.spatial(x)
        return h+self.temporal(h)


class Refine(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.top = STBlock(16,width)
        self.deep = nn.Sequential(STBlock(width,2*width),STBlock(2*width,2*width))
        self.out = nn.Sequential(STBlock(3*width,width),nn.Conv3d(width,2,1))

    def forward(self,x):
        a = self.top(x)
        low = self.deep(F.avg_pool3d(a,(1,2,2)))
        up = F.interpolate(low,size=a.shape[2:],mode='nearest')
        return self.out(torch.cat([a,up],1)).float()


class CycleReader(nn.Module):
    """All measured phases, complex multi-coil operator, deterministic RSS output.
    Data have shape [phase,batch,coil,x,ky]. No reference image is an input.
    """
    def __init__(self, width=24, cascades=6, cg=3):
        super().__init__()
        if min(cascades,cg)<1 or width%4:
            raise ValueError('reader dimensions')
        self.refine = nn.ModuleList(Refine(width) for _ in range(cascades))
        self.lambda_log = nn.Parameter(torch.full((cascades,),-2.))
        self.cg = cg

    def forward(self,data,mask,sens,context):
        t,b,_,h,w = data.shape
        obs = measured(data,mask)
        m = mask.flatten(0,1)
        s = sens[None].expand(t,-1,-1,-1,-1).flatten(0,1)
        y = obs.flatten(0,1)
        rhs = adj(y,s)
        # Frequency-wise count normalization avoids treating missing values as data.
        pooled = obs.sum(0)/mask.sum(0).clamp_min(1)[:,None,None,:]
        shared = adj(pooled,sens)[None].expand(t,-1,-1,-1).flatten(0,1)
        psf = ifft(m.float()).abs()[:,None,:].expand(-1,h,-1)
        fm = context.flatten(0,1) if context is not None else rhs.real.new_zeros(t*b,7,h,w)
        fixed = torch.cat([as_real(rhs),as_real(shared),psf[:,None],fm],1)
        x = rhs
        for i,layer in enumerate(self.refine):
            # Capture this layer by value for backward recomputation.
            def step(z,loglam,layer=layer):
                grad = adj(reveal(encode(z,s),m),s)-rhs
                features = torch.cat([as_real(z),as_real(grad),fixed],1)
                sequence = features.unflatten(0,(t,b)).permute(1,2,0,3,4)
                update = layer(sequence).permute(2,0,1,3,4).flatten(0,1)
                prior = z-grad+.08*as_complex(update)
                return cg_dc(prior,rhs,s,m,F.softplus(loglam)+1e-3,self.cg)
            args = (x,self.lambda_log[i])
            x = (checkpoint(step,*args,use_reentrant=False) if torch.is_grad_enabled()
                 else step(*args))
        fitted = consistent(x,y,m,s)
        return rss(fitted).unflatten(0,(t,b)),fitted.unflatten(0,(t,b))


def quality_loss(image,truth):
    """One scalar per slice. Full-reference values appear only in training/scoring."""
    peak = truth.amax((0,2,3)).clamp_min(1e-7)[None,:,None,None]
    a,b = image/peak,truth/peak
    err = a-b
    structural = 1-ssim(a.flatten(0,1),b.flatten(0,1)).reshape(a.shape[:2]).mean(0)
    temporal = (err-err.roll(1,0)).abs().mean((0,2,3))
    return err.abs().mean((0,2,3))+3*err.square().mean((0,2,3))+.12*structural+.1*temporal
