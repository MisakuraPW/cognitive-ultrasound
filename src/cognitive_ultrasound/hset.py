"""H4 innovation gates and H1/H2 conditional set acquisition. No teacher action targets."""
import torch
from torch import nn
from .predict_core import chart, packed, depth_chart, integrate, crps_parts
from .calibrate_fm import joint
from .sequence_belief import choose

ARMS = ("update", "score", "particles", "structured", "joint")


class Gates(nn.Module):
    """Interpolate the two non-overlapping components of the original FM step."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(8, 24, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(24, 2, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, old, raw, mask, obs, p):
        m = old.mean(1)
        a = joint(m, obs, mask, p)
        b = raw.mean(1) - m - a
        r = (depth_chart(obs)-m)*mask[:, None]
        x = torch.stack((m, old.std(1, unbiased=False), raw.std(1, unbiased=False),
                         r, a, b, mask[:, None].expand_as(m).float(), a.abs()), 1)
        u, v = self.net(x).tanh().unbind(1)
        return raw + (u*a + v*b)[:, None]


class Selector(nn.Module):
    """Spatial processing precedes invariant pooling. Learned conditional pair effects."""
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.encode = nn.Sequential(nn.Conv1d(112, 48, 5, padding=2), nn.SiLU(),
                                    nn.Conv1d(48, 48, 5, padding=2), nn.SiLU())
        self.context = nn.Sequential(nn.Conv1d(96, 64, 5, padding=2), nn.SiLU(),
                                     nn.Conv1d(64, 34, 1))
        self.offset = nn.Parameter(torch.zeros(112))
        i = torch.arange(112)
        self.register_buffer("distance", (i[:, None]-i).abs())
        j = i.double()
        d = (torch.pi/112*j[:56,None]*(j[None]+.5)).cos()*(2/112)**.5
        d[0] /= 2**.5
        self.register_buffer("projector", (d.T@d).float())

    def forward(self, z, scores):
        if self.mode == "score":
            # Log transform is fixed. No particles, depth or history enter this arm.
            x = (scores.clamp_min(1e-9).log()+5)[:,None,None].expand(-1,4,112,-1)
        elif self.mode == "particles":
            x = torch.cat([z,z],2)
        else:
            mu = z.mean(1,keepdim=True)
            x = torch.cat([mu.expand_as(z), 8*((z-mu)@self.projector)],2)
        f = self.encode(x.flatten(0,1)).reshape(len(z),4,48,112)
        h = self.context(torch.cat((f.mean(1), f.var(1,unbiased=False)),1))
        base, amplitude, k, q = h.split([1,1,16,16],1)
        # row i is the change of all candidate logits after including i.
        pair = (k.transpose(1,2)@q)/4 + self.offset[self.distance]*(
            1 + amplitude.transpose(1,2).tanh())
        return base[:,0], pair


@torch.no_grad()
def select(scores, pairs):
    batch = torch.arange(len(scores), device=scores.device)
    order = []
    used = torch.zeros_like(scores,dtype=torch.bool)
    for _ in range(14):
        j = scores.masked_fill(used, -torch.inf).argmax(1)
        used[batch,j] = True
        scores = scores + pairs[batch,j]
        order.append(j)
    return used, torch.stack(order,1)


class Strategy(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in (*ARMS,"original"):
            raise ValueError(arm)
        with torch.random.fork_rng(devices=[]):
            self.gates = Gates() if arm in ("update","joint") else None
        self.selector = None if arm in ("update","original") else Selector(arm)

    def plan(self, model, z):
        if self.selector is None:
            return choose(model.scores(packed(model,z))), None
        score = model.scores(packed(model,z)) if self.selector.mode=="score" else None
        b,w = self.selector(z,score)
        m,o = select(b,w)
        return m,(b,w,o)

    def assimilate(self, model, z, obs, mask, eps, p):
        sparse = obs.masked_fill(~mask[:,None],0)
        next_z = chart(model,integrate(model,packed(model,z),sparse,mask,eps))
        return next_z if self.gates is None else self.gates(z,next_z,mask,sparse,p)


@torch.no_grad()
def marginal(e, p, idx, valid):
    """All 112 exact one-line marginal gains conditional on the prefix (Schur complement)."""
    # e: B x 56 x 112, prefix has at most 13 columns, padded entries disappear.
    p = p.to(e)
    rows = p[idx]*valid[:,:,None]
    block = rows.gather(2,idx[:,None].expand(-1,len(idx[0]),-1))*valid[:,None]
    noise = 1-p[0,0]
    coeff = torch.linalg.solve(block+noise*torch.eye(idx.shape[1],device=p.device,dtype=p.dtype), rows)
    residual = e - (e.gather(2,idx[:,None].expand(-1,56,-1))*valid[:,None])@coeff
    cond = p - rows.transpose(1,2)@coeff
    g = cond/(cond.diagonal(dim1=1,dim2=2)+noise)[:,None]
    drop = 2*(residual*(residual@g)).sum(1)-residual.square().sum(1)*g.square().sum(1)
    return drop/e.square().sum((1,2)).clamp_min(1e-9)[:,None]


def policy_loss(plan, error, p, key):
    base,w,order = plan
    b = len(error)
    # Same history, empty prefix, policy prefix and random prefix. Labels never drive actions.
    alt = torch.rand(b,112,generator=key,device=base.device).argsort(1)
    idx = torch.cat((order[:,:13],order[:,:13],alt[:,:13]))
    count = torch.randint(1,14,(3*b,1),generator=key,device=base.device)
    count[:b] = 0
    valid = torch.arange(13,device=base.device)[None]<count
    prefix = torch.zeros(3*b,112,device=base.device).scatter_(1,idx,valid.float())
    truth = marginal(error.detach().repeat(3,1,1),p,idx,valid)
    center = (truth*(1-prefix)).sum(1,keepdim=True)/(112-count)
    std = (((truth-center).square()*(1-prefix)).sum(1,keepdim=True)/(112-count)).sqrt()
    target = ((truth-center)/std.clamp_min(1e-6)).clamp(-4,4)
    logits = base.repeat(3,1)+(prefix[:,None]@w.repeat(3,1,1)).squeeze(1)
    prob = target.masked_fill(prefix.bool(),-torch.inf).softmax(-1)
    return -(prob*logits.masked_fill(prefix.bool(),-1e6).log_softmax(-1)).sum(-1).mean()


def state_loss(z, target, mask):
    err = z.mean(1)-target
    free = (~mask)[:,None]
    crps = crps_parts(z,target)[0]
    return ((crps+err.square())*free).mean()+.25*(err.square()*mask[:,None]).mean()
