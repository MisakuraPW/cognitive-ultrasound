"""Instrument a frozen Flow without changing its trained velocity or policy."""
from dataclasses import dataclass
import torch

from cognitive_ultrasound.field_model import Field, pack, unpack


def mesh(key):
    """Return a rule and endpoints. An Hn run uses exactly n velocity calls."""
    alg, n = key[0], int(key[1:])
    if alg not in 'EHLR' or n <= 0 or (alg=='H' and n%2):
        raise ValueError(key)
    count=n//2 if alg=='H' else n
    s=[i/count for i in range(count+1)]
    if alg=='L':
        s=[x*x for x in s]
    if alg=='R':
        s=[1-(1-x)**2 for x in s]
    return alg,s


def solve(source, velocity, key, record=None):
    alg,t=mesh(key)
    x=source
    for u,v in zip(t[:-1],t[1:]):
        h=v-u
        k=velocity(x,u)
        if alg=='H':
            k=(k+velocity(x+h*k,v))*.5
        y=x+h*k
        if record is not None:
            record(u,h,x,k,y)
        x=y
    return x


class EchoPath:
    def __init__(self, net, y, mask, old):
        self.model,self.mask,self.old=net.flow,mask,old
        self.ctr,self.cond,_,_,age,last,self.obs=net.flow.prepare(y,mask,old)
        self.last=torch.where(mask[:,None,None],self.obs,last)
        self.age=torch.where(mask,0.,(age+1).clamp_max(32.))

    def start(self, eps, idx):
        return self.model.source(eps,idx,self.old,self.mask,self.ctr)

    def velocity(self,u,s):
        b,k,_,d,h,w=u.shape
        x=pack(u.reshape(-1,2*d,h,w))
        ctx=self.cond[:,None].expand(-1,k,-1,-1,-1).flatten(0,1)
        t=x.new_full((b*k,1,h//2,w),s)
        inp=torch.cat((x,ctx,t),1)
        v=self.model.velocity(inp.contiguous(memory_format=torch.channels_last))
        v=unpack(v.float()).reshape_as(u)
        return torch.stack([v[:,:,0].masked_fill(self.mask[:,None,None,None],0.),v[:,:,1]],2)

    def finish(self,u):
        x=(self.ctr[:,None]+u).clamp(-1.5,1.5)
        post=torch.where(self.mask[:,None,None,None],self.obs[:,None,:x.size(3)],x[:,:,0])
        return Field(post,x[:,:,1],self.last,self.age)

    def __call__(self,source,key,record=None):
        return self.finish(solve(source,self.velocity,key,record))


def scrambled(field, shift):
    # Relabel particles separately by column. Keep current/next links, all depths
    # and both frequency bands paired. shift B,W applies a cyclic permutation.
    k=field.post.shape[1]
    ix=(torch.arange(k,device=shift.device)[None,:,None]+shift[:,None])%k
    gather=lambda x:x.gather(1,ix[:,:,None,None,:].expand_as(x))
    return field._replace(post=gather(field.post),forecast=gather(field.forecast))


def read_scores(policy, b, arm="full"):
    """Frozen head feature interventions. Zero covariance is a descriptor change."""
    f=policy.descriptors(b)
    if arm in ("mean","marginal"):
        q=f.clone()
        z=q[:,:77].reshape(len(q),11,7,-1)
        if arm=="mean":
            z[:,3:7]=0.
            z[:,10]=0.
        else:
            # Use marginal variances for the change SD, then remove both products.
            a=b.post[:,:,0].var(1,correction=0)
            c=b.forecast[:,:,0].var(1,correction=0)
            z[:,4]=(a+c).sqrt().reshape(len(q),7,-1,a.shape[-1]).mean(2)
            z[:,5:7]=0.
        f=q
    elif arm != "full":
        raise ValueError(arm)
    s=policy.net(f)[:,0].float().clamp(-4.,4.)
    return s,f


def candidates(score,flip):
    """Two legal matched comparisons with a common, independent reference ranking.

    Edge: swap ranks 14 vs 15. Block: ranks 12,15,18 vs 13,14,17.
    No future observation enters. A/B ordering is randomised before revealing values.
    """
    order=score.argsort(dim=1,descending=True,stable=True)
    pairs=[]
    for n,aa,bb in ((13,[14],[15]),(11,[12,15,18],[13,14,17])):
        shared=torch.zeros_like(score,dtype=torch.bool).scatter_(1,order[:,:n],True)
        def act(cols):
            return shared.scatter(1,order[:,[j-1 for j in cols]],True)
        pairs.append(torch.stack([act(aa),act(bb)],1))
    m=torch.stack(pairs,1)
    return torch.where(flip[:,:,None,None],m.flip(2),m)


def delta(masks):
    return masks[:,:,0].float()-masks[:,:,1].float()


def pair_gap(s,dm):
    return (dm*s[:,None]).sum(-1)


def repeat(obj,n):
    return type(obj)(*(x.repeat_interleave(n,0) for x in obj))


def outcomes(net,belief,reader,masks,y0,y1,eps,ix):
    """All four branches use the same canonical posterior, memory and RNG.

    y1 is hidden until masks are committed. A read at t+1 gives immediate
    y1 and one-step-late y0. This is the gain head's training convention.
    """
    b,c,_,w=masks.shape
    q=c*2
    mat=masks.reshape(b*q,w)
    def dup(x):
        return x.repeat_interleave(q,0)
    _,s,late,_,_=net.receive(torch.where(mat[:,None],dup(y1),0.),mat,
        repeat(belief,q),repeat(reader,q),dup(eps),dup(ix),True)
    unseen=~masks.any(2)
    def loss(pred,truth,hidden):
        err=(pred-dup(truth)).square().mean(1).reshape(b,c,2,w)
        return err.mean(-1), ((err*hidden[:,:,None]).sum(-1)/
                               hidden.sum(-1,keepdim=True).clamp_min(1))
    n,u=loss(s.image,y1,unseen)
    p,r=loss(late,y0,unseen & (~reader.mask[:,None]))
    return dict(now=n,late=p,hidden_now=u,hidden_late=r,dual=(n+p)/2)


def energy_parts(x,v,h,y):
    # Population (not unbiased) moments, on real/complex coordinates, K in dim 1.
    def prod(a,b):
        return (a.conj()*b).real
    def pooled(a):
        return a.flatten(1).mean(1)
    xc=x-x.mean(1,keepdim=True)
    vc=v-v.mean(1,keepdim=True)
    c=v.mean(1)
    center=pooled(prod(c,c))
    inner=pooled(prod(vc,vc))
    vx=prod(xc,xc).mean(1)
    vy=y.var(1,correction=0)
    cov=prod(xc,vc).mean(1)
    extra=h*h*prod(vc,vc).mean(1)
    residual=(vy-vx-2*h*cov-extra).abs().flatten(1).amax(1)
    return dict(center=center,inner=inner,energy=pooled(prod(v,v)),
        variance=pooled(vx),dvar=pooled(vy-vx),linear=pooled(2*h*cov),
        quadratic=pooled(extra),error=residual)
