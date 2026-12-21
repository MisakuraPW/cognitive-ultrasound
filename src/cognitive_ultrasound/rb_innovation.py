"""One bounded residual on top of frozen local scores. Context ends at t-1."""
import torch
from torch import nn
from .rb_age import reward

ARMS=("s","h","m","v","j")
WIDTH=(2,30,54,62,62)


class Context:
    def __init__(self,d):
        self.age=torch.zeros(1,112,device=d)
        self.last=torch.zeros(1,56,112,device=d)
        self.change=torch.zeros_like(self.last)
        self.seen=torch.zeros_like(self.age,dtype=torch.bool)

    def observe(self,y,mask):
        low=.5*(y[:,::2]+y[:,1::2])
        self.change.copy_(torch.where(mask[:,None],(low-self.last)*self.seen[:,None],self.change))
        self.last.copy_(torch.where(mask[:,None],low,self.last))
        self.seen.logical_or_(mask)
        self.age.copy_(torch.where(mask,0.,self.age+1))


def blocks(x):
    return x.reshape(len(x),8,7,112).mean(2)


def features(scores,s,c,arm):
    log=scores.clamp_min(1e-9).log()
    f=[(log+5)[:,None],(log-log.mean(1,keepdim=True))[:,None]]
    if arm!="s":
        age=c.age
        previous=s.past[0,2,:,0,:]
        recent=(age<2).float()
        neighbor=torch.nn.functional.max_pool1d(recent[:,None],3,1,1)
        f.extend([torch.stack([age/(8+age),s.mask.float(),previous],1),neighbor,
                  blocks(c.last),blocks(c.change)*4,blocks((s.obs[:,::2]-s.obs[:,1::2])*.5)*5])
    if arm in ("m","v","j"):f.extend([blocks(s.mu),4*blocks(s.delta),4*blocks(s.innovation)])
    if arm in ("v","j"):f.append(blocks(s.z.var(1,unbiased=False))*100)
    x=torch.cat(f,1).clamp(-6,6)
    if x.shape[1]!=WIDTH[ARMS.index(arm)]:raise ValueError("features")
    return torch.nn.functional.pad(x,(0,0,0,62-x.shape[1]))


def correlation(z):
    e=(z-z.mean(1,keepdim=True)).reshape(len(z),4,8,7,112).transpose(1,2).flatten(2,3)
    norm=e/(e.square().sum(2,keepdim=True)+28*.0025).sqrt()
    return norm.transpose(2,3)@norm


def local(b,age):
    scale=b.std(1,unbiased=False,keepdim=True).clamp_min(1e-6)
    return b+.5*scale*reward(age,"local"),scale


class Increment(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:raise ValueError(arm)
        self.arm=arm
        self.body=nn.Sequential(nn.Conv1d(62,40,5,padding=2),nn.SiLU(),
                                nn.Conv1d(40,40,5,padding=2),nn.SiLU())
        self.query=nn.Conv1d(40,8,1)
        self.output=nn.Conv1d(40,17,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        d=torch.arange(112,dtype=torch.float32)
        self.register_buffer("distance",torch.exp(-(d[:,None]-d).abs()[None]/
                             torch.tensor([1,2,3,4,6,8,12,16])[:,None,None]))

    def factors(self,x):
        # All arms share an identical network. One additional input only in J.
        x=x[:,:WIDTH[ARMS.index(self.arm)]]
        x=torch.nn.functional.pad(x,(0,0,0,62-x.shape[1]))
        h=self.body(x)
        base,key,a=self.output(h).split((1,8,8),1)
        return base[:,0],key,a,self.query(h)

    def sampled(self,x,corr,order,cols,pos):
        # Exactly the proposed perturbation at the historical prefix. No
        # supervision from a different trajectory after the swapped action.
        b,key,a,q=self.factors(x)
        def gather(v,j):
            return v.gather(2,j[:,None].expand(-1,8,-1))
        k=gather(key,order)
        r=self.distance[:,order[:,:,None],cols[:,None,:]].permute(1,0,2,3)
        if self.arm=="j":r=r+.5*corr
        pair=k.transpose(1,2)@gather(q,cols)/8**.5+(gather(a,order)[:,:,:,None]*r).mean(1)
        valid=torch.arange(14,device=x.device)[None,:]<pos[:,None]
        return .5*b.gather(1,cols).tanh()+(.25/13)*(pair.tanh()*valid[:,:,None]).sum(1)

    def forward(self,x,corr=None):
        base,key,a,q=self.factors(x)
        relation=self.distance[None]
        if self.arm=="j":relation=relation+.5*corr
        pair=key.transpose(1,2)@q/8**.5+(a[:,:,:,None]*relation).mean(1)
        # Total shift for any candidate after 0..13 picks is below .75 base SD.
        return .5*base.tanh(),(.25/13)*pair.tanh()

    def adjust(self,b,w,scores,s,c):
        prior,scale=local(b,c.age)
        d,p=self(features(scores,s,c,self.arm),correlation(s.z) if self.arm=="j" else None)
        return prior+scale*d,w+scale[:,:,None]*p
