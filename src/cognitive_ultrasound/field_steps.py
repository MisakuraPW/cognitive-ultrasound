"""Train and validate exactly the same online system, with reusable CUDA graphs.

All stochastic inputs are explicit. A cold block has no previous state. Subsequent
blocks carry their own state without frames from the future. Padding never incurs
loss and each new video batch has a separate cold start.
"""
from typing import NamedTuple

import torch

from .field_model import Field, PARTICLES, LINES, masked, ld
from .rb_dual import State

FIT = ("velocity","center","crps","local","instant","lag","forecast","risk_head","valid")
VAL = ("now_db","late_db","prior","after_local","center","ensemble","var","sharp",
       "age","overlap","energy","detail_err","spread","valid","warm")


class Sample(NamedTuple):
    x: torch.Tensor
    remaining: torch.Tensor
    noise: torch.Tensor
    picks: torch.Tensor
    tau: torch.Tensor
    exploration: torch.Tensor


def sample(x,remaining,d,seed,fit,temperature=0.,particles=PARTICLES,probe=False):
    H,W = x.shape[-2]//2,x.shape[-1]
    t,b = len(x)-2,x.shape[1]
    gen = torch.Generator(device=x.device).manual_seed(seed)
    k = particles+int(fit)
    idx = torch.randint(particles,(t,b,k),device=x.device,generator=gen)
    tau = torch.rand((t,b),device=x.device,generator=gen)
    r = torch.rand((t,b,W),device=x.device,generator=gen)
    if fit:
        r = -(-r.clamp_(1.e-6,1.-1.e-6).log_()).log_()*temperature
    eps = torch.randn((t,b,k,2,1,H,W),device=x.device,generator=gen)
    if probe and fit:
        # Match counterfactual offsets and swaps before optional detail noise.
        extra=torch.rand((t,b,W+1),device=x.device,generator=gen)
        r=torch.cat((r,extra),2)
    if d==2:
        # Paired experiments use identical low-channel innovations, indices and clocks.
        eps=torch.cat((eps,torch.randn(eps.shape,device=x.device,generator=gen)),4)
    return Sample(x,remaining,eps,idx,tau,r)


def mse(a,b):
    return (a-b).square().mean((1,2))


def db(a,b):
    return 10*torch.log10(4/mse(a,b).clamp_min(1.e-12))


def observation_risk(b,ctx,truth,mask,budget=LINES):
    correction=mask.shape[1]/(mask.shape[1]-budget)
    prior,base,ctr,_=ctx
    x=b.post[:,:,0]
    low=truth[:,0]
    miss=~mask[:,None]
    def missing(y):
        return (y*miss).mean((1,2))*correction
    def err(y):
        return missing((y-low).square())
    risk = [err(prior[:,0]),err(base[:,0]),err(ctr[:,0,0]),err(x.mean(1))]
    v=missing(x.var(1,unbiased=True))
    width=missing(x.std(1,unbiased=False))
    # Conditional calibration: a correct ensemble should indicate large errors.
    z=x.sort(1).values
    k=x.size(1)
    if k==4:
        spread=(3*(z[:,3]-z[:,0])+(z[:,2]-z[:,1]))/12
    else:
        weights=2*torch.arange(k,dtype=z.dtype,device=z.device)+1-k
        spread=(z*weights[None,:,None,None]).sum(1)/(k*(k-1))
    sharp=missing((x-low[:,None]).abs().mean(1)-spread)
    energy=err(ctr[:,0,0])-err(x.mean(1))
    detail=(missing((b.post[:,:,1].mean(1)-truth[:,1]).square())
            if b.post.size(2)==2 else torch.zeros_like(v))
    return (*risk,v,sharp,energy,detail,width)


def execute(net,q,old,reader,fit,amp):
    x,n,noise,picks,tau,perturb=q
    b=len(n)
    d=net.flow.d
    spec=net.spec
    if x.shape[-2:]!=(spec.height,spec.width) or noise.shape[2]!=spec.particles+int(fit):
        raise ValueError("sample and network dimensions do not match")
    cold=old is None
    steps=len(x)-2
    stage=getattr(net,"stage",None)
    records=[]
    metrics=x.new_zeros(len(stage.fit if stage else FIT)) if fit else x.new_zeros(b,len(stage.val if stage else VAL))
    with torch.set_grad_enabled(fit), torch.autocast(device_type=x.device.type,
            dtype=torch.bfloat16,enabled=amp and fit):
        for t in range(steps):
            init=cold and t==0
            lag=not cold or t>=2
            live=(t<n).float()
            nxt=(t+1<n).float()
            if init:
                m=net.policy.cold_mask.expand(b,-1)
            else:
                decide=stage.decide if stage and fit else net.policy.choose
                m,score=decide(old.truncated(),perturb[t,:,:spec.width] if fit else None)
            # Action first. The simulator exposes only the selected measurements.
            truth=x[t+1]
            obs=masked(truth,m)
            labels=ld(truth)
            if fit:
                target=torch.stack((labels[:,:d],ld(x[t+2])[:,:d]),1)
                belief,s,late,pred,ctx=net.receive(obs,m,old,reader,noise[t],picks[t],
                                                  lag,target,tau[t],nxt)
                cost=net.flow.losses(belief,ctx,m,target,nxt,warm=not init)
                y=mse(s.image,truth)*spec.correction
                delay=mse(late,x[t])*spec.correction if lag else y*0.
                predict=mse(pred,truth) if not init else y*0.
                value=(net.policy.supervision(score,ctx[0],labels) if not init else y*0.)
                values=torch.cat((cost,torch.stack((y,delay,predict,value,live),1)),1)
                if stage:
                    if lag:
                        records.append((old.truncated(),reader.truncated(),m,score))
                    values=stage.training(values)
                metrics=metrics+(values*live[:,None]).sum(0)
            else:
                belief,s,late,pred,ctx=net.receive(obs,m,old,reader,noise[t],picks[t],lag)
                score0=db(s.image,truth)
                # Accumulate the actual displayed frames. First and last use
                # the immediate estimate, every interior target is revisited once.
                score_late = score0 if init else score0*(1-nxt)
                if lag:
                    score_late = score_late + db(late,x[t])
                valid_warm=live*0 if init else live
                r0,r1,r2,r3,var,sharp,energy,detail,spread=observation_risk(belief,ctx,labels,m,spec.lines)
                age=belief.age.mean(1)
                overlap=(m & reader.mask).float().sum(1) if not init else live*0
                aux=torch.stack((r0,r1,r2,r3,var,sharp,age,overlap,energy,detail,spread),1)
                if stage:
                    aux=torch.cat((aux,stage.geometry(m,belief)),1)
                metrics=metrics+torch.cat((torch.stack((score0,score_late),1)*live[:,None],
                   aux*valid_warm[:,None],torch.stack((live,valid_warm),1)),1)
            # Only through and T propagate gradient across belief updates. The
            # controller and readout remain independent of that gradient.
            old=belief if fit and net.flow.cross_frame else belief.truncated()
            reader=s
        if fit:
            if stage:
                metrics=stage.probe(metrics,q,records)
            # Coefficients apply to unnormalised MSE on [-1,1]. Score loss trains
            # only the policy, never the posterior or the reader.
            loss=(metrics[0]+metrics[1]+.1*(metrics[2]+metrics[3])+metrics[4]+metrics[5]+
                  .1*metrics[6]+.1*metrics[7])/(steps*b)
    if fit:
        loss.backward()
    return metrics.detach(),old.truncated(),reader.truncated()


def clone_group(x):
    return None if x is None else type(x)(*(v.detach().clone() for v in x))


def copy_group(dst,src):
    if dst is None and src is None:
        return
    for d,s in zip(dst,src,strict=True):
        d.copy_(s)


class Runner:
    """A graph keeps its own static gradients and outputs. The optimizer always
    lives outside graph capture; its parameters and moment tensors are shared."""
    def __init__(self,net,fit,amp):
        self.net,self.fit,self.amp=net,fit,amp
        self.params=tuple(net.parameters())
        self.graph=None

    def eager(self,q,b,s):
        if self.fit:
            self.net.zero_grad(set_to_none=True)
        return execute(self.net,q,b,s,self.fit,self.amp)

    def capture(self,q,b,s):
        self.args=tuple(map(clone_group,(q,b,s)))
        if self.fit:
            self.net.zero_grad(set_to_none=True)
        g=torch.cuda.CUDAGraph()
        stream=torch.cuda.current_stream()
        with torch.cuda.graph(g,stream=stream):
            self.result=execute(self.net,*self.args,self.fit,self.amp)
        if self.fit:
            self.grads=tuple(p.grad for p in self.params)
            if any(v is None for v in self.grads):
                raise ValueError("unused parameter in graph")
        self.graph=g

    def __call__(self,q,b,s):
        if self.graph is None:
            return self.eager(q,b,s)
        for a,v in zip(self.args,(q,b,s),strict=True):
            copy_group(a,v)
        self.graph.replay()
        if self.fit:
            for p,g in zip(self.params,self.grads,strict=True):
                p.grad=g
        return self.result


def flatten(result):
    z,b,s=result
    return (z,*b,*s)


def assert_close(a,b):
    for x,y in zip(a,b,strict=True):
        if x.is_floating_point() and not torch.isfinite(x).all().item():
            raise ValueError("nonfinite graph value")
        torch.testing.assert_close(x,y,rtol=2.e-5,atol=2.e-6,equal_nan=False)
