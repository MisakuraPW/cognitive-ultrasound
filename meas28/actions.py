"""Use set-dependent benefits before a single exposure. No reader-to-policy path."""
import math
import torch
from torch import nn
from meas27.adapter import Transfer,Memory,line_signal,selected,inverse_ky
from meas27.transfer_data import ACS
from .sense import solve,GRID

class Interactions(nn.Module):
    """Adapt hset.Selector to any native width, using fresh_TD descriptors.

    A symmetric pair energy lets exchange training and deployment use the same
    set utility. No spacing penalty, diversity target or coverage template.
    """
    def __init__(self):
        super().__init__()
        self.embed=nn.Sequential(nn.Conv1d(79,32,1),nn.SiLU(),
                                 nn.Conv1d(32,32,3,padding=1),nn.SiLU(),nn.Conv1d(32,16,1))
        self.relative=nn.Parameter(torch.zeros(17))
        nn.init.zeros_(self.embed[-1].bias)
        with torch.no_grad():
            self.embed[-1].weight[8:].zero_()
    def forward(self,d,k):
        q,v=self.embed(d).float().chunk(2,1)
        # Matmul uses fp32 to avoid tie artifacts after the mixed-precision encoder.
        with torch.autocast(device_type=d.device.type,enabled=False):
            p=q.transpose(1,2)@v
            p=(p+p.transpose(1,2))*(.5/math.sqrt(8))
        ix=torch.arange(d.size(2),device=d.device)
        dist=(ix[None]-ix[:,None]).abs()
        return (p+self.relative[dist.clamp_max(16)]).masked_fill(dist[None]==0,0.)/math.sqrt(k)

def marginal(pair,prefix):
    return (pair*prefix[:,:,None]).sum(1)

@torch.no_grad()
def select_set(unary,pair,required,free):
    # Complete the plan using only the past; do NOT read an intermediate echo.
    used=required.expand_as(unary).clone()
    score=unary+marginal(pair,used)
    for _ in range(free):
        j=score.masked_fill(used,-torch.inf).argmax(1,keepdim=True)
        used.scatter_(1,j,True)
        score=score+pair.gather(1,j[:,:,None].expand(-1,1,pair.size(-1))).squeeze(1)
    return used

class Experiment(Transfer):
    def __init__(self,domain,mode,method=None):
        super().__init__(domain=='mri')
        self.domain=domain
        self.mode=mode
        self.fixed_reader=self.mr
        self.method=method
        if self.mr:
            if method not in GRID:raise ValueError('a validation-locked fixed method is required')
            # No joint reconstruction model or checkpoint. The optimizer only
            # sees the flow, the score head and optional pair interactions.
            del self.reader
        self.rf_budget=10 if domain=='tue' else 18
        self.rich=('rich' in mode or 'focus' in mode)
        self.primary=1 if 'focus' in mode or (domain=='tue' and self.rich) else 0
        # Same starting weights for shared heads, independent of experimental arms.
        with torch.random.fork_rng(devices=[]):
            self.interact=Interactions() if mode.endswith('set') else None
        if self.rich:
            if self.mr:raise ValueError('receiver features are for ultrasound')
            # Six physical features, folded over depth without downsampling
            # in angle. Initially this is exactly the unmodified field.
            self.extra=nn.Sequential(nn.Conv2d(24,32,3,padding=1),nn.SiLU(),
                                     nn.Conv2d(32,24,1))
            nn.init.zeros_(self.extra[-1].bias)
            nn.init.zeros_(self.extra[-1].weight)

    def observation(self,x):
        return line_signal(x,True) if self.mr else (x[:,self.primary]*2-1).clamp(-1,1)

    def choose(self,previous,rand,explore=False):
        if previous is None or explore or self.interact is None:
            return super().choose(previous,rand,explore)
        d=self.policy.descriptors(previous.truncated())
        unary=self.policy.net(d)[:,0].float()
        pair=self.interact(d,self.spec.lines)
        m=select_set(unary.clamp(-4,4),pair,self.required,self.spec.lines-(ACS if self.mr else 0))
        return m,(unary,pair)

    @staticmethod
    def exchange_logits(score,mask,ids):
        if isinstance(score,tuple):
            unary,pair=score
            # Every alternative shares the same k-1 measurements; any interactions
            # inside that common set cancel in the centered training loss.
            keep=mask.scatter(1,ids[:,:1],False)
            score=unary+marginal(pair,keep)
        return score.gather(1,ids)

    def receive(self,obs,m,previous,state,eps,idx,delay,labels=None,clock=None,has_next=None):
        obs=selected(obs,m)
        extra=None
        if self.rich:
            packed=torch.cat([obs[:,:,i::4] for i in range(4)],1)
            extra=self.extra(packed.contiguous(memory_format=torch.channels_last))
        b,ctx=self.flow(self.observation(obs),m,previous,eps,idx,labels,clock,has_next,evidence=extra)
        if not self.mr:
            s,late,pred,raw=self.reader(obs,m,b,state,delay)
        else:
            with torch.no_grad(),torch.autocast(device_type=obs.device.type,enabled=False):
                prior=None if state is None else state.image
                image=solve(obs,m,self.method,prior)
                raw=inverse_ky(obs)
            empty=image.new_empty(0)
            s,late,pred=Memory(empty,image,empty),None,None
        return b,s,late,pred,raw,ctx

    @torch.no_grad()
    def gain(self,raw,truth,truth_prev,m,previous,memory,eps,idx,draw):
        if not self.mr:
            return super().gain(raw,truth,truth_prev,m,previous,memory,eps,idx,draw)
        ids,alts=self.candidates(m,draw)
        # Only training labels, following action choice. Every swap has identical
        # calibration and identical causal temporal reference.
        with torch.autocast(device_type=raw.device.type,enabled=False):
            images=solve(raw.repeat_interleave(4,dim=0),alts.flatten(0,1),self.method,
                         memory.image.repeat_interleave(4,dim=0))
            risks=(images.view(len(m),4,*truth.shape[1:]).clamp(0,1)-truth[:,None]).square().mean((2,3))
            return ids,(risks.mean(1,keepdim=True)-risks)*(self.width*4*20.)
