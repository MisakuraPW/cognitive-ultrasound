"""One local correction of the F0 posterior. Only sparse inputs enter the update."""
import numpy as np
import torch
from torch import nn
from .hset_train import (depth_chart,from_cold,generator,packed,process_noise,
                         Strategy,reveal,tick,batch,save,load,measure)
from .hset import select
from .predict_core import crps_parts
from .preparation.common import digest,atomic_json
from .predict_report import table
from .selector_pair import adapt_scores

MODES=("mean","joint","readout")
EPOCHS=5


class Correct(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Conv2d(10,24,(3,5),padding=(1,2)),nn.SiLU(),
                                 nn.Conv2d(24,24,(3,5),padding=(1,2)),nn.SiLU(),
                                 nn.Conv2d(24,2,1))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)
        self.register_buffer("depth",torch.linspace(-1.,1.,56)[None,:,None])

    def forward(self,old,raw,y,mask,mode):
        if mode=="base":
            return raw,raw
        if mode not in MODES:
            raise ValueError(mode)
        prev=old.mean(1)
        mu=raw.mean(1)
        visible=mask[:,None].expand_as(prev)
        obs=depth_chart(reveal(y,mask))
        innovation=torch.where(visible,obs-prev,0.)
        left=nn.functional.pad(prev,(1,1),mode="replicate")
        x=torch.stack([prev,mu,mu-prev,old.std(1,unbiased=False),raw.std(1,unbiased=False),
                       visible.float(),innovation,torch.where(visible,obs-mu,0.),
                       self.depth.expand_as(prev),left[...,2:]+left[...,:-2]-2*prev],1)
        shift,log_scale=self.local(x).tanh().unbind(1)
        output=raw+.20*shift[:,None]
        if mode!="mean":
            output=output+torch.expm1(.60*log_scale)[:,None]*(raw-mu[:,None])
        return output,(raw if mode=="readout" else output)


@torch.no_grad()
def action(policy,net,z,scale):
    s=net.scores(packed(net,z))
    if scale is not None:
        s=adapt_scores(s,*scale)
    return select(*policy.selector(z,s))[0]


def loss_map(z,target):
    return .5*(z.mean(1)-target).abs()+.5*crps_parts(z,target)[0]


def unroll(model,head,mod,items,mode,key,*,scale=None,forced=None,train=False,times=None):
    x,pair,m0,y0,lengths=items
    state=readout=from_cold(model,(pair,m0,y0),key)
    masks=[m0]
    estimates=[]
    rawstates=[]
    loss=[]
    if times is not None:
        mark=tick(x.device)
    for t in range(1,x.shape[1]):
        if train and (t-1)%3==0:
            state=state.detach()
        m=action(head,model,readout,None if t==1 else scale) if forced is None else forced[:,t]
        if times is not None:
            host=m.cpu()
            times.append(1000*(tick(x.device)-mark))
        y=reveal(x[:,t],m)
        if times is not None:
            mark=tick(x.device)
        eps=process_noise(model,packed(model,state),key)
        raw=head.assimilate(model,state,y,m,eps,None)
        readout,state=mod(state,raw,y,m,mode)
        if train:
            free=(~m)[:,None]
            loss.append((loss_map(readout,depth_chart(x[:,t]))*free).sum((1,2))/(98*56))
        else:
            estimates.append(readout)
            rawstates.append(raw)
        masks.append(m)
    if train:
        valid=torch.arange(1,x.shape[1],device=x.device)[None]<lengths[:,None]
        return ((torch.stack(loss,1)*valid).sum(1)/valid.sum(1)).mean()
    return torch.stack(estimates,1),torch.stack(masks,1),torch.stack(rawstates,1)


@torch.no_grad()
def calibrate(net,head,mod,items,modes):
    # Paired old-score histories and paired noise from training cases only.
    device=items[0].device
    def run(mode,forced=None):
        return unroll(net,head,mod,items,mode,generator(device,"calibration",4071),forced=forced)
    def moments(states):
        log=net.scores(packed(net,states[:,:-1].flatten(0,1))).clamp_min(1e-9).log()
        valid=(torch.arange(2,items[0].shape[1],device=device)[None]<items[-1][:,None])
        v=log[valid.flatten()]
        stats=[float(v.mean()),float(v.std(unbiased=False))]
        if not np.isfinite(stats).all() or stats[1]<1e-6:
            raise ValueError("degenerate estimator")
        return stats
    base,masks,_=run("base")
    target=moments(base)
    return {k:[moments(run(k,masks)[0]),target] for k in modes}


@torch.no_grad()
def development(net,head,mod,items,scale):
    x,*_,lengths=items
    z,m,_=unroll(net,head,mod,items,"joint",generator(x.device,"dev",4071),scale=scale)
    scores=measure(z.flatten(0,1),depth_chart(x[:,1:].flatten(0,1)),~m[:,1:].flatten(0,1))
    val=scores.reshape(len(x),-1,3)
    ok=torch.arange(1,x.shape[1],device=x.device)[None]<lengths[:,None]
    avg=((val*ok[...,None]).sum(1)/ok.sum(1,keepdim=True)).mean(0)
    if not torch.isfinite(avg).all():
        raise FloatingPointError("development")
    return avg.tolist()


def train(out,root,c,v,data,rec,net,head,mod,device):
    opt=torch.optim.AdamW(mod.parameters(),lr=.0015,weight_decay=.0001)
    latest=out/"last.pt"
    curve=[]
    if latest.exists():
        r=load(latest)
        if r["run"]!=digest(rec):raise ValueError("resume identity")
        mod.load_state_dict(r["mod"])
        opt.load_state_dict(r["opt"])
        curve=r["curve"]
    examples=batch(root,c,data,c["groups"]["train"][:256],False,24,device)
    dev=batch(root,v,data,v["cases"][:32],True,32,device)
    cal=[x[:32] for x in examples]
    for epoch in range(len(curve),EPOCHS):
        order=torch.randperm(256,generator=generator("cpu","correct",epoch))
        losses=[]
        mod.train()
        start=tick(device)
        for j,index in enumerate(order.split(8)):
            items=[a[index.to(device)] for a in examples]
            opt.zero_grad(set_to_none=True)
            value=unroll(net,head,mod,items,"joint",generator(device,"correct",epoch,j),train=True)
            if not torch.isfinite(value):raise FloatingPointError("training")
            value.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(value.item())
            if j in (0,15,31):
                print("RES_TRAIN",epoch+1,j+1,losses[-1],flush=True)
        mod.eval()
        mid=tick(device)
        scale=calibrate(net,head,mod,cal,["joint"])
        mae,crps,sd=development(net,head,mod,dev,scale["joint"])
        curve.append(dict(epoch=epoch+1,train_loss=np.mean(losses).item(),mae=mae,
                          crps=crps,sd=sd,objective=(mae+crps)/2,train_s=mid-start,dev_s=tick(device)-mid))
        save(out/f"epoch-{epoch+1}.pt",mod.state_dict())
        save(latest,dict(run=digest(rec),curve=curve,mod=mod.state_dict(),opt=opt.state_dict()))
        print("RES_DEV",curve[-1],flush=True)
    table(out/"curve.csv",curve)
    best=min(curve,key=lambda r:r["objective"])
    mod.load_state_dict(load(out/f"epoch-{best['epoch']}.pt"))
    scale=calibrate(net,head,mod.eval(),cal,MODES)
    save(out/"selected.pt",mod.state_dict())
    from .provenance import sha256
    atomic_json(out/"selected.json",dict(run=digest(rec),weights=sha256(out/"selected.pt"),
        scales=scale,epoch=best["epoch"],parameters=sum(p.numel() for p in mod.parameters()),
        peak_bytes=torch.cuda.max_memory_allocated()))
