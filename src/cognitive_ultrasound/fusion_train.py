"""Matched fine tuning. Policies only see the posterior preceding the action."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from .fusion_eval import policies,actions,SHA,locked,atomic_json,digest,sha256,table
from .fusion_bench import shared_info
from .hset_train import (Strategy, generator, from_cold, reveal, process_noise, packed, depth_chart,
                         policy_loss, batch, validate, tick, save, load)
from .hset import select
from .hset_report import chosen
from .belief_lock import bind

EPOCHS=8
BATCH=16
CAP=24
SEEDS=(3107,8131)


def inputs(z,p,empirical):
    # Same marginal variances, different cross-angle terms. Use correlation
    # plus a per-candidate expected residual reduction under the joint kernel.
    e=(z-z.mean(1,keepdim=True)).flatten(1,2)
    c=e.transpose(1,2)@e/e.shape[1]
    v=c.diagonal(dim1=1,dim2=2)
    sd=v.clamp_min(1e-12).sqrt()
    norm=sd[:,:,None]*sd[:,None]
    template=p/p[0,0]
    corr=(c/norm).clamp(-1,1) if empirical else template.expand_as(c)
    cov=c if empirical else norm*template
    benefit=2*(cov*p).sum(1)-v*p.square().sum(0)
    scale=v.mean(1,keepdim=True).clamp_min(1e-8)
    line=torch.stack(((v/scale).log1p(),(benefit/scale).asinh()),-1)
    pair=torch.stack((corr,corr.square(),template.expand_as(c),
                      line[:,:,0,None].expand_as(c),line[:,None,:,0].expand_as(c)),-1)
    return line,pair


def residual(d):
    h=nn.Sequential(nn.Linear(d,12),nn.SiLU(),nn.Linear(12,1))
    nn.init.zeros_(h[-1].weight)
    nn.init.zeros_(h[-1].bias)
    return h


class Fusion(Strategy):
    def __init__(self,prior,p,empirical):
        super().__init__("score")
        self.load_state_dict(prior)
        self.register_buffer("p",p.float())
        self.empirical=empirical
        self.line=residual(2)
        self.pair=residual(5)

    def logits(self,model,z):
        b,w=self.selector(z,model.scores(packed(model,z)))
        x,y=inputs(z,self.p,self.empirical)
        b=b+self.line(x).squeeze(-1).tanh()
        w=w+.25*self.pair(y).squeeze(-1).tanh()
        return b,w

    def plan(self,model,z):
        b,w=self.logits(model,z)
        m,o=select(b,w)
        return m,(b,w,o)


def train_step(model,head,items,p,seed,e,j):
    x,pair,mask,obs,lengths=items
    noise=generator(x.device,"fusion",seed,e,j)
    label=generator(x.device,"fusion_prefix",seed,e,j)
    z=from_cold(model,(pair,mask,obs),noise)
    valid=lengths.tolist()
    total=sum(k-1 for k in valid)
    loss=0.
    # Action is discrete. No gradients through the frozen filter. Release
    # selector activations frame by frame, one optimizer step per clip batch.
    for t in range(1,max(valid)):
        m,plan=head.plan(model,z)
        truth=depth_chart(x[:,t])
        ix=[i for i,k in enumerate(valid) if t<k]
        value=policy_loss(tuple(a[ix] for a in plan),(truth-z.mean(1))[ix],p,label)*len(ix)/total
        value.backward()
        loss=loss+value.detach()
        with torch.no_grad():
            eps=process_noise(model,packed(model,z),noise)
            z=head.assimilate(model,z,reveal(x[:,t],m),m,eps,p)
    return loss


def train(out,root,c,v,data,model,head,p,record):
    seed=record["seed"]
    opt=torch.optim.AdamW(head.parameters(),lr=record["lr"],weight_decay=.0001)
    device=p.device
    latest=out/"last.pt"
    curve=[]
    if latest.exists():
        snap=load(latest)
        if snap["run"]!=digest(record):
            raise ValueError("wrong snapshot")
        head.load_state_dict(snap["head"])
        opt.load_state_dict(snap["opt"])
        curve=snap["curve"]
    pool=[]
    dev=[batch(root,v,data,v["cases"][i:i+16],True,32,device) for i in range(0,64,16)]
    for e in range(len(curve),EPOCHS):
        order=torch.randperm(1024,generator=generator("cpu","order",seed,e))
        start=tick(device)
        head.train()
        losses=[]
        for j,ix in enumerate(order.split(BATCH)):
            if not pool:
                items=batch(root,c,data,[c["groups"]["train"][i] for i in ix.tolist()],False,CAP,device)
                if j==0:
                    slots=[a.new_empty((1024,*a.shape[1:])) for a in items]
                for dest,value in zip(slots,items):
                    dest[ix.to(device)]=value
            else:
                items=[a[ix.to(device)] for a in pool]
            opt.zero_grad(set_to_none=True)
            value=train_step(model,head,items,p,seed,e,j)
            if not torch.isfinite(value):
                raise FloatingPointError("objective")
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(float(value))
            if j in (0,15,31,47,63):
                print("FUSION_TRAIN",e+1,j+1,losses[-1],tick(device)-start,flush=True)
        if not pool:
            pool=slots
        mid=tick(device)
        proxy,mae=np.mean([validate(model,head.eval(),q,p) for q in dev],0).tolist()
        curve.append(dict(epoch=e+1,loss=float(np.mean(losses)),proxy=proxy,mae=mae,
                          supervised=int(pool[-1].sum())-1024,train_s=mid-start,dev_s=tick(device)-mid))
        save(out/f"epoch-{e+1}.pt",head.state_dict())
        save(latest,dict(run=digest(record),curve=curve,head=head.state_dict(),opt=opt.state_dict()))
        print("FUSION_DEV",curve[-1],flush=True)
    table(out/"curve.csv",curve)
    best=min(curve,key=lambda a:a["proxy"])
    path=out/"selected.pt"
    save(path,load(out/f"epoch-{best['epoch']}.pt"))
    atomic_json(out/"selected.json",dict(run=digest(record),weights=sha256(path),epoch=best["epoch"],
         dev_proxy=best["proxy"],parameters=sum(a.numel() for a in head.parameters()),
         peak_bytes=torch.cuda.max_memory_allocated()))


def run(out,data,arm):
    shared,info=shared_info(out,data)
    root,base,c,v=locked(out,data)
    seed=SEEDS[int(arm[-1])-1]
    record=dict(revision=(out/"revision.txt").read_text().strip(),arm=arm,seed=seed,shared=digest(info),
        score=SHA,epochs=EPOCHS,batch=BATCH,lr=.0004,cap=CAP,train=digest(c["groups"]["train"]),
        dev=info["development"],select="64 case macro recursive analytic MSE, first 32 frames",
        limit=160 if arm.endswith("1") else 64)
    bind(out,record)
    model,p,heads=policies(out,base,info)
    torch.manual_seed(seed)
    head=heads["score"]
    if arm!="continue1":
        head=Fusion(head.state_dict(),p,arm.startswith("real")).to(p.device)
    if not (out/"selected.json").exists():
        train(out,root,c,v,data,model,head,p,record)
    rec=chosen(out)
    head.load_state_dict(load(out/"selected.pt"))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    actions(out,data,shared,info,model,p,{arm:head.eval()},rec,record["limit"])


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
